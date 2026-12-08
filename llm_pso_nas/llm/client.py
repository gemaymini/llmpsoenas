"""OpenAI-compatible LLM client with low-effort thinking/reasoning mode support.

Configured by default for:
    model = "gpt-6.1-sol"
    api_base = "https://token0001.com/v1"
    reasoning_effort = "low"
"""

from __future__ import annotations

import json
import random
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..config import LLMConfig
from ..search_space.nasbench201 import (
    EDGE_NAMES,
    NAS_BENCH_201_OPS,
    arch_str_to_ops,
    format_transition_diff,
    ops_to_arch_str,
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


def strip_inline_think_tags(text: str) -> tuple[str, Optional[str]]:
    """Separate inline `<think>...</think>` blocks (if emitted by proxy) from final answer."""
    matches = _THINK_BLOCK_RE.findall(text)
    if not matches:
        return text.strip(), None
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    return cleaned, "\n".join(matches)


@dataclass
class LLMResponse:
    """Normalized response returned by an LLM call."""

    content: str
    reasoning_content: Optional[str] = None
    raw_usage: Dict[str, Any] = field(default_factory=dict)
    latency_sec: float = 0.0


class BaseLLMClient(ABC):
    """Abstract interface for querying an LLM during PSO batch optimization."""

    @abstractmethod
    def generate(self, user_prompt: str, system_prompt: Optional[str] = None) -> LLMResponse:
        """Send prompt and return normalized `LLMResponse`."""


class OpenAILLMClient(BaseLLMClient):
    """OpenAI-compatible client supporting both `openai` SDK and `urllib` HTTP fallback."""

    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg
        if not cfg.api_key:
            raise ValueError(
                "LLM API key is missing. Set `OPENAI_API_KEY` (or `LLM_API_KEY`) environment "
                "variable, pass `--api-key`, or run `--mock` for offline testing."
            )
        self._sdk_client = None
        try:
            from openai import OpenAI

            self._sdk_client = OpenAI(
                api_key=cfg.api_key,
                base_url=cfg.api_base.rstrip("/"),
                timeout=cfg.timeout,
                max_retries=0,  # Managed explicitly in `generate` for unified backoff control
            )
        except ImportError:
            self._sdk_client = None

    def generate(self, user_prompt: str, system_prompt: Optional[str] = None) -> LLMResponse:
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        last_err: Optional[Exception] = None
        for attempt in range(1, self.cfg.max_retries + 1):
            t0 = time.monotonic()
            try:
                if self._sdk_client is not None:
                    resp = self._call_via_sdk(messages)
                else:
                    resp = self._call_via_urllib(messages)
                resp.latency_sec = time.monotonic() - t0
                return resp
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt >= self.cfg.max_retries:
                    break
                sleep_s = self.cfg.retry_backoff ** (attempt - 1)
                time.sleep(sleep_s)

        raise RuntimeError(
            f"LLM request to {self.cfg.api_base} (model={self.cfg.model}) failed "
            f"after {self.cfg.max_retries} attempts: {last_err}"
        ) from last_err

    def _call_via_sdk(self, messages: List[Dict[str, str]]) -> LLMResponse:
        assert self._sdk_client is not None
        if self.cfg.api_mode == "responses":
            kwargs: Dict[str, Any] = {
                "model": self.cfg.model,
                "input": messages,
            }
            if self.cfg.reasoning_effort:
                kwargs["reasoning"] = {"effort": self.cfg.reasoning_effort}
            if self.cfg.temperature is not None:
                kwargs["temperature"] = self.cfg.temperature
            if self.cfg.max_completion_tokens is not None:
                kwargs["max_output_tokens"] = self.cfg.max_completion_tokens

            raw = self._sdk_client.responses.create(**kwargs)
            text = getattr(raw, "output_text", "") or ""
            cleaned, inline_think = strip_inline_think_tags(text)
            usage = raw.usage.model_dump() if getattr(raw, "usage", None) is not None else {}
            return LLMResponse(
                content=cleaned,
                reasoning_content=inline_think,
                raw_usage=usage,
            )

        # Standard Chat Completions API (/v1/chat/completions)
        kwargs = {
            "model": self.cfg.model,
            "messages": messages,
        }
        if self.cfg.temperature is not None:
            kwargs["temperature"] = self.cfg.temperature
        if self.cfg.max_completion_tokens is not None:
            kwargs["max_completion_tokens"] = self.cfg.max_completion_tokens

        try:
            if self.cfg.reasoning_effort:
                raw = self._sdk_client.chat.completions.create(
                    reasoning_effort=self.cfg.reasoning_effort,
                    **kwargs,
                )
            else:
                raw = self._sdk_client.chat.completions.create(**kwargs)
        except TypeError:
            # Compatibility with older openai>=1.x releases where `reasoning_effort` goes via extra_body
            extra_body = (
                {"reasoning_effort": self.cfg.reasoning_effort}
                if self.cfg.reasoning_effort
                else None
            )
            raw = self._sdk_client.chat.completions.create(extra_body=extra_body, **kwargs)

        msg = raw.choices[0].message
        raw_text = msg.content or ""
        cleaned, inline_think = strip_inline_think_tags(raw_text)
        reasoning = (
            getattr(msg, "reasoning_content", None)
            or getattr(msg, "reasoning", None)
            or inline_think
        )
        if reasoning is not None and not isinstance(reasoning, str):
            reasoning = json.dumps(reasoning, ensure_ascii=False)
        usage = raw.usage.model_dump() if getattr(raw, "usage", None) is not None else {}
        return LLMResponse(
            content=cleaned,
            reasoning_content=reasoning,
            raw_usage=usage,
        )

    def _call_via_urllib(self, messages: List[Dict[str, str]]) -> LLMResponse:
        base = self.cfg.api_base.rstrip("/")
        if self.cfg.api_mode == "responses":
            url = f"{base}/responses"
            payload: Dict[str, Any] = {"model": self.cfg.model, "input": messages}
            if self.cfg.reasoning_effort:
                payload["reasoning"] = {"effort": self.cfg.reasoning_effort}
            if self.cfg.max_completion_tokens is not None:
                payload["max_output_tokens"] = self.cfg.max_completion_tokens
        else:
            url = f"{base}/chat/completions"
            payload = {"model": self.cfg.model, "messages": messages}
            if self.cfg.reasoning_effort:
                payload["reasoning_effort"] = self.cfg.reasoning_effort
            if self.cfg.max_completion_tokens is not None:
                payload["max_completion_tokens"] = self.cfg.max_completion_tokens

        if self.cfg.temperature is not None:
            payload["temperature"] = self.cfg.temperature

        req = urllib.request.Request(
            url=url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.cfg.api_key}",
                "User-Agent": "llm-pso-nas/0.1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as http_err:
            err_body = http_err.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {http_err.code} from {url}: {err_body}") from http_err

        if self.cfg.api_mode == "responses":
            raw_text = data.get("output_text", "")
            if not raw_text:
                for item in data.get("output", []):
                    for c in item.get("content", []):
                        if c.get("type") in ("output_text", "text"):
                            raw_text += c.get("text", "")
            cleaned, inline_think = strip_inline_think_tags(raw_text)
            return LLMResponse(
                content=cleaned,
                reasoning_content=inline_think,
                raw_usage=data.get("usage", {}),
            )

        choice_msg = data["choices"][0]["message"]
        raw_text = choice_msg.get("content") or ""
        cleaned, inline_think = strip_inline_think_tags(raw_text)
        reasoning = (
            choice_msg.get("reasoning_content")
            or choice_msg.get("reasoning")
            or inline_think
        )
        return LLMResponse(
            content=cleaned,
            reasoning_content=reasoning,
            raw_usage=data.get("usage", {}),
        )


class MockLLMClient(BaseLLMClient):
    """Heuristic PSO-emulating mock LLM for offline end-to-end testing without API tokens.

    Extracts each particle's `particle_id`, current encoding, `pbest`, and `gbest` directly
    from the generated prompt, performs cognitive + social operator recombination plus guided
    exploration, and emits valid JSON matching the output schema.
    """

    _PARTICLE_HEADER_RE = re.compile(
        r"### Particle ID:\s*(\d+)\s*.*?Current Encoding\*\*:\s*`([^`]+)`.*?pbest Encoding:\s*`([^`]+)`.*?gbest Encoding:\s*`([^`]+)`",
        flags=re.DOTALL,
    )

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)

    def generate(self, user_prompt: str, system_prompt: Optional[str] = None) -> LLMResponse:
        proposals = []
        for match in self._PARTICLE_HEADER_RE.finditer(user_prompt):
            pid = int(match.group(1))
            curr_arch = match.group(2).strip()
            pbest_arch = match.group(3).strip()
            gbest_arch = match.group(4).strip()

            curr_ops = list(arch_str_to_ops(curr_arch))
            pbest_ops = arch_str_to_ops(pbest_arch)
            gbest_ops = arch_str_to_ops(gbest_arch)

            new_ops = list(curr_ops)
            reasons: list[str] = []

            # Cognitive pull: revert 1 differing edge toward pbest if any
            pbest_diff_indices = [i for i in range(6) if new_ops[i] != pbest_ops[i]]
            if pbest_diff_indices:
                idx = self.rng.choice(pbest_diff_indices)
                old_op = new_ops[idx]
                new_ops[idx] = pbest_ops[idx]
                reasons.append(
                    f"Guided by Cognitive pbest comparison, reverted Edge ({EDGE_NAMES[idx]}) from "
                    f"`{old_op}` back to `{pbest_ops[idx]}` to restore an effective feature pathway"
                )

            # Social pull: learn 1 differing edge from gbest if any
            gbest_diff_indices = [i for i in range(6) if new_ops[i] != gbest_ops[i]]
            if gbest_diff_indices:
                idx = self.rng.choice(gbest_diff_indices)
                old_op = new_ops[idx]
                new_ops[idx] = gbest_ops[idx]
                reasons.append(
                    f"Guided by Social gbest comparison, updated Edge ({EDGE_NAMES[idx]}) from "
                    f"`{old_op}` to `{gbest_ops[idx]}` to adopt a proven global-best topological motif"
                )

            # Exploratory mutation if already aligned with pbest & gbest
            if new_ops == curr_ops:
                idx = self.rng.randrange(6)
                preferred = ["nor_conv_3x3", "nor_conv_1x1", "skip_connect"]
                candidates = [op for op in preferred if op != new_ops[idx]] or [
                    op for op in NAS_BENCH_201_OPS if op != new_ops[idx]
                ]
                chosen = self.rng.choice(candidates)
                old_op = new_ops[idx]
                new_ops[idx] = chosen
                reasons.append(
                    f"Current encoding already aligns with pbest and gbest; following Inertia exploration, "
                    f"upgraded Edge ({EDGE_NAMES[idx]}) from `{old_op}` to `{chosen}` to increase expressivity"
                )

            new_arch = ops_to_arch_str(new_ops)
            diff_summary = format_transition_diff(curr_arch, new_arch)
            proposals.append(
                {
                    "particle_id": pid,
                    "new_encoding": new_arch,
                    "changed_edges": [s.strip() for s in diff_summary.split(";")],
                    "reason": f"Operator changes: {diff_summary}. Rationale: " + "; ".join(reasons) + ".",
                }
            )

        payload = json.dumps({"particles": proposals}, ensure_ascii=False, indent=2)
        return LLMResponse(
            content=payload,
            reasoning_content="Mock low-effort reasoning trace.",
            raw_usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            latency_sec=0.001,
        )


def build_llm_client(cfg: LLMConfig, use_mock: bool = False, seed: int = 42) -> BaseLLMClient:
    """Factory to instantiate either the real OpenAI-compatible client or the offline mock."""
    if use_mock:
        return MockLLMClient(seed=seed)
    return OpenAILLMClient(cfg)
