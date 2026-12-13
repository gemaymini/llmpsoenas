"""OpenAI-compatible & DeepSeek V4 LLM client with thinking/reasoning mode support.

Configured by default for:
    model = "deepseek-v4.1-flash"
    api_base = "https://token0001.com/v1"
    reasoning_effort = "low"
"""

from __future__ import annotations

import json
import logging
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

logger = logging.getLogger("llm_pso_nas")

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_DEEPSEEK_DEFAULT_MAX_TOKENS = 8192


def is_deepseek_model(model: str) -> bool:
    """Return True if `model` targets the DeepSeek model family (e.g. `deepseek-v4.1-flash`)."""
    return "deepseek" in (model or "").strip().lower()


def build_deepseek_thinking_params(cfg: LLMConfig) -> Dict[str, Any]:
    """Build DeepSeek V4 `thinking` and `reasoning_effort` request parameters.

    DeepSeek V4 (`deepseek-v4.1-flash`, `deepseek-v4-pro`, `deepseek-flash`) enables
    thinking by default unless `thinking={"type": "disabled"}` is explicitly sent.
    When thinking is enabled, valid `reasoning_effort` levels are `low`, `medium`, `high`.
    """
    effort_raw = (cfg.reasoning_effort or "").strip().lower()
    disable_aliases = {"none", "disabled", "off", "false"}

    if cfg.thinking is False or effort_raw in disable_aliases:
        return {"thinking": {"type": "disabled"}}

    if cfg.thinking is True or bool(effort_raw):
        effort = "low" if effort_raw in ("", "minimal") else effort_raw
        params: Dict[str, Any] = {"thinking": {"type": "enabled"}}
        if effort in ("low", "medium", "high"):
            params["reasoning_effort"] = effort
        return params

    return {"thinking": {"type": "disabled"}}


def _extract_http_status_code(exc: Exception) -> Optional[int]:
    """Extract HTTP status code from OpenAI SDK `APIStatusError` or wrapped HTTP errors."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    match = re.search(r"\bHTTP\s+(\d{3})\b|\bError code:\s*(\d{3})\b", str(exc))
    if match:
        code_str = match.group(1) or match.group(2)
        return int(code_str)
    return None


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


def _relax_deepseek_params_on_400(
    err_text: str,
    extra_params: Dict[str, Any],
    max_tokens_box: List[Optional[int]],
    user_set_max_tokens: bool,
) -> bool:
    """Drop or relax unsupported optional DeepSeek parameters when an upstream relay returns HTTP 400.

    Returns True if parameters were adjusted and an immediate retry should be attempted.
    """
    lower = err_text.lower()
    if "max_tokens" in lower and max_tokens_box[0] is not None and not user_set_max_tokens:
        if max_tokens_box[0] > 4096:
            logger.warning("Upstream rejected max_tokens=%s; retrying with max_tokens=4096", max_tokens_box[0])
            max_tokens_box[0] = 4096
        else:
            logger.warning("Upstream rejected max_tokens=4096; retrying without max_tokens")
            max_tokens_box[0] = None
        return True

    generic_field_err = any(
        kw in lower for kw in ("unknown", "unrecognized", "extra", "unexpected", "invalid", "unsupported")
    )
    if "reasoning_effort" in extra_params and ("reasoning_effort" in lower or generic_field_err):
        logger.warning("Upstream rejected `reasoning_effort`; retrying without `reasoning_effort`")
        extra_params.pop("reasoning_effort", None)
        return True

    if "thinking" in extra_params and ("thinking" in lower or generic_field_err):
        logger.warning("Upstream rejected `thinking` parameter; retrying without `thinking`")
        extra_params.pop("thinking", None)
        return True

    return False


class OpenAILLMClient(BaseLLMClient):
    """OpenAI-compatible & DeepSeek V4 client supporting both `openai` SDK and `urllib` fallback."""

    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg
        if not cfg.api_key:
            raise ValueError(
                "LLM API key is missing. Set `DEEPSEEK_API_KEY`, `OPENAI_API_KEY`, or `LLM_API_KEY` "
                "(in environment or `.env`), pass `--api-key`, or run `--mock` for offline testing."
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

    def _effective_reasoning_effort_openai(self) -> Optional[str]:
        if self.cfg.thinking is False:
            return None
        effort = (self.cfg.reasoning_effort or "").strip()
        if not effort or effort.lower() in {"none", "disabled", "off", "false"}:
            return None
        return effort

    def generate(self, user_prompt: str, system_prompt: Optional[str] = None) -> LLMResponse:
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        last_err: Optional[Exception] = None
        attempts_made = 0
        for attempt in range(1, self.cfg.max_retries + 1):
            attempts_made = attempt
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
                status_code = _extract_http_status_code(exc)
                # Permanent auth / quota / permission errors (401, 402, 403): fail immediately
                if status_code in (401, 402, 403):
                    break
                if attempt >= self.cfg.max_retries:
                    break
                sleep_s = self.cfg.retry_backoff ** (attempt - 1)
                logger.warning(
                    "LLM request failed (model=%s, attempt %d/%d, %s%s), retrying in %.1fs",
                    self.cfg.model, attempt, self.cfg.max_retries, type(exc).__name__,
                    f", HTTP {status_code}" if status_code is not None else "", sleep_s,
                )
                time.sleep(sleep_s)

        status_code = _extract_http_status_code(last_err) if last_err is not None else None
        hint = ""
        if status_code in (401, 402, 403):
            hint = (
                " [Hint: check that your API key (`--api-key` / `DEEPSEEK_API_KEY` / `OPENAI_API_KEY`) "
                f"has remaining quota and channel-group permission for model '{self.cfg.model}']"
            )
        raise RuntimeError(
            f"LLM request to {self.cfg.api_base} (model={self.cfg.model}) failed "
            f"after {attempts_made} attempt(s): {last_err}{hint}"
        ) from last_err

    def _call_via_sdk(self, messages: List[Dict[str, str]]) -> LLMResponse:
        assert self._sdk_client is not None
        use_deepseek = is_deepseek_model(self.cfg.model)
        api_mode = self.cfg.api_mode
        if use_deepseek and api_mode == "responses":
            logger.warning(
                "Model '%s' uses /v1/chat/completions; switching api_mode from 'responses' to 'chat_completions'.",
                self.cfg.model,
            )
            api_mode = "chat_completions"

        if api_mode == "responses":
            kwargs: Dict[str, Any] = {
                "model": self.cfg.model,
                "input": messages,
            }
            oa_effort = self._effective_reasoning_effort_openai()
            if oa_effort:
                kwargs["reasoning"] = {"effort": oa_effort}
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

        # DeepSeek Chat Completions path (`deepseek-v4.1-flash`, `deepseek-v4-pro`, `deepseek-reasoner`, etc.)
        if use_deepseek:
            extra_params = build_deepseek_thinking_params(self.cfg)
            user_set_max = self.cfg.max_completion_tokens is not None
            max_tokens_box: List[Optional[int]] = [
                self.cfg.max_completion_tokens
                if user_set_max
                else _DEEPSEEK_DEFAULT_MAX_TOKENS
            ]
            while True:
                ds_kwargs: Dict[str, Any] = {
                    "model": self.cfg.model,
                    "messages": messages,
                }
                if self.cfg.temperature is not None:
                    ds_kwargs["temperature"] = self.cfg.temperature
                if max_tokens_box[0] is not None:
                    ds_kwargs["max_tokens"] = max_tokens_box[0]
                if extra_params:
                    ds_kwargs["extra_body"] = dict(extra_params)

                try:
                    raw = self._sdk_client.chat.completions.create(**ds_kwargs)
                    break
                except Exception as exc:  # noqa: BLE001
                    if _extract_http_status_code(exc) == 400 and _relax_deepseek_params_on_400(
                        str(exc), extra_params, max_tokens_box, user_set_max
                    ):
                        continue
                    raise
        else:
            # Standard OpenAI Chat Completions API (/v1/chat/completions)
            kwargs = {
                "model": self.cfg.model,
                "messages": messages,
            }
            if self.cfg.temperature is not None:
                kwargs["temperature"] = self.cfg.temperature
            if self.cfg.max_completion_tokens is not None:
                kwargs["max_completion_tokens"] = self.cfg.max_completion_tokens

            oa_effort = self._effective_reasoning_effort_openai()
            try:
                if oa_effort:
                    raw = self._sdk_client.chat.completions.create(
                        reasoning_effort=oa_effort,
                        **kwargs,
                    )
                else:
                    raw = self._sdk_client.chat.completions.create(**kwargs)
            except TypeError:
                logger.warning("SDK rejected chat arguments, retrying with extra_body")
                extra_body = {"reasoning_effort": oa_effort} if oa_effort else None
                raw = self._sdk_client.chat.completions.create(extra_body=extra_body, **kwargs)

        choice = raw.choices[0]
        msg = choice.message
        raw_text = msg.content or ""
        cleaned, inline_think = strip_inline_think_tags(raw_text)
        reasoning = (
            getattr(msg, "reasoning_content", None)
            or getattr(msg, "reasoning", None)
            or inline_think
        )
        if reasoning is not None and not isinstance(reasoning, str):
            reasoning = json.dumps(reasoning, ensure_ascii=False)
        if not cleaned.strip() and getattr(choice, "finish_reason", None) == "length":
            raise RuntimeError(
                "Model returned empty content (finish_reason='length'); reasoning tokens "
                "exhausted max_tokens. Pass a larger `--max-tokens` or `--no-thinking`."
            )
        usage = raw.usage.model_dump() if getattr(raw, "usage", None) is not None else {}
        return LLMResponse(
            content=cleaned,
            reasoning_content=reasoning,
            raw_usage=usage,
        )

    def _call_via_urllib(self, messages: List[Dict[str, str]]) -> LLMResponse:
        base = self.cfg.api_base.rstrip("/")
        use_deepseek = is_deepseek_model(self.cfg.model)
        api_mode = self.cfg.api_mode
        if use_deepseek and api_mode == "responses":
            logger.warning(
                "Model '%s' uses /v1/chat/completions; switching api_mode from 'responses' to 'chat_completions'.",
                self.cfg.model,
            )
            api_mode = "chat_completions"

        if api_mode == "responses":
            url = f"{base}/responses"
            payload: Dict[str, Any] = {"model": self.cfg.model, "input": messages}
            oa_effort = self._effective_reasoning_effort_openai()
            if oa_effort:
                payload["reasoning"] = {"effort": oa_effort}
            if self.cfg.max_completion_tokens is not None:
                payload["max_output_tokens"] = self.cfg.max_completion_tokens
            if self.cfg.temperature is not None:
                payload["temperature"] = self.cfg.temperature
            data = self._post_urllib_json(url, payload)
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

        url = f"{base}/chat/completions"
        if use_deepseek:
            extra_params = build_deepseek_thinking_params(self.cfg)
            user_set_max = self.cfg.max_completion_tokens is not None
            max_tokens_box: List[Optional[int]] = [
                self.cfg.max_completion_tokens
                if user_set_max
                else _DEEPSEEK_DEFAULT_MAX_TOKENS
            ]
            while True:
                payload = {"model": self.cfg.model, "messages": messages}
                if self.cfg.temperature is not None:
                    payload["temperature"] = self.cfg.temperature
                if max_tokens_box[0] is not None:
                    payload["max_tokens"] = max_tokens_box[0]
                payload.update(extra_params)
                try:
                    data = self._post_urllib_json(url, payload)
                    break
                except Exception as exc:  # noqa: BLE001
                    if _extract_http_status_code(exc) == 400 and _relax_deepseek_params_on_400(
                        str(exc), extra_params, max_tokens_box, user_set_max
                    ):
                        continue
                    raise
        else:
            payload = {"model": self.cfg.model, "messages": messages}
            oa_effort = self._effective_reasoning_effort_openai()
            if oa_effort:
                payload["reasoning_effort"] = oa_effort
            if self.cfg.max_completion_tokens is not None:
                payload["max_completion_tokens"] = self.cfg.max_completion_tokens
            if self.cfg.temperature is not None:
                payload["temperature"] = self.cfg.temperature
            data = self._post_urllib_json(url, payload)

        choice = data["choices"][0]
        choice_msg = choice["message"]
        raw_text = choice_msg.get("content") or ""
        cleaned, inline_think = strip_inline_think_tags(raw_text)
        reasoning = (
            choice_msg.get("reasoning_content")
            or choice_msg.get("reasoning")
            or inline_think
        )
        if not cleaned.strip() and choice.get("finish_reason") == "length":
            raise RuntimeError(
                "Model returned empty content (finish_reason='length'); reasoning tokens "
                "exhausted max_tokens. Pass a larger `--max-tokens` or `--no-thinking`."
            )
        return LLMResponse(
            content=cleaned,
            reasoning_content=reasoning,
            raw_usage=data.get("usage", {}),
        )

    def _post_urllib_json(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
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
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as http_err:
            err_body = http_err.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {http_err.code} from {url}: {err_body}") from http_err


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
