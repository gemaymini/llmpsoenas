"""OpenAI-compatible and DeepSeek clients with native tool calls and an offline simulator."""

from __future__ import annotations

import json
import logging
import random
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from ..config import LLMConfig
from ..search_space.nasbench201 import (
    EDGE_NAMES,
    NAS_BENCH_201_OPS,
    arch_str_to_ops,
    diff_architectures,
    format_transition_diff,
    has_active_path,
    normalize_arch_str,
    ops_to_arch_str,
)
from .tool_calling import LLMResponse, ToolSession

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


class BaseLLMClient(ABC):
    """Abstract interface for querying an LLM during PSO batch optimization."""

    @abstractmethod
    def generate(
        self, user_prompt: str, system_prompt: Optional[str] = None, *, tools: Optional[ToolSession] = None
    ) -> LLMResponse:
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

    def generate(
        self, user_prompt: str, system_prompt: Optional[str] = None, *, tools: Optional[ToolSession] = None
    ) -> LLMResponse:
        if tools is not None:
            deepseek = is_deepseek_model(self.cfg.model)
            return tools.run(
                user_prompt, system_prompt, self._request_turn,
                responses=self.cfg.api_mode == "responses" and not deepseek,
                deepseek=deepseek,
            )
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return self._request_turn(messages, {})

    def _request_turn(self, messages: List[Dict[str, Any]], options: dict) -> LLMResponse:
        last_err: Optional[Exception] = None
        attempts_made = 0
        for attempt in range(1, self.cfg.max_retries + 1):
            attempts_made = attempt
            t0 = time.monotonic()
            try:
                if self._sdk_client is not None:
                    resp = self._call_via_sdk(messages, options)
                else:
                    resp = self._call_via_urllib(messages, options)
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

    def _call_via_sdk(self, messages: List[Dict[str, Any]], options: dict) -> LLMResponse:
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
                **options,
            }
            oa_effort = self._effective_reasoning_effort_openai()
            if oa_effort:
                kwargs["reasoning"] = {"effort": oa_effort}
            if self.cfg.temperature is not None:
                kwargs["temperature"] = self.cfg.temperature
            if self.cfg.max_completion_tokens is not None:
                kwargs["max_output_tokens"] = self.cfg.max_completion_tokens

            raw = self._sdk_client.responses.create(**kwargs)
            return self._parse_responses({
                "output_text": getattr(raw, "output_text", ""),
                "output": [item.model_dump(exclude_none=True) for item in getattr(raw, "output", [])],
                "usage": raw.usage.model_dump() if getattr(raw, "usage", None) else {},
            })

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
                    **options,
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
                **options,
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
        message = {
            "content": msg.content,
            "tool_calls": [
                {"id": c.id, "function": {"name": c.function.name, "arguments": c.function.arguments}}
                for c in getattr(msg, "tool_calls", None) or []
            ],
        }
        if getattr(msg, "reasoning_content", None) is not None:
            message["reasoning_content"] = msg.reasoning_content
        elif getattr(msg, "reasoning", None) is not None:
            message["reasoning"] = msg.reasoning
        usage = raw.usage.model_dump() if getattr(raw, "usage", None) else {}
        return self._parse_chat(message, getattr(choice, "finish_reason", None), usage)

    def _call_via_urllib(self, messages: List[Dict[str, Any]], options: dict) -> LLMResponse:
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
            payload: Dict[str, Any] = {"model": self.cfg.model, "input": messages, **options}
            oa_effort = self._effective_reasoning_effort_openai()
            if oa_effort:
                payload["reasoning"] = {"effort": oa_effort}
            if self.cfg.max_completion_tokens is not None:
                payload["max_output_tokens"] = self.cfg.max_completion_tokens
            if self.cfg.temperature is not None:
                payload["temperature"] = self.cfg.temperature
            data = self._post_urllib_json(url, payload)
            return self._parse_responses(data)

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
                payload = {"model": self.cfg.model, "messages": messages, **options}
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
            payload = {"model": self.cfg.model, "messages": messages, **options}
            oa_effort = self._effective_reasoning_effort_openai()
            if oa_effort:
                payload["reasoning_effort"] = oa_effort
            if self.cfg.max_completion_tokens is not None:
                payload["max_completion_tokens"] = self.cfg.max_completion_tokens
            if self.cfg.temperature is not None:
                payload["temperature"] = self.cfg.temperature
            data = self._post_urllib_json(url, payload)

        choice = data["choices"][0]
        return self._parse_chat(choice["message"], choice.get("finish_reason"), data.get("usage") or {})

    @staticmethod
    def _parse_responses(data: dict) -> LLMResponse:
        items = data.get("output") or []
        raw_text = data.get("output_text") or "".join(
            part.get("text", "") for item in items for part in item.get("content") or []
            if part.get("type") in ("output_text", "text")
        )
        cleaned, inline_think = strip_inline_think_tags(raw_text)
        calls = [
            {"id": item["call_id"], "type": "function",
             "function": {"name": item["name"], "arguments": item["arguments"]}}
            for item in items if item.get("type") == "function_call"
        ]
        return LLMResponse(
            content=cleaned, reasoning_content=inline_think, raw_usage=data.get("usage") or {},
            tool_calls=calls, output_items=items,
        )

    @staticmethod
    def _parse_chat(msg: dict, finish_reason: Optional[str], usage: dict) -> LLMResponse:
        cleaned, inline_think = strip_inline_think_tags(msg.get("content") or "")
        reasoning = msg.get("reasoning_content", msg.get("reasoning") or inline_think)
        if reasoning is not None and not isinstance(reasoning, str):
            reasoning = json.dumps(reasoning, ensure_ascii=False)
        if finish_reason == "length" and (not cleaned or msg.get("tool_calls")):
            raise RuntimeError(
                "Model returned incomplete content (finish_reason='length'). "
                "Pass a larger `--max-tokens` or `--no-thinking`."
            )
        calls = [
            {"id": c["id"], "type": "function",
             "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}}
            for c in msg.get("tool_calls") or []
        ]
        return LLMResponse(content=cleaned, reasoning_content=reasoning, raw_usage=usage, tool_calls=calls)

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

    Reads the current, inertia and best positions from the batch and uses native
    tool messages for validated examples and candidate checks.
    """

    _PARTICLE_BLOCK_RE = re.compile(
        r"### Particle ID:\s*(\d+)\s*\n(.*?)(?=\n### Particle ID:|\n## 6\. Task|\Z)",
        flags=re.DOTALL,
    )

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(seed)

    @staticmethod
    def _extract_arch(pattern: str, text: str) -> Optional[str]:
        m = re.search(pattern, text)
        return normalize_arch_str(m.group(1).strip()) if m else None

    @staticmethod
    def _witness_clause(label: str, new_arch: str, ref_arch: str) -> str:
        diffs = diff_architectures(new_arch, ref_arch)
        if not diffs:
            return f"vs {label}: identical"
        d = diffs[0]
        return f"vs {label}: ({d.edge_name}) {d.op_a}!={d.op_b}"

    def generate(
        self, user_prompt: str, system_prompt: Optional[str] = None, *, tools: Optional[ToolSession] = None
    ) -> LLMResponse:
        if tools is None:
            return self._propose(user_prompt, {}, {}, None)
        return tools.run(user_prompt, system_prompt, self._mock_turn)

    @classmethod
    def _strategy(cls, prompt: str, pid: int, block: str) -> str:
        """Deterministic offline policy. The real model makes its own choice."""
        progress = re.search(r"Iteration `(\d+)/", prompt)
        iteration = int(progress[1]) if progress else 1
        curr_arch = cls._extract_arch(r"Current Encoding\*\*:\s*`([^`]+)`", block)
        pbest_arch = cls._extract_arch(r"pbest Encoding:\s*`([^`]+)`", block)
        allowed_match = re.search(r"Allowed strategies:\s*([^\n.]+)", prompt)
        allowed = {
            s.strip() for s in allowed_match[1].split(",")
        } if allowed_match else {"inertia", "cognitive", "social"}
        validation = re.search(r"Comparison: pbest = ([\d.]+)%, current = ([\d.]+)%", block)
        if (
            "cognitive" in allowed
            and curr_arch is not None
            and pbest_arch is not None
            and curr_arch != pbest_arch
            and validation
            and float(validation[1]) > float(validation[2])
        ):
            return "cognitive"
        if "social" in allowed and "social:" in prompt and (pid + iteration) % 2:
            return "social"
        return "inertia"

    def _mock_turn(self, messages: List[dict], options: dict) -> LLMResponse:
        """Exercise the same call IDs, history and read-only tools as a chat model."""
        prompt = next(m["content"] for m in messages if m["role"] == "user")
        ids = [int(m[1]) for m in self._PARTICLE_BLOCK_RE.finditer(prompt)]
        calls = []

        def request(name: str, **args: Any) -> None:
            calls.append({
                "id": f"mock_{len(messages)}_{len(calls)}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            })

        decoder = json.JSONDecoder()
        results = [decoder.raw_decode(m["content"].lstrip())[0] for m in messages if m["role"] == "tool"]
        schemas = {t["function"]["name"]: t["function"]["parameters"] for t in options.get("tools", ())}
        tool_enabled = bool(schemas) and options.get("tool_choice") == "auto"
        if (
            "query_distribution" in schemas
            or prompt.startswith("Relocate particle ")
            or any("edge_statistics" in r for r in results)
        ):
            return self._relocation_turn(prompt, schemas, results, request, calls, tool_enabled)
        if not results and tool_enabled:
            schema = schemas["query_social"]
            count = min(2, schema["properties"]["high_count"]["maximum"])
            for match in self._PARTICLE_BLOCK_RE.finditer(prompt):
                pid = int(match[1])
                if self._strategy(prompt, pid, match[2]) != "social":
                    continue
                request("query_social", particle_id=pid, high_count=count, low_count=count, order="nearest")
                request("get_gbest", particle_id=pid)
            if calls:
                return LLMResponse(content="", tool_calls=calls)

        examples: dict[int, dict] = {}
        blocked = {pid: set() for pid in ids}
        gbest = next((r["gbest_encoding"] for r in results if "gbest_encoding" in r), None)
        for result in results:
            pid = result.get("particle_id")
            if pid not in blocked:
                continue
            if "high" in result:
                examples[pid] = result
            for item in result.get("tabu", []):
                ops = list(arch_str_to_ops(result["gbest_encoding"]))
                ops[EDGE_NAMES.index(item["edge"])] = item["op"]
                blocked[pid].add(ops_to_arch_str(ops))
            blocked[pid].update(item["encoding"] for item in result.get("checks", []) if item["blocked"])

        # Keep the draft across tool turns, revising it only if a check failed.
        prior = next((m for m in reversed(messages) if m["role"] == "assistant"), None)
        if prior and prior.get("content") and messages[-1]["role"] == "tool":
            checked = [r for r in results if "checks" in r][-max(1, len(ids)):]
            if checked and not any(c["blocked"] for r in checked for c in r["checks"]):
                return LLMResponse(content=prior["content"])

        draft = self._propose(prompt, examples, blocked, gbest)
        if tool_enabled:
            for item in json.loads(draft.content)["particles"]:
                if item["novelty_witness"] == "restore pbest":
                    continue
                request("check_encodings", particle_id=item["particle_id"], encodings=[item["new_encoding"]])
            draft.tool_calls = calls
        return draft

    @staticmethod
    def _relocation_turn(
        prompt: str, schemas: dict, results: list, request, calls: list, tool_enabled: bool = True,
    ) -> LLMResponse:
        """Offline policy using only the same native tool observations as the real model."""
        if "query_social" in schemas:
            props = schemas["query_social"]["properties"]
            pid = props["particle_id"]["enum"][0]
            max_high = props["high_count"]["maximum"]
        else:
            m = re.search(r"Relocate particle (\d+)", prompt)
            pid = int(m[1]) if m else int(results[0]["particle_id"])
            max_high = 2
        if not results and tool_enabled:
            n = min(2, max_high)
            request("query_distribution", particle_id=pid)
            request("query_social", particle_id=pid, high_count=n, low_count=n, order="performance")
            return LLMResponse(content="", tool_calls=calls)

        distribution = next(r for r in results if "edge_statistics" in r)
        stats = distribution["edge_statistics"]
        # Test an underrepresented input filter or residual shortcut, and compare
        # with unconstrained candidates from other unexplored regions.
        candidates = [c for r in results for c in r.get("candidates", [])]
        if not candidates and tool_enabled:
            motifs = [("0->1", "nor_conv_3x3"), ("0->2", "nor_conv_3x3"), ("0->3", "skip_connect")]
            edge, op = min(motifs, key=lambda m: (stats[m[0]][m[1]]["swarm"], -stats[m[0]][m[1]]["lift_pp"]))
            request("find_unexplored", particle_id=pid, edge=edge, operator=op, count=3)
            request("find_unexplored", particle_id=pid, edge=edge, operator="any", count=3)
            return LLMResponse(content="", tool_calls=calls)
        checks = [c for r in results for c in r.get("checks", [])]
        if not checks and tool_enabled:
            drafts = list(dict.fromkeys(c["encoding"] for c in candidates))
            request("check_encodings", particle_id=pid, encodings=drafts)
            return LLMResponse(content="", tool_calls=calls)

        allowed = {c["encoding"] for c in checks if not c["blocked"]}
        samples = next(r for r in results if "high" in r)
        high = [arch_str_to_ops(r["encoding"]) for r in samples["high"]]
        low = [arch_str_to_ops(r["encoding"]) for r in samples["low"]]

        def rank(row: dict) -> tuple:
            ops = arch_str_to_ops(row["encoding"])
            prior = int("nor_conv_3x3" in ops[:2]) + int(ops[3] == "skip_connect")
            occupancy = sum(stats[e][op]["swarm"] for e, op in zip(EDGE_NAMES, ops))

            def overlap(group):
                return sum(a == b for ref in group for a, b in zip(ops, ref)) / max(1, len(group))

            return (prior, overlap(high) - overlap(low), row["mean_edge_lift_pp"], -occupancy)

        chosen = max((c for c in candidates if c["encoding"] in allowed), key=rank)
        ops = arch_str_to_ops(chosen["encoding"])
        direction = "Explore spatial filters and complementary residual paths in a new region."
        reason = (
            f"Among {distribution['unexplored_centers']} empty centers, compare {len(high)} high "
            f"and {len(low)} low samples. This cell has {rank(chosen)[0]} of two preferred motifs "
            f"(input 3x3 filter, direct skip) and mean edge lift {chosen['mean_edge_lift_pp']} pp. "
            f"The direct operator {ops[3]} occurs in {stats['0->3'][ops[3]]['swarm']} current cells."
        )
        return LLMResponse(content=json.dumps({"particles": [{
            "particle_id": pid, "strategy": "social", "direction": direction,
            "reason": reason, "new_encoding": chosen["encoding"],
        }]}))

    def _propose(
        self, user_prompt: str, samples: dict, blocked: dict, gbest_arch: Optional[str]
    ) -> LLMResponse:
        proposals = []
        retrieved_gbest = gbest_arch
        batch_chosen: List[tuple[int, str]] = []

        for match in self._PARTICLE_BLOCK_RE.finditer(user_prompt):
            pid = int(match.group(1))
            block_txt = match.group(2)
            curr_arch = self._extract_arch(r"Current Encoding\*\*:\s*`([^`]+)`", block_txt)
            pbest_arch = self._extract_arch(r"pbest Encoding:\s*`([^`]+)`", block_txt)
            if curr_arch is None or pbest_arch is None:
                continue

            prev_arch = self._extract_arch(r"Previous Original Encoding:\s*`([^`]+)`", block_txt)
            dup_arch = self._extract_arch(
                r"LLM-Proposed Duplicate Encoding \(Forbidden\):\s*`([^`]+)`", block_txt
            )

            curr_ops = list(arch_str_to_ops(curr_arch))
            pbest_ops = arch_str_to_ops(pbest_arch)

            new_ops = list(curr_ops)
            reasons: list[str] = []

            strategy = self._strategy(user_prompt, pid, block_txt)
            examples = samples.get(pid, {})
            high = [arch_str_to_ops(r["encoding"]) for r in examples.get("high", [])]
            low = [arch_str_to_ops(r["encoding"]) for r in examples.get("low", [])]
            if strategy == "social" and not (high or low):
                strategy = "inertia"
            gbest_arch = retrieved_gbest if strategy == "social" else None
            restore = False
            protected = None
            if strategy == "cognitive":
                different = [i for i in range(6) if curr_ops[i] != pbest_ops[i]]
                protected = self.rng.choice(different)
                new_ops[protected] = pbest_ops[protected]
                restore = new_ops == list(pbest_ops)
                if restore:
                    direction = (
                        f"Lock in pbest operator `{pbest_ops[protected]}` on ({EDGE_NAMES[protected]}) "
                        "(prior change degraded validation), and depart from pbest next by tuning mid/late convolutional branches."
                    )
                else:
                    direction = "Recover effective pbest pathways while refining remaining branches."
                reasons.append(f"Validation fell. Restore the personal-best operator on {EDGE_NAMES[protected]}")
            elif strategy == "social":
                def contrast(i: int, op: str) -> float:
                    good = sum(x[i] == op for x in high) / max(1, len(high))
                    bad = sum(x[i] == op for x in low) / max(1, len(low))
                    return good - bad

                _, idx, op = max(
                    (contrast(i, op) - contrast(i, old), i, op)
                    for i, old in enumerate(curr_ops) for op in NAS_BENCH_201_OPS if op != old
                )
                new_ops[idx] = op
                region = "input" if idx in (0, 1, 3) else "output" if idx >= 4 else "intermediate"
                direction = f"Favor {op} on {region} paths based on measured examples."
                reasons.append(f"Compared {len(high)} high and {len(low)} low samples on {EDGE_NAMES[idx]}")
            else:
                direction = "Increase 3x3 convolutions near the input and retain output shortcuts."
                targets = [i for i in (0, 1, 3, 2, 4, 5) if new_ops[i] != "nor_conv_3x3"]
                if targets:
                    new_ops[targets[0]] = "nor_conv_3x3"
                else:
                    new_ops[5] = "skip_connect"
                    direction = "Introduce a shortcut at the output to balance spatial filtering."
                reasons.append(direction)

            forbidden: set[str] = {curr_arch, pbest_arch} | blocked.get(pid, set())
            if gbest_arch is not None:
                forbidden.add(gbest_arch)
            forbidden.update(ops_to_arch_str(ops) for ops in high + low)
            if prev_arch is not None:
                forbidden.add(prev_arch)
            if dup_arch is not None:
                forbidden.add(dup_arch)
            for _, peer_arch in batch_chosen:
                forbidden.add(peer_arch)

            # Exploratory or novelty-witness correction if unchanged or colliding with any forbidden reference
            def novel(arch: str) -> bool:
                return arch not in forbidden and has_active_path(arch)

            cand_arch = ops_to_arch_str(new_ops)
            if not restore and not novel(cand_arch):
                preferred = ["nor_conv_3x3", "nor_conv_1x1", "skip_connect", "avg_pool_3x3"]
                edge_order = [i for i in range(6) if i != protected]
                self.rng.shuffle(edge_order)
                escaped = False
                for idx in edge_order:
                    op_choices = [op for op in preferred if op != new_ops[idx]] + [
                        op for op in NAS_BENCH_201_OPS if op not in preferred and op != new_ops[idx]
                    ]
                    for chosen in op_choices:
                        trial_ops = list(new_ops)
                        trial_ops[idx] = chosen
                        trial_arch = ops_to_arch_str(trial_ops)
                        if novel(trial_arch):
                            old_op = new_ops[idx]
                            new_ops = trial_ops
                            cand_arch = trial_arch
                            reasons.append(
                                f"Adjusted Edge ({EDGE_NAMES[idx]}) from `{old_op}` to `{chosen}` "
                                "during novelty-witness verification to ensure strict novelty and connectivity"
                            )
                            escaped = True
                            break
                    if escaped:
                        break
                if not escaped:
                    idx = self.rng.choice(edge_order)
                    alt_ops = [op for op in NAS_BENCH_201_OPS if op != new_ops[idx]]
                    old_op = new_ops[idx]
                    new_ops[idx] = self.rng.choice(alt_ops)
                    cand_arch = ops_to_arch_str(new_ops)
                    reasons.append(
                        f"Exploratory mutation on Edge ({EDGE_NAMES[idx]}) from `{old_op}` to `{new_ops[idx]}`"
                    )

            new_arch = cand_arch
            draft_edges = {edge_name: op for edge_name, op in zip(EDGE_NAMES, new_ops)}
            witness_parts = [self._witness_clause("current", new_arch, curr_arch)]
            if prev_arch is not None:
                witness_parts.append(self._witness_clause("previous", new_arch, prev_arch))
            if dup_arch is not None:
                witness_parts.append(self._witness_clause("llm_duplicate", new_arch, dup_arch))
            witness_parts.append(self._witness_clause("pbest", new_arch, pbest_arch))
            if gbest_arch is not None:
                witness_parts.append(self._witness_clause("gbest", new_arch, gbest_arch))
            for peer_pid, peer_arch in batch_chosen:
                witness_parts.append(self._witness_clause(f"peer P{peer_pid}", new_arch, peer_arch))

            batch_chosen.append((pid, new_arch))
            diff_summary = format_transition_diff(curr_arch, new_arch)
            proposals.append(
                {
                    "particle_id": pid,
                    "strategy": strategy,
                    "direction": direction,
                    "reason": f"Operator changes: {diff_summary}. Rationale: " + "; ".join(reasons) + ".",
                    "draft_edges": draft_edges,
                    "novelty_witness": "restore pbest" if restore else "; ".join(witness_parts),
                    "new_encoding": new_arch,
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
