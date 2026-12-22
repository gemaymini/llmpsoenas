"""Bounded, native function calling for Chat Completions and Responses."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .social import SocialKnowledgeBase

TOOL_LIMIT_NOTICE = (
    "Tool round limit reached. Output the final JSON immediately using your verified candidates."
)

# Matches DeepSeek internal DSML function-call markup (`<｜DSML｜...` / `<｜｜DSML｜｜...` / `<|DSML|...`)
_DSML_MARKUP_RE = re.compile(r"<[｜|]+\s*DSML\s*[｜|]+.*", flags=re.DOTALL | re.IGNORECASE)


def contains_dsml(text: Optional[str]) -> bool:
    """Return True if `text` contains raw DeepSeek DSML tool-call markup."""
    if not text:
        return False
    return bool(_DSML_MARKUP_RE.search(text))


def strip_dsml(text: Optional[str]) -> str:
    """Remove raw DeepSeek DSML tool-call markup from `text`."""
    if not text:
        return ""
    return _DSML_MARKUP_RE.sub("", text).strip()


@dataclass
class LLMResponse:
    content: str
    reasoning_content: Optional[str] = None
    raw_usage: dict[str, Any] = field(default_factory=dict)
    latency_sec: float = 0.0
    tool_calls: list[dict] = field(default_factory=list)
    # Responses API output includes reasoning and function calls needed for replay.
    output_items: list[dict] = field(default_factory=list)


class ToolSession:
    """Keep assistant calls and tool results separate from the user's text."""

    def __init__(self, knowledge: SocialKnowledgeBase, max_rounds: int = 8):
        self.knowledge = knowledge
        self.max_rounds = max_rounds
        self.rounds = 0
        self.messages: list[dict] = []
        self.events: list[dict] = []

    def grant_extra_rounds(self, extra_rounds: int = 3) -> None:
        """Grant an independent tool-round allowance starting from the current round count."""
        self.max_rounds = self.rounds + max(0, int(extra_rounds))

    def scrub_last_assistant(self) -> None:
        """Ensure no dirty `<｜｜DSML｜｜ calls>` response remains in conversation history before retry."""
        if not self.messages:
            return
        last = self.messages[-1]
        if last.get("role") == "assistant" and isinstance(last.get("content"), str):
            if contains_dsml(last["content"]):
                cleaned = strip_dsml(last["content"])
                last["content"] = cleaned or "[Incomplete draft omitted; awaiting final JSON]"

    def run(
        self,
        user_prompt: str,
        system_prompt: Optional[str],
        request: Callable[[list[dict], dict], LLMResponse],
        *,
        responses: bool = False,
        deepseek: bool = False,
    ) -> LLMResponse:
        if not self.messages and system_prompt:
            self.messages.append({"role": "system", "content": system_prompt})
        self.messages.append({"role": "user", "content": user_prompt})
        tools = [
            {"type": "function", **spec, "strict": False} if responses
            else {"type": "function", "function": spec}
            for spec in self.knowledge.functions
        ]
        while True:
            enabled = self.rounds < self.max_rounds
            if enabled:
                options: dict[str, Any] = {"tools": tools, "tool_choice": "auto"}
            elif deepseek:
                # Omit `tools` completely on DeepSeek's final forced-JSON turn so it never emits raw DSML.
                options = {}
            else:
                options = {"tools": tools, "tool_choice": "none"}
            response = request(list(self.messages), options)
            calls = response.tool_calls
            if not calls:
                hist_content = response.content
                if contains_dsml(hist_content):
                    hist_content = (
                        strip_dsml(hist_content)
                        or "[Incomplete draft omitted; awaiting final JSON]"
                    )
                self.messages.append({"role": "assistant", "content": hist_content})
                return response
            if not enabled:
                raise RuntimeError("Model requested tools despite tool_choice=none at the tool-round limit")
            self.rounds += 1
            reached_limit = self.rounds >= self.max_rounds
            if responses:
                self.messages.extend(response.output_items)
            else:
                msg = {"role": "assistant", "content": response.content or None, "tool_calls": calls}
                if deepseek and response.reasoning_content is not None:
                    msg["reasoning_content"] = response.reasoning_content
                self.messages.append(msg)

            events = []
            for idx, call in enumerate(calls):
                fn = call["function"]
                result = self.knowledge.execute(fn["name"], fn["arguments"])
                payload_for_model = result
                if reached_limit and idx == len(calls) - 1 and isinstance(result, dict):
                    payload_for_model = {**result, "notice": TOOL_LIMIT_NOTICE}
                text = json.dumps(payload_for_model, ensure_ascii=False, separators=(",", ":"))
                if responses:
                    self.messages.append({
                        "type": "function_call_output", "call_id": call["id"], "output": text,
                    })
                else:
                    self.messages.append({"role": "tool", "tool_call_id": call["id"], "content": text})
                events.append({"id": call["id"], **fn, "result": result})
            self.events.append({
                "round": self.rounds, "calls": events, "usage": response.raw_usage,
                "latency_sec": round(response.latency_sec, 3),
            })
