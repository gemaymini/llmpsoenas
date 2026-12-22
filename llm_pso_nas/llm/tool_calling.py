"""Bounded, native function calling for Chat Completions and Responses."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .social import SocialKnowledgeBase

PROPOSE_MAX_TOOL_ROUNDS = 8
RETRY_EXTRA_TOOL_ROUNDS = 3
ROUND_LIMIT_NOTICE = (
    "Tool round limit reached. Output the final JSON immediately using your verified candidates."
)

_DSML_RE = re.compile(r"<[｜|]{1,4}\s*DSML\s*[｜|]{1,4}.*", flags=re.DOTALL | re.IGNORECASE)


def has_dsml_markup(text: str) -> bool:
    """Return True if `text` contains leaked DeepSeek DSML tool-call markup."""
    return bool(text and _DSML_RE.search(text))


def strip_dsml_markup(text: str) -> tuple[str, bool]:
    """Strip leaked `<｜DSML｜...>` / `<||DSML||...>` blocks from assistant text."""
    if not text or not _DSML_RE.search(text):
        return text, False
    return _DSML_RE.sub("", text).strip(), True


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

    def __init__(self, knowledge: SocialKnowledgeBase, max_rounds: int = PROPOSE_MAX_TOOL_ROUNDS):
        self.knowledge = knowledge
        self.max_rounds = max_rounds
        self.rounds = 0
        self.messages: list[dict] = []
        self.events: list[dict] = []

    @property
    def has_history(self) -> bool:
        """Return True if non-system conversation turns exist in `self.messages`."""
        return any(m.get("role") != "system" for m in self.messages)

    def add_quota(self, extra_rounds: int = RETRY_EXTRA_TOOL_ROUNDS) -> None:
        """Supplement extra tool-calling rounds for retry or `social_repair`."""
        if extra_rounds > 0:
            self.max_rounds += extra_rounds

    def prepare_retry(
        self,
        raw_reply: str = "",
        extra_rounds: int = RETRY_EXTRA_TOOL_ROUNDS,
    ) -> None:
        """Remove any failed dirty DSML reply from `self.messages` and supplement tool quota."""
        if (
            self.messages
            and self.messages[-1].get("role") == "assistant"
            and not self.messages[-1].get("tool_calls")
        ):
            stored = str(self.messages[-1].get("content") or "")
            if has_dsml_markup(raw_reply) or has_dsml_markup(stored) or not stored.strip():
                self.messages.pop()

        if self.messages and self.messages[-1].get("role") == "user":
            # No tool turns occurred after that user prompt; pop it to avoid consecutive user turns.
            self.messages.pop()

        self.add_quota(extra_rounds)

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
                # Omit `tools` completely at the final generation turn for DeepSeek so the
                # server does not inject DSML tool templates that trigger raw `<｜DSML｜...>` text.
                options = {}
            else:
                options = {"tools": tools, "tool_choice": "none"}

            response = request(list(self.messages), options)
            calls = response.tool_calls
            if not calls:
                clean_content, had_dsml = strip_dsml_markup(response.content)
                if not had_dsml:
                    self.messages.append({"role": "assistant", "content": response.content})
                elif clean_content:
                    self.messages.append({"role": "assistant", "content": clean_content})
                return response
            if not enabled:
                raise RuntimeError("Model requested tools despite reaching the tool-round limit")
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
                text = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
                if reached_limit and idx == len(calls) - 1:
                    text = f"{text}\n{ROUND_LIMIT_NOTICE}"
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
