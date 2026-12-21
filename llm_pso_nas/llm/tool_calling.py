"""Bounded, native function calling for Chat Completions and Responses."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .social import SocialKnowledgeBase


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

    def __init__(self, knowledge: SocialKnowledgeBase, max_rounds: int = 5):
        self.knowledge = knowledge
        self.max_rounds = max_rounds
        self.rounds = 0
        self.messages: list[dict] = []
        self.events: list[dict] = []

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
            options = {"tools": tools, "tool_choice": "auto" if enabled else "none"}
            response = request(list(self.messages), options)
            calls = response.tool_calls
            if not calls:
                self.messages.append({"role": "assistant", "content": response.content})
                return response
            if not enabled:
                raise RuntimeError("Model requested tools despite tool_choice=none at the tool-round limit")
            self.rounds += 1
            if responses:
                self.messages.extend(response.output_items)
            else:
                msg = {"role": "assistant", "content": response.content or None, "tool_calls": calls}
                if deepseek and response.reasoning_content is not None:
                    msg["reasoning_content"] = response.reasoning_content
                self.messages.append(msg)

            events = []
            for call in calls:
                fn = call["function"]
                result = self.knowledge.execute(fn["name"], fn["arguments"])
                text = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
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
