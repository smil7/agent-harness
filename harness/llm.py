"""Model access: one wrapper that every call goes through, plus a mock model.

Every call returns an LLMResponse with plain-dict content blocks, so the rest of
the harness never depends on SDK objects. The CostTracker records tokens and
dollars per call.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class LLMResponse:
    content: list[dict[str, Any]]
    stop_reason: str
    input_tokens: int
    output_tokens: int

    @property
    def text(self) -> str:
        return "\n".join(b["text"] for b in self.content if b.get("type") == "text")

    @property
    def tool_uses(self) -> list[dict[str, Any]]:
        return [b for b in self.content if b.get("type") == "tool_use"]


class LLM(Protocol):
    def create(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        system: str | None = None,
        max_tokens: int = 1024,
    ) -> LLMResponse: ...


# --------------------------------------------------------------------------- cost


@dataclass
class CallRecord:
    purpose: str
    input_tokens: int
    output_tokens: int
    usd: float


@dataclass
class CostTracker:
    """Turns token usage into dollars. Prices are USD per 1M tokens."""

    price_in: float = 0.0
    price_out: float = 0.0
    calls: list[CallRecord] = field(default_factory=list)
    verbose: bool = True

    def record(self, resp: LLMResponse, purpose: str) -> CallRecord:
        usd = (resp.input_tokens * self.price_in + resp.output_tokens * self.price_out) / 1e6
        rec = CallRecord(purpose, resp.input_tokens, resp.output_tokens, usd)
        self.calls.append(rec)
        if self.verbose:
            print(f"  [{purpose}] tokens in={rec.input_tokens} out={rec.output_tokens} ${usd:.5f}")
        return rec

    @property
    def total_usd(self) -> float:
        return sum(c.usd for c in self.calls)

    @property
    def total_tokens(self) -> int:
        return sum(c.input_tokens + c.output_tokens for c in self.calls)

    def summary(self) -> str:
        by_purpose: dict[str, float] = {}
        for c in self.calls:
            by_purpose[c.purpose] = by_purpose.get(c.purpose, 0.0) + c.usd
        parts = ", ".join(f"{k}=${v:.5f}" for k, v in by_purpose.items())
        return (
            f"{len(self.calls)} calls, {self.total_tokens} tokens, "
            f"${self.total_usd:.5f} total ({parts or 'no calls'})"
        )


def call_llm(
    llm: LLM,
    cost: CostTracker,
    purpose: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    system: str | None = None,
    max_tokens: int = 1024,
) -> LLMResponse:
    """The single choke point for model calls: call, then log tokens and cost."""
    resp = llm.create(messages=messages, tools=tools, system=system, max_tokens=max_tokens)
    cost.record(resp, purpose)
    return resp


# --------------------------------------------------------------------------- real model


def _block_to_dict(block: Any) -> dict[str, Any]:
    if isinstance(block, dict):
        return block
    return block.model_dump(mode="json", exclude_none=True)


class AnthropicLLM:
    """Claude through the official SDK. Needs ANTHROPIC_API_KEY in the environment."""

    def __init__(self, model: str):
        from anthropic import Anthropic  # imported here so --mock needs no key

        self.client = Anthropic()
        self.model = model

    def create(self, messages, tools=None, system=None, max_tokens=1024) -> LLMResponse:
        kwargs: dict[str, Any] = {"model": self.model, "max_tokens": max_tokens, "messages": messages}
        if tools:
            kwargs["tools"] = tools
        if system:
            kwargs["system"] = system
        resp = self.client.messages.create(**kwargs)
        return LLMResponse(
            content=[_block_to_dict(b) for b in resp.content],
            stop_reason=resp.stop_reason or "end_turn",
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
        )


# --------------------------------------------------------------------------- mock model


def estimate_tokens(obj: Any) -> int:
    """Rough token count (~4 characters per token). Used only by the mock."""
    text = obj if isinstance(obj, str) else json.dumps(obj, default=str)
    return max(1, len(text) // 4)


class MockLLM:
    """A scripted stand-in for Claude so the whole loop runs without an API key.

    It follows the same protocol as the real model: it asks for tools with
    tool_use blocks, reads tool_result blocks, and answers in text. Token counts
    are estimated from the size of the request, so the budget and compaction
    logic behave like they would with a real model.
    """

    PRODUCTS = ("drug_a", "drug_b")

    def __init__(self) -> None:
        self._next_id = 0

    def _id(self) -> str:
        self._next_id += 1
        return f"toolu_mock_{self._next_id}"

    def create(self, messages, tools=None, system=None, max_tokens=1024) -> LLMResponse:
        last = messages[-1]
        content = last["content"]

        if isinstance(content, str) and content.startswith("[compaction request]"):
            blocks = [{"type": "text", "text": self._summarize(content)}]
        elif isinstance(content, list) and any(b.get("type") == "tool_result" for b in content):
            blocks = [{"type": "text", "text": self._answer_from_results(content)}]
        else:
            question = content if isinstance(content, str) else str(content)
            calls = self._plan_tool_calls(question, messages, tools or [])
            if calls:
                blocks = calls
            elif any(w in question.lower() for w in ("summarize", "so far", "recap")):
                # Answer from memory only: proves facts survived compaction.
                blocks = [{"type": "text", "text": "From memory: " + self._facts(json.dumps(messages, default=str))}]
            else:
                blocks = [{"type": "text", "text": "I don't have a tool for that question."}]

        stop = "tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn"
        return LLMResponse(
            content=blocks,
            stop_reason=stop,
            input_tokens=estimate_tokens([system or "", tools or [], messages]),
            output_tokens=estimate_tokens(blocks),
        )

    def _plan_tool_calls(self, question, messages, tools):
        names = {t["name"] for t in tools}
        q = question.lower()
        products = [p for p in self.PRODUCTS if p in q or p.replace("_", " ") in q]
        if not products:  # follow-up like "and the other one?": reuse earlier products
            history = json.dumps(messages[:-1], default=str).lower()
            products = [p for p in self.PRODUCTS if p in history]
        quarter = (re.findall(r"\bq[1-4]\b", q) or ["q2"])[-1].upper()
        calls = []
        if "get_sales" in names and any(w in q for w in ("sales", "sold", "units")):
            calls += [self._tool_use("get_sales", {"product": p, "quarter": quarter}) for p in products]
        if "search_docs" in names and any(w in q for w in ("label", "doc", "storage", "approved")):
            calls += [self._tool_use("search_docs", {"product": p}) for p in products]
        if "unknown_tool_probe" in q:  # lets tests exercise the error path
            calls.append(self._tool_use("does_not_exist", {}))
        return calls

    def _tool_use(self, name, args):
        return {"type": "tool_use", "id": self._id(), "name": name, "input": args}

    @staticmethod
    def _answer_from_results(blocks):
        lines = []
        for b in blocks:
            if b.get("type") != "tool_result":
                continue
            prefix = "Tool error: " if b.get("is_error") else ""
            lines.append(f"- {prefix}{b.get('content', '')}")
        return "Here is what I found:\n" + "\n".join(lines)

    @staticmethod
    def _facts(text):
        facts = re.findall(r"(drug_[ab] sold \d+ units in Q\d|Drug [AB]: [^.;\"\\]+)", text)
        unique = list(dict.fromkeys(facts))
        return "; ".join(unique) if unique else "no key facts yet."

    def _summarize(self, prompt):
        return "Earlier: " + self._facts(prompt)


def make_llm(mock: bool, model: str) -> tuple[LLM, CostTracker]:
    """Build the model and a cost tracker priced from the environment."""
    if mock:
        # Illustrative prices so the cost log shows non-zero numbers in the demo.
        return MockLLM(), CostTracker(price_in=1.0, price_out=5.0)
    price_in = float(os.getenv("PRICE_IN_PER_MTOK", "0"))
    price_out = float(os.getenv("PRICE_OUT_PER_MTOK", "0"))
    if price_in == 0 and price_out == 0:
        print("Note: PRICE_IN_PER_MTOK / PRICE_OUT_PER_MTOK not set, costs will show $0.")
    return AnthropicLLM(model), CostTracker(price_in=price_in, price_out=price_out)
