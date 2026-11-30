"""Short-term memory: keep the conversation inside a token budget.

Strategy (compaction): when the last request was over budget, summarize the
older turns into one message and keep the most recent turns word for word.

Compaction only runs between user questions, and the kept part always starts
on a real user question. That guarantees a tool_use block is never separated
from its tool_result, which the API would reject.
"""

from __future__ import annotations

import json
from typing import Any

from .llm import LLM, CostTracker, call_llm

SUMMARY_PREFIX = "Summary of the earlier conversation:"

COMPACTION_TAG = "[compaction request]"

SUMMARY_PROMPT = (
    "Summarize the conversation below for your own future reference. "
    "Keep every fact, number, product name, decision and open question. "
    "Drop greetings and repetition. Be brief.\n\n"
)


def is_question(message: dict[str, Any]) -> bool:
    """A user turn that is plain text (not a tool_result message)."""
    return message["role"] == "user" and isinstance(message["content"], str)


def over_budget(last_input_tokens: int, budget: int) -> bool:
    return budget > 0 and last_input_tokens > budget


def split_for_compaction(messages: list[dict[str, Any]], keep: int) -> tuple[list, list]:
    """Return (old, recent). `recent` starts on a user question, so it never
    begins with a tool_result whose tool_use was cut off."""
    if len(messages) <= keep:
        return [], list(messages)
    cut = len(messages) - keep
    while cut < len(messages) and not is_question(messages[cut]):
        cut += 1
    if cut >= len(messages):  # no question in the tail: keep only the last question onwards
        cut = max(i for i, m in enumerate(messages) if is_question(m))
    return list(messages[:cut]), list(messages[cut:])


def render(messages: list[dict[str, Any]]) -> str:
    """Flatten messages (including tool calls and results) into plain text."""
    lines = []
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            lines.append(f"{m['role']}: {content}")
            continue
        for block in content:
            kind = block.get("type")
            if kind == "text":
                lines.append(f"{m['role']}: {block['text']}")
            elif kind == "tool_use":
                lines.append(f"assistant called {block['name']}({json.dumps(block['input'])})")
            elif kind == "tool_result":
                lines.append(f"tool result: {block.get('content', '')}")
    return "\n".join(lines)


def compact(
    messages: list[dict[str, Any]],
    llm: LLM,
    cost: CostTracker,
    keep: int = 4,
) -> list[dict[str, Any]]:
    """Summarize everything except the last `keep` messages (adjusted to a safe cut)."""
    old, recent = split_for_compaction(messages, keep)
    if not old:
        return messages
    resp = call_llm(
        llm,
        cost,
        purpose="compact",
        messages=[{"role": "user", "content": f"{COMPACTION_TAG} {SUMMARY_PROMPT}{render(old)}"}],
        max_tokens=400,
    )
    summary = resp.text.strip() or "(empty summary)"
    return [
        {"role": "user", "content": f"{SUMMARY_PREFIX} {summary}"},
        {"role": "assistant", "content": "Understood, I'll use that context."},
    ] + recent
