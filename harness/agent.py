"""The agent loop: Claude decides, the MCP server acts, repeat until an answer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from .llm import LLM, CostTracker, call_llm
from .memory import compact, over_budget

SYSTEM_PROMPT = (
    "You are an analyst assistant for a pharma commercial team. "
    "Use the tools to look up sales numbers and product label facts; never guess numbers. "
    "If a tool returns an error, explain it or try a corrected call. Answer concisely."
)


class ToolClient(Protocol):
    """The two MCP client calls the harness needs (mcp.Client satisfies this)."""

    async def list_tools(self) -> Any: ...
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any: ...


async def discover_tools(client: ToolClient) -> list[dict[str, Any]]:
    """MCP tool definitions -> the shape the Anthropic Messages API expects."""
    listed = await client.list_tools()
    return [
        {"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
        for t in listed.tools
    ]


def result_text(result: Any) -> str:
    """Join the text parts of an MCP CallToolResult."""
    parts = [getattr(b, "text", "") for b in result.content]
    return "\n".join(p for p in parts if p) or "(no output)"


@dataclass
class Harness:
    client: ToolClient
    llm: LLM
    cost: CostTracker
    tools: list[dict[str, Any]]
    max_tool_turns: int = 10
    budget: int = 3000  # input tokens; 0 disables compaction
    keep: int = 4  # messages kept word for word when compacting
    messages: list[dict[str, Any]] = field(default_factory=list)  # persists across questions
    last_input_tokens: int = 0
    compactions: int = 0

    async def ask(self, question: str) -> str:
        """Answer one user question. Compaction happens here, before the new turn."""
        if over_budget(self.last_input_tokens, self.budget):
            before = len(self.messages)
            self.messages = compact(self.messages, self.llm, self.cost, keep=self.keep)
            self.compactions += 1
            print(f"  [memory] over budget ({self.last_input_tokens} > {self.budget} tokens): "
                  f"compacted {before} messages -> {len(self.messages)}")

        self.messages.append({"role": "user", "content": question})
        return await self._tool_loop()

    async def _tool_loop(self) -> str:
        for _ in range(self.max_tool_turns):
            resp = call_llm(self.llm, self.cost, "agent", self.messages,
                            tools=self.tools, system=SYSTEM_PROMPT)
            self.last_input_tokens = resp.input_tokens
            # Replay the assistant turn exactly as returned.
            self.messages.append({"role": "assistant", "content": resp.content})

            if not resp.tool_uses:
                return resp.text

            # Every tool_use gets a tool_result in the very next user message.
            results = []
            for use in resp.tool_uses:
                print(f"  [tool] {use['name']}({use['input']})")
                try:
                    out = await self.client.call_tool(use["name"], use["input"])
                    text, is_error = result_text(out), bool(getattr(out, "is_error", False))
                except Exception as exc:  # transport or server failure: tell the model
                    text, is_error = f"Tool call failed: {exc}", True
                results.append({"type": "tool_result", "tool_use_id": use["id"],
                                "content": text, "is_error": is_error})
            self.messages.append({"role": "user", "content": results})

        stop = f"[Stopped after {self.max_tool_turns} tool-use turns]"
        self.messages.append({"role": "assistant", "content": stop})
        return stop
