import asyncio
from types import SimpleNamespace

from harness.agent import Harness, discover_tools
from harness.llm import AnthropicLLM, CostTracker, LLMResponse, MockLLM

TOOLS = [
    {"name": "get_sales", "description": "", "input_schema": {"type": "object"}},
    {"name": "search_docs", "description": "", "input_schema": {"type": "object"}},
]


class FakeClient:
    """Stands in for mcp.Client: records calls, can fail on demand."""

    def __init__(self, fail_on=None):
        self.calls = []
        self.fail_on = fail_on

    async def list_tools(self):
        return SimpleNamespace(tools=[
            SimpleNamespace(name="get_sales", description="Sales.", input_schema={"type": "object"}),
        ])

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if name == self.fail_on:
            raise RuntimeError("server unreachable")
        if name not in {"get_sales", "search_docs"}:
            return SimpleNamespace(content=[SimpleNamespace(text=f"Unknown tool: {name!r}")], is_error=True)
        return SimpleNamespace(content=[SimpleNamespace(text=f"{arguments['product']} ok")], is_error=False)


def make(client=None, llm=None, **kw):
    return Harness(client=client or FakeClient(), llm=llm or MockLLM(),
                   cost=CostTracker(verbose=False), tools=TOOLS, **kw)


def assert_tool_pairs_valid(messages):
    """Every tool_use is answered by a tool_result in the very next message."""
    for i, m in enumerate(messages):
        if m["role"] != "assistant" or isinstance(m["content"], str):
            continue
        ids = {b["id"] for b in m["content"] if b["type"] == "tool_use"}
        if ids:
            nxt = messages[i + 1]
            got = {b["tool_use_id"] for b in nxt["content"] if b["type"] == "tool_result"}
            assert nxt["role"] == "user" and got == ids


def test_discover_tools_converts_schema():
    tools = asyncio.run(discover_tools(FakeClient()))
    assert tools == [{"name": "get_sales", "description": "Sales.", "input_schema": {"type": "object"}}]


def test_tool_loop_calls_tools_and_answers():
    h = make()
    answer = asyncio.run(h.ask("Q2 sales of drug_a and drug_b?"))
    assert h.client.calls == [("get_sales", {"product": "drug_a", "quarter": "Q2"}),
                              ("get_sales", {"product": "drug_b", "quarter": "Q2"})]
    assert "drug_a ok" in answer and "drug_b ok" in answer
    assert_tool_pairs_valid(h.messages)
    assert [c.purpose for c in h.cost.calls] == ["agent", "agent"]  # ask, then answer


def test_unknown_tool_error_goes_back_to_model():
    h = make()
    answer = asyncio.run(h.ask("unknown_tool_probe for drug_a"))
    assert "Tool error" in answer
    assert_tool_pairs_valid(h.messages)


def test_transport_exception_becomes_error_result():
    h = make(client=FakeClient(fail_on="get_sales"))
    answer = asyncio.run(h.ask("Q2 sales of drug_a?"))
    assert "Tool call failed: server unreachable" in answer


class AlwaysToolLLM:
    """A model that never stops calling tools, to test the turn cap."""

    def __init__(self):
        self.n = 0

    def create(self, messages, tools=None, system=None, max_tokens=1024):
        self.n += 1
        block = {"type": "tool_use", "id": f"t{self.n}", "name": "get_sales",
                 "input": {"product": "drug_a", "quarter": "Q1"}}
        return LLMResponse([block], "tool_use", 10, 5)


def test_max_tool_turns_caps_the_loop():
    h = make(llm=AlwaysToolLLM(), max_tool_turns=3)
    answer = asyncio.run(h.ask("loop forever"))
    assert answer == "[Stopped after 3 tool-use turns]"
    assert len(h.client.calls) == 3
    assert_tool_pairs_valid(h.messages)


def test_memory_persists_and_compacts_between_questions():
    h = make(budget=150, keep=4)
    asyncio.run(h.ask("Q2 sales of drug_a?"))
    asyncio.run(h.ask("Q3 sales of drug_a?"))
    asyncio.run(h.ask("Q1 sales of drug_a?"))
    assert h.compactions >= 1
    assert h.messages[0]["content"].startswith("Summary of the earlier conversation:")
    assert_tool_pairs_valid(h.messages)
    assert "compact" in [c.purpose for c in h.cost.calls]


def test_cost_tracker_prices_tokens():
    cost = CostTracker(price_in=3.0, price_out=15.0, verbose=False)
    rec = cost.record(LLMResponse([], "end_turn", 1_000_000, 100_000), "agent")
    assert rec.usd == 3.0 + 1.5
    assert cost.total_usd == 4.5


def test_anthropic_response_is_normalized():
    """The real-model adapter turns SDK blocks into plain dicts and reads usage."""
    from anthropic.types import Message, TextBlock, ToolUseBlock, Usage

    sdk_msg = Message(
        id="msg_1", type="message", role="assistant", model="m", stop_reason="tool_use",
        content=[TextBlock(type="text", text="Checking."),
                 ToolUseBlock(type="tool_use", id="toolu_1", name="get_sales",
                              input={"product": "drug_a", "quarter": "Q2"})],
        usage=Usage(input_tokens=321, output_tokens=12),
    )
    seen = {}

    class FakeMessages:
        def create(self, **kw):
            seen.update(kw)
            return sdk_msg

    llm = AnthropicLLM.__new__(AnthropicLLM)
    llm.client, llm.model = SimpleNamespace(messages=FakeMessages()), "m"
    resp = llm.create(messages=[{"role": "user", "content": "hi"}], tools=TOOLS, system="s")
    assert seen["tools"] == TOOLS and seen["system"] == "s"
    assert resp.input_tokens == 321 and resp.output_tokens == 12
    assert resp.tool_uses == [{"type": "tool_use", "id": "toolu_1", "name": "get_sales",
                               "input": {"product": "drug_a", "quarter": "Q2"}}]
    assert resp.text == "Checking."
