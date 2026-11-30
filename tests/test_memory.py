from harness.llm import CostTracker, MockLLM
from harness.memory import (
    SUMMARY_PREFIX,
    compact,
    is_question,
    over_budget,
    render,
    split_for_compaction,
)


def tool_turn(question, tool_id, result):
    """One question that used one tool: 4 messages."""
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": tool_id, "name": "get_sales",
             "input": {"product": "drug_a", "quarter": "Q2"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": tool_id, "content": result, "is_error": False}]},
        {"role": "assistant", "content": [{"type": "text", "text": f"Answer: {result}"}]},
    ]


def history():
    return (tool_turn("Q2 sales of drug_a?", "t1", "drug_a sold 140 units in Q2.")
            + tool_turn("Q3 sales of drug_a?", "t2", "drug_a sold 155 units in Q3."))


def test_over_budget():
    assert over_budget(700, 600)
    assert not over_budget(500, 600)
    assert not over_budget(10_000, 0)  # 0 disables compaction


def test_split_never_starts_on_tool_result():
    msgs = history()
    for keep in range(1, len(msgs) + 1):
        old, recent = split_for_compaction(msgs, keep)
        assert old + recent == msgs
        assert is_question(recent[0]), f"keep={keep} starts on {recent[0]}"


def test_split_keeps_everything_when_short():
    msgs = history()[:2]
    old, recent = split_for_compaction(msgs, keep=4)
    assert old == [] and recent == msgs


def test_render_includes_tool_calls_and_results():
    text = render(history())
    assert "assistant called get_sales" in text
    assert "tool result: drug_a sold 140 units in Q2." in text


def test_compact_summarizes_old_and_keeps_recent():
    msgs = history()
    cost = CostTracker(verbose=False)
    out = compact(msgs, MockLLM(), cost, keep=4)
    assert out[0]["content"].startswith(SUMMARY_PREFIX)
    assert "drug_a sold 140 units in Q2" in out[0]["content"]  # fact survived
    assert out[2:] == msgs[4:]  # second turn kept word for word
    assert len(cost.calls) == 1 and cost.calls[0].purpose == "compact"


def test_compact_noop_when_nothing_old():
    msgs = history()[:4]
    assert compact(msgs, MockLLM(), CostTracker(verbose=False), keep=10) == msgs
