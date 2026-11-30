"""Runs the real MCP server over stdio with the mock model: the full path minus the API."""

import asyncio
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

from harness.agent import Harness, discover_tools
from harness.llm import CostTracker, MockLLM

SERVER = str(Path(__file__).resolve().parent.parent / "server.py")


async def session(questions, budget):
    params = StdioServerParameters(command=sys.executable, args=[SERVER])
    async with Client(params) as client:
        tools = await discover_tools(client)
        h = Harness(client=client, llm=MockLLM(), cost=CostTracker(verbose=False),
                    tools=tools, budget=budget)
        answers = [await h.ask(q) for q in questions]
        return tools, h, answers


def test_real_server_end_to_end_with_compaction():
    tools, h, answers = asyncio.run(session([
        "What were Q2 sales of drug_a and drug_b?",
        "What does the label say about storage for drug_a and drug_b?",
        "And Q3 sales for drug_a and drug_b?",
        "Summarize everything you know so far.",
    ], budget=600))

    assert {t["name"] for t in tools} == {"get_sales", "search_docs"}
    assert "drug_a sold 140 units in Q2." in answers[0]
    assert "cold-chain" in answers[1]
    assert h.compactions >= 1
    # Facts from before compaction are still available afterwards.
    assert "drug_a sold 140 units in Q2" in answers[3]
    assert h.cost.total_usd == 0  # tracker built with default zero prices here
    assert h.cost.total_tokens > 0
