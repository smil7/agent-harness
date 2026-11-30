"""Command-line entry point.

    python -m harness server.py            # chat with Claude (needs ANTHROPIC_API_KEY)
    python -m harness server.py --mock     # no key needed: scripted model
    python -m harness server.py --mock --demo --budget 600   # watch compaction fire
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

from dotenv import load_dotenv
from mcp import Client, StdioServerParameters

from .agent import Harness, discover_tools
from .llm import make_llm

DEMO_QUESTIONS = [
    "What were Q2 sales of drug_a and drug_b?",
    "What does the label say about storage for drug_a and drug_b?",
    "And Q3 sales for drug_a and drug_b?",
    "What were Q1 sales for both?",
    "Summarize everything you know so far.",
]


def server_params(path: str) -> StdioServerParameters:
    command = sys.executable if path.endswith(".py") else "node"
    return StdioServerParameters(command=command, args=[path])


async def run(args: argparse.Namespace) -> None:
    llm, cost = make_llm(mock=args.mock, model=args.model)
    async with Client(server_params(args.server)) as client:
        tools = await discover_tools(client)
        print("Connected. Tools:", ", ".join(t["name"] for t in tools))
        harness = Harness(client=client, llm=llm, cost=cost, tools=tools,
                          max_tool_turns=args.max_tool_turns, budget=args.budget, keep=args.keep)

        questions = DEMO_QUESTIONS if args.demo else None
        while True:
            if questions is not None:
                if not questions:
                    break
                query = questions.pop(0)
                print(f"\nQuery: {query}")
            else:
                try:
                    query = input("\nQuery (or 'quit'): ").strip()
                except EOFError:
                    break
                if query.lower() in {"quit", "exit"}:
                    break
                if not query:
                    continue
            answer = await harness.ask(query)
            print(f"\n{answer}")

        print(f"\nSession cost: {cost.summary()}")
        print(f"Compactions: {harness.compactions}, messages in memory: {len(harness.messages)}")


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser(prog="harness", description="Minimal agent harness over MCP.")
    p.add_argument("server", help="path to the MCP server script, e.g. server.py")
    p.add_argument("--mock", action="store_true", help="use the scripted model (no API key)")
    p.add_argument("--demo", action="store_true", help="run a fixed list of questions")
    p.add_argument("--model", default=os.getenv("MODEL", "claude-haiku-5-5"))
    p.add_argument("--budget", type=int, default=int(os.getenv("TOKEN_BUDGET", "3000")),
                   help="input-token budget before compaction (0 = off)")
    p.add_argument("--keep", type=int, default=4, help="messages kept verbatim on compaction")
    p.add_argument("--max-tool-turns", type=int, default=10)
    args = p.parse_args()
    if not args.mock and not os.getenv("ANTHROPIC_API_KEY"):
        p.error("ANTHROPIC_API_KEY is not set. Add it to .env, or run with --mock.")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
