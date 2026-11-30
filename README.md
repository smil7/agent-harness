# agent-harness

A minimal agent harness built from scratch in Python, without an agent framework. Claude runs in a tool loop against my own MCP server. Every model call is logged with tokens and cost, and the conversation stays inside a token budget by compacting old turns.

I built it to understand what frameworks like LangGraph do under the hood: the tool loop, MCP tool discovery, short-term memory and token accounting.

```mermaid
flowchart LR
    U[You] -->|question| CL
    subgraph H[harness]
        CL[chat loop<br/>keeps messages] --> PQ[tool loop<br/>max 10 turns]
        PQ --> LLM[call_llm<br/>logs tokens + $]
        CL -. over budget .-> CP[compact<br/>summarize old turns]
    end
    LLM <-->|messages.create| API[Claude API]
    PQ <-->|call_tool| S[MCP server<br/>get_sales, search_docs]
```

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/smil7/agent-harness && cd agent-harness
uv sync

# No API key needed: a scripted model drives the same loop
uv run python -m harness server.py --mock --demo --budget 600

# With Claude
cp .env.example .env        # then add your ANTHROPIC_API_KEY
uv run python -m harness server.py
```

Run the tests with `uv run pytest -q`.

## What a session looks like

From the mock demo, with the budget set low so compaction fires:

```text
Query: What were Q2 sales of drug_a and drug_b?
  [agent] tokens in=219 out=57 $0.00050
  [tool] get_sales({'product': 'drug_a', 'quarter': 'Q2'})
  [tool] get_sales({'product': 'drug_b', 'quarter': 'Q2'})
  [agent] tokens in=352 out=28 $0.00049
...
Query: What were Q1 sales for both?
  [compact] tokens in=287 out=58 $0.00058
  [memory] over budget (766 > 600 tokens): compacted 12 messages -> 6
...
Query: Summarize everything you know so far.
From memory: drug_a sold 140 units in Q2; ... drug_b sold 80 units in Q1

Session cost: 11 calls, 5665 tokens, $0.00800 total (agent=$0.00677, compact=$0.00122)
```

The last answer comes from memory alone. Facts from the first question survived two compactions.

## How it works

| File | What it does |
| --- | --- |
| `server.py` | FastMCP server with two tools (`get_sales`, `search_docs`) and one resource. Type hints become the tool schema; docstrings become the description the model reads. |
| `harness/agent.py` | The loop. It discovers MCP tools and converts them to the Messages API format, calls Claude, runs each `tool_use` on the MCP server, returns every result as a `tool_result`, and repeats until a text answer or the turn cap. |
| `harness/llm.py` | `call_llm()`, the single place every model call goes through. It logs input and output tokens and cost. Also contains the Claude adapter and a scripted `MockLLM`. |
| `harness/memory.py` | Short-term memory: the budget check, a safe split point, and `compact()`, which summarizes old turns and keeps recent ones verbatim. |
| `harness/__main__.py` | CLI: interactive chat or `--demo`, plus `--mock`, `--budget`, `--keep` and `--max-tool-turns`. |

## Design decisions

| Decision | Why | Trade-off |
| --- | --- | --- |
| Build the loop by hand, no framework | See exactly what happens on every call | No checkpointing, streaming or graph tooling for free |
| Tool errors go back to the model as `is_error` results | The model can retry or explain instead of the run crashing | A model can loop on a failing tool, so a turn cap is needed |
| Cap at 10 tool turns | Bounds cost and runaway loops | A very long task stops early |
| Context size read from `usage.input_tokens` | Exact for the model, no tokenizer dependency | Only known after a call |
| Summarize instead of only trimming | Keeps facts from early turns | One extra small LLM call; summaries can lose detail |
| Keep the last 4 messages verbatim | Recent turns matter most | Fixed number, not adaptive |
| Compact only between questions, cut on a user question | A `tool_use` must never be separated from its `tool_result` (the API rejects it) | Context can grow past budget inside one long tool loop; the turn cap bounds it |
| One `call_llm` choke point | Cost is attributed per purpose (agent vs. compact) | All new call sites must use it |
| A mock model with the same protocol | Tests and CI run with no key and no cost | It is scripted, not intelligent |

## How this maps to LangGraph

The same agent as a graph has an agent node, a tools node, and a conditional edge on "are there tool calls?". The checkpointer replaces the persistent `messages` list. A summarization node replaces `compact()`. A store would hold long-term memory.

## What's next

- **Long-term memory:** save user facts to a store namespaced by user (e.g. Postgres + pgvector) and retrieve them at the start of a session.
- **Compaction eval:** ask about early facts after N compactions and score recall, to tune `keep` and the summary prompt.
- **Tracing:** send each step to Langfuse or OpenTelemetry instead of printing it.
- **Guardrails:** a human-approval hook before tools with side effects.
