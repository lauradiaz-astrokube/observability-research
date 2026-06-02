"""
ClickHouse + ad-hoc PoC: LangGraph agent with manual OTel instrumentation
writing directly to ClickHouse via clickhouse-connect.

This simulates what would need to be built in a custom solution:
- Manual span creation with LLM-specific attributes
- Direct ClickHouse writes
- No managed UI — raw data only
"""

import os
import time
import uuid
from datetime import datetime, timezone
from dotenv import load_dotenv

import clickhouse_connect
from langchain_openai import AzureChatOpenAI
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage
from langchain_core.callbacks import BaseCallbackHandler

load_dotenv()

# ── ClickHouse client ──────────────────────────────────────────────────────────
ch = clickhouse_connect.get_client(
    host="localhost", port=8123,
    username="clickhouse", password="clickhouse",
    database="llm_observability",
)

# ── Manual instrumentation callback ───────────────────────────────────────────
class ClickHouseObservabilityHandler(BaseCallbackHandler):
    """Custom callback that writes LLM spans to ClickHouse."""

    def __init__(self, session_id: str, user_id: str):
        self.session_id = session_id
        self.user_id = user_id
        self.trace_id = str(uuid.uuid4()).replace("-", "")
        self.spans = []
        self._llm_start_times = {}

    def on_chat_model_start(self, serialized, messages, run_id, **kwargs):
        self._llm_start_times[str(run_id)] = time.time()

    def on_llm_end(self, response, run_id, **kwargs):
        start = self._llm_start_times.pop(str(run_id), time.time())
        end = time.time()
        duration_ms = (end - start) * 1000

        usage = {}
        if response.generations:
            gen = response.generations[0][0]
            if hasattr(gen, "generation_info") and gen.generation_info:
                usage = gen.generation_info.get("usage", {}) or {}
            if hasattr(gen, "message") and hasattr(gen.message, "usage_metadata"):
                meta = gen.message.usage_metadata or {}
                usage = {
                    "prompt_tokens": meta.get("input_tokens", 0),
                    "completion_tokens": meta.get("output_tokens", 0),
                    "total_tokens": meta.get("total_tokens", 0),
                }

        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        total_tokens = usage.get("total_tokens", prompt_tokens + completion_tokens)

        # gpt-4o-mini pricing: $0.15/1M input, $0.60/1M output
        cost = (prompt_tokens * 0.00000015) + (completion_tokens * 0.0000006)

        output_text = ""
        if response.generations:
            gen = response.generations[0][0]
            if hasattr(gen, "text"):
                output_text = gen.text[:500]
            elif hasattr(gen, "message"):
                output_text = str(gen.message.content)[:500]

        self.spans.append({
            "trace_id": self.trace_id,
            "span_id": str(uuid.uuid4()).replace("-", ""),
            "parent_span_id": "",
            "name": "AzureChatOpenAI",
            "kind": "LLM",
            "session_id": self.session_id,
            "user_id": self.user_id,
            "start_time": datetime.fromtimestamp(start, tz=timezone.utc),
            "end_time": datetime.fromtimestamp(end, tz=timezone.utc),
            "duration_ms": duration_ms,
            "model": "gpt-4o-mini",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost_usd": cost,
            "tool_name": "",
            "tool_input": "",
            "tool_output": "",
            "input": "",
            "output": output_text,
            "status": "OK",
            "attributes": {},
        })

    def on_tool_start(self, serialized, input_str, run_id, **kwargs):
        self._tool_starts = getattr(self, "_tool_starts", {})
        self._tool_starts[str(run_id)] = {
            "start": time.time(),
            "name": serialized.get("name", "unknown"),
            "input": str(input_str)[:500],
        }

    def on_tool_end(self, output, run_id, **kwargs):
        tool_starts = getattr(self, "_tool_starts", {})
        info = tool_starts.pop(str(run_id), {"start": time.time(), "name": "unknown", "input": ""})
        end = time.time()

        self.spans.append({
            "trace_id": self.trace_id,
            "span_id": str(uuid.uuid4()).replace("-", ""),
            "parent_span_id": "",
            "name": info["name"],
            "kind": "TOOL",
            "session_id": self.session_id,
            "user_id": self.user_id,
            "start_time": datetime.fromtimestamp(info["start"], tz=timezone.utc),
            "end_time": datetime.fromtimestamp(end, tz=timezone.utc),
            "duration_ms": (end - info["start"]) * 1000,
            "model": "",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
            "tool_name": info["name"],
            "tool_input": info["input"],
            "tool_output": str(output)[:500],
            "input": info["input"],
            "output": str(output)[:500],
            "status": "OK",
            "attributes": {},
        })

    def flush(self):
        if not self.spans:
            return
        ch.insert(
            "llm_spans",
            [list(s.values()) for s in self.spans],
            column_names=list(self.spans[0].keys()),
        )
        print(f"  → {len(self.spans)} spans written to ClickHouse (trace_id: {self.trace_id[:8]}...)")
        self.spans = []


# ── Agent setup ───────────────────────────────────────────────────────────────
llm = AzureChatOpenAI(
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    azure_deployment=os.environ["AZURE_OPENAI_DEPLOYMENT"],
    api_version=os.environ["AZURE_OPENAI_API_VERSION"],
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
)


@tool
def get_steel_price(region: str) -> str:
    """Get current steel price for a region."""
    return f"Steel price in {region}: $850/ton (as of June 2026)"


@tool
def get_production_volume(plant: str) -> str:
    """Get monthly production volume for a steel plant."""
    return f"Plant {plant} produced 150,000 tons in May 2026"


tools = [get_steel_price, get_production_volume]
llm_with_tools = llm.bind_tools(tools)


def agent(state: MessagesState):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}


def should_continue(state: MessagesState):
    last = state["messages"][-1]
    return "tools" if last.tool_calls else END


graph = (
    StateGraph(MessagesState)
    .add_node("agent", agent)
    .add_node("tools", ToolNode(tools))
    .add_conditional_edges("agent", should_continue)
    .add_edge("tools", "agent")
    .set_entry_point("agent")
    .compile()
)

# ── Run tests ─────────────────────────────────────────────────────────────────
print("=== ClickHouse Ad-hoc PoC — LangGraph agent ===\n")

test_cases = [
    ("What is the steel price in Europe and what did the Gijón plant produce last month?", "session-001", "user-001"),
    ("Get me production volume for the Bremen plant.", "session-002", "user-001"),
    ("What is 2+2?", "session-003", "user-002"),
]

for i, (query, session_id, user_id) in enumerate(test_cases, 1):
    print(f"[Test {i}] {query}")
    handler = ClickHouseObservabilityHandler(session_id=session_id, user_id=user_id)
    start = time.time()
    result = graph.invoke(
        {"messages": [HumanMessage(content=query)]},
        config={"callbacks": [handler]},
    )
    elapsed = time.time() - start
    print(f"  Response: {result['messages'][-1].content[:100]}")
    print(f"  Time: {elapsed:.2f}s")
    handler.flush()
    print()

# ── Query results ─────────────────────────────────────────────────────────────
print("=== Data in ClickHouse ===\n")

rows = ch.query("""
    SELECT
        session_id,
        kind,
        name,
        prompt_tokens,
        completion_tokens,
        total_tokens,
        round(cost_usd * 1000000, 2) AS cost_microdollars,
        round(duration_ms, 0) AS duration_ms,
        tool_input,
        tool_output
    FROM llm_spans
    ORDER BY start_time
""").result_rows

print(f"{'session':<12} {'kind':<6} {'name':<25} {'in_tok':<8} {'out_tok':<8} {'cost_μ$':<10} {'ms':<8} {'tool_input'}")
print("-" * 110)
for r in rows:
    session, kind, name, pt, ct, tt, cost_u, dur, ti, to_ = r
    print(f"{session:<12} {kind:<6} {name:<25} {pt:<8} {ct:<8} {cost_u:<10} {dur:<8} {ti[:40]}")

total_tokens = sum(r[5] for r in rows if r[1] == "LLM")
total_cost = sum(r[6] for r in rows if r[1] == "LLM")
print(f"\nTotal tokens (LLM): {total_tokens}")
print(f"Total cost (μ$): {total_cost:.2f}")
print(f"\nRaw SQL to reproduce: SELECT session_id, sum(total_tokens), sum(cost_usd) FROM llm_observability.llm_spans WHERE kind='LLM' GROUP BY session_id")
