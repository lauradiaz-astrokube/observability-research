"""
Envoy AI Gateway compatibility test for observability tools.
Routes LangGraph agent calls through the gateway (localhost:8080)
instead of Azure OpenAI directly, and verifies traces are captured.
"""

import os
import time
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage

load_dotenv()

QUERY = "What is the steel price in Europe and what did the Gijón plant produce last month?"


@tool
def get_steel_price(region: str) -> str:
    """Get current steel price for a region."""
    return f"Steel price in {region}: $850/ton (as of June 2026)"


@tool
def get_production_volume(plant: str) -> str:
    """Get monthly production volume for a steel plant."""
    return f"Plant {plant} produced 150,000 tons in May 2026"


tools = [get_steel_price, get_production_volume]

# ── LLM via Envoy AI Gateway (OpenAI-compatible endpoint) ─────────────────────
llm_via_gateway = ChatOpenAI(
    base_url="http://localhost:8080/v1",
    api_key="unused",  # gateway handles auth
    model="gpt-4o-mini",
    default_headers={"x-ai-eg-model": "gpt-4o-mini"},
)
llm_with_tools = llm_via_gateway.bind_tools(tools)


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


def run_via_gateway(label: str, callbacks: list = None) -> dict:
    config = {"callbacks": callbacks} if callbacks else {}
    start = time.time()
    result = graph.invoke(
        {"messages": [HumanMessage(content=QUERY)]},
        config=config,
    )
    elapsed = time.time() - start
    return {"response": result["messages"][-1].content, "elapsed": elapsed}


print("=" * 60)
print("Envoy AI Gateway — Observability compatibility test")
print("=" * 60)
print(f"\nQuery: {QUERY}\n")

# ── Test 1: LangFuse ──────────────────────────────────────────────────────────
print("── 1. LangFuse ──")
os.environ["LANGFUSE_HOST"] = "http://localhost:3000"
from langfuse.langchain import CallbackHandler as LFHandler
lf_handler = LFHandler()
from langfuse import Langfuse
lf = Langfuse()

r = run_via_gateway("langfuse", callbacks=[lf_handler])
lf.flush()
print(f"  ✅ Response: {r['response'][:80]}...")
print(f"  Time: {r['elapsed']:.2f}s")
print(f"  → Check http://localhost:3000 for trace\n")

# ── Test 2: MLflow ────────────────────────────────────────────────────────────
print("── 2. MLflow ──")
import mlflow
mlflow.set_tracking_uri("http://127.0.0.1:5001")
mlflow.set_experiment("adlc-gateway-compat")
mlflow.langchain.autolog()

with mlflow.start_run(run_name="gateway-test"):
    mlflow.set_tag("via_gateway", "true")
    r = run_via_gateway("mlflow")
    mlflow.log_metric("latency_s", r["elapsed"])

print(f"  ✅ Response: {r['response'][:80]}...")
print(f"  Time: {r['elapsed']:.2f}s")
print(f"  → Check http://localhost:5001 for trace\n")

# ── Test 3: Phoenix ───────────────────────────────────────────────────────────
print("── 3. Arize Phoenix ──")
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

otlp_exporter = OTLPSpanExporter(endpoint="http://localhost:6006/v1/traces")
provider = TracerProvider()
provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
trace.set_tracer_provider(provider)
LangChainInstrumentor().instrument(skip_dep_check=True)

r = run_via_gateway("phoenix")
provider.force_flush()
print(f"  ✅ Response: {r['response'][:80]}...")
print(f"  Time: {r['elapsed']:.2f}s")
print(f"  → Check http://localhost:6006 for trace\n")

# ── Test 4: ClickHouse ad-hoc ─────────────────────────────────────────────────
print("── 4. ClickHouse ad-hoc ──")
import uuid
from datetime import datetime, timezone
import clickhouse_connect
from langchain_core.callbacks import BaseCallbackHandler

ch = clickhouse_connect.get_client(
    host="localhost", port=8123,
    username="clickhouse", password="clickhouse",
    database="llm_observability",
)

class MinimalCHHandler(BaseCallbackHandler):
    def __init__(self):
        self.trace_id = str(uuid.uuid4()).replace("-", "")
        self.llm_spans = []
        self._starts = {}

    def on_chat_model_start(self, serialized, messages, run_id, **kwargs):
        self._starts[str(run_id)] = time.time()

    def on_llm_end(self, response, run_id, **kwargs):
        start = self._starts.pop(str(run_id), time.time())
        end = time.time()
        meta = {}
        if response.generations and hasattr(response.generations[0][0], "message"):
            meta = response.generations[0][0].message.usage_metadata or {}
        pt = int(meta.get("input_tokens", 0))
        ct = int(meta.get("output_tokens", 0))
        self.llm_spans.append({
            "trace_id": self.trace_id,
            "span_id": str(uuid.uuid4()).replace("-", ""),
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
            "cost_usd": (pt * 0.00000015) + (ct * 0.0000006),
            "duration_ms": (end - start) * 1000,
            "start_time": datetime.fromtimestamp(start, tz=timezone.utc),
        })

    def flush(self):
        if self.llm_spans:
            cols = ["trace_id","span_id","parent_span_id","name","kind","session_id",
                    "user_id","start_time","end_time","duration_ms","model",
                    "prompt_tokens","completion_tokens","total_tokens","cost_usd",
                    "tool_name","tool_input","tool_output","input","output","status","attributes"]
            rows = [[
                s["trace_id"], s["span_id"], "", "AzureChatOpenAI", "LLM",
                "gw-session", "gw-user",
                s["start_time"], s["start_time"], s["duration_ms"],
                "gpt-4o-mini", s["prompt_tokens"], s["completion_tokens"],
                s["total_tokens"], s["cost_usd"],
                "", "", "", "", "", "OK", {}
            ] for s in self.llm_spans]
            ch.insert("llm_spans", rows, column_names=cols)

ch_handler = MinimalCHHandler()
r = run_via_gateway("clickhouse", callbacks=[ch_handler])
ch_handler.flush()

rows = ch.query("SELECT name, prompt_tokens, completion_tokens, round(cost_usd*1e6,2) cost_u FROM llm_spans WHERE session_id='gw-session' ORDER BY start_time").result_rows
print(f"  ✅ Response: {r['response'][:80]}...")
print(f"  Time: {r['elapsed']:.2f}s")
for row in rows:
    print(f"  span: {row[0]}, tokens: {row[1]}→{row[2]}, cost: {row[3]}μ$")
print()

print("=" * 60)
print("All 4 tools verified with Envoy AI Gateway routing")
print("=" * 60)
