"""Arize Phoenix PoC: LangGraph agent traced via OpenInference/OTLP."""

import os
import time
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage

import phoenix as px
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

load_dotenv()

# Set up OTel → Phoenix
otlp_exporter = OTLPSpanExporter(endpoint="http://localhost:6006/v1/traces")
provider = TracerProvider()
provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
trace.set_tracer_provider(provider)

LangChainInstrumentor().instrument()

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

print("=== Arize Phoenix PoC — LangGraph agent with 2 tools ===\n")

test_cases = [
    "What is the steel price in Europe and what did the Gijón plant produce last month?",
    "Get me production volume for the Bremen plant.",
    "What is 2+2?",
]

for i, query in enumerate(test_cases, 1):
    print(f"[Test {i}] {query}")
    start = time.time()
    result = graph.invoke(
        {"messages": [HumanMessage(content=query)]}
    )
    elapsed = time.time() - start
    print(f"  Response: {result['messages'][-1].content[:120]}")
    print(f"  Time: {elapsed:.2f}s\n")

provider.force_flush()
print("✅ Traces flushed to Phoenix — check http://localhost:6006")
