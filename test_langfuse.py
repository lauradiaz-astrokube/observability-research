"""LangFuse PoC: LangGraph agent with tool calls traced to LangFuse v4."""

import os
import time
from dotenv import load_dotenv

load_dotenv()
os.environ["LANGFUSE_HOST"] = os.environ.get("LANGFUSE_HOST", "http://localhost:3000")

from langchain_openai import AzureChatOpenAI
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage
from langfuse.langchain import CallbackHandler
from langfuse import Langfuse

lf = Langfuse()
assert lf.auth_check(), "LangFuse auth failed — check .env keys"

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

print("=== LangFuse PoC — LangGraph agent with 2 tools ===\n")

test_cases = [
    ("What is the steel price in Europe and what did the Gijón plant produce last month?", "session-001"),
    ("Get me production volume for the Bremen plant.", "session-002"),
    ("What is 2+2?", "session-003"),
]

for i, (query, session_id) in enumerate(test_cases, 1):
    print(f"[Test {i}] {query}")
    start = time.time()
    handler = CallbackHandler(
        trace_context={"tags": [f"session:{session_id}", "poc", f"test:{i}"]}
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content=query)]},
        config={"callbacks": [handler]},
    )
    elapsed = time.time() - start
    print(f"  Response: {result['messages'][-1].content[:120]}")
    print(f"  Time: {elapsed:.2f}s\n")

lf.flush()
print("✅ Traces flushed to LangFuse — check http://localhost:3000")
