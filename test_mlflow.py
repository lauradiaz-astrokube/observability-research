"""MLflow PoC: LangGraph agent with autolog traced to MLflow."""

import os
import time
import mlflow
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, END
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage

load_dotenv()

mlflow.set_tracking_uri("http://127.0.0.1:5001")
mlflow.set_experiment("adlc-agent-poc")
mlflow.langchain.autolog()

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

print("=== MLflow PoC — LangGraph agent with 2 tools ===\n")

test_cases = [
    "What is the steel price in Europe and what did the Gijón plant produce last month?",
    "Get me production volume for the Bremen plant.",
    "What is 2+2?",
]

for i, query in enumerate(test_cases, 1):
    print(f"[Test {i}] {query}")
    start = time.time()
    with mlflow.start_run(run_name=f"test-{i}"):
        mlflow.set_tag("session_id", f"poc-session-00{i}")
        mlflow.set_tag("user_id", "poc-user")
        result = graph.invoke(
            {"messages": [HumanMessage(content=query)]}
        )
        elapsed = time.time() - start
        mlflow.log_metric("latency_s", elapsed)
        mlflow.log_param("query", query[:100])
    print(f"  Response: {result['messages'][-1].content[:120]}")
    print(f"  Time: {elapsed:.2f}s\n")

print("✅ Traces logged to MLflow — check http://localhost:5001")
