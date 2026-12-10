"""Command line version of the final agent from agent_step_by_step.ipynb.

Features: tool calling, ReAct loop, conversation memory, and human in the loop.

Usage:
    python agent.py
Type "quit" to exit.
"""

import os
from getpass import getpass
from typing import Annotated

from typing_extensions import TypedDict

from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


class State(TypedDict):
    messages: Annotated[list, add_messages]


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers a and b."""
    return a * b


@tool
def human_assistance(query: str) -> str:
    """Ask a human expert for help when you are unsure."""
    human_reply = interrupt({"query": query})  # pauses the graph here
    return human_reply["data"]


def build_graph():
    tools = [multiply]
    if os.getenv("TAVILY_API_KEY"):
        from langchain_tavily import TavilySearch

        tools.append(TavilySearch(max_results=2))
    tools.append(human_assistance)

    llm = init_chat_model(f"groq:{MODEL}").bind_tools(tools)

    def chatbot(state: State):
        return {"messages": [llm.invoke(state["messages"])]}

    builder = StateGraph(State)
    builder.add_node("chatbot", chatbot)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "chatbot")
    builder.add_conditional_edges("chatbot", tools_condition)
    builder.add_edge("tools", "chatbot")  # ReAct loop
    return builder.compile(checkpointer=MemorySaver())


def pending_query(state) -> str:
    """Return the question the agent is asking the human, if any."""
    for task in state.tasks:
        for item in task.interrupts:
            value = item.value
            if isinstance(value, dict):
                return value.get("query", "")
            return str(value)
    return ""


def run_turn(graph, user_input: str, config: dict) -> str:
    payload = {"messages": [("user", user_input)]}
    while True:
        last = None
        for event in graph.stream(payload, config, stream_mode="values"):
            last = event["messages"][-1]

        state = graph.get_state(config)
        if not state.next:  # finished, no pause
            return last.content

        print(f"\n[Agent is asking a human] {pending_query(state)}")
        answer = input("Your answer: ")
        payload = Command(resume={"data": answer})


def main():
    if not os.getenv("GROQ_API_KEY"):
        os.environ["GROQ_API_KEY"] = getpass("GROQ_API_KEY (required): ")

    graph = build_graph()
    config = {"configurable": {"thread_id": "cli-session"}}

    print(f"LangGraph agent ready (model: {MODEL}). Type 'quit' to exit.\n")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            break
        if not user_input:
            continue
        print(f"\nAgent: {run_turn(graph, user_input, config)}\n")


if __name__ == "__main__":
    main()
