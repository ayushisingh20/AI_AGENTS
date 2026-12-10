# Build an AI Agent with LangGraph, Step by Step

A hands-on tutorial that builds an AI agent from scratch with **LangGraph** and **Groq**. Each step adds exactly one new idea on top of the last, from a plain chatbot to an agent that uses tools, remembers the conversation, and pauses to ask a human for help.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-agents-1C3C3C)
![License](https://img.shields.io/badge/License-MIT-green)

## What you will build

By the end of the notebook you have an agent that can:

- Hold a conversation with an LLM through a LangGraph state graph
- Call tools (a custom `multiply` function and optional Tavily web search)
- Loop through the **ReAct** pattern (reason, act, observe) until it can answer
- Remember earlier messages using a checkpointer and `thread_id`
- Stream every step as it happens
- Pause with `interrupt()` to ask a human for help, then resume with their answer

```mermaid
flowchart LR
    S([START]) --> C[chatbot]
    C -- tool requested --> T[tools]
    T --> C
    C -- no tool needed --> E([END])
```

## Steps covered

| Step | Topic |
|---|---|
| 1 to 3 | Setup: install libraries, add API keys, connect the LLM |
| 4 | **State**: the shared memory that flows through the graph |
| 5 | A basic chatbot graph (nodes and edges) |
| 6 | Give the LLM **tools** |
| 7 | Run tools automatically with a graph |
| 8 | **ReAct loop**: the LLM can use tools many times |
| 9 | **Memory**: remember across messages |
| 10 | **Streaming**: watch each step happen |
| 11 | **Human-in-the-loop**: the agent asks you for help |

## Tech stack

- [LangGraph](https://langchain-ai.github.io/langgraph/) for the agent graph, memory, and human-in-the-loop
- [LangChain](https://python.langchain.com/) for the model and tool interfaces
- [Groq](https://groq.com/) to run the LLM (`openai/gpt-oss-120b` by default)
- [Tavily](https://tavily.com/) for optional web search

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/ayushisingh20/langgraph-agent-step-by-step.git
cd langgraph-agent-step-by-step
```

### 2. Create a virtual environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Add your API keys

| Key | Required | Where to get it |
|---|---|---|
| `GROQ_API_KEY` | Yes | https://console.groq.com/keys (free) |
| `TAVILY_API_KEY` | No, only for web search | https://app.tavily.com (free) |

Copy the example file and fill in your keys:

```bash
cp .env.example .env
```

The notebook also prompts for the keys securely with `getpass` if they are not already set in your environment. Your `.env` file is listed in `.gitignore`, so it will not be committed.

### 4. Run the notebook

```bash
jupyter lab agent_step_by_step.ipynb
```

Read each explanation, run the cell, and compare with the "What you should see" note. Run cells from top to bottom.

### 5. Or run the finished agent in the terminal

`agent.py` is a command line version of the final agent (tools, ReAct loop, memory, and human-in-the-loop).

```bash
python agent.py
```

Try asking it `What is 5 multiplied by 10, then multiplied by 2?`, or `I need expert guidance for building an AI agent. Please request assistance for me.` to see it pause and ask you for an answer.

## Project structure

```
langgraph-agent-step-by-step/
├── agent_step_by_step.ipynb   # The full step by step tutorial
├── agent.py                   # Terminal version of the final agent
├── requirements.txt           # Python dependencies
├── .env.example               # Template for your API keys
├── .gitignore
├── LICENSE
└── README.md
```

## Key concepts

| Idea | Code |
|---|---|
| State | `class State(TypedDict)` with `add_messages` |
| Node | A Python function that takes `state` and returns new messages |
| Edge | `add_edge(A, B)` |
| Decision | `add_conditional_edges(..., tools_condition)` |
| Tools | `@tool` function, `llm.bind_tools(...)`, and `ToolNode` |
| ReAct loop | Edge from `tools` back to `chatbot` |
| Memory | `compile(checkpointer=MemorySaver())` plus a `thread_id` |
| Streaming | `graph.stream(..., stream_mode="updates" / "values")` |
| Human help | `interrupt(...)` to pause, `Command(resume=...)` to continue |

## Troubleshooting

- **Model not found or retired.** Groq changes its model list over time. Step 3 of the notebook lists the chat models available to your key. Pick one and update the `init_chat_model("groq:<model>")` call, or set `GROQ_MODEL` in your `.env` for `agent.py`.
- **No web search.** Web search only works when `TAVILY_API_KEY` is set. Without it, the agent still runs with the other tools.
- **Graph picture does not show.** The optional diagram in Step 5 needs internet access. If it fails, the notebook falls back to an ASCII drawing.

## Ideas to extend it

- Add more tools by writing your own `@tool` functions
- Swap in a different model or provider
- Add a new node and edge, such as a summarizing step or a guardrail
- Replace `MemorySaver` with a persistent checkpointer (SQLite or Postgres)

## License

Released under the [MIT License](LICENSE).

## Author

**Ayushi Singh**. Find me on [GitHub](https://github.com/ayushisingh20) and [LinkedIn](http://www.linkedin.com/in/ayushi1234).
