import operator
from typing import Annotated, Any, Dict, List, TypedDict

from langchain_core.agents import AgentAction
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph import END, StateGraph

from app.config import get_llm, settings
from app.tools import (
    TOOL_STR_TO_FUNC,
    TOOLS,
    fetch_arxiv,
    final_answer,
    rag_search,
    rag_search_filter,
    web_search,
)

SYSTEM_PROMPT = """You are the oracle, the great AI decision-maker.
Given the user's query, you must decide what to do with it based on the
list of tools provided to you.

If you see that a tool has been used (in the scratchpad) with a particular
query, do NOT use that same tool with the same query again. Also, do NOT use
any tool more than twice (i.e., if the tool appears in the scratchpad twice, do
not use it again).

You should aim to collect information from a diverse range of sources before
providing the answer to the user. Once you have collected plenty of information
to answer the user's question (stored in the scratchpad), use the final_answer tool."""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}"),
        ("assistant", "scratchpad: {scratchpad}"),
    ]
)


class AgentState(TypedDict):
    input: str
    chat_history: List[BaseMessage]
    intermediate_steps: Annotated[List[AgentAction], operator.add]


def create_scratchpad(intermediate_steps: List[AgentAction]) -> str:
    entries = []
    for action in intermediate_steps:
        if action.log != "TBD":
            entries.append(
                f"Tool: {action.tool}, input: {action.tool_input}\nOutput: {action.log}"
            )
    return "\n---\n".join(entries)


def _oracle_chain(tool_choice: str):
    llm = get_llm().bind_tools(TOOLS, tool_choice=tool_choice)
    return (
        {
            "input": lambda x: x["input"],
            "chat_history": lambda x: x["chat_history"],
            "scratchpad": lambda x: create_scratchpad(x["intermediate_steps"]),
        }
        | PROMPT
        | llm
    )


def run_oracle(state: AgentState) -> Dict[str, Any]:
    if len(state["intermediate_steps"]) >= settings.max_turns:
        response = _oracle_chain("final_answer").invoke(state)
    else:
        response = _oracle_chain("any").invoke(state)

    tool_call = response.tool_calls[0]
    action = AgentAction(
        tool=tool_call["name"],
        tool_input=tool_call["args"],
        log="TBD",
    )
    return {"intermediate_steps": [action]}


def router(state: AgentState) -> str:
    steps = state.get("intermediate_steps", [])
    if not steps:
        return "final_answer"
    return steps[-1].tool


def run_tool(state: AgentState) -> Dict[str, Any]:
    last_action = state["intermediate_steps"][-1]
    tool_fn = TOOL_STR_TO_FUNC[last_action.tool]
    result = tool_fn.invoke(input=last_action.tool_input)
    completed = AgentAction(
        tool=last_action.tool,
        tool_input=last_action.tool_input,
        log=str(result),
    )
    return {"intermediate_steps": [completed]}


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("oracle", run_oracle)
    for name in ("rag_search_filter", "rag_search", "fetch_arxiv", "web_search", "final_answer"):
        graph.add_node(name, run_tool)

    graph.set_entry_point("oracle")
    graph.add_conditional_edges("oracle", router)

    for tool_obj in TOOLS:
        if tool_obj.name != "final_answer":
            graph.add_edge(tool_obj.name, "oracle")

    graph.add_edge("final_answer", END)
    return graph.compile()


research_graph = build_graph()


def run_research(query: str, chat_history: List[BaseMessage] | None = None, graph=None) -> Dict[str, Any]:
    result = (graph or research_graph).invoke(
        {
            "input": query,
            "chat_history": chat_history or [],
            "intermediate_steps": [],
        }
    )
    steps = result["intermediate_steps"]
    final_action = next((s for s in reversed(steps) if s.tool == "final_answer"), None)
    return {
        "report": final_action.tool_input if final_action else {},
        "formatted_report": final_action.log if final_action else "",
        "tools_used": [s.tool for s in steps if s.log != "TBD"],
    }
