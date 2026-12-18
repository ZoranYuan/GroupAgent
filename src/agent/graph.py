"""定义 Group Agent 的任务路由图."""

from langgraph.graph import END, START, StateGraph

from agent.context import AgentRuntimeContext
from agent.nodes.chat import chat_node
from agent.nodes.interrupt import interrupt_node
from agent.nodes.memory import memory_node
from agent.nodes.summarize import summarize_node
from agent.state import AgentTask, GroupAgentState
from constants.exception import (
    DETAIL_UNSUPPORTED_AGENT_TASK,
)
from infra.checkpoint.factory import create_memory_checkpointer


def route_task(state: GroupAgentState) -> str:
    """根据请求中的任务类型选择对应节点."""
    if state.task is AgentTask.SUMMARY:
        return "summarize"
    if state.task is AgentTask.CHAT:
        return "chat"
    raise ValueError(DETAIL_UNSUPPORTED_AGENT_TASK.format(task=state.task))


def after_chat(state: GroupAgentState) -> str:
    if state.interrupt_request is not None:
        return "interrupt"
    return "end"


def build_dev_agent_graph():
    graph = StateGraph(GroupAgentState, context_schema=AgentRuntimeContext)
    graph.add_node("summarize", summarize_node)
    graph.add_node("chat", chat_node)
    graph.add_node("prepare_memory", memory_node)
    graph.add_node("interrupt", interrupt_node)


    graph.add_conditional_edges(
        START,
        route_task,
        {
            "summarize": "summarize",
            "chat": "prepare_memory",
        },
    )

    # graph.add_conditional_edges(
    #     "chat",
    #     after_chat,
    #     {
    #         "interrupt": "interrupt",
    #         "end": END,
    #     },
    # )

    graph.add_edge("summarize", END)
    graph.add_edge("prepare_memory", "chat")
    graph.add_edge("chat", END)

    return graph.compile()


def build_agent_graph():
    """构建支持摘要和聊天任务的 Agent graph."""
    graph = StateGraph(GroupAgentState, context_schema=AgentRuntimeContext)
    graph.add_node("summarize", summarize_node)
    graph.add_node("chat", chat_node)
    graph.add_node("prepare_memory", memory_node)

    graph.add_conditional_edges(
        START,
        route_task,
        {
            "summarize": "summarize",
            "chat": "prepare_memory",
        },
    )
    graph.add_edge("summarize", END)
    graph.add_edge("prepare_memory", "chat")
    graph.add_edge("chat", END)

    checkpointer = create_memory_checkpointer()

    return graph.compile(checkpointer=checkpointer)
