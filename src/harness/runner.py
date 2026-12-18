"""执行 Agent graph 并产出与传输层无关的事件."""

import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass

from langchain_core.messages import AIMessage
from langgraph.errors import GraphRecursionError

from agent.context import AgentRuntimeContext
from agent.runtime import agent_graph
from agent.state import GroupAgentState
from config.config import settings
from constants.exception import (
    DETAIL_AGENT_MODEL_FAILED,
    DETAIL_AGENT_RECURSION_LIMIT,
    DETAIL_AGENT_TASK_FAILED,
    DETAIL_CUSTOM_EVENT_NOT_DICT,
    DETAIL_UNSUPPORTED_CUSTOM_EVENT,
    LOG_AGENT_MODEL_FAILED,
    LOG_AGENT_RECURSION_LIMIT,
    LOG_AGENT_RUN_FAILED,
)
from harness.exceptions import ModelExecutionError
from harness.observability import RunTrace

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentEvent:
    """一次 Agent 运行产生的事件."""

    name: str
    data: dict[str, object]


async def stream_agent_events(
    *,
    state: GroupAgentState,
    thread_id: str,
    context: AgentRuntimeContext,
) -> AsyncIterator[AgentEvent]:
    """将模型文本和工具状态分别从 messages、custom 转换为 SSE 业务事件."""
    # 【简历对照点 · Q32 Badcase 归因】每次 run 建一个 trace，收集工具状态、
    # 模型回答与错误，结束时输出结构化日志（thread_id + run_id 可定位）。
    trace = RunTrace(
        thread_id=thread_id,
        group_id=context.auth_scope.group_id,
        task=state.task.value,
        question=state.question,
    )
    try:
        async for _namespace, mode, payload in agent_graph.astream(
            state,
            config={
                "configurable": {"thread_id": thread_id},
                "recursion_limit": settings.agent_recursion_limit,
            },
            context=context,
            stream_mode=["messages", "custom", "updates"],
            subgraphs=True,
        ):
            if mode == "messages":
                message, _metadata = payload
                if not isinstance(message, AIMessage) or not message.text:
                    continue
                trace.record_answer(message.text)
                yield AgentEvent(name="token", data={"content": message.text})

            elif mode == "custom":
                if not isinstance(payload, dict):
                    raise TypeError(DETAIL_CUSTOM_EVENT_NOT_DICT)
                event_type = payload.get("type")
                if not isinstance(event_type, str) or event_type not in (
                    "tool_start",
                    "tool_end",
                    "compress",
                ):
                    raise ValueError(
                        DETAIL_UNSUPPORTED_CUSTOM_EVENT.format(event_type=event_type)
                    )
                if event_type == "tool_end":
                    trace.record_tool(
                        name=str(payload.get("name", "")),
                        status=str(payload.get("status", "success")),
                        detail=str(payload.get("detail", "")),
                    )
                yield AgentEvent(
                    name=event_type,
                    data={
                        key: value for key, value in payload.items() if key != "type"
                    },
                )
            elif mode == "updates":
                # TODO 判断是否有中断产生，告知前端去进行处理，直接结束此轮的 agent run
                pass

        trace.finish(outcome="completed")
        yield AgentEvent(
            # 向前端发送一个 completed 事件，表示 LLM 的输出已经结束
            name="completed",
            data={"task": state.task.value},
        )

    except GraphRecursionError:
        logger.warning(LOG_AGENT_RECURSION_LIMIT)
        trace.record_error("graph_recursion_limit")
        trace.finish(outcome="error")
        yield AgentEvent(
            name="error",
            data={"message": DETAIL_AGENT_RECURSION_LIMIT},
        )

    # 捕获模型执行异常的错误，执行统一的处理
    except ModelExecutionError:
        logger.exception(
            LOG_AGENT_MODEL_FAILED,
            extra={
                "group_id": context.auth_scope.group_id,
                "task": state.task.value,
            },
        )
        trace.record_error("model_execution_failed")
        trace.finish(outcome="error")
        yield AgentEvent(
            name="error",
            data={"message": DETAIL_AGENT_MODEL_FAILED},
        )

    except Exception:
        logger.exception(
            LOG_AGENT_RUN_FAILED,
            extra={
                "group_id": context.auth_scope.group_id,
                "task": state.task.value,
            },
        )
        trace.record_error("agent_run_failed")
        trace.finish(outcome="error")
        yield AgentEvent(
            name="error",
            data={"message": DETAIL_AGENT_TASK_FAILED},
        )
