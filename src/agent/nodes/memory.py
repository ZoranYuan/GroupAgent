"""在进入聊天 Agent 前增量压缩较早的会话历史."""

import logging
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.types import Overwrite

from agent.state import GroupAgentState
from agent.utils.memory import (
    count_memory_tokens,
    split_recent_turns,
    strip_tool_outputs,
    summary_messages,
)
from config.config import settings
from constants.exception import (
    LOG_MEMORY_COMPRESSION_FAILED,
)
from harness.llm.summarize_memory import summarize_memory

logger = logging.getLogger(__name__)

async def memory_node(
    state: GroupAgentState, config: RunnableConfig
) -> dict[str, Any]:
    """先清理旧工具结果，仍超出预算时再生成增量摘要。"""
    if not state.messages or not (state.question or "").strip():
        return {}

    writer = get_stream_writer()
    summary_ctx = summary_messages(state.conversation_summary)
    question_msg = HumanMessage(content=state.question or "")

    estimated_tokens = count_memory_tokens(
        [*summary_ctx, *state.messages, question_msg]
    )
    if estimated_tokens < settings.memory_trigger_tokens:
        return {}

    older, recent = split_recent_turns(
        state.messages, keep_tokens=settings.memory_keep_tokens
    )
    if not older:
        # 没有可压缩的旧轮次
        return {}

    # 只清理旧轮次，保留近期工具结果。
    stripped_older = strip_tool_outputs(older)
    after_strip_tokens = count_memory_tokens(
        [*summary_ctx, *stripped_older, *recent, question_msg]
    )

    if after_strip_tokens < settings.memory_trigger_tokens:
        # 已满足预算，沿用原摘要。
        logger.info(
            "上下文第一层压缩完成（工具输出清理）：清理 %s 条工具消息，Token %s→%s",
            sum(1 for m in older if m.type == "tool"),
            estimated_tokens,
            after_strip_tokens,
        )
        writer({"type": "compress", "level": "tool_strip"})
        return {"messages": Overwrite([*stripped_older, *recent])}

    # 使用清理后的历史生成摘要，减少模型输入。
    try:
        summary = await summarize_memory(
            previous_summary=state.conversation_summary,
            messages=stripped_older,
            config=config,
        )
    except Exception:
        # 摘要失败时保留已清理的历史。
        logger.warning(LOG_MEMORY_COMPRESSION_FAILED, exc_info=True)
        writer({"type": "compress", "level": "tool_strip"})
        return {"messages": Overwrite([*stripped_older, *recent])}

    logger.info(
        "上下文第二层压缩完成（LLM 摘要）：移除 %s 条旧消息，Token %s→%s",
        len(older),
        estimated_tokens,
        after_strip_tokens,
    )
    writer({"type": "compress", "level": "summary"})
    return {
        "conversation_summary": summary,
        "messages": Overwrite(recent),
    }
