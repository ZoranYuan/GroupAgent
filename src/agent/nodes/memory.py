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
    """双层渐进式压缩：先无损清理工具输出，仍超阈值再用 LLM 摘要旧轮次。

    第一层（strip_tool_outputs）零信息损失、不调用模型，能降下的 token 优先用
    它解决；只有还不够才进入有损的第二层。摘要失败时保留第一层成果，而不是
    整体放弃，避免工具正文重新灌回上下文。
    """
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

    # ---- 第一层：无损清理旧轮次的工具输出 ----
    stripped_older = strip_tool_outputs(older)
    after_strip_tokens = count_memory_tokens(
        [*summary_ctx, *stripped_older, *recent, question_msg]
    )

    if after_strip_tokens < settings.memory_trigger_tokens:
        # 无损清理已达标：写回清理后的消息，不动摘要。
        logger.info(
            "上下文第一层压缩完成（工具输出清理）：清理 %s 条工具消息，Token %s→%s",
            sum(1 for m in older if m.type == "tool"),
            estimated_tokens,
            after_strip_tokens,
        )
        writer({"type": "compress", "level": "tool_strip"})
        return {"messages": Overwrite([*stripped_older, *recent])}

    # ---- 第二层：仍有损，用 LLM 摘要旧轮次 ----
    # 摘要输入用清理后的旧轮次：工具正文本就是噪声，不必再喂给摘要模型。
    try:
        summary = await summarize_memory(
            previous_summary=state.conversation_summary,
            messages=stripped_older,
            config=config,
        )
    except Exception:
        # 摘要失败：降级保留第一层成果，不让工具正文回到上下文。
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
