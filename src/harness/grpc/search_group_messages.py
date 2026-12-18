"""组织子块召回、父块查询和 IM 原文获取。

【简历对照点 · 检索层失败降级】
面试讲法："向量检索/DB/IM 回源任一数据依赖故障时，返回 status=degraded
让模型如实说明'暂时查不到'，而不是误判成'没有历史'导致编造；权限错误
仍上抛给 SSE 层，不被降级吞掉。"
代码位置：_degraded_result 与各 try/except 中的 GroupAuthorizationError 分支。
"""

import logging
from contextlib import aclosing
from dataclasses import asdict
from time import perf_counter

from config.config import settings
from domain.auth_scope import AuthScope
from domain.chat_message import ChatMessage
from domain.time_hint import TimeHint
from harness.exceptions import GroupAuthorizationError
from harness.utils.merge_seq_ranges import merge_seq_ranges
from infra.mysql.database import get_session_factory
from infra.mysql.message_chunk_repository import MessageChunkRepository
from infra.monitoring import RAG_RETRIEVAL_DURATION
from infra.rag.message_retriever import retrieve_message_chunks
from transport.grpc.client import get_grpc_client
from transport.grpc.proto.group_agent_pb2 import MessageStatus, MessageType

logger = logging.getLogger(__name__)


def _degraded_result(reason: str) -> dict[str, object]:
    """检索依赖不可用时的降级结果：让模型如实说明，而不是误判成"没有历史"。"""
    return {
        "status": "degraded",
        "messages": [],
        "extra_message": (
            "历史检索服务暂时不可用，本次未能获取相关消息。"
            f"{reason}请如实告知用户当前无法查询群聊历史，不要编造内容，也不要反复重试。"
        ),
    }


async def get_group_messages(
    *,
    auth_scope: AuthScope,
    ranges: list[tuple[int, int]],
    limit: int = 100,
    timeout_seconds: float = 60.0,
) -> list[ChatMessage]:
    """按 seq 范围收齐 IM 返回的正常文本消息。"""
    if not ranges:
        return []

    client = get_grpc_client()
    messages: list[ChatMessage] = []
    async with aclosing(
        client.search_group_messages(
            token=auth_scope.token.get_secret_value(),
            group_id=auth_scope.group_id,
            ranges=ranges,
            limit=limit,
            timeout_seconds=timeout_seconds,
        )
    ) as batches:
        async for batch in batches:
            messages.extend(
                ChatMessage(
                    message_id=message.message_id,
                    conversation_id=message.conversation_id,
                    sender_id=message.sender_id,
                    sender_name=message.sender_name,
                    seq=message.seq,
                    content=message.content,
                    status=message.status,
                    send_time=message.send_time,
                )
                for message in batch.messages
                if message.type == MessageType.MESSAGE_TYPE_TEXT
                and message.status == MessageStatus.MESSAGE_STATUS_NORMAL
                and message.content.strip()
            )

    return sorted(messages, key=lambda message: message.seq)


async def search_group_messages(
    *,
    query: str,
    auth_scope: AuthScope,
    time_hint: TimeHint | None = None,
    topk: int = settings.rag_candidate_top_k,
) -> dict[str, object]:
    """召回父块范围内的可见原文；数据依赖故障时降级返回，权限错误继续上抛。"""
    started_at = perf_counter()
    try:
        hits = await retrieve_message_chunks(
            query=query,
            group_id=auth_scope.group_id,
            time_hint=time_hint,
            topk=topk,
        )
    except GroupAuthorizationError:
        # 权限问题不可降级，交给 SSE 层返回明确的鉴权错误。
        raise
    except Exception as error:
        RAG_RETRIEVAL_DURATION.labels(outcome="error").observe(
            perf_counter() - started_at
        )
        logger.warning("向量检索失败，降级返回：query=%s error=%s", query, error, exc_info=True)
        return _degraded_result("（向量检索异常）")
    else:
        RAG_RETRIEVAL_DURATION.labels(outcome="success").observe(
            perf_counter() - started_at
        )

    parent_ids = list(dict.fromkeys(hit.node.metadata["parent_id"] for hit in hits))
    if not parent_ids:
        return {
            "status": "success",
            "messages": [],
            "extra_message": "当前群聊的索引中未检索到相关消息。",
        }

    # DB 父块查询与 IM 回源同属数据依赖，失败同样降级，避免整条 SSE 崩掉。
    try:
        session_factory = get_session_factory()
        async with session_factory() as session:
            parents = await MessageChunkRepository(session).get_parent_chunks_by_ids(
                group_id=auth_scope.group_id,
                parent_ids=parent_ids,
            )

        if not parents:
            return {
                "status": "success",
                "messages": [],
                "extra_message": "已召回相关索引，但未找到对应父块。",
            }

        # 数据库 Session 已释放，再通过 IM 获取合并范围内的原文。
        ranges = merge_seq_ranges(
            [(parent.seq_start, parent.seq_end) for parent in parents]
        )
        messages = await get_group_messages(auth_scope=auth_scope, ranges=ranges)
    except GroupAuthorizationError:
        raise
    except Exception as error:
        logger.warning(
            "父块查询或 IM 回源失败，降级返回：query=%s error=%s",
            query,
            error,
            exc_info=True,
        )
        return _degraded_result("（原文回源异常）")

    return {
        "status": "success",
        "messages": [asdict(message) for message in messages],
        "extra_message": "" if messages else "IM 未返回当前用户可见的有效消息。",
    }
