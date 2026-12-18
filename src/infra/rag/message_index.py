import hashlib
import logging
from typing import Sequence

from llama_index.core.schema import TextNode

from config.config import settings
from domain.chat_message import ChatMessage
from harness.llm.cluster_messages import cluster_messages
from infra.mysql.database import get_session_factory
from infra.mysql.message_chunk_repository import MessageChunkRepository
from infra.mysql.models.message_chunk import MessageChunk
from infra.rag.vector.vector_store import get_vector_index

logger = logging.getLogger(__name__)


def _stable_id(*parts: str | int) -> str:
    """由业务定位信息生成确定性 ID（同输入永远同 ID）。

    【简历对照点 · 消费幂等的基石】
    父块 ID = hash(group_id, seq_start, seq_end)；子块 ID = hash(group_id, parent_id, index)。
    重跑索引时 ID 不变，Milvus upsert 按 ID 覆盖 → 重复消费结果收敛，不会残留
    重复子块。这是"派生数据只需 at-least-once + 幂等消费"能成立的前提。
    位置锚点不含消息正文/topic 文本，故消息编辑或 LLM 聚类文案波动都不会换 ID。
    """
    raw = "|".join(str(part) for part in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _message_text(message: ChatMessage) -> str:
    """用于父块字符预算，包含人物、时间和原始正文。"""
    sender = message.sender_name or message.sender_id
    return (
        f"[seq={message.seq}, send_time={message.send_time}] "
        f"[{sender} ({message.sender_id})]: "
        f"{message.content}"
    )


def _child_message_text(message: ChatMessage, body_part: str) -> str:
    """子块保留原始发言；消息时间范围单独放在 metadata。"""
    sender = message.sender_name or message.sender_id
    return f"{message.send_time}: {sender}: {body_part}"


def _parent_batches(
    messages: Sequence[ChatMessage],
):

    batches: list[list[ChatMessage]] = []
    current: list[ChatMessage] = []
    size = 0

    for message in sorted(messages, key=lambda item: item.seq):
        length = len(_message_text(message))

        if current and (
            len(current) >= settings.rag_parent_message_count
            or size + length > settings.rag_parent_max_chars
        ):
            batches.append(current)
            current = []
            size = 0

        current.append(message)
        size += length

    # 保留最后一条 current
    if current:
        batches.append(current)

    return batches


async def build_message_chunks(
    *, group_id: str, messages: Sequence[ChatMessage]
) -> tuple[list[MessageChunk], list[TextNode]]:
    parents: list[MessageChunk] = []
    children: list[TextNode] = []

    for batch in _parent_batches(messages=messages):
        # 父块 ID 确定性：由群聊 + seq 范围算出，重跑复用同一个 ID。
        # 旧实现先查库找已有父块、找不到才用雪花 ID；改成确定性 ID 后不再需要
        # 这次查询（省一次 DB 往返），且重跑天然覆盖，不产生重复父块。
        parent = MessageChunk(
            id=_stable_id("parent", group_id, batch[0].seq, batch[-1].seq),
            group_id=group_id,
            seq_start=batch[0].seq,
            seq_end=batch[-1].seq,
        )

        parents.append(parent)

        message_group = await cluster_messages(batch)
        seq_ms = {str(message.seq): message for message in batch}
        child_index = 0  # 父块内子块序号，用于确定性 ID

        for group in message_group.groups:
            members = sorted(
                [seq_ms[seq] for seq in group.seqs],
                key=lambda message: message.seq,
            )
            metadata = {
                "parent_id": parent.id,
                "group_id": group_id,
                "topic": group.topic,
            }

            topic_prefix = f"主题：{group.topic}\n"

            def append_child(current: list[tuple[ChatMessage, str]]) -> None:
                nonlocal child_index
                chunk_metadata = {
                    **metadata,
                    "start_time": min(
                        message.send_time for message, _ in current
                    ),
                    "end_time": max(
                        message.send_time for message, _ in current
                    ),
                }
                content = "\n".join(
                    _child_message_text(message, body_part)
                    for message, body_part in current
                )
                children.append(
                    TextNode(
                        # 子块 ID = hash(group_id, 父块ID, 序号)。同一批消息重跑
                        # topic/分组若稳定则 ID 完全一致，upsert 覆盖收敛。
                        id_=_stable_id("child", group_id, parent.id, child_index),
                        # 每个 children 需要单独拼接上主题
                        text=f"{topic_prefix}{content}",
                        metadata=chunk_metadata,
                        excluded_embed_metadata_keys=list(chunk_metadata),
                        excluded_llm_metadata_keys=list(chunk_metadata),
                    )
                )
                child_index += 1

            current: list[tuple[ChatMessage, str]] = []
            size = 0
            for message in members:
                body = message.content or ""
                if not body:
                    continue

                for start in range(0, len(body), settings.rag_message_max_chars):
                    body_part = body[start : start + settings.rag_message_max_chars]
                    if (
                        current
                        and size + len(body_part) > settings.rag_chunk_max_chars
                    ):
                        # 装箱为 TextNode 放入到 children 中
                        append_child(current)
                        current = []
                        size = 0

                    current.append((message, body_part))
                    size += len(body_part)

            if current:
                append_child(current)
    return parents, children


async def index_group_messages(*, group_id: str, messages: Sequence[ChatMessage]) -> int:
    if not messages:
        return 0

    parents, children = await build_message_chunks(group_id=group_id, messages=messages)

    # 【简历对照点 · 跨存储 dual-write 的顺序修正】
    # 先写 Milvus 子块，成功后最后写 MySQL 父块（父块 = 水位标记）。
    # 原因：get_group_latest_seq 取父块 max(seq_end) 当同步水位，若先写父块，
    # 子块失败时水位已推进 → 这批消息被永久跳过、检索缺失。反过来：
    #   - 子块失败 → 父块没写 → 水位不动 → 下次同步重拉重建；
    #   - 子块成功/父块失败 → 孤儿子块（回源查不到父块被过滤，无害），重跑被
    #     确定性 ID 的 upsert 覆盖收敛。
    # 代价：父块与子块无法原子，但父块只是"可重建的完成标记"，顺序保证了
    # "水位推进 ⇒ 子块已建"这个单向不变量。
    if children:
        # 模型首次可能需要下载到本地，所以这里异步执行
        index = await get_vector_index()
        await index.ainsert_nodes(children)

    session_factory = get_session_factory()
    # 即使整批消息都没有可索引的主题，也要保存父块以推进同步位置。
    async with session_factory.begin() as session:
        await MessageChunkRepository(session).save(
            group_id=group_id,
            chunks=parents,
        )

    return len(children)
