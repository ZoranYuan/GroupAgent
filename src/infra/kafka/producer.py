"""群聊索引任务生产者。
"""

import json
import logging
from collections.abc import Sequence
from dataclasses import asdict

from aiokafka import AIOKafkaProducer

from config.config import settings
from domain.chat_message import ChatMessage

logger = logging.getLogger(__name__)

_producer: AIOKafkaProducer | None = None


async def start_producer() -> None:
    """启动时建立生产者连接（幂等，重复调用安全）。"""
    global _producer
    if _producer is not None:
        return
    producer = AIOKafkaProducer(
        bootstrap_servers=settings.kafka_bootstrap_servers,
        enable_idempotence=True,
        acks="all",
    )
    await producer.start()
    _producer = producer
    logger.info("Kafka 索引任务生产者已启动：%s", settings.kafka_bootstrap_servers)


async def stop_producer() -> None:
    """关闭生产者，释放连接。"""
    global _producer
    if _producer is not None:
        await _producer.stop()
        _producer = None


async def publish_index_task(group_id: str, messages: Sequence[ChatMessage]) -> bool:
    """发布一条"给该群聊建索引"的事件。

    key 用 group_id：同一群聊进同一分区，保证群聊内父子块的写入顺序；
    不同群聊落不同分区，可并行消费。与 IM 后端用 conversationID 做分区键同源。

    Returns:
        True 表示事件已投递；False 表示 Kafka 暂时不可用（已记录日志，不阻塞回答）。
    """
    if not messages:
        return False

    payload = {
        "group_id": group_id,
        "messages": [asdict(message) for message in messages],
    }
    try:
        producer = await start_producer()  # 延迟初始化，未启动的服务也能安全调用
        await producer.send_and_wait(
            settings.kafka_index_topic,
            key=group_id.encode("utf-8"),
            value=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        )
        return True
    except Exception as error:
        # 主链路已经拿到消息要回答，这里绝不能抛异常打断 SSE 流。
        logger.warning(
            "索引事件投递失败（索引可能延迟重建）：group=%s n=%d error=%s",
            group_id,
            len(messages),
            error,
        )
        return False
