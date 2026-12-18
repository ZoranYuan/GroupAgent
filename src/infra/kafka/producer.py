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
    """按群 ID 分区发布索引任务，投递失败时返回 False。"""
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
        # 索引投递失败不应中断当前 SSE 响应。
        logger.warning(
            "索引事件投递失败（索引可能延迟重建）：group=%s n=%d error=%s",
            group_id,
            len(messages),
            error,
        )
        return False
