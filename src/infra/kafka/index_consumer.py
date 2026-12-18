"""消费群聊索引任务。重试耗尽后记录失败并提交偏移量，避免阻塞后续任务。"""

import asyncio
import json
import logging

from aiokafka import AIOKafkaConsumer

from config.config import settings
from domain.chat_message import ChatMessage
from infra.rag.message_index import index_group_messages

logger = logging.getLogger(__name__)

_stop_event = asyncio.Event()
_consumer: AIOKafkaConsumer | None = None


async def _process(payload: dict) -> None:
    """处理单条索引事件；异常向外抛，由外层决定是否重试。"""
    group_id = payload.get("group_id")
    raw_messages = payload.get("messages") or []
    if not group_id or not raw_messages:
        logger.warning("索引事件字段缺失，跳过：%s", payload)
        return

    # 反序列化为领域对象（生产者用 asdict 编码）。
    messages = [ChatMessage(**item) for item in raw_messages]
    await index_group_messages(group_id=group_id, messages=messages)


async def _consume_loop() -> None:
    global _consumer
    consumer = AIOKafkaConsumer(
        settings.kafka_index_topic,
        bootstrap_servers=settings.kafka_bootstrap_servers,
        group_id=settings.kafka_index_group,
        enable_auto_commit=False,  # 手动提交：处理成功才推进 offset
        auto_offset_reset="earliest",
    )
    _consumer = consumer
    await consumer.start()
    logger.info(
        "Kafka 索引任务消费者已启动：topic=%s group=%s",
        settings.kafka_index_topic,
        settings.kafka_index_group,
    )
    try:
        async for record in consumer:
            if _stop_event.is_set():
                break
            try:
                payload = json.loads(record.value.decode("utf-8"))
            except Exception as error:
                logger.warning("索引事件解析失败，跳过：offset=%s error=%s", record.offset, error)
                await consumer.commit()
                continue

            # 有界退避重试
            delay = settings.kafka_index_retry_initial_seconds
            for attempt in range(1, settings.kafka_index_max_attempts + 1):
                try:
                    await _process(payload)
                    await consumer.commit()
                    break
                except Exception as error:
                    if attempt >= settings.kafka_index_max_attempts:
                        logger.warning(
                            "索引事件重试耗尽，提交 offset 跳过（派生数据可重建）："
                            "topic=%s offset=%s group=%s error=%s",
                            record.topic,
                            record.offset,
                            payload.get("group_id"),
                            error,
                        )
                        await consumer.commit()
                        break
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, settings.kafka_index_retry_max_seconds)
    finally:
        # 主动关闭时由 stop_consumer 释放连接，异常退出时在这里清理。
        if not _stop_event.is_set() and _consumer is not None:
            await _consumer.stop()
            _consumer = None


async def start_consumer() -> asyncio.Task:
    """在 FastAPI lifespan 中启动后台消费任务。"""
    _stop_event.clear()
    return asyncio.create_task(_consume_loop(), name="group-index-consumer")


async def stop_consumer(task: asyncio.Task) -> None:
    """优雅关闭：置停止信号、唤醒 poll、取消任务并确保连接释放。"""
    global _consumer
    _stop_event.set()
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    # cancel 可能打断 async for 内部的 poll，显式 stop 确保 socket 资源释放。
    if _consumer is not None:
        await _consumer.stop()
        _consumer = None
        logger.info("Kafka 索引任务消费者已停止")
