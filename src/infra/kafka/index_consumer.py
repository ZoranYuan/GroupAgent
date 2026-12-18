"""群聊索引任务消费者：在后台把 Kafka 事件转成父块/子块索引。

【简历对照点 · 消费侧幂等 + 有界重试】
1. 父块写 MySQL 前先 find_chunk_by_range 查重复用 ID；子块写 Milvus 是 upsert
   覆盖。所以同一事件重复消费，结果收敛一致——这就是"派生数据不需要 inbox"的
   依据。
2. 索引过程偶发失败（DB 抖动 / Milvus 超时）做有界退避重试；耗尽后记日志并
   **提交 offset 跳过**——因为索引是派生数据、水位没推进会让下次同步重拉重建，
   跳过不会永久丢数据，反而能避免一条坏事件卡死整个分区。
"""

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
        # 连接释放统一交给 stop_consumer（避免 cancel 打断 stop 造成资源泄漏）；
        # 这里只负责在非取消退出时兜底停止，防止直连断开后留下悬挂连接。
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
