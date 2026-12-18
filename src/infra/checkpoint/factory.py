"""Checkpointer 的创建；当前使用进程内存保存运行状态."""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

_DEFAULT_SERDE = JsonPlusSerializer()

def create_memory_checkpointer() -> InMemorySaver:
    """创建独立的内存 Checkpointer。"""
    return InMemorySaver(serde=_DEFAULT_SERDE)
