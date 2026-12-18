"""工具返回结果的统一信封。

【简历对照点 · Q8 统一 Tool Message 格式】
所有工具都返回 {status, data, extra_message} 三个键，模型只需理解一套结构：
- status: success / degraded，降级状态可被统一识别；
- data: 各工具自己的 payload（检索结果、增量消息、未读消息）；
- extra_message: 给模型的补充说明，degraded 时必填，告诉它如实说明、不要编造。

统一格式还让错误护栏、结果缓存、日志归因能用同一套逻辑处理所有工具结果，
不必为每个工具写分支。
"""

from typing import Any, Literal


def tool_result(
    *,
    status: Literal["success", "degraded"],
    data: Any,
    extra_message: str = "",
) -> dict[str, Any]:
    """构造统一格式的工具返回。"""
    return {"status": status, "data": data, "extra_message": extra_message}
