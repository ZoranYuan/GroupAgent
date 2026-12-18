"""统一工具返回值的状态、数据和补充说明。"""

from typing import Any, Literal


def tool_result(
    *,
    status: Literal["success", "degraded"],
    data: Any,
    extra_message: str = "",
) -> dict[str, Any]:
    """构造统一格式的工具返回。"""
    return {"status": status, "data": data, "extra_message": extra_message}
