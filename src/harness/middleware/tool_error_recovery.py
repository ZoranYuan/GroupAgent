"""工具调用失败护栏：分型、有界重试、错误回传自我修复。

【简历对照点 · Agent 工程化 / 失败兜底】
面试讲法："工具失败不再一律抛崩整条 SSE，而是分三型——瞬时错误退避重试、
参数错误回传给模型自我修正、权限错误直接上抛不被降级吞；原始异常只进日志，
只把脱敏说明回传模型，防止堆栈泄露。"
代码位置：awrap_tool_call 的分型逻辑；_is_transient 的类型+关键词判定；
chat_agent.py 的中间件栈顺序（护栏放最内层，避免重试被预算层拦截）。

设计原则：
- 业务工具（search_messages / sync_group_messages）保持干净，只抛原始异常；
  所有"失败后怎么办"集中在本中间件。
- 错误分三型：
  1. 瞬时错误（网络/超时/限流）→ 中间件内有界退避重试，耗尽后回传安全错误给模型降级回答。
  2. 参数错误（模型填错参数）→ 不重试，回传带原因的安全错误，让模型自我修正后重调。
  3. 权限/配置错误（token 失效、无权限、未配置）→ 不可自我修复，直接向上抛，
     由 SSE 层转成明确错误，避免模型反复尝试绕过权限。

错误信封只把脱敏后的 safe_message 回传给模型，原始异常只进日志，不进上下文
（防止内部路径、密钥、堆栈通过模型输出泄露）。
"""

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware.types import (
    AgentMiddleware,
    ToolCallRequest,
)
from langchain.messages import ToolMessage
from langgraph.types import Command

from agent.context import AgentRuntimeContext
from config.config import settings
from harness.exceptions import GroupAuthorizationError
from infra.monitoring import TOOL_CALL_OUTCOME

logger = logging.getLogger(__name__)

# 参数类错误：模型有机会通过修正参数自愈，回传原因让它重试。
_PARAM_ERROR_TYPES: tuple[type[BaseException], ...] = (
    ValueError,
    TypeError,
    KeyError,
)

# 瞬时类错误：网络抖动、超时、限流、依赖临时不可用，值得退避重试。
_TRANSIENT_ERROR_TYPES: tuple[type[BaseException], ...] = (
    TimeoutError,
    ConnectionError,
    OSError,
)


def _is_transient(error: Exception) -> bool:
    """判定是否为可重试的瞬时错误。

    - 标准网络/超时异常按类型判定；
    - 其它异常按消息中的状态码/关键词兜底判定，避免依赖具体 SDK 类型。
    """
    if isinstance(error, _TRANSIENT_ERROR_TYPES):
        return True
    if isinstance(error, _PARAM_ERROR_TYPES):
        return False

    text = f"{type(error).__name__}: {error}".lower()
    transient_markers = (
        "timeout",
        "timed out",
        "deadline exceeded",
        "unavailable",
        "connection",
        "reset by peer",
        "temporarily",
        "429",
        "500",
        "502",
        "503",
        "504",
    )
    return any(marker in text for marker in transient_markers)


class ToolErrorRecoveryMiddleware(AgentMiddleware[Any, AgentRuntimeContext, Any]):
    """工具调用错误护栏：分型 + 有界重试 + 错误回传自我修复。"""

    def __init__(
        self,
        *,
        max_retries: int | None = None,
        initial_delay_seconds: float | None = None,
        max_delay_seconds: float | None = None,
    ) -> None:
        # 复用模型重试的配置项，避免引入一套重复配置；失败分型才是这里的重点。
        self._max_retries = (
            settings.llm_max_retries if max_retries is None else max_retries
        )
        self._initial_delay = (
            settings.llm_retry_initial_delay_seconds
            if initial_delay_seconds is None
            else initial_delay_seconds
        )
        self._max_delay = (
            settings.llm_retry_max_delay_seconds
            if max_delay_seconds is None
            else max_delay_seconds
        )

    def _safe_message(self, tool_name: str, error: Exception, category: str) -> str:
        """生成回传给模型的安全错误说明，不含堆栈和内部细节。"""
        if category == "param":
            return (
                f"工具 {tool_name} 的参数未被接受：{error}。"
                "请检查参数格式与取值范围后修正并重新调用；若无法修正，请直接依据已有信息回答。"
            )
        if category == "transient":
            return (
                f"工具 {tool_name} 当前暂时不可用（已重试仍未成功）。"
                "请不要用相同参数反复调用；改为依据已有信息回答，并如实说明该部分数据暂时无法获取。"
            )
        return (
            f"工具 {tool_name} 调用失败。"
            "请不要反复调用；依据已有信息回答，并如实说明这部分信息当前无法获取。"
        )

    def _error_message(
        self,
        request: ToolCallRequest,
        error: Exception,
        category: str,
    ) -> ToolMessage:
        tool_name = request.tool_call.get("name", "unknown")
        return ToolMessage(
            content=self._safe_message(tool_name, error, category),
            tool_call_id=request.tool_call["id"],
            status="error",
        )

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        tool_name = request.tool_call.get("name", "unknown")
        attempt = 0
        while True:
            try:
                result = await handler(request)
                TOOL_CALL_OUTCOME.labels(tool=tool_name, outcome="success").inc()
                return result
            except GroupAuthorizationError:
                # 鉴权类错误直接抛出，由外层 SSE 统一处理。
                TOOL_CALL_OUTCOME.labels(tool=tool_name, outcome="auth_error").inc()
                raise
            except Exception as error:
                # 参数错误：不重试，回传原因让模型自我修正。
                if isinstance(error, _PARAM_ERROR_TYPES):
                    logger.warning("工具 %s 参数错误：%s", tool_name, error)
                    TOOL_CALL_OUTCOME.labels(tool=tool_name, outcome="param_error").inc()
                    return self._error_message(request, error, "param")

                transient = _is_transient(error)
                if transient and attempt < self._max_retries:
                    delay = min(
                        self._initial_delay * (2**attempt),
                        self._max_delay,
                    )
                    delay *= random.uniform(0.75, 1.25)
                    logger.warning(
                        "工具 %s 调用失败（%s），第 %s/%s 次重试：%s",
                        tool_name,
                        type(error).__name__,
                        attempt + 1,
                        self._max_retries,
                        error,
                    )
                    await asyncio.sleep(delay)
                    attempt += 1
                    continue

                # 瞬时耗尽或非瞬时未知错误：回传安全错误，让模型降级回答。
                logger.warning(
                    "工具 %s 调用失败并停止重试（%s, transient=%s）：%s",
                    tool_name,
                    type(error).__name__,
                    transient,
                    error,
                    exc_info=True,
                )
                TOOL_CALL_OUTCOME.labels(tool=tool_name, outcome="failed").inc()
                return self._error_message(
                    request,
                    error,
                    "transient" if transient else "unknown",
                )
