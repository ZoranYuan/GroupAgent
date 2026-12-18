"""Agent Harness 业务和访问校验异常."""


class BusinessError(Exception):
    """业务异常基类."""


class ModelExecutionError(BusinessError):
    """模型请求失败或重试耗尽，当前 Agent 任务应中断."""


class GroupAuthorizationError(BusinessError):
    """Group Agent 身份认证和访问校验异常基类."""


class ToolError(BusinessError):
    """工具调用异常基类."""


class ToolAccessDeniedError(ToolError):
    """当前用户或运行上下文无权调用该工具."""


class InvalidTokenError(GroupAuthorizationError):
    """IM 后端判定 token 无效或已过期."""


class GroupAccessDeniedError(GroupAuthorizationError):
    """用户身份有效，但无权访问指定 Group."""
