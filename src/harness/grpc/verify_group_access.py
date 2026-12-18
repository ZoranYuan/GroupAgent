"""通过 IM 校验群聊访问权限，不读取未读消息."""

from transport.grpc.client import get_grpc_client
from transport.grpc.proto.group_agent_pb2 import VerifyGroupAccessResponse

from constants.exception import (
    DETAIL_IM_THREAD_ID_MISSING,
)


async def verify_group_access(
    *, token: str, group_id: str
) -> VerifyGroupAccessResponse:
    """校验当前用户的群聊访问权限，返回 Agent Thread 标识."""
    grpc_client = get_grpc_client()
    response = await grpc_client.verify_group_access(token=token, group_id=group_id)
    if not response.thread_id:
        raise RuntimeError(DETAIL_IM_THREAD_ID_MISSING)
    return response
