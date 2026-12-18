from typing import AsyncGenerator

import grpc

from config.config import settings
from transport.exception_maps import GRPC_STATUS_EXCEPTION_MAP
from transport.grpc.exceptions import GrpcAuthNotConfiguredError
from transport.grpc.proto import group_agent_pb2, group_agent_pb2_grpc


class GrpcClient:
    def __init__(
        self,
        *,
        server_url: str,
        timeout_seconds: float = 5.0,
    ) -> None:
        if not server_url:
            raise GrpcAuthNotConfiguredError
        self._channel = grpc.aio.insecure_channel(server_url)
        self._stub = group_agent_pb2_grpc.GroupAgentContextServiceStub(self._channel)
        self._timeout_seconds = timeout_seconds

    async def search_group_messages(
        self,
        *,
        token: str,
        group_id: str,
        ranges: list[tuple[int, int]],
        limit: int = 100,
        timeout_seconds: float = 60.0,
    ) -> AsyncGenerator[group_agent_pb2.SearchGroupMessagesResponse, None]:
        """按指定 seq 范围流式读取当前用户可见的群聊消息。"""
        call = self._stub.SearchGroupMessages(
            group_agent_pb2.SearchGroupMessagesRequest(
                group_id=group_id,
                ranges=[
                    group_agent_pb2.MessageSeqRange(seq_start=start, seq_end=end)
                    for start, end in ranges
                ],
                limit=limit,
            ),
            metadata=(("authorization", f"Bearer {token}"),),
            timeout=timeout_seconds,
        )

        try:
            async for batch in call:
                yield batch
        except grpc.aio.AioRpcError as error:
            exception_type = GRPC_STATUS_EXCEPTION_MAP.get(error.code())
            if exception_type is not None:
                raise exception_type from error
            raise
        finally:
            if not call.done():
                call.cancel()

    async def sync_group_messages(
        self,
        *,
        token: str,
        group_id: str,
        after_seq: int,
        limit: int = 100,
        timeout_seconds: float = 60.0,
    ) -> AsyncGenerator[group_agent_pb2.SyncGroupMessagesResponse, None]:
        """按群聊流式补齐指定 seq 之后的消息."""
        request = group_agent_pb2.SyncGroupMessagesRequest(
            group_id=group_id,
            after_seq=after_seq,
            limit=limit,
        )

        call = self._stub.SyncGroupMessages(
            request,
            metadata=(("authorization", f"Bearer {token}"),),
            timeout=timeout_seconds,
        )

        try:
            async for batch in call:
                yield batch
        except grpc.aio.AioRpcError as error:
            exception_type = GRPC_STATUS_EXCEPTION_MAP.get(error.code())
            if exception_type is not None:
                raise exception_type from error
            raise
        finally:
            # 消费方提前退出时，取消仍在进行的 RPC。
            if not call.done():
                call.cancel()

    async def verify_group_access(
        self,
        *,
        token: str,
        group_id: str,
    ) -> group_agent_pb2.VerifyGroupAccessResponse:
        try:
            return await self._stub.VerifyGroupAccess(
                group_agent_pb2.VerifyGroupAccessRequest(
                    group_id=group_id,
                ),
                metadata=(("authorization", f"Bearer {token}"),),
                timeout=self._timeout_seconds,
            )
        except grpc.aio.AioRpcError as error:
            exception_type = GRPC_STATUS_EXCEPTION_MAP.get(error.code())
            if exception_type is not None:
                raise exception_type from error
            raise

    async def get_group_unread_messages(
        self,
        *,
        token: str,
        group_id: str,
        limit: int = 100,
        timeout_seconds: float = 60.0,
    ) -> AsyncGenerator[group_agent_pb2.GetGroupUnreadMessagesResponse, None]:
        """流式获取当前用户在指定群聊的本次未读消息快照."""
        call = self._stub.GetGroupUnreadMessages(
            group_agent_pb2.GetGroupUnreadMessagesRequest(
                group_id=group_id,
                limit=limit,
            ),
            metadata=(("authorization", f"Bearer {token}"),),
            timeout=timeout_seconds,
        )

        try:
            async for batch in call:
                yield batch
        except grpc.aio.AioRpcError as error:
            exception_type = GRPC_STATUS_EXCEPTION_MAP.get(error.code())
            if exception_type is not None:
                raise exception_type from error
            raise
        finally:
            if not call.done():
                call.cancel()

    async def close(self) -> None:
        await self._channel.close()


_client: GrpcClient | None = None


def get_grpc_client() -> GrpcClient:
    """在异步调用中首次创建客户端，后续调用复用同一实例."""
    global _client
    if _client is None:
        _client = GrpcClient(
            server_url=settings.grpc_url,
            timeout_seconds=settings.grpc_time_out,
        )
    return _client


async def close_grpc_client() -> None:
    """关闭并清除当前进程共享的客户端."""
    global _client
    if _client is not None:
        await _client.close()
        _client = None
