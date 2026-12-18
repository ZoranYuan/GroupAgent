import asyncio
from dataclasses import asdict
import importlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import SecretStr

from domain.auth_scope import AuthScope
from domain.chat_message import ChatMessage

sync_tool = importlib.import_module("agent.tools.sync_group_messages")


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
@pytest.mark.parametrize("has_messages", [True, False])
async def test_returns_increment_without_waiting_for_background_index(
    monkeypatch, has_messages,
):
    scope = AuthScope(group_id="group", token=SecretStr("test-token"))
    runtime = SimpleNamespace(context=SimpleNamespace(auth_scope=scope))
    factory = MagicMock()
    repository = SimpleNamespace(get_group_latest_seq=AsyncMock(return_value=50))
    monkeypatch.setattr(sync_tool, "get_session_factory", lambda: factory)
    monkeypatch.setattr(sync_tool, "MessageChunkRepository", lambda session: repository)

    messages = [ChatMessage(
        message_id="m51", conversation_id="conv", sender_id="u1",
        sender_name="小明", seq=51, content="最新决定", status=0, send_time=1000,
    )] if has_messages else []
    fetch = AsyncMock(return_value=messages)
    monkeypatch.setattr(sync_tool, "fetch_group_messages", fetch)

    publish = AsyncMock()
    monkeypatch.setattr(sync_tool, "publish_index_task", publish)
    result = await asyncio.wait_for(sync_tool.sync_group_messages.coroutine(runtime), 1)
    assert result["status"] == "success"
    assert result["data"] == [asdict(message) for message in messages]
    fetch.assert_awaited_once_with(
        auth_scope=scope, after_seq=50, index_messages=False,
    )
    if has_messages:
        publish.assert_awaited_once_with(group_id="group", messages=messages)
    else:
        publish.assert_not_awaited()
