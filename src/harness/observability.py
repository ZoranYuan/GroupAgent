"""记录每次 Agent 运行的工具调用、回答和异常。"""

import json
import logging
import uuid
from typing import Any

logger = logging.getLogger("group_agent.run_trace")


class RunTrace:
    """一次 run 的证据收集器，结束时输出一条日志。"""

    def __init__(self, *, thread_id: str, group_id: str, task: str, question: str | None) -> None:
        self.run_id = uuid.uuid4().hex[:12]
        self.thread_id = thread_id
        self.group_id = group_id
        self.task = task
        self.question = question or ""
        self.tools: list[dict[str, Any]] = []
        self.answer_parts: list[str] = []
        self.error: str | None = None

    def record_tool(self, name: str, status: str, detail: str = "") -> None:
        self.tools.append({"name": name, "status": status, "detail": detail})

    def record_answer(self, text: str) -> None:
        self.answer_parts.append(text)

    def record_error(self, error: str) -> None:
        self.error = error

    def finish(self, outcome: str) -> None:
        record = {
            "run_id": self.run_id,
            "thread_id": self.thread_id,
            "group_id": self.group_id,
            "task": self.task,
            "question": self.question,
            "outcome": outcome,
            "tools": self.tools,
            "answer": "".join(self.answer_parts),
            "error": self.error,
        }
        logger.info(json.dumps(record, ensure_ascii=False, default=str))
