"""Badcase 归因用的结构化运行日志。

【简历对照点 · Q32 区分模型/检索/工程问题】
每次 run 结束时打一条 JSON 日志，记录三层证据：
- tools: 调用了哪些工具、各自 status（success/degraded/error）→ 工程层
- retrieval: 检索返回的 status 与消息条数 → 检索层
- answer: 模型最终回答文本 → 模型层

坏答案来了按这个顺序判读：
1. tools/retrieval 里有 degraded/error → 工程或检索问题（数据本就没到位）
2. 证据到位但 answer 答错/编造 → 模型问题（prompt 或模型能力）
3. answer 为空但有 error → 工程异常

不引入第三方 trace 系统，用标准 logging 输出 JSON，可直接被日志采集。
"""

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
