"""群聊消息父块的 ORM 模型，不保存消息正文。"""

from sqlalchemy import BigInteger, CheckConstraint, Index, String
from sqlalchemy.orm import Mapped, mapped_column

from infra.mysql.base import Base


class MessageChunk(Base):
    """通过群 ID和 seq 范围定位 IM 中的父块消息。"""

    __tablename__ = "group_message_parent_chunks"
    __table_args__ = (
        Index("ix_parent_group_seq", "group_id", "seq_start", "seq_end"),
        CheckConstraint("seq_start <= seq_end", name="ck_parent_seq_range"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    group_id: Mapped[str] = mapped_column("group_id", String(64))
    seq_start: Mapped[int] = mapped_column(BigInteger)
    seq_end: Mapped[int] = mapped_column(BigInteger)
