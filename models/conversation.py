"""Conversations and the messages they hold.

Two tables rather than one, because the messages are what gets sent to the model
on every turn and we want to be able to read, count and later search them. The
link between them uses ForeignKey and relationship, which go one step past the
course examples: ForeignKey is the column that stores the parent's id, and
relationship is the Python-side attribute SQLAlchemy fills in from it.
"""
from datetime import datetime
from decimal import Decimal

from sqlalchemy import DateTime, ForeignKey, Numeric, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from models.base import Base


class Conversation(Base):
    __tablename__ = "conversation"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    cost_total_usd: Mapped[Decimal] = mapped_column(
        Numeric(14, 8), default=Decimal("0")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    messages: Mapped[list["Message"]] = relationship(
        back_populates="conversation",
        order_by="Message.position",
        # Deleting a conversation deletes its messages, in the database and in
        # the session, instead of leaving rows pointing at nothing.
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    @property
    def turns(self) -> int:
        return sum(1 for message in self.messages if message.role == "user")

    def as_prompt(self) -> list[dict]:
        """The shape LiteLLM expects: role and content, in order."""
        return [{"role": m.role, "content": m.content} for m in self.messages]


class Message(Base):
    __tablename__ = "message"

    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversation.id", ondelete="CASCADE"), index=True
    )
    position: Mapped[int] = mapped_column(index=True)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    conversation: Mapped[Conversation] = relationship(back_populates="messages")
