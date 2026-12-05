"""Conversations and the messages they hold.

Two tables rather than one, because the messages are what gets sent to the model
on every turn and we want to be able to read, count and later search them. The
link between them uses ForeignKey and relationship, which go one step past the
course examples: ForeignKey is the column that stores the parent's id, and
relationship is the Python-side attribute SQLAlchemy fills in from it.
"""
from datetime import datetime
from decimal import Decimal

from sqlalchemy import DateTime, ForeignKey, Numeric, String, Text, func, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from models.base import Base


class Conversation(Base):
    __tablename__ = "conversation"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    # Derived from the first user message rather than asked for, so that starting
    # a conversation stays a single call with nothing extra to fill in.
    title: Mapped[str | None] = mapped_column(String(200), default=None)
    # A deliberate denormalisation: the same figure is the sum of the messages'
    # cost_usd. It is stored so that conversations can be listed and sorted by
    # what they cost without loading every message of every one of them. The
    # service keeps the two in step, and the tests assert that they agree.
    # Both defaults on purpose. default is applied by SQLAlchemy when the ORM
    # creates the object; server_default is in the table itself, so a row
    # inserted by anything else - a migration, a fixture, psql - also starts at
    # zero instead of failing the NOT NULL. Alembic autogenerate does not infer
    # server_default from a Python default, so leaving it out here leaves the
    # column without one in the database too.
    cost_total_usd: Mapped[Decimal] = mapped_column(
        Numeric(14, 8), default=Decimal("0"), server_default=text("0")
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

    def as_prompt(self, limit: int | None = None) -> list[dict]:
        """The shape LiteLLM expects: role and content, in order.

        With a limit, only that many of the most recent messages are replayed,
        because an uncapped history means every turn sends more tokens than the
        one before it and costs more for the same question.

        The limit counts history, not the system message, which is always kept
        and never counted: it is the conversation's instructions rather than part
        of its history, and dropping it halfway through would silently change how
        the model behaves. Counting it would also mean that the smallest allowed
        limit left room for no history at all.

        What remains has to start with a user message, because a history opening
        with an answer to a question nobody asked makes no sense to the model and
        some providers reject it outright.
        """
        system = [m for m in self.messages if m.role == "system"][:1]
        history = [m for m in self.messages if m.role != "system"]
        if limit is not None and len(history) > limit:
            history = history[-limit:]
            while history and history[0].role != "user":
                history.pop(0)
        return [{"role": m.role, "content": m.content} for m in system + history]


class Message(Base):
    __tablename__ = "message"

    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[str] = mapped_column(
        ForeignKey("conversation.id", ondelete="CASCADE"), index=True
    )
    position: Mapped[int] = mapped_column(index=True)
    role: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)

    # What this message cost, and who wrote it. Only assistant messages carry
    # these: a user message is not generated, so it has no model and no price of
    # its own, and its tokens are already counted in the answer's prompt_tokens.
    # Per message rather than per conversation, because that is what answers
    # "which turn got expensive" instead of only "this conversation cost 3 cents".
    model: Mapped[str | None] = mapped_column(String(100), default=None)
    prompt_tokens: Mapped[int | None] = mapped_column(default=None)
    completion_tokens: Mapped[int | None] = mapped_column(default=None)
    cost_usd: Mapped[Decimal] = mapped_column(
        Numeric(14, 8), default=Decimal("0"), server_default=text("0")
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    conversation: Mapped[Conversation] = relationship(back_populates="messages")
