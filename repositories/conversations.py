"""Reading and writing conversations.

This started as a dictionary in memory, became a module of functions over
SQLAlchemy, and is now a class built around one session. The class is what makes
the service testable: a service that imports functions is wired to them for good,
while a service handed a repository can be handed a different one in a test.

The repository also opens and closes the transaction, through commit and
rollback. Strictly those belong to a unit of work rather than to a repository,
and with a second repository in play they would have to move out; with one
session and one aggregate the extra class would only add a name.
"""
import uuid
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.orm import Session

from models import Conversation, Message

TITLE_LENGTH = 200


class ConversationRepository:
    def __init__(self, db: Session) -> None:
        self._db = db

    def create(self, system: str | None = None, title: str | None = None) -> Conversation:
        """Start a conversation, optionally pinned to a system prompt."""
        conversation = Conversation(
            id=uuid.uuid4().hex[:12],
            title=(title or "").strip()[:TITLE_LENGTH] or None,
            cost_total_usd=Decimal("0"),
        )
        self._db.add(conversation)
        if system:
            self.add_message(conversation, "system", system)
        self._db.flush()  # assigns the row without ending the transaction
        return conversation

    def get(self, conversation_id: str) -> Conversation | None:
        return self._db.get(Conversation, conversation_id)

    def page(self, skip: int = 0, limit: int = 20) -> list[Conversation]:
        query = (
            select(Conversation)
            .order_by(Conversation.created_at.desc())
            .offset(skip)
            .limit(limit)
        )
        return list(self._db.scalars(query))

    def count(self) -> int:
        return len(list(self._db.scalars(select(Conversation.id))))

    def delete(self, conversation: Conversation) -> None:
        """Deletes the messages too, by the cascade on the relationship."""
        self._db.delete(conversation)

    def add_message(
        self,
        conversation: Conversation,
        role: str,
        content: str,
        model: str | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        cost_usd: float = 0.0,
    ) -> Message:
        message = Message(
            conversation=conversation,
            position=len(conversation.messages),
            role=role,
            content=content,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            # Through the string form on purpose: Decimal(0.1) is not a tenth,
            # while Decimal("0.1") is.
            cost_usd=Decimal(str(cost_usd)),
        )
        self._db.add(message)
        return message

    def commit(self) -> None:
        self._db.commit()

    def rollback(self) -> None:
        self._db.rollback()
