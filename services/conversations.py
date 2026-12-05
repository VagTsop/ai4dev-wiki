"""Conversation storage, backed by the database.

This used to be a dictionary in memory, which lost everything on restart and
could not be shared between worker processes. The interface is almost the same;
what changed is that every function now takes the session it should work in.
"""
import uuid
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.orm import Session

from models import Conversation, Message


def create(db: Session, system: str | None = None) -> Conversation:
    """Start a conversation, optionally pinned to a system prompt."""
    conversation = Conversation(id=uuid.uuid4().hex[:12], cost_total_usd=Decimal("0"))
    db.add(conversation)
    if system:
        add_message(db, conversation, "system", system)
    db.flush()  # assigns the row without ending the transaction
    return conversation


def get(db: Session, conversation_id: str) -> Conversation | None:
    return db.get(Conversation, conversation_id)


def delete(db: Session, conversation_id: str) -> bool:
    conversation = db.get(Conversation, conversation_id)
    if conversation is None:
        return False
    db.delete(conversation)
    return True


def add_message(db: Session, conversation: Conversation, role: str, content: str) -> Message:
    message = Message(
        conversation=conversation,
        position=len(conversation.messages),
        role=role,
        content=content,
    )
    db.add(message)
    return message


def add_cost(conversation: Conversation, amount: float) -> None:
    """Accumulate the conversation's bill.

    The float is converted through its string form on purpose: Decimal(0.1) is
    not a tenth, while Decimal("0.1") is.
    """
    conversation.cost_total_usd = (
        Decimal(conversation.cost_total_usd) + Decimal(str(amount))
    )


def ids(db: Session) -> list[str]:
    return list(db.scalars(select(Conversation.id).order_by(Conversation.created_at)))
