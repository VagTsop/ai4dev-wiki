"""What happens on a turn of a conversation, with no knowledge of HTTP.

All of this lived in routers/chat.py, which meant the rules of a conversation
were only reachable through a web request: the router decided when to commit and
when to roll back, and a CLI or a scheduled job could not have reused any of it.
The transaction boundary belongs to the code that knows what one unit of work is,
and that is this module, not the HTTP layer.

Layering, from the outside in: the router speaks HTTP, this module holds the
rules, repositories/ touches the database. None of the three reaches past the
next one.
"""
from decimal import Decimal

from sqlalchemy.orm import Session

from core.config import settings
from models import Conversation
from repositories import conversations
from services.llm import LLMError, call_model


class ConversationNotFound(LookupError):
    """Asked for a conversation that is not stored.

    A service exception rather than an HTTPException: raising a 404 from here
    would tie the rules of a conversation to the web framework. The handler in
    exception_handlers.py turns it into a response.
    """

    def __init__(self, conversation_id: str):
        super().__init__(conversation_id)
        self.conversation_id = conversation_id


def _require(db: Session, conversation_id: str) -> Conversation:
    conversation = conversations.get(db, conversation_id)
    if conversation is None:
        raise ConversationNotFound(conversation_id)
    return conversation


def _add_cost(conversation: Conversation, amount: float) -> None:
    """Accumulate the conversation's bill.

    The float is converted through its string form on purpose: Decimal(0.1) is
    not a tenth, while Decimal("0.1") is.
    """
    conversation.cost_total_usd = (
        Decimal(conversation.cost_total_usd) + Decimal(str(amount))
    )


async def send_message(
    db: Session,
    *,
    message: str,
    conversation_id: str | None = None,
    system: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> dict:
    """One turn: ask the model, then store the exchange if it answered."""
    if conversation_id:
        conversation = _require(db, conversation_id)
    else:
        conversation = conversations.create(db, system)

    # The new message is not written yet. It joins the prompt as a plain dict, so
    # that a failed call leaves the stored history exactly as it was and there is
    # nothing to undo afterwards.
    #
    # The limit trims what is sent, not what is stored: a long conversation stays
    # complete in the database and readable through read(), while the prompt stops
    # growing. The message about to be sent is not counted, so the window is the
    # history and the limit is a ceiling on it.
    prompt = conversation.as_prompt(limit=settings.max_history_messages) + [
        {"role": "user", "content": message}
    ]

    try:
        # Note for later: the transaction opened above stays open across this
        # call, which can take tens of seconds on a local model. Fine for one
        # user, worth splitting into two transactions under real traffic.
        result = await call_model(prompt, model, temperature, max_tokens)
    except LLMError:
        db.rollback()
        raise

    conversations.add_message(db, conversation, "user", message)
    conversations.add_message(db, conversation, "assistant", result["answer"])
    _add_cost(conversation, result["cost_usd"])
    db.commit()

    return {
        "conversation_id": conversation.id,
        "turns": conversation.turns,
        "cost_total_usd": float(conversation.cost_total_usd),
        **result,
    }


def read(db: Session, conversation_id: str) -> dict:
    """Everything that was stored, which is more than was last sent."""
    conversation = _require(db, conversation_id)
    return {
        "conversation_id": conversation.id,
        "turns": conversation.turns,
        "cost_total_usd": float(conversation.cost_total_usd),
        "messages": conversation.as_prompt(),
    }


def forget(db: Session, conversation_id: str) -> None:
    """Delete a conversation and, by cascade, its messages."""
    _require(db, conversation_id)
    conversations.delete(db, conversation_id)
    db.commit()
