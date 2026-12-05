"""Endpoints for a conversation that remembers what was said."""
from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, status

from core.config import settings
from dependencies.db import SessionDep
from schemas.chat import ChatRequest, ChatResponse, ConversationResponse
from services import conversations
from services.llm import LLMError, call_model

router = APIRouter(
    tags=["chat"],
    responses={404: {"description": "Conversation not found"}},
)

ConversationId = Annotated[
    str,
    Path(min_length=1, max_length=64, description="Returned by POST /chat"),
]


def _require(db, conversation_id: str):
    conversation = conversations.get(db, conversation_id)
    if conversation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No conversation with id '{conversation_id}'.",
        )
    return conversation


@router.post(
    "/chat",
    summary="Send a message in a conversation",
    description="Starts a conversation when conversation_id is omitted, otherwise "
                "continues the existing one. The history is replayed to the model on "
                "every turn, which is why tokens_in grows, up to the most recent "
                "MAX_HISTORY_MESSAGES messages. Older turns stay stored and readable, "
                "they are simply no longer sent.",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    response_description="The reply, plus the cost of this turn and of the conversation",
)
async def chat(payload: ChatRequest, db: SessionDep) -> ChatResponse:
    if payload.conversation_id:
        conversation = _require(db, payload.conversation_id)
    else:
        conversation = conversations.create(db, payload.system)

    # The new message is not written yet. It joins the prompt as a plain dict, so
    # that a failed call leaves the stored history exactly as it was and there is
    # nothing to undo afterwards.
    #
    # The limit trims what is sent, not what is stored: a long conversation stays
    # complete in the database and readable through GET, while the prompt stops
    # growing. The message about to be sent is not counted, so the window is the
    # history and the limit is a ceiling on it.
    prompt = conversation.as_prompt(limit=settings.max_history_messages) + [
        {"role": "user", "content": payload.message}
    ]

    try:
        # Note for later: the transaction opened above stays open across this
        # call, which can take tens of seconds on a local model. Fine for one
        # user, worth splitting into two transactions under real traffic.
        result = await call_model(
            prompt,
            payload.model,
            payload.temperature,
            payload.max_tokens,
        )
    except LLMError:
        db.rollback()
        raise

    conversations.add_message(db, conversation, "user", payload.message)
    conversations.add_message(db, conversation, "assistant", result["answer"])
    conversations.add_cost(conversation, result["cost_usd"])
    db.commit()

    return ChatResponse(
        conversation_id=conversation.id,
        turns=conversation.turns,
        cost_total_usd=float(conversation.cost_total_usd),
        **result,
    )


@router.get(
    "/chat/{conversation_id}",
    summary="Read a conversation",
    description="The full message list, system prompt included. This is everything "
                "that was stored, which on a long conversation is more than the "
                "window last sent to the model.",
    response_model=ConversationResponse,
)
async def read_conversation(
    conversation_id: ConversationId, db: SessionDep
) -> ConversationResponse:
    conversation = _require(db, conversation_id)
    return ConversationResponse(
        conversation_id=conversation.id,
        turns=conversation.turns,
        cost_total_usd=float(conversation.cost_total_usd),
        messages=conversation.as_prompt(),
    )


@router.delete(
    "/chat/{conversation_id}",
    summary="Forget a conversation",
    status_code=status.HTTP_204_NO_CONTENT,
    response_description="Deleted",
)
async def delete_conversation(conversation_id: ConversationId, db: SessionDep) -> None:
    _require(db, conversation_id)
    conversations.delete(db, conversation_id)
    db.commit()
