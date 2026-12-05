"""Endpoints for a conversation that remembers what was said.

Nothing here decides anything about conversations. The router reads the request,
hands it to services/chat.py and shapes the answer; the rules and the transaction
belong to the service, and a missing conversation is reported by the handler
registered in exception_handlers.py.
"""
from typing import Annotated

from fastapi import APIRouter, Path, status

from dependencies.db import SessionDep
from schemas.chat import ChatRequest, ChatResponse, ConversationResponse
from services import chat as chat_service

router = APIRouter(
    tags=["chat"],
    responses={404: {"description": "Conversation not found"}},
)

ConversationId = Annotated[
    str,
    Path(min_length=1, max_length=64, description="Returned by POST /chat"),
]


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
    result = await chat_service.send_message(
        db,
        message=payload.message,
        conversation_id=payload.conversation_id,
        system=payload.system,
        model=payload.model,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
    )
    return ChatResponse(**result)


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
    return ConversationResponse(**chat_service.read(db, conversation_id))


@router.delete(
    "/chat/{conversation_id}",
    summary="Forget a conversation",
    status_code=status.HTTP_204_NO_CONTENT,
    response_description="Deleted",
)
async def delete_conversation(conversation_id: ConversationId, db: SessionDep) -> None:
    chat_service.forget(db, conversation_id)
