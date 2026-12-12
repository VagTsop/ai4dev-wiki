"""Endpoints for a conversation that remembers what was said.

Nothing here decides anything about conversations, and nothing here knows that a
database exists. The router asks FastAPI for a ChatService, hands it the request
and shapes the answer; the rules and the transaction belong to the service, and a
missing conversation is reported by the handler in exception_handlers.py.
"""
import json
from typing import Annotated

from fastapi import APIRouter, Path, status
from fastapi.responses import StreamingResponse

from dependencies.pagination import PaginationDep
from dependencies.services import ChatServiceDep
from schemas.chat import (
    ChatRequest,
    ChatResponse,
    ConversationMessageRequest,
    ConversationMessages,
    ConversationResponse,
    ConversationsPage,
)
from services.llm import LLMError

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
async def chat(payload: ChatRequest, service: ChatServiceDep) -> ChatResponse:
    result = await service.send_message(
        message=payload.message,
        conversation_id=payload.conversation_id,
        system=payload.system,
        model=payload.model,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
    )
    return ChatResponse(**result)


@router.post(
    "/chat/stream",
    summary="Send a message and receive the answer as it is written",
    description="Server-sent events. The first event carries the conversation_id, "
                "then one event per piece of the answer, then a closing event with "
                "the metrics. The turn is stored only once that closing event is "
                "reached, so an interrupted stream leaves the history untouched. "
                "Swagger cannot render a stream, so try this with curl.",
    response_description="A text/event-stream of JSON events",
)
async def chat_stream(payload: ChatRequest, service: ChatServiceDep) -> StreamingResponse:
    async def events():
        # This one catches. Once the response has started the status code is
        # already on the wire, so the exception handler has nothing left to set
        # and a failure has to travel inside the stream itself.
        try:
            async for event in service.stream_message(
                message=payload.message,
                conversation_id=payload.conversation_id,
                system=payload.system,
                model=payload.model,
                temperature=payload.temperature,
                max_tokens=payload.max_tokens,
            ):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except LLMError as exc:
            yield f"data: {json.dumps({'error': exc.message}, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@router.get(
    "/chat",
    summary="List conversations",
    description="Newest first, with the title taken from the first message and the "
                "running total. Summaries only: the messages are not read.",
    response_model=ConversationsPage,
)
async def list_conversations(
    service: ChatServiceDep, pagination: PaginationDep
) -> ConversationsPage:
    return ConversationsPage(**service.list_conversations(**pagination))


@router.get(
    "/chat/{conversation_id}",
    summary="Read a conversation",
    description="The full message list, system prompt included. This is everything "
                "that was stored, which on a long conversation is more than the "
                "window last sent to the model.",
    response_model=ConversationResponse,
)
async def read_conversation(
    conversation_id: ConversationId, service: ChatServiceDep
) -> ConversationResponse:
    return ConversationResponse(**service.read(conversation_id))


@router.get(
    "/chat/{conversation_id}/messages",
    summary="The messages of a conversation, with what each cost",
    description="The stored rows rather than the prompt: every message with "
                "its position, the model that wrote it, its tokens and its own "
                "cost. Reading the conversation gives role and content, which "
                "is what a model needs; this is what a person needs when the "
                "total looks wrong and the question is which turn caused it.",
    response_model=ConversationMessages,
)
async def conversation_messages(
    conversation_id: ConversationId, service: ChatServiceDep
) -> ConversationMessages:
    return ConversationMessages(**service.messages(conversation_id))


@router.post(
    "/chat/{conversation_id}/messages",
    summary="Send a message to a conversation named in the path",
    description="The same turn as POST /chat, addressed to a conversation that "
                "already exists. The id is in the URL instead of the body, so a "
                "caller holding a conversation does not have to repeat it and "
                "cannot start a new one by mistake.",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
)
async def send_to_conversation(
    conversation_id: ConversationId,
    payload: ConversationMessageRequest,
    service: ChatServiceDep,
) -> ChatResponse:
    # The conversation has to exist: this route addresses one, it does not open
    # one. service.send_message would happily start a new conversation for an
    # unknown id, which would turn a typo in the URL into a silent new thread.
    service.messages(conversation_id)
    result = await service.send_message(
        message=payload.message,
        conversation_id=conversation_id,
        model=payload.model,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
    )
    return ChatResponse(**result)


@router.delete(
    "/chat/{conversation_id}",
    summary="Forget a conversation",
    status_code=status.HTTP_204_NO_CONTENT,
    response_description="Deleted",
)
async def delete_conversation(
    conversation_id: ConversationId, service: ChatServiceDep
) -> None:
    service.forget(conversation_id)
