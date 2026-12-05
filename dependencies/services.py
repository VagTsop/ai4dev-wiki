"""Where the services get assembled.

One place that knows which repository a service is given and which client it
calls, so no endpoint has to construct anything and no service has to find its
own collaborators. Swapping an implementation is an edit here, not a hunt through
the routers.

Each provider is a function and each Annotated alias names its result, which is
the same shape as dependencies/db.py and dependencies/pagination.py: FastAPI
resolves the chain, SessionDep first, from the endpoint's type hints.
"""
from typing import Annotated

from fastapi import Depends

from dependencies.db import SessionDep
from repositories.conversations import ConversationRepository
from services.chat import ChatService
from services.llm import LLMClient


def get_conversation_repository(db: SessionDep) -> ConversationRepository:
    return ConversationRepository(db)


ConversationRepositoryDep = Annotated[
    ConversationRepository, Depends(get_conversation_repository)
]


def get_llm_client() -> LLMClient:
    return LLMClient()


LLMClientDep = Annotated[LLMClient, Depends(get_llm_client)]


def get_chat_service(
    conversations: ConversationRepositoryDep, llm: LLMClientDep
) -> ChatService:
    return ChatService(conversations, llm)


ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
