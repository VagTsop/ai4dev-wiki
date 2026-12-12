"""Request and response schemas for the /chat endpoints."""
from datetime import datetime

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=4000,
        description="What the user says in this turn",
    )
    conversation_id: str | None = Field(
        default=None,
        description="Continue an existing conversation. Omit to start a new one",
    )
    system: str | None = Field(
        default=None,
        max_length=2000,
        description="Behaviour for the whole conversation. Only read when a new one starts",
    )
    model: str | None = Field(default=None, description="Override the default model")
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="0 keeps answers predictable, higher values sample more freely",
    )
    max_tokens: int | None = Field(
        default=None,
        ge=1,
        le=8000,
        description="Hard ceiling on the answer length. The reply is cut if it is reached",
    )


class ConversationSummary(BaseModel):
    conversation_id: str
    title: str | None = Field(
        default=None, description="Taken from the first message of the conversation"
    )
    turns: int = Field(description="How many user messages this conversation holds")
    cost_total_usd: float = Field(description="Cost of the whole conversation so far")


class ChatResponse(ConversationSummary):
    answer: str
    model: str
    finish_reason: str | None = Field(
        default=None,
        description="'stop' when the model finished, 'length' when max_tokens cut it off",
    )
    tokens_in: int
    tokens_out: int
    cost_usd: float = Field(description="Cost of this turn alone")
    seconds: float


class Message(BaseModel):
    role: str
    content: str


class ConversationResponse(ConversationSummary):
    messages: list[Message]


class ConversationsPage(BaseModel):
    count: int = Field(description="How many conversations are stored, before paging")
    skip: int
    limit: int
    conversations: list[ConversationSummary] = Field(description="The requested page")


class MessageRecord(BaseModel):
    """One stored message, with what it cost.

    Reading a conversation returns role and content, which is the shape the
    model needs. This is the shape a person needs when the bill looks wrong:
    the same rows, plus which model wrote each answer and what that single turn
    cost. Those columns were in the table from the day cost accounting was
    added; nothing ever exposed them.
    """

    position: int = Field(description="Order within the conversation, from 0")
    role: str
    content: str
    model: str | None = Field(
        default=None,
        description="Only an assistant message has one: a user message is not "
                    "generated, so it has no model and no price of its own",
    )
    tokens_in: int | None = Field(
        default=None,
        description="Prompt tokens of the call that produced this answer, which "
                    "already include the replayed history",
    )
    tokens_out: int | None = None
    cost_usd: float = Field(description="What this turn alone cost")
    created_at: datetime


class ConversationMessages(BaseModel):
    conversation_id: str
    count: int = Field(description="How many messages are stored, system included")
    messages: list[MessageRecord]


class ConversationMessageRequest(BaseModel):
    """A turn sent to a conversation named in the path.

    The same fields as ChatRequest minus conversation_id and system: the
    conversation is in the URL, and its behaviour was set when it started.
    """

    message: str = Field(
        min_length=1,
        max_length=4000,
        description="What the user says in this turn",
    )
    model: str | None = Field(default=None, description="Override the default model")
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=8000)
