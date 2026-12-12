"""What happens on a turn of a conversation, with no knowledge of HTTP.

All of this lived in routers/chat.py, which meant the rules of a conversation
were only reachable through a web request: the router decided when to commit and
when to roll back, and a CLI or a scheduled job could not have reused any of it.
The transaction boundary belongs to the code that knows what one unit of work is,
and that is this module, not the HTTP layer.

The collaborators arrive through the constructor rather than through imports. It
costs a few lines in dependencies/services.py and buys the thing that matters
here: the rules below can be exercised against a fake repository and a fake
LLMClient, with no database and no model call.

Layering, from the outside in: the router speaks HTTP, this class holds the
rules, the repository touches the database. None of the three reaches past the
next one.
"""
from collections.abc import AsyncIterator
from decimal import Decimal

from core.config import settings
from models import Conversation
from repositories.conversations import ConversationRepository
from services.llm import LLMClient, LLMError


class ConversationNotFound(LookupError):
    """Asked for a conversation that is not stored.

    A service exception rather than an HTTPException: raising a 404 from here
    would tie the rules of a conversation to the web framework. The handler in
    exception_handlers.py turns it into a response.
    """

    def __init__(self, conversation_id: str):
        super().__init__(conversation_id)
        self.conversation_id = conversation_id


class ChatService:
    def __init__(self, conversations: ConversationRepository, llm: LLMClient) -> None:
        self._conversations = conversations
        self._llm = llm

    # --- reading ---------------------------------------------------------

    def read(self, conversation_id: str) -> dict:
        """Everything that was stored, which is more than was last sent."""
        conversation = self._require(conversation_id)
        return {
            **self._summary(conversation),
            "messages": conversation.as_prompt(),
        }

    def messages(self, conversation_id: str) -> dict:
        """The stored messages with their accounting, oldest first.

        read() hands back the prompt form, because that is what a caller
        replaying a conversation needs. This hands back the rows: per-message
        model, tokens and cost, which is what answers "which turn got
        expensive" rather than only "this conversation cost three cents".
        """
        conversation = self._require(conversation_id)
        messages = sorted(conversation.messages, key=lambda m: m.position)
        return {
            "conversation_id": conversation.id,
            "count": len(messages),
            "messages": [
                {
                    "position": m.position,
                    "role": m.role,
                    "content": m.content,
                    "model": m.model,
                    "tokens_in": m.prompt_tokens,
                    "tokens_out": m.completion_tokens,
                    "cost_usd": float(m.cost_usd),
                    "created_at": m.created_at,
                }
                for m in messages
            ],
        }

    def list_conversations(self, skip: int = 0, limit: int = 20) -> dict:
        """A page of conversations, newest first.

        Only the summary of each, which is why the conversation carries a title
        and a running total: listing them does not have to read their messages.
        """
        return {
            "count": self._conversations.count(),
            "skip": skip,
            "limit": limit,
            "conversations": [
                self._summary(c) for c in self._conversations.page(skip, limit)
            ],
        }

    # --- writing ---------------------------------------------------------

    async def send_message(
        self,
        *,
        message: str,
        conversation_id: str | None = None,
        system: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict:
        """One turn: ask the model, then store the exchange if it answered."""
        conversation = self._start_or_continue(conversation_id, system, message)
        prompt = self._prompt(conversation, message)

        try:
            # Note for later: the transaction opened above stays open across this
            # call, which can take tens of seconds on a local model. Fine for one
            # user, worth splitting into two transactions under real traffic.
            result = await self._llm.complete(prompt, model, temperature, max_tokens)
        except LLMError:
            self._conversations.rollback()
            raise

        self._record(conversation, message, result)
        return {**self._summary(conversation), **result}

    async def stream_message(
        self,
        *,
        message: str,
        conversation_id: str | None = None,
        system: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[dict]:
        """The same turn, yielding the answer as it is written.

        Nothing is stored until the closing event arrives with the full answer.
        A stream that stops halfway - the client disconnecting, the provider
        failing - leaves the history untouched, because half an answer in the
        history would be replayed into every later turn as if it were complete.
        """
        conversation = self._start_or_continue(conversation_id, system, message)
        prompt = self._prompt(conversation, message)

        # An opening event, so a client knows which conversation it is in before
        # the first word arrives and does not have to wait for the last event.
        yield {"conversation_id": conversation.id, "title": conversation.title}

        try:
            async for event in self._llm.stream(prompt, model, temperature, max_tokens):
                if not event.get("done"):
                    yield event
                    continue
                self._record(conversation, message, event)
                yield {**event, **self._summary(conversation)}
        except LLMError:
            self._conversations.rollback()
            raise

    def forget(self, conversation_id: str) -> None:
        """Delete a conversation and, by cascade, its messages."""
        conversation = self._require(conversation_id)
        self._conversations.delete(conversation)
        self._conversations.commit()

    # --- internals -------------------------------------------------------

    def _require(self, conversation_id: str) -> Conversation:
        conversation = self._conversations.get(conversation_id)
        if conversation is None:
            raise ConversationNotFound(conversation_id)
        return conversation

    def _start_or_continue(
        self, conversation_id: str | None, system: str | None, message: str
    ) -> Conversation:
        if conversation_id:
            return self._require(conversation_id)
        # The first message becomes the title, so a listing is readable without
        # anyone having had to name the conversation.
        return self._conversations.create(system=system, title=message)

    @staticmethod
    def _prompt(conversation: Conversation, message: str) -> list[dict]:
        """The history plus the message about to be sent.

        The new message is not written yet. It joins the prompt as a plain dict,
        so that a failed call leaves the stored history exactly as it was and
        there is nothing to undo afterwards.

        The limit trims what is sent, not what is stored: a long conversation
        stays complete in the database and readable through read(), while the
        prompt stops growing. The message about to be sent is not counted, so the
        window is the history and the limit is a ceiling on it.
        """
        return conversation.as_prompt(limit=settings.max_history_messages) + [
            {"role": "user", "content": message}
        ]

    def _record(self, conversation: Conversation, message: str, result: dict) -> None:
        """Store the finished exchange and bill it to the conversation.

        The cost goes on the assistant message, because that is the one the model
        produced. The user message is free: its tokens are already counted in the
        answer's prompt_tokens.
        """
        self._conversations.add_message(conversation, "user", message)
        self._conversations.add_message(
            conversation,
            "assistant",
            result["answer"],
            model=result["model"],
            prompt_tokens=result["tokens_in"],
            completion_tokens=result["tokens_out"],
            cost_usd=result["cost_usd"],
        )
        # Recomputed from the messages rather than incremented, so the stored
        # total cannot drift away from them however many turns it has seen.
        conversation.cost_total_usd = sum(
            (m.cost_usd for m in conversation.messages), start=Decimal("0")
        )
        self._conversations.commit()

    @staticmethod
    def _summary(conversation: Conversation) -> dict:
        return {
            "conversation_id": conversation.id,
            "title": conversation.title,
            "turns": conversation.turns,
            "cost_total_usd": float(conversation.cost_total_usd),
        }
