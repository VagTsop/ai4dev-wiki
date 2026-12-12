"""Request and response schemas for the /classify endpoint.

The point of this module is the closed set. Every field the model fills in is
either a value from a fixed list, a boolean, an integer in range, or null —
nothing is free text except the one-line summary, which is the only field a
human has to read rather than a program.
"""
from typing import Literal

from pydantic import BaseModel, Field

# A question is routed by subject. The names follow the curriculum, so a card
# can be matched against the slides of a lecture later on.
Topic = Literal[
    "setup",
    "prompting",
    "structured_output",
    "evaluation",
    "rag",
    "agents",
    "cost",
    "other",
]

# What kind of answer the question is asking for. A definition wants prose, a
# debug question wants the cause, an administrative one is about the course
# itself and never needs the material at all.
Intent = Literal["definition", "how_to", "debug", "comparison", "administrative"]


class QuestionCard(BaseModel):
    """What the assistant works out about a question before it answers.

    Validation is the contract: if the model invents a topic, misspells an
    intent or returns a lecture number outside the course, model_validate_json
    raises and the caller gets an error instead of a plausible-looking answer.
    """

    topic: Topic = Field(description="Which part of the course the question belongs to")
    intent: Intent = Field(description="What kind of answer the asker wants")
    needs_code: bool = Field(
        description="True when a useful answer has to show code, false when prose is enough",
    )
    lecture: int | None = Field(
        default=None,
        ge=1,
        le=24,
        description="The lecture the question names, or null when it names none. "
                    "Null is the correct answer here: a guessed number is worse "
                    "than no number, because the reader cannot tell them apart",
    )
    summary: str = Field(
        min_length=1,
        max_length=200,
        description="The question in one sentence, for a human scanning a list",
    )


class ClassifyRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
        description="The question to route",
    )
    model: str | None = Field(
        default=None,
        description="Override the default model, e.g. ollama_chat/llama3.2:1b",
    )
    prompt: str = Field(
        default="v2",
        description="Which prompt version to use. Kept in the API so the "
                    "evaluation can compare versions against the same cases",
    )


class ClassifyResponse(BaseModel):
    card: QuestionCard
    model: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    seconds: float
