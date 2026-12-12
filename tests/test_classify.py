"""The golden set as a test suite.

Two kinds of test live here, and the difference matters. The schema tests cost
nothing, need no key and no network, and they run everywhere: they check the
contract that stops a wrong answer from reaching a caller. The golden-set tests
call a real model, so they cost money and cannot be trusted to be stable; they
are marked `llm` and skipped unless a model is configured.

    pytest tests                  # schema tests only, when no key is set
    pytest tests -m llm           # the golden set against a real model
    pytest tests -m "not llm"     # skip the model even when a key is set
"""
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.config import PROVIDER_KEYS, settings
from schemas.classify import QuestionCard
from services.classify import _extract_json, classify_question, guarantee_level

CASES = json.loads(
    (Path(__file__).parents[1] / "evaluation" / "eval_cases.json").read_text("utf8")
)

# Running the golden set needs somewhere to send the question: a cloud key, or
# a local model that answers without one.
HAS_MODEL = bool(
    settings.local_model or any(settings.api_key(p) for p in PROVIDER_KEYS)
)


# --- the schema: free, offline, and the reason the endpoint is safe -----------

def test_card_accepts_a_valid_answer():
    card = QuestionCard.model_validate_json(
        '{"topic": "rag", "intent": "definition", "needs_code": false, '
        '"lecture": null, "summary": "Τι είναι το RAG"}'
    )
    assert card.topic == "rag"
    assert card.lecture is None


def test_card_rejects_an_invented_topic():
    # The whole point of the closed set: 'retrieval' is a reasonable word and a
    # wrong answer, and it must not reach the caller.
    with pytest.raises(ValidationError):
        QuestionCard.model_validate_json(
            '{"topic": "retrieval", "intent": "definition", "needs_code": false, '
            '"summary": "x"}'
        )


def test_card_rejects_a_lecture_outside_the_course():
    with pytest.raises(ValidationError):
        QuestionCard.model_validate_json(
            '{"topic": "rag", "intent": "definition", "needs_code": false, '
            '"lecture": 99, "summary": "x"}'
        )


def test_card_rejects_an_empty_summary():
    with pytest.raises(ValidationError):
        QuestionCard.model_validate_json(
            '{"topic": "rag", "intent": "definition", "needs_code": false, '
            '"summary": ""}'
        )


@pytest.mark.parametrize("raw", [
    '{"topic": "rag"}',
    '```json\n{"topic": "rag"}\n```',
    '```\n{"topic": "rag"}\n```',
    'Here is the card:\n{"topic": "rag"}\nHope that helps.',
])
def test_json_is_found_however_the_model_wraps_it(raw):
    assert json.loads(_extract_json(raw)) == {"topic": "rag"}


def test_a_reply_with_no_json_is_an_error_not_a_crash():
    with pytest.raises(ValueError):
        _extract_json("I am afraid I cannot help with that.")


def test_the_guarantee_level_is_chosen_from_the_model():
    # Three levels, and the one in use has to be reported: a score with a
    # schema and the same score without it are different measurements.
    _, local = guarantee_level("ollama_chat/gemma3:4b")
    _, cloud = guarantee_level("anthropic/claude-haiku-5-5")
    _, unknown = guarantee_level("")
    assert cloud == "schema"
    assert local in {"json_mode", "schema"}
    assert unknown == "prompt_only"


# --- the golden set: needs a model, costs money ------------------------------

@pytest.mark.llm
@pytest.mark.asyncio
@pytest.mark.skipif(not HAS_MODEL, reason="no API key and no local model configured")
@pytest.mark.parametrize("case", CASES, ids=[f"case{c['id']}" for c in CASES])
async def test_golden_set(case):
    result = await classify_question(case["question"])
    card = result["card"]
    for field, expected in case["expect"].items():
        assert getattr(card, field) == expected, (
            f"{field}: expected {expected!r}, got {getattr(card, field)!r} "
            f"— {case['why']}"
        )
