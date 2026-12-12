"""Endpoint that routes a question into a validated card."""
from fastapi import APIRouter, status

from schemas.classify import ClassifyRequest, ClassifyResponse
from services.classify import classify_question

router = APIRouter(
    tags=["classify"],
    responses={502: {"description": "Provider error, or an answer outside the schema"}},
)


@router.post(
    "/classify",
    summary="Route a question",
    description="Sends one question to a model and returns a validated card: "
                "topic, intent, whether code is needed, the lecture it names "
                "and a one-line summary. Values come from closed sets, so an "
                "answer outside them is rejected rather than passed on.",
    response_model=ClassifyResponse,
    status_code=status.HTTP_200_OK,
    response_description="The card with the call's metrics",
)
async def classify(payload: ClassifyRequest) -> ClassifyResponse:
    result = await classify_question(payload.question, payload.model, payload.prompt)
    return ClassifyResponse(**result)
