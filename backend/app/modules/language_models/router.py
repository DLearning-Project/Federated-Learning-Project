from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from . import service, tutor
from .schemas import GlossaryTerm, LoraCalcInput, LoraCalcResponse, SimulatorRoundInput, SimulatorRoundResponse

router = APIRouter(prefix="/language-models", tags=["language-models"])


@router.post("/calculate", response_model=LoraCalcResponse)
def calculate(body: LoraCalcInput) -> LoraCalcResponse:
    return service.calculate(body)


@router.post("/simulator/round", response_model=SimulatorRoundResponse)
def simulator_round(body: SimulatorRoundInput) -> SimulatorRoundResponse:
    return service.simulator_round(body)


@router.get("/glossary", response_model=list[GlossaryTerm])
def glossary() -> list[GlossaryTerm]:
    return service.glossary()


@router.get("/paper")
def paper() -> dict[str, Any]:
    """Paper metadata and reported results (Tables 2-4), labeled paper-reported."""
    return service.paper()


@router.post("/tutor", response_model=tutor.TutorReply)
def ask_tutor(body: tutor.TutorRequest, request: Request) -> tutor.TutorReply | JSONResponse:
    """Ask the LoRA tutor (OpenAI Responses API). Scope and limits are enforced in tutor.py."""
    client_id = request.client.host if request.client else "unknown"
    try:
        return tutor.ask(body, client_id)
    except tutor.TutorError as e:
        return JSONResponse(status_code=e.status, content={"detail": e.detail, "code": e.code})
