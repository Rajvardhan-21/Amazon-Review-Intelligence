"""ReviewGPT technical knowledge base, grounded assistant chat, and Project Viva Mode routes."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from backend.services.audit_service import log_event
from backend.services.reviewgpt_engine import (
    answer_reviewgpt_query,
    build_viva_questions,
    get_full_knowledge_base,
)

router = APIRouter(prefix="/api/reviewgpt", tags=["ReviewGPT"])


class ReviewGptChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    mode: str = Field(default="explain", pattern="^(explain|viva|dataset)$")
    history: Optional[List[Dict[str, str]]] = None
    actor_role: str = Field(default="Analyst")


@router.get("/knowledge-base")
def api_reviewgpt_kb() -> Dict[str, Any]:
    return get_full_knowledge_base()


@router.post("/chat")
def api_reviewgpt_chat(payload: ReviewGptChatRequest) -> Dict[str, Any]:
    res = answer_reviewgpt_query(
        message=payload.message,
        mode=payload.mode,
        history=payload.history,
    )
    log_event(
        action="reviewgpt_query",
        module="ReviewGPT",
        actor_role=payload.actor_role,
        details={"mode": payload.mode, "query_preview": payload.message[:80]},
    )
    return res


@router.get("/viva")
def api_reviewgpt_viva(
    level: str = Query(
        default="all",
        pattern="^(all|beginner|intermediate|advanced|practical|architecture)$",
    ),
) -> Dict[str, Any]:
    return build_viva_questions(level=level)
