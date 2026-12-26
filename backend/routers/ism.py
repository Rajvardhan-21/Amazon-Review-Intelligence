"""ISM Governance, Risk Matrix, Privacy Compliance, Moderation & Audit Log routes."""
from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query

from backend.models import ModerationActionRequest
from backend.services.audit_service import get_audit_logs, set_moderation_status
from backend.services.ism_governance import RBAC_ROLES, compute_ism_overview

router = APIRouter(prefix="/api/ism", tags=["ISM Governance"])


@router.get("/overview")
def api_ism_overview() -> Dict[str, Any]:
    try:
        return compute_ism_overview()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/moderate")
def api_ism_moderate(payload: ModerationActionRequest) -> Dict[str, Any]:
    result = set_moderation_status(
        review_id=payload.review_id,
        status=payload.status,
        actor_role=payload.actor_role,
        reason=payload.reason,
    )
    return {"status": "success", "moderation": result}


@router.get("/audit-log")
def api_ism_audit_log(
    limit: int = Query(default=100, ge=1, le=500),
    role: Optional[str] = Query(default=None),
    module: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    logs = get_audit_logs(limit=limit, role=role, module=module)
    return {"items": logs, "total": len(logs), "rbac_roles": RBAC_ROLES}
