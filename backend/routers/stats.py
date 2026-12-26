"""Hypothesis testing routes: correlation, ANOVA/Kruskal-Wallis, sampling & 95% CIs."""
from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Query

from backend.models import SamplingRequest
from backend.services.audit_service import log_event
from backend.services.data_loader import load_cleaned_df
from backend.services.stats_engine import (
    compute_category_comparison,
    compute_correlation,
    compute_sampling_ci,
)

router = APIRouter(prefix="/api/stats", tags=["Hypothesis Testing"])


@router.get("/correlation")
def api_correlation(
    max_scatter: int = Query(default=500, ge=50, le=2000),
) -> Dict[str, Any]:
    try:
        df = load_cleaned_df()
        result = compute_correlation(df, max_scatter_points=max_scatter)
        log_event(
            action="stats_correlation_run",
            module="Hypothesis Testing",
            actor_role="Analyst",
            details={"n": result["n"], "pearson_r": result["pearson"]["r"]},
        )
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/anova")
def api_anova(
    max_categories: int = Query(default=12, ge=2, le=30),
) -> Dict[str, Any]:
    try:
        df = load_cleaned_df()
        result = compute_category_comparison(df, max_categories=max_categories)
        if result.get("available"):
            log_event(
                action="stats_anova_run",
                module="Hypothesis Testing",
                actor_role="Analyst",
                details={
                    "test_used": result["test_used"],
                    "statistic": result["statistic"],
                    "p_value": result["p_value_display"],
                },
            )
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/sampling")
def api_sampling_get(seed: int = Query(default=42)) -> Dict[str, Any]:
    try:
        df = load_cleaned_df()
        return compute_sampling_ci(df, sample_sizes=[500, 1000, 5000], seed=seed)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/sampling")
def api_sampling_post(payload: SamplingRequest) -> Dict[str, Any]:
    try:
        df = load_cleaned_df()
        sizes = [int(s) for s in payload.sample_sizes if int(s) >= 10][:6]
        if not sizes:
            sizes = [500, 1000, 5000]
        result = compute_sampling_ci(df, sample_sizes=sizes, seed=payload.seed)
        log_event(
            action="stats_sampling_run",
            module="Hypothesis Testing",
            actor_role="Analyst",
            details={"sample_sizes": sizes, "seed": payload.seed},
        )
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
