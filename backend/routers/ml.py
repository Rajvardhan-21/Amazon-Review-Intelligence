"""Sentiment, ABSA, leak-free 4-model ML comparison, and Error Analysis routes."""
from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query

from backend.models import AnalyzeTextRequest, TrainModelsRequest
from backend.services.absa_engine import compute_dataset_absa
from backend.services.data_loader import load_cleaned_df
from backend.services.ml_pipeline import (
    analyze_live_review,
    compare_review_predictions,
    get_cached_ml_results,
    get_ml_run_status,
    get_saved_models_info,
    train_and_compare_models,
)

router = APIRouter(prefix="/api", tags=["Sentiment, ABSA & ML"])


@router.post("/sentiment/analyze")
def api_analyze_sentiment(payload: AnalyzeTextRequest) -> Dict[str, Any]:
    df = None
    try:
        df = load_cleaned_df()
    except FileNotFoundError:
        pass
    return analyze_live_review(payload.text, df_fallback=df)


@router.get("/sentiment/absa")
def api_absa_breakdown(
    max_rows: int = Query(default=25000, ge=500, le=100000),
) -> Dict[str, Any]:
    try:
        df = load_cleaned_df()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return compute_dataset_absa(df, max_rows=max_rows)


@router.post("/ml/train")
def api_ml_train(payload: TrainModelsRequest = TrainModelsRequest()) -> Dict[str, Any]:
    try:
        df = load_cleaned_df()
        return train_and_compare_models(
            df=df,
            test_size=payload.test_size,
            max_samples=payload.max_samples,
            include_lstm=payload.include_lstm,
            include_distilbert=payload.include_distilbert,
            distilbert_max_samples=payload.distilbert_max_samples,
            distilbert_train_samples=payload.distilbert_train_samples,
            lstm_epochs=payload.lstm_epochs,
            bert_epochs=payload.bert_epochs,
            actor_role=payload.actor_role,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ML training failed: {exc}") from exc


@router.get("/ml/saved-models")
def api_ml_saved_models() -> Dict[str, Any]:
    return get_saved_models_info()


@router.post("/ml/compare-predict")
def api_ml_compare_predict(payload: AnalyzeTextRequest) -> Dict[str, Any]:
    df = None
    try:
        df = load_cleaned_df()
    except FileNotFoundError:
        pass
    return compare_review_predictions(payload.text, df_fallback=df)


@router.get("/ml/status")
def api_ml_status() -> Dict[str, Any]:
    return get_ml_run_status()


@router.get("/ml/results")
def api_ml_results() -> Dict[str, Any]:
    cached = get_cached_ml_results()
    if cached is not None:
        return cached
    raise HTTPException(
        status_code=400,
        detail="No ML benchmark results yet. Trigger POST /api/ml/train on a cleaned dataset.",
    )


@router.get("/ml/errors")
def api_ml_errors(
    category: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    cached = get_cached_ml_results()
    if cached is None:
        raise HTTPException(
            status_code=400,
            detail="No ML error analysis yet. Run POST /api/ml/train first.",
        )
    ea = cached.get("error_analysis", {})
    samples = ea.get("samples", [])
    if category and category != "all":
        samples = [s for s in samples if s.get("error_category") == category]
    return {
        "source_model": ea.get("source_model"),
        "total_errors": ea.get("total_errors", 0),
        "total_test": ea.get("total_test", 0),
        "category_counts": ea.get("category_counts", {}),
        "samples": samples,
    }
