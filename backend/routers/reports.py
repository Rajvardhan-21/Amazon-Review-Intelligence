"""Executive PDF report export route (ReportLab)."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from backend.routers.overview import api_overview
from backend.services.absa_engine import compute_dataset_absa
from backend.services.audit_service import log_event
from backend.services.data_loader import load_cleaned_df
from backend.services.ism_governance import compute_ism_overview
from backend.services.ml_pipeline import get_cached_ml_results
from backend.services.pdf_report import generate_pdf_report
from backend.services.spark_pipeline import get_pipeline_metrics
from backend.services.stats_engine import (
    compute_category_comparison,
    compute_correlation,
    compute_sampling_ci,
)

router = APIRouter(prefix="/api/reports", tags=["Reports"])


@router.get("/pdf")
def api_export_pdf_report(actor_role: str = Query(default="Analyst")):
    try:
        df = load_cleaned_df()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=400,
            detail="No cleaned dataset available. Load and clean a dataset before exporting the PDF report.",
        ) from exc

    overview = api_overview()
    try:
        pipeline = get_pipeline_metrics()
    except Exception:
        pipeline = None

    try:
        corr = compute_correlation(df, max_scatter_points=200)
    except Exception:
        corr = None

    try:
        anova = compute_category_comparison(df)
    except Exception:
        anova = None

    try:
        sampling = compute_sampling_ci(df, sample_sizes=[500, 1000, 5000])
    except Exception:
        sampling = None

    try:
        absa = compute_dataset_absa(df, max_rows=15000)
    except Exception:
        absa = None

    ml_results = get_cached_ml_results()

    try:
        ism = compute_ism_overview(df)
    except Exception:
        ism = None

    pdf_bytes = generate_pdf_report(
        overview=overview,
        pipeline=pipeline,
        corr=corr,
        anova=anova,
        sampling=sampling,
        absa=absa,
        ml_results=ml_results,
        ism=ism,
    )

    log_event(
        action="pdf_report_exported",
        module="Reports",
        actor_role=actor_role,
        details={"bytes": len(pdf_bytes)},
    )

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": 'attachment; filename="amazon_review_intelligence_report.pdf"'
        },
    )
