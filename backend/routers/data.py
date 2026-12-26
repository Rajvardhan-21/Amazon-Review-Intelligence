"""Data ingestion, schema mapping, cleaning, export, Big Data metrics, and review explorer routes."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from backend.config import (
    CLEANED_CSV_PATH,
    CLEANED_PARQUET_PATH,
    RAW_DIR,
    RAW_PARQUET_PATH,
    SPARK_SCREENSHOTS_DIR,
)
from backend.models import CleanRequest, DatasetDownloadRequest, SchemaMapUpdateRequest
from backend.services.audit_service import log_event
from backend.services.data_loader import (
    download_kaggle_dataset,
    get_dataset_info,
    ingest_uploaded_bytes,
    load_cleaned_df,
    load_metadata,
    update_schema_map,
)
from backend.services.spark_pipeline import get_pipeline_metrics, run_cleaning_pipeline

router = APIRouter(prefix="/api", tags=["Dataset & Big Data"])


@router.post("/dataset/download")
def api_download_dataset(payload: DatasetDownloadRequest) -> Dict[str, Any]:
    try:
        meta = download_kaggle_dataset(
            dataset_handle=payload.dataset_handle,
            max_rows=payload.max_rows or 100000,
            actor_role=payload.actor_role,
        )
        return {"status": "success", "dataset": meta}
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Download failed: {exc}") from exc


@router.post("/dataset/upload")
async def api_upload_dataset(
    file: UploadFile = File(...),
    actor_role: str = Query(default="Admin"),
    max_rows: int = Query(default=150000, ge=100, le=500000),
) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        meta = ingest_uploaded_bytes(
            filename=file.filename,
            content=content,
            actor_role=actor_role,
            max_rows=max_rows,
        )
        return {"status": "success", "dataset": meta}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to ingest file: {exc}") from exc


@router.get("/dataset/info")
def api_dataset_info() -> Dict[str, Any]:
    return get_dataset_info()


@router.get("/dataset/raw-preview")
def api_raw_dataset_preview(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=5, le=100),
    search: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    """Fast paginated preview of the original ingested dataset (all columns, privacy-masked)."""
    if not RAW_PARQUET_PATH.exists():
        raise HTTPException(
            status_code=400,
            detail="No original dataset is loaded yet. Upload a file or trigger KaggleHub download first.",
        )

    import json
    import pyarrow.parquet as pq

    meta = load_metadata() or {}
    pf = pq.ParquetFile(str(RAW_PARQUET_PATH))
    columns = list(pf.schema.names)
    q = (search or "").strip()

    if not q:
        # Zero-full-load fast row slicing via PyArrow row groups
        total = int(pf.metadata.num_rows)
        total_pages = max(1, (total + page_size - 1) // page_size)
        safe_page = min(page, total_pages)
        start = (safe_page - 1) * page_size
        end = min(start + page_size, total)

        chunks = []
        offset = 0
        for rg_idx in range(pf.num_row_groups):
            rg_rows = pf.metadata.row_group(rg_idx).num_rows
            rg_end = offset + rg_rows
            if rg_end <= start:
                offset = rg_end
                continue
            if offset >= end:
                break
            rg_table = pf.read_row_group(rg_idx)
            sl_start = max(0, start - offset)
            sl_end = min(rg_rows, end - offset)
            chunks.append(rg_table.slice(sl_start, sl_end - sl_start).to_pandas())
            offset = rg_end

        page_df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=columns)
    else:
        df = pd.read_parquet(RAW_PARQUET_PATH)
        mask = pd.Series(False, index=df.index)
        for col in df.columns:
            if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
                mask = mask | df[col].astype(str).str.contains(q, case=False, na=False, regex=False)
        filtered = df.loc[mask]
        total = int(len(filtered))
        total_pages = max(1, (total + page_size - 1) // page_size)
        safe_page = min(page, total_pages)
        start = (safe_page - 1) * page_size
        page_df = filtered.iloc[start : start + page_size]

    rows = json.loads(page_df.to_json(orient="records", date_format="iso"))
    return {
        "source_name": meta.get("source_name", "Original Dataset"),
        "source_type": meta.get("source_type", "upload"),
        "privacy": meta.get("privacy", {}),
        "columns": columns,
        "column_count": len(columns),
        "total": total,
        "page": safe_page,
        "page_size": page_size,
        "total_pages": total_pages,
        "rows": rows,
        "search": q,
    }


@router.get("/dataset/export-raw")
def api_export_raw_dataset(
    format: str = Query(default="parquet", pattern="^(csv|parquet)$"),
    actor_role: str = Query(default="Analyst"),
):
    if not RAW_PARQUET_PATH.exists():
        raise HTTPException(status_code=400, detail="No original dataset loaded yet.")
    if format == "parquet":
        target = RAW_PARQUET_PATH
        media_type = "application/octet-stream"
    else:
        target = RAW_DIR / "dataset_original_masked.csv"
        if not target.exists() or target.stat().st_mtime < RAW_PARQUET_PATH.stat().st_mtime:
            pd.read_parquet(RAW_PARQUET_PATH).to_csv(target, index=False)
        media_type = "text/csv; charset=utf-8"

    log_event(
        action=f"original_dataset_exported_{format}",
        module="Dataset Management",
        actor_role=actor_role,
        details={"format": format, "file": target.name},
    )
    return FileResponse(
        path=str(target),
        media_type=media_type,
        filename=f"amazon_reviews_original.{format}",
    )


@router.put("/dataset/schema-map")
def api_update_schema_map(
    payload: SchemaMapUpdateRequest,
    actor_role: str = Query(default="Admin"),
) -> Dict[str, Any]:
    try:
        meta = update_schema_map(payload.schema_map, actor_role=actor_role)
        return {"status": "success", "schema_map": meta["schema_map"]}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/dataset/clean")
def api_clean_dataset(payload: CleanRequest = CleanRequest()) -> Dict[str, Any]:
    try:
        metrics = run_cleaning_pipeline(
            use_pyspark=payload.use_pyspark,
            schema_map_override=payload.schema_map,
            top_n_words=payload.top_n_words,
            actor_role=payload.actor_role,
        )
        return {"status": "success", "metrics": metrics}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Cleaning pipeline failed: {exc}") from exc


@router.get("/dataset/export")
def api_export_dataset(
    format: str = Query(default="csv", pattern="^(csv|parquet)$"),
    actor_role: str = Query(default="Analyst"),
):
    target = CLEANED_PARQUET_PATH if format == "parquet" else CLEANED_CSV_PATH
    if not target.exists():
        raise HTTPException(
            status_code=400,
            detail="Cleaned dataset not available. Run POST /api/dataset/clean first.",
        )
    log_event(
        action=f"dataset_exported_{format}",
        module="Dataset Management",
        actor_role=actor_role,
        details={"format": format, "file": target.name},
    )
    media_type = (
        "application/octet-stream" if format == "parquet" else "text/csv; charset=utf-8"
    )
    return FileResponse(
        path=str(target),
        media_type=media_type,
        filename=f"amazon_reviews_cleaned.{format}",
    )


@router.get("/bigdata/metrics")
def api_bigdata_metrics() -> Dict[str, Any]:
    try:
        return get_pipeline_metrics()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/bigdata/spark-screenshot")
async def api_upload_spark_screenshot(
    file: UploadFile = File(...),
) -> Dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing image file.")
    ext = Path(file.filename).suffix.lower()
    if ext not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise HTTPException(status_code=400, detail="Only PNG, JPG, JPEG, or WEBP images are allowed.")
    # Remove previous screenshots
    for old in SPARK_SCREENSHOTS_DIR.glob("*"):
        if old.is_file():
            old.unlink()
    dest = SPARK_SCREENSHOTS_DIR / f"spark_ui{ext}"
    dest.write_bytes(await file.read())
    log_event(
        action="spark_screenshot_uploaded",
        module="Big Data Pipeline",
        actor_role="Admin",
        details={"filename": dest.name},
    )
    return {"status": "success", "url": f"/api/bigdata/spark-screenshot?t={dest.stat().st_mtime_ns}"}


@router.get("/bigdata/spark-screenshot")
def api_get_spark_screenshot():
    files = sorted(SPARK_SCREENSHOTS_DIR.glob("spark_ui.*"))
    if not files:
        raise HTTPException(status_code=404, detail="No Spark UI screenshot uploaded yet.")
    path = files[0]
    ext = path.suffix.lower().lstrip(".")
    media = "image/jpeg" if ext in {"jpg", "jpeg"} else f"image/{ext}"
    return FileResponse(path=str(path), media_type=media)


@router.get("/reviews")
def api_get_reviews(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=5, le=100),
    search: Optional[str] = Query(default=None),
    rating: Optional[int] = Query(default=None, ge=1, le=5),
    sentiment: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    aspect: Optional[str] = Query(default=None),
    date_from: Optional[str] = Query(default=None),
    date_to: Optional[str] = Query(default=None),
    sort_by: str = Query(default="review_id"),
    sort_dir: str = Query(default="asc", pattern="^(asc|desc)$"),
) -> Dict[str, Any]:
    try:
        df = load_cleaned_df()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    categories = sorted(df["category"].dropna().astype(str).unique().tolist())

    filtered = df
    if search:
        s = search.strip()
        if s:
            filtered = filtered[
                filtered["review_text"].astype(str).str.contains(s, case=False, na=False, regex=False)
                | filtered["product_id"].astype(str).str.contains(s, case=False, na=False, regex=False)
                | filtered["review_id"].astype(str).str.contains(s, case=False, na=False, regex=False)
            ]
    if rating is not None:
        filtered = filtered[filtered["rating"].round().astype(int) == rating]
    if sentiment and sentiment.lower() != "all":
        filtered = filtered[filtered["sentiment_label"].str.lower() == sentiment.lower()]
    if category and category.lower() != "all":
        filtered = filtered[filtered["category"] == category]
    if aspect and aspect.lower() != "all":
        filtered = filtered[
            filtered["aspects"].fillna("").str.contains(aspect.lower(), case=False, na=False, regex=False)
        ]
    if date_from and "timestamp" in filtered.columns:
        dt_from = pd.to_datetime(date_from, errors="coerce")
        if pd.notna(dt_from):
            filtered = filtered[pd.to_datetime(filtered["timestamp"], errors="coerce") >= dt_from]
    if date_to and "timestamp" in filtered.columns:
        dt_to = pd.to_datetime(date_to, errors="coerce")
        if pd.notna(dt_to):
            filtered = filtered[pd.to_datetime(filtered["timestamp"], errors="coerce") <= dt_to]

    allowed_sort = {
        "review_id", "rating", "sentiment_polarity", "word_count", "category", "timestamp"
    }
    if sort_by in allowed_sort and sort_by in filtered.columns:
        filtered = filtered.sort_values(
            by=sort_by, ascending=(sort_dir == "asc"), na_position="last"
        )

    total = int(len(filtered))
    total_pages = max(1, (total + page_size - 1) // page_size)
    safe_page = min(page, total_pages)
    start = (safe_page - 1) * page_size
    page_df = filtered.iloc[start : start + page_size].copy()

    if "timestamp" in page_df.columns:
        page_df["timestamp"] = pd.to_datetime(page_df["timestamp"], errors="coerce").dt.strftime(
            "%Y-%m-%d"
        ).fillna("")

    items: List[Dict[str, Any]] = []
    for row in page_df.to_dict(orient="records"):
        aspects_raw = str(row.get("aspects") or "")
        row["aspects_list"] = [a for a in aspects_raw.split(",") if a]
        items.append(row)

    return {
        "items": items,
        "total": total,
        "page": safe_page,
        "page_size": page_size,
        "total_pages": total_pages,
        "available_categories": categories,
    }
