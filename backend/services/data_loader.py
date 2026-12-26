"""Dynamic dataset ingestion, schema auto-mapping, Parquet caching, and ISM privacy masking."""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.config import (
    CLEANED_PARQUET_PATH,
    DEFAULT_KAGGLE_DATASET,
    METADATA_PATH,
    RAW_DIR,
    RAW_PARQUET_PATH,
)
from backend.models import CANONICAL_FIELDS
from backend.services.audit_service import log_event

# Regex patterns for PII masking (Privacy by Design)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
)
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

SCHEMA_SYNONYMS: Dict[str, List[str]] = {
    "review_text": [
        "reviewtext",
        "review_text",
        "text",
        "body",
        "review_body",
        "comment",
        "comments",
        "content",
        "review",
        "message",
        "feedback",
        "summary",
        "title",
    ],
    "rating": [
        "overall",
        "rating",
        "ratings",
        "star_rating",
        "stars",
        "score",
        "star",
        "review_rating",
        "product_rating",
    ],
    "category": [
        "category",
        "categories",
        "product_category",
        "main_category",
        "department",
        "genre",
        "brand",
        "product_type",
        "group",
    ],
    "timestamp": [
        "unixreviewtime",
        "reviewtime",
        "review_date",
        "date",
        "timestamp",
        "time",
        "created_at",
        "posted_at",
        "review_time",
    ],
    "product_id": [
        "asin",
        "product_id",
        "productid",
        "item_id",
        "itemid",
        "sku",
        "parent_asin",
        "product",
        "product_name",
    ],
    "reviewer_id": [
        "reviewerid",
        "reviewer_id",
        "customer_id",
        "customerid",
        "user_id",
        "userid",
        "author_id",
        "author",
        "reviewername",
        "reviewer_name",
        "username",
    ],
}

SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".json", ".jsonl", ".ndjson", ".parquet"}


def _normalize_col(name: str) -> str:
    return re.sub(r"[^a-z0-9_]", "", name.strip().lower().replace(" ", "_").replace("-", "_"))


def infer_schema_map(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Dynamically map source dataset columns to canonical platform fields."""
    columns = list(df.columns)
    norm_map = {col: _normalize_col(str(col)) for col in columns}
    assigned: Dict[str, Optional[str]] = {field: None for field in CANONICAL_FIELDS}
    used_cols: set[str] = set()

    sample = df.head(500)

    # Pass 1: exact / priority synonym matching
    for field in CANONICAL_FIELDS:
        synonyms = SCHEMA_SYNONYMS[field]
        best_col: Optional[str] = None
        best_score = 0

        for col in columns:
            if col in used_cols:
                continue
            nc = norm_map[col]
            score = 0
            for idx, syn in enumerate(synonyms):
                syn_norm = _normalize_col(syn)
                if nc == syn_norm:
                    score = max(score, 100 - idx)
                elif syn_norm in nc:
                    score = max(score, 60 - idx)
            # Avoid accidentally picking review summary/title over full review text
            if field == "review_text" and nc in {"summary", "title", "headline"}:
                score = min(score, 40)
            if score > best_score:
                best_score = score
                best_col = col

        if best_col is not None and best_score >= 35:
            assigned[field] = best_col
            used_cols.add(best_col)

    # Pass 2: heuristic content inspection for unmapped core columns
    remaining = [c for c in columns if c not in used_cols]
    if assigned["rating"] is None:
        for col in remaining:
            s = pd.to_numeric(sample[col], errors="coerce").dropna()
            if len(s) > 10 and s.between(1, 5).mean() > 0.9:
                assigned["rating"] = col
                used_cols.add(col)
                break

    remaining = [c for c in columns if c not in used_cols]
    if assigned["review_text"] is None:
        best_len = 0.0
        best_col = None
        for col in remaining:
            if pd.api.types.is_string_dtype(sample[col]) or sample[col].dtype == object:
                avg_len = sample[col].dropna().astype(str).str.len().mean()
                if pd.notna(avg_len) and avg_len > best_len and avg_len >= 12:
                    best_len = float(avg_len)
                    best_col = col
        if best_col is not None:
            assigned["review_text"] = best_col
            used_cols.add(best_col)

    remaining = [c for c in columns if c not in used_cols]
    if assigned["timestamp"] is None:
        for col in remaining:
            series = sample[col].dropna()
            if series.empty:
                continue
            num = pd.to_numeric(series, errors="coerce").dropna()
            if len(num) > 10 and num.between(946684800, 2000000000).mean() > 0.8:
                assigned["timestamp"] = col
                used_cols.add(col)
                break
            parsed = pd.to_datetime(series.astype(str).head(50), errors="coerce", format="mixed")
            if parsed.notna().mean() > 0.7:
                assigned["timestamp"] = col
                used_cols.add(col)
                break

    return assigned


def hash_reviewer_id(value: Any) -> str:
    """SHA-256 pseudonymization for reviewer identifiers (Privacy by Design)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "anon_unknown"
    raw = str(value).strip()
    if not raw or raw.lower() in {"nan", "none", "null"}:
        return "anon_unknown"
    if raw.startswith("anon_") and len(raw) == 21:
        return raw
    digest = hashlib.sha256(f"ari-ism-salt-v1::{raw}".encode("utf-8")).hexdigest()[:16]
    return f"anon_{digest}"


def mask_pii_text(text_series: pd.Series) -> Tuple[pd.Series, Dict[str, int]]:
    """Mask emails, phone numbers, and SSN-like patterns in review text."""
    s = text_series.fillna("").astype(str)
    email_count = int(s.str.count(EMAIL_RE).sum())
    phone_count = int(s.str.count(PHONE_RE).sum())
    ssn_count = int(s.str.count(SSN_RE).sum())

    if email_count > 0:
        s = s.str.replace(EMAIL_RE, "[EMAIL_MASKED]", regex=True)
    if phone_count > 0:
        s = s.str.replace(PHONE_RE, "[PHONE_MASKED]", regex=True)
    if ssn_count > 0:
        s = s.str.replace(SSN_RE, "[ID_MASKED]", regex=True)

    return s, {
        "emails_masked": email_count,
        "phones_masked": phone_count,
        "ids_masked": ssn_count,
        "total_pii_masked": email_count + phone_count + ssn_count,
    }


def apply_privacy_controls(
    df: pd.DataFrame, schema_map: Dict[str, Optional[str]]
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Apply SHA-256 hashing on reviewer_id and PII masking on review_text."""
    out = df.copy()
    privacy_stats: Dict[str, Any] = {
        "reviewer_ids_hashed": 0,
        "reviewer_id_column": schema_map.get("reviewer_id"),
        "sha256_enabled": True,
        "emails_masked": 0,
        "phones_masked": 0,
        "ids_masked": 0,
        "total_pii_masked": 0,
        "processed_at": datetime.now(timezone.utc).isoformat(),
    }

    rev_col = schema_map.get("reviewer_id")
    if rev_col and rev_col in out.columns:
        out[rev_col] = out[rev_col].map(hash_reviewer_id)
        privacy_stats["reviewer_ids_hashed"] = int(out[rev_col].notna().sum())

    # Also pseudonymize any extra reviewer name columns if present
    for col in list(out.columns):
        nc = _normalize_col(str(col))
        if nc in {"reviewername", "reviewer_name", "username", "author", "email", "phone"} and col != rev_col:
            out[col] = out[col].map(hash_reviewer_id)
            privacy_stats["reviewer_ids_hashed"] += int(out[col].notna().sum())

    text_col = schema_map.get("review_text")
    if text_col and text_col in out.columns:
        masked_s, counts = mask_pii_text(out[text_col])
        out[text_col] = masked_s
        privacy_stats.update(counts)

    return out, privacy_stats


def _read_dataframe(file_path: Path, max_rows: Optional[int] = None) -> pd.DataFrame:
    ext = file_path.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(file_path, nrows=max_rows, low_memory=False)
    if ext == ".tsv":
        return pd.read_csv(file_path, sep="\t", nrows=max_rows, low_memory=False)
    if ext == ".parquet":
        df = pd.read_parquet(file_path)
        return df.head(max_rows) if max_rows else df
    if ext in {".jsonl", ".ndjson"}:
        return pd.read_json(file_path, lines=True, nrows=max_rows)
    if ext == ".json":
        try:
            df = pd.read_json(file_path, lines=True, nrows=max_rows)
            if len(df.columns) >= 1 and len(df) > 0:
                return df
        except ValueError:
            pass
        df = pd.read_json(file_path)
        return df.head(max_rows) if max_rows else df
    raise ValueError(f"Unsupported file format: {ext}")


def _sanitize_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    """Convert mixed/nested object columns cleanly so PyArrow Parquet write always succeeds."""
    clean = df.copy()
    for col in clean.columns:
        if clean[col].dtype == object:
            # Convert dicts/lists/non-string objects safely
            clean[col] = clean[col].map(
                lambda x: None
                if x is None or (isinstance(x, float) and np.isnan(x))
                else (json.dumps(x, default=str) if isinstance(x, (dict, list)) else str(x))
            )
    return clean


def _save_metadata(meta: Dict[str, Any]) -> None:
    METADATA_PATH.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def load_metadata() -> Optional[Dict[str, Any]]:
    if not METADATA_PATH.exists():
        return None
    try:
        return json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ingest_file(
    file_path: Path,
    source_name: str,
    source_type: str = "upload",
    max_rows: Optional[int] = 175000,
    actor_role: str = "Admin",
) -> Dict[str, Any]:
    """Read raw file, auto-map schema, apply privacy controls, and cache raw Parquet."""
    df = _read_dataframe(file_path, max_rows=max_rows)
    if df.empty:
        raise ValueError("Uploaded dataset is empty.")

    # Ensure unique string column names
    df.columns = [str(c).strip() for c in df.columns]
    schema_map = infer_schema_map(df)
    df, privacy_stats = apply_privacy_controls(df, schema_map)
    df = _sanitize_for_parquet(df)

    # Clear stale cleaned dataset when new raw dataset is ingested
    if CLEANED_PARQUET_PATH.exists():
        CLEANED_PARQUET_PATH.unlink()

    df.to_parquet(RAW_PARQUET_PATH, index=False)
    raw_sha256 = _file_sha256(RAW_PARQUET_PATH)

    missing_values = {col: int(cnt) for col, cnt in df.isna().sum().to_dict().items()}
    duplicate_count = int(df.duplicated().sum())
    sample_rows = json.loads(df.head(10).to_json(orient="records", date_format="iso"))

    meta: Dict[str, Any] = {
        "source_name": source_name,
        "source_type": source_type,
        "ingested_at": datetime.now(timezone.utc).isoformat(),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "columns": list(df.columns),
        "dtypes": {col: str(dt) for col, dt in df.dtypes.items()},
        "missing_values": missing_values,
        "duplicate_count": duplicate_count,
        "schema_map": schema_map,
        "privacy": privacy_stats,
        "integrity": {"raw_parquet_sha256": raw_sha256},
        "sample_rows": sample_rows,
        "raw_parquet_path": str(RAW_PARQUET_PATH),
    }
    _save_metadata(meta)

    log_event(
        action="dataset_ingested",
        module="Dataset Management",
        actor_role=actor_role,
        details={
            "source_name": source_name,
            "source_type": source_type,
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "pii_masked": privacy_stats["total_pii_masked"],
            "reviewer_ids_hashed": privacy_stats["reviewer_ids_hashed"],
        },
    )
    return meta


def ingest_uploaded_bytes(
    filename: str,
    content: bytes,
    actor_role: str = "Admin",
    max_rows: Optional[int] = 150000,
) -> Dict[str, Any]:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename).name)
    target = RAW_DIR / f"uploaded_{safe_name}"
    target.write_bytes(content)
    return ingest_file(
        target,
        source_name=safe_name,
        source_type="upload",
        max_rows=max_rows,
        actor_role=actor_role,
    )


def download_kaggle_dataset(
    dataset_handle: Optional[str] = None,
    max_rows: int = 100000,
    actor_role: str = "Admin",
) -> Dict[str, Any]:
    """Download dataset via kagglehub, auto-detect data files, and cache as raw Parquet."""
    handle = dataset_handle or DEFAULT_KAGGLE_DATASET
    try:
        import kagglehub  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "kagglehub is not installed. Run `pip install kagglehub` or upload a CSV/JSON/Parquet file directly."
        ) from exc

    try:
        downloaded_path = Path(kagglehub.dataset_download(handle))
    except Exception as exc:
        # Check existing local KaggleHub cache so transient network hiccups don't block re-sampling
        cache_base = Path.home() / ".cache" / "kagglehub" / "datasets" / handle.replace("/", os.sep) / "versions"
        if cache_base.exists():
            versions = sorted([v for v in cache_base.iterdir() if v.is_dir()], reverse=True)
            if versions:
                downloaded_path = versions[0]
            else:
                downloaded_path = None
        else:
            downloaded_path = None
        if downloaded_path is None:
            log_event(
                action="kaggle_download_failed",
                module="Dataset Management",
                actor_role=actor_role,
                status="error",
                details={"dataset_handle": handle, "error": str(exc)},
            )
            raise RuntimeError(
                f"Failed to download '{handle}' via kagglehub: {exc}. "
                "Verify Kaggle credentials/network access or upload the file manually."
            ) from exc

    candidates = [
        p
        for p in downloaded_path.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    if not candidates:
        raise RuntimeError(
            f"No supported data files ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) found in {downloaded_path}"
        )

    # Sort descending by file size so we pick the primary review dataset files
    candidates.sort(key=lambda p: p.stat().st_size, reverse=True)

    # If multiple category files exist, combine up to max_rows with inferred category label
    frames: List[pd.DataFrame] = []
    remaining = max_rows
    source_files: List[str] = []

    for fpath in candidates:
        if remaining <= 0:
            break
        try:
            chunk = _read_dataframe(fpath, max_rows=remaining)
            if chunk.empty:
                continue
            chunk.columns = [str(c).strip() for c in chunk.columns]
            # Derive category from filename if dataset has no category column
            temp_map = infer_schema_map(chunk)
            if temp_map.get("category") is None:
                inferred_cat = (
                    fpath.stem.replace("_", " ")
                    .replace("-", " ")
                    .replace("reviews", "")
                    .strip()
                    .title()
                    or "General"
                )
                chunk["category"] = inferred_cat
            frames.append(chunk)
            source_files.append(fpath.name)
            remaining -= len(chunk)
            # If the single largest file already provides >= 50k rows or there are different schemas, stop
            if len(frames) == 1 and len(chunk) >= min(50000, max_rows):
                break
        except Exception:
            continue

    if not frames:
        raise RuntimeError("Downloaded files could not be parsed as tabular data.")

    combined = pd.concat(frames, ignore_index=True)
    combined_path = RAW_DIR / "kaggle_ingested.parquet"
    _sanitize_for_parquet(combined).to_parquet(combined_path, index=False)

    meta = ingest_file(
        combined_path,
        source_name=f"{handle} ({', '.join(source_files[:3])})",
        source_type="kagglehub",
        max_rows=max_rows,
        actor_role=actor_role,
    )
    meta["detected_files"] = [str(p.relative_to(downloaded_path)) for p in candidates[:20]]
    _save_metadata(meta)
    return meta


def update_schema_map(
    new_map: Dict[str, Optional[str]], actor_role: str = "Admin"
) -> Dict[str, Any]:
    meta = load_metadata()
    if meta is None or not RAW_PARQUET_PATH.exists():
        raise FileNotFoundError("No dataset is loaded yet. Download or upload a dataset first.")

    cols = set(meta.get("columns", []))
    validated: Dict[str, Optional[str]] = {}
    for field in CANONICAL_FIELDS:
        col = new_map.get(field)
        if col is not None and col != "" and col not in cols:
            raise ValueError(f"Column '{col}' does not exist in dataset.")
        validated[field] = col if col else None

    meta["schema_map"] = validated
    _save_metadata(meta)

    log_event(
        action="schema_map_updated",
        module="Dataset Management",
        actor_role=actor_role,
        details={"schema_map": validated},
    )
    return meta


def load_raw_df() -> pd.DataFrame:
    if not RAW_PARQUET_PATH.exists():
        raise FileNotFoundError("No raw dataset loaded. Upload or download a dataset first.")
    return pd.read_parquet(RAW_PARQUET_PATH)


def load_cleaned_df() -> pd.DataFrame:
    if not CLEANED_PARQUET_PATH.exists():
        raise FileNotFoundError(
            "Dataset has not been cleaned yet. Run POST /api/dataset/clean first."
        )
    return pd.read_parquet(CLEANED_PARQUET_PATH)


def get_dataset_info() -> Dict[str, Any]:
    meta = load_metadata()
    if meta is None or not RAW_PARQUET_PATH.exists():
        return {
            "loaded": False,
            "cleaned": False,
            "message": "No dataset loaded yet. Download via KaggleHub or upload a CSV/JSON/JSONL/Parquet file.",
        }
    info = dict(meta)
    info["loaded"] = True
    info["cleaned"] = CLEANED_PARQUET_PATH.exists()
    if CLEANED_PARQUET_PATH.exists():
        try:
            cdf = pd.read_parquet(CLEANED_PARQUET_PATH, columns=["rating"])
            info["cleaned_row_count"] = int(len(cdf))
        except Exception:
            info["cleaned_row_count"] = None
    return info
