"""Big Data Pipeline using PySpark DataFrames & MLlib with upgraded preprocessing & Pandas fallback."""
from __future__ import annotations

import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.config import (
    CLEANED_CSV_PATH,
    CLEANED_PARQUET_PATH,
    PIPELINE_METRICS_PATH,
    RAW_PARQUET_PATH,
    SPARK_APP_NAME,
    SPARK_DRIVER_MEMORY,
    USE_PYSPARK,
)
from backend.services.audit_service import log_event
from backend.services.data_loader import load_metadata, load_raw_df

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "while", "with", "at", "by", "for",
    "from", "of", "on", "in", "to", "into", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "this", "that", "these", "those", "it", "its",
    "i", "me", "my", "we", "our", "you", "your", "he", "him", "his", "she", "her",
    "they", "them", "their", "as", "so", "very", "just", "too", "also",
    "about", "up", "out", "over", "after", "before", "all", "any", "both", "each",
    "more", "most", "other", "some", "such", "than", "then", "only", "same", "when",
    "where", "which", "who", "what", "how", "why", "one", "get", "got", "im", "ive",
    "product", "item", "amazon", "really", "even", "br",
}

ASPECT_KEYWORDS: Dict[str, List[str]] = {
    "battery": ["battery", "charge", "charging", "charger", "power", "battery life", "drain", "mah", "recharge"],
    "quality": ["quality", "build", "material", "craftsmanship", "solid", "premium", "well-made", "well made", "flimsy", "taste", "fresh", "flavor"],
    "price": ["price", "cost", "value", "money", "expensive", "cheap", "worth", "budget", "overpriced", "affordable", "deal", "bargain"],
    "delivery": ["delivery", "shipping", "shipped", "arrived", "late", "fast", "delay", "prime", "courier", "on time", "early"],
    "packaging": ["packaging", "package", "box", "wrapped", "damaged", "sealed", "bubble", "container", "leaked", "crushed"],
    "durability": ["durability", "durable", "lasted", "broke", "broken", "sturdy", "fragile", "wear", "reliable", "defective", "dead"],
    "customer service": ["customer service", "support", "refund", "return", "replacement", "seller", "warranty", "responsive", "vendor"],
}

WORD_TOKEN_RE = re.compile(r"[a-zA-Z]{2,}")
HTML_TAG_RE = re.compile(r"<[^>]+>")
ELONGATED_RE = re.compile(r"([a-zA-Z])\1{2,}")
CONTRAST_SPLIT_RE = re.compile(r"\b(?:but|however|although|though|yet|except|unfortunately)\b", re.IGNORECASE)
WHITESPACE_RE = re.compile(r"\s+")

CONTRACTIONS: List[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bwon['’]t\b", re.I), "will not"),
    (re.compile(r"\bcan['’]t\b", re.I), "cannot"),
    (re.compile(r"\bdon['’]t\b", re.I), "do not"),
    (re.compile(r"\bdoesn['’]t\b", re.I), "does not"),
    (re.compile(r"\bdidn['’]t\b", re.I), "did not"),
    (re.compile(r"\bisn['’]t\b", re.I), "is not"),
    (re.compile(r"\baren['’]t\b", re.I), "are not"),
    (re.compile(r"\bwasn['’]t\b", re.I), "was not"),
    (re.compile(r"\bweren['’]t\b", re.I), "were not"),
    (re.compile(r"\bwouldn['’]t\b", re.I), "would not"),
    (re.compile(r"\bcouldn['’]t\b", re.I), "could not"),
    (re.compile(r"\bshouldn['’]t\b", re.I), "should not"),
    (re.compile(r"\bhaven['’]t\b", re.I), "have not"),
    (re.compile(r"\bhasn['’]t\b", re.I), "has not"),
    (re.compile(r"\bhadn['’]t\b", re.I), "had not"),
    (re.compile(r"\bn['’]t\b", re.I), " not"),
]

# Optional VADER sentiment analyzer
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer  # type: ignore

    _VADER = SentimentIntensityAnalyzer()
except Exception:
    _VADER = None


def preprocess_text(text: str) -> str:
    """Clean HTML, decode entities, expand negation contractions, and collapse elongated chars."""
    if not text:
        return ""
    s = html.unescape(str(text))
    if "<" in s:
        s = HTML_TAG_RE.sub(" ", s)
    if "'" in s or "’" in s:
        for pattern, repl in CONTRACTIONS:
            s = pattern.sub(repl, s)
    s = ELONGATED_RE.sub(r"\1\1", s)
    s = WHITESPACE_RE.sub(" ", s).strip()
    return s


def compute_vader_score(text: str, clause_weighted: bool = True) -> float:
    """Negation-aware, contrast-clause-weighted VADER compound polarity in [-1, 1]."""
    cleaned = preprocess_text(text)
    if not cleaned:
        return 0.0

    if _VADER is not None:
        base_score = float(_VADER.polarity_scores(cleaned)["compound"])
        if clause_weighted and CONTRAST_SPLIT_RE.search(cleaned):
            parts = [p.strip() for p in CONTRAST_SPLIT_RE.split(cleaned) if p.strip()]
            if len(parts) >= 2:
                tail_score = float(_VADER.polarity_scores(parts[-1])["compound"])
                # Give higher weight to the post-contrast clause ("great look, BUT broke")
                return float(max(-1.0, min(1.0, 0.35 * base_score + 0.65 * tail_score)))
        return base_score

    # Fallback deterministic lexicon
    pos = {"good", "great", "excellent", "amazing", "love", "loved", "best", "awesome", "perfect", "fast", "sturdy", "happy", "worth", "recommend"}
    neg = {"bad", "worst", "terrible", "awful", "hate", "hated", "broken", "poor", "cheap", "slow", "delay", "refund", "return", "disappointed", "useless", "defect"}
    tokens = WORD_TOKEN_RE.findall(cleaned.lower())
    if not tokens:
        return 0.0
    score = sum(1 for t in tokens if t in pos) - sum(1 for t in tokens if t in neg)
    return float(max(-1.0, min(1.0, score / max(len(tokens) ** 0.5, 1.0))))


def _fast_batch_vader(texts: List[str]) -> np.ndarray:
    """Fast contrast-clause-aware VADER scoring optimized for 150K+ reviews."""
    if _VADER is None:
        return np.array([compute_vader_score(t) for t in texts], dtype=np.float32)

    ps = _VADER.polarity_scores
    out = np.empty(len(texts), dtype=np.float32)
    split_fn = CONTRAST_SPLIT_RE.split
    search_fn = CONTRAST_SPLIT_RE.search
    for i, t in enumerate(texts):
        if not t:
            out[i] = 0.0
            continue
        base = ps(t)["compound"]
        if search_fn(t):
            parts = split_fn(t)
            tail = parts[-1].strip()
            if len(tail) >= 4:
                out[i] = 0.35 * base + 0.65 * ps(tail)["compound"]
                continue
        out[i] = base
    return np.clip(out, -1.0, 1.0)


def polarity_to_label(polarity: float) -> str:
    if polarity >= 0.08:
        return "Positive"
    if polarity <= -0.08:
        return "Negative"
    return "Neutral"


def extract_aspects_fast(text: str) -> str:
    low = (text or "").lower()
    found = [
        aspect
        for aspect, kws in ASPECT_KEYWORDS.items()
        if any(kw in low for kw in kws)
    ]
    return ",".join(found)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_spark_runtime() -> Dict[str, bool]:
    java_path = shutil.which("java")
    java_ok = False
    if java_path:
        try:
            proc = subprocess.run(
                [java_path, "-version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=5,
            )
            java_ok = proc.returncode == 0
        except Exception:
            java_ok = False

    pyspark_ok = False
    try:
        import pyspark  # type: ignore  # noqa: F401
        pyspark_ok = True
    except Exception:
        pyspark_ok = False

    return {"java_available": java_ok, "pyspark_available": pyspark_ok}


def _parse_timestamps(series: pd.Series) -> pd.Series:
    if series is None or series.empty:
        return pd.Series(pd.NaT, index=pd.RangeIndex(0))
    num = pd.to_numeric(series, errors="coerce")
    if num.notna().mean() > 0.7:
        median = num.dropna().median()
        unit = "ms" if median > 1e11 else "s"
        return pd.to_datetime(num, unit=unit, errors="coerce", utc=True).dt.tz_localize(None)
    return pd.to_datetime(series.astype(str), errors="coerce", format="mixed")


def _find_summary_col(df: pd.DataFrame, text_col: str) -> Optional[str]:
    for col in df.columns:
        low = str(col).strip().lower()
        if low in {"summary", "title", "headline", "review_title"} and col != text_col:
            return col
    return None


def _canonicalize_pandas(df: pd.DataFrame, schema_map: Dict[str, Optional[str]]) -> tuple[pd.DataFrame, Dict[str, int]]:
    out = pd.DataFrame(index=df.index)
    tcol = schema_map.get("review_text")
    rcol = schema_map.get("rating")
    ccol = schema_map.get("category")
    tscol = schema_map.get("timestamp")
    pcol = schema_map.get("product_id")
    ucol = schema_map.get("reviewer_id")

    if not tcol or tcol not in df.columns:
        raise ValueError("Schema map is missing a valid 'review_text' column.")
    if not rcol or rcol not in df.columns:
        raise ValueError("Schema map is missing a valid 'rating' column.")

    raw_text = df[tcol].astype("string").fillna("")
    summary_col = _find_summary_col(df, tcol)
    summaries_combined = 0
    if summary_col:
        sum_list = df[summary_col].astype("string").fillna("").str.strip().tolist()
        txt_list = raw_text.astype(str).tolist()
        merged_list: List[str] = []
        for s_val, t_val in zip(sum_list, txt_list):
            if s_val and t_val:
                prefix = s_val[:20].lower()
                if not t_val.lower().startswith(prefix):
                    merged_list.append(f"{s_val}. {t_val}")
                    summaries_combined += 1
                else:
                    merged_list.append(t_val)
            elif t_val:
                merged_list.append(t_val)
            else:
                merged_list.append(s_val)
        out["review_text"] = pd.Series(merged_list, index=df.index, dtype="string")
    else:
        out["review_text"] = raw_text

    # Mark originally empty texts as NA so null filter removes them
    out.loc[out["review_text"].str.strip().str.len() == 0, "review_text"] = pd.NA

    out["rating"] = pd.to_numeric(df[rcol], errors="coerce")
    out["category"] = (
        df[ccol].fillna("General").astype(str).str.strip().replace("", "General")
        if ccol and ccol in df.columns
        else "General"
    )
    out["timestamp"] = (
        _parse_timestamps(df[tscol])
        if tscol and tscol in df.columns
        else pd.NaT
    )
    out["product_id"] = (
        df[pcol].fillna("UNKNOWN_PROD").astype(str).str.strip().replace("", "UNKNOWN_PROD")
        if pcol and pcol in df.columns
        else [f"PROD_{i % 500:04d}" for i in range(len(df))]
    )
    out["reviewer_id"] = (
        df[ucol].fillna("anon_unknown").astype(str)
        if ucol and ucol in df.columns
        else "anon_unknown"
    )
    return out, {"summaries_combined": summaries_combined, "summary_column": 1 if summary_col else 0}


def _build_metrics(
    df_clean: pd.DataFrame,
    engine: str,
    rows_before: int,
    nulls_removed: int,
    duplicates_removed: int,
    invalid_ratings_removed: int,
    partitions: int,
    processing_time: float,
    top_words: List[Dict[str, Any]],
    pipeline_stages: List[Dict[str, Any]],
    preprocessing_stats: Optional[Dict[str, Any]] = None,
    spark_note: Optional[str] = None,
) -> Dict[str, Any]:
    rows_after = int(len(df_clean))

    cat_agg = (
        df_clean.groupby("category", as_index=False)
        .agg(
            review_count=("rating", "count"),
            avg_rating=("rating", "mean"),
            avg_polarity=("sentiment_polarity", "mean"),
            avg_word_count=("word_count", "mean"),
        )
        .sort_values("review_count", ascending=False)
        .head(20)
    )
    cat_agg["avg_rating"] = cat_agg["avg_rating"].round(3)
    cat_agg["avg_polarity"] = cat_agg["avg_polarity"].round(4)
    cat_agg["avg_word_count"] = cat_agg["avg_word_count"].round(1)

    prod_agg = (
        df_clean.groupby(["product_id", "category"], as_index=False)
        .agg(
            review_count=("rating", "count"),
            avg_rating=("rating", "mean"),
            avg_polarity=("sentiment_polarity", "mean"),
        )
        .sort_values("review_count", ascending=False)
        .head(20)
    )
    prod_agg["avg_rating"] = prod_agg["avg_rating"].round(3)
    prod_agg["avg_polarity"] = prod_agg["avg_polarity"].round(4)

    summary_cols = ["rating", "review_length", "word_count", "sentiment_polarity"]
    summary_stats: List[Dict[str, Any]] = []
    for col in summary_cols:
        if col not in df_clean.columns:
            continue
        s = pd.to_numeric(df_clean[col], errors="coerce").dropna()
        if s.empty:
            continue
        summary_stats.append(
            {
                "metric": col,
                "count": int(s.count()),
                "mean": round(float(s.mean()), 4),
                "std": round(float(s.std(ddof=1)) if len(s) > 1 else 0.0, 4),
                "min": round(float(s.min()), 4),
                "q25": round(float(s.quantile(0.25)), 4),
                "median": round(float(s.median()), 4),
                "q75": round(float(s.quantile(0.75)), 4),
                "max": round(float(s.max()), 4),
            }
        )

    cleaned_sha = _file_sha256(CLEANED_PARQUET_PATH) if CLEANED_PARQUET_PATH.exists() else ""

    return {
        "engine": engine,
        "engine_label": "PySpark DataFrame & MLlib" if engine == "pyspark" else "Pandas Fallback (PySpark code intact)",
        "spark_note": spark_note,
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "rows_before": rows_before,
        "rows_after": rows_after,
        "retention_rate_pct": round((rows_after / rows_before * 100.0) if rows_before else 0.0, 2),
        "nulls_removed": nulls_removed,
        "duplicates_removed": duplicates_removed,
        "invalid_ratings_removed": invalid_ratings_removed,
        "partitions": partitions,
        "processing_time_sec": round(processing_time, 3),
        "throughput_rows_per_sec": round(rows_before / max(processing_time, 0.001), 1),
        "preprocessing_stats": preprocessing_stats or {},
        "cleaned_parquet_sha256": cleaned_sha,
        "pipeline_stages": pipeline_stages,
        "summary_stats": summary_stats,
        "category_aggregations": cat_agg.to_dict(orient="records"),
        "product_aggregations": prod_agg.to_dict(orient="records"),
        "top_words": top_words,
        "cleaned_parquet_path": str(CLEANED_PARQUET_PATH),
    }


def _run_pyspark_pipeline(
    schema_map: Dict[str, Optional[str]],
    top_n_words: int = 30,
) -> Dict[str, Any]:
    """Full PySpark DataFrame & MLlib transformation pipeline."""
    from pyspark.ml.feature import RegexTokenizer, StopWordsRemover  # type: ignore
    from pyspark.sql import SparkSession  # type: ignore
    from pyspark.sql import functions as F  # type: ignore

    t0 = time.perf_counter()
    spark = (
        SparkSession.builder.appName(SPARK_APP_NAME)
        .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .master("local[*]")
        .getOrCreate()
    )

    try:
        raw_sdf = spark.read.parquet(str(RAW_PARQUET_PATH))
        rows_before = int(raw_sdf.count())
        partitions = int(raw_sdf.rdd.getNumPartitions())

        tcol = schema_map.get("review_text")
        rcol = schema_map.get("rating")
        ccol = schema_map.get("category")
        tscol = schema_map.get("timestamp")
        pcol = schema_map.get("product_id")
        ucol = schema_map.get("reviewer_id")

        if not tcol or not rcol:
            raise ValueError("Schema map must define 'review_text' and 'rating'.")

        sdf = raw_sdf.select(
            F.col(f"`{tcol}`").cast("string").alias("review_text"),
            F.col(f"`{rcol}`").cast("double").alias("rating"),
            (F.coalesce(F.col(f"`{ccol}`").cast("string"), F.lit("General")) if ccol else F.lit("General")).alias("category"),
            (F.col(f"`{tscol}`").cast("string") if tscol else F.lit(None).cast("string")).alias("raw_timestamp"),
            (F.coalesce(F.col(f"`{pcol}`").cast("string"), F.lit("UNKNOWN_PROD")) if pcol else F.lit("UNKNOWN_PROD")).alias("product_id"),
            (F.coalesce(F.col(f"`{ucol}`").cast("string"), F.lit("anon_unknown")) if ucol else F.lit("anon_unknown")).alias("reviewer_id"),
        )

        sdf_nonnull = sdf.filter(
            F.col("review_text").isNotNull()
            & (F.length(F.trim(F.col("review_text"))) > 0)
            & F.col("rating").isNotNull()
        )
        after_null = int(sdf_nonnull.count())
        nulls_removed = rows_before - after_null

        sdf_valid = sdf_nonnull.filter((F.col("rating") >= 1.0) & (F.col("rating") <= 5.0))
        after_rating = int(sdf_valid.count())
        invalid_ratings_removed = after_null - after_rating

        sdf_dedup = sdf_valid.dropDuplicates(["review_text", "rating", "product_id", "reviewer_id"])
        rows_after = int(sdf_dedup.count())
        duplicates_removed = after_rating - rows_after

        tokenizer = RegexTokenizer(inputCol="review_text", outputCol="raw_tokens", pattern="\\W+", minTokenLength=2)
        tokenized = tokenizer.transform(sdf_dedup)
        remover = StopWordsRemover(inputCol="raw_tokens", outputCol="filtered_tokens")
        cleaned_tokens_df = remover.transform(tokenized)

        featured = (
            cleaned_tokens_df
            .withColumn("review_length", F.length(F.col("review_text")))
            .withColumn("word_count", F.size(F.col("raw_tokens")))
            .withColumn("timestamp", F.to_timestamp(F.col("raw_timestamp")))
        )

        word_freq_rows = (
            featured.select(F.explode(F.col("filtered_tokens")).alias("word"))
            .filter(F.length(F.col("word")) >= 3)
            .groupBy("word")
            .count()
            .orderBy(F.desc("count"))
            .limit(top_n_words)
            .collect()
        )
        top_words = [{"word": r["word"], "count": int(r["count"])} for r in word_freq_rows]

        pdf = featured.select(
            "review_text", "rating", "category", "timestamp",
            "product_id", "reviewer_id", "review_length", "word_count"
        ).toPandas()

        cleaned_texts = [preprocess_text(t) for t in pdf["review_text"].astype(str).tolist()]
        pdf["review_text"] = cleaned_texts
        pdf["review_id"] = [f"REV_{i+1:06d}" for i in range(len(pdf))]
        pol_arr = _fast_batch_vader(cleaned_texts)
        pdf["sentiment_polarity"] = np.round(pol_arr, 4)
        pdf["sentiment_label"] = np.where(pol_arr >= 0.08, "Positive", np.where(pol_arr <= -0.08, "Negative", "Neutral"))
        pdf["aspects"] = [extract_aspects_fast(t) for t in cleaned_texts]

        pdf.to_parquet(CLEANED_PARQUET_PATH, index=False)
        pdf.to_csv(CLEANED_CSV_PATH, index=False)

        elapsed = time.perf_counter() - t0
        pipeline_stages = [
            {"stage": "Ingestion", "rows": rows_before, "dropped": 0, "description": "Loaded raw Parquet into Spark DataFrame"},
            {"stage": "Null Filtering", "rows": after_null, "dropped": nulls_removed, "description": "Removed null/empty review text and ratings"},
            {"stage": "Rating Validation", "rows": after_rating, "dropped": invalid_ratings_removed, "description": "Retained valid star ratings in [1, 5]"},
            {"stage": "Deduplication", "rows": rows_after, "dropped": duplicates_removed, "description": "Removed duplicate reviews across text/rating/product/reviewer"},
            {"stage": "MLlib Tokenization & Sentiment", "rows": rows_after, "dropped": 0, "description": "RegexTokenizer, StopWordsRemover, negation-aware VADER & ABSA"},
        ]
        return _build_metrics(
            df_clean=pdf,
            engine="pyspark",
            rows_before=rows_before,
            nulls_removed=nulls_removed,
            duplicates_removed=duplicates_removed,
            invalid_ratings_removed=invalid_ratings_removed,
            partitions=partitions,
            processing_time=elapsed,
            top_words=top_words,
            pipeline_stages=pipeline_stages,
        )
    finally:
        spark.stop()


def _run_pandas_fallback_pipeline(
    schema_map: Dict[str, Optional[str]],
    top_n_words: int = 30,
    spark_note: Optional[str] = None,
) -> Dict[str, Any]:
    """Upgraded high-speed Pandas fallback for 150K+ reviews with contrast-weighted VADER."""
    t0 = time.perf_counter()
    raw_df = load_raw_df()
    rows_before = int(len(raw_df))

    df, merge_stats = _canonicalize_pandas(raw_df, schema_map)
    df["review_text"] = df["review_text"].astype("string").str.strip()

    # Stage 1: Null & empty filtering
    mask_valid = df["review_text"].notna() & (df["review_text"].str.len() > 0) & df["rating"].notna()
    df_nn = df.loc[mask_valid].copy()
    after_null = int(len(df_nn))
    nulls_removed = rows_before - after_null

    # Stage 2: Invalid rating removal [1, 5]
    df_val = df_nn.loc[df_nn["rating"].between(1.0, 5.0)].copy()
    after_rating = int(len(df_val))
    invalid_ratings_removed = after_null - after_rating

    # Stage 3: Deduplication
    df_clean = df_val.drop_duplicates(
        subset=["review_text", "rating", "product_id", "reviewer_id"]
    ).copy()
    rows_after = int(len(df_clean))
    duplicates_removed = after_rating - rows_after

    # Stage 4: Text preprocessing (HTML stripping, contraction expansion, elongated normalization)
    raw_texts = df_clean["review_text"].astype(str).tolist()
    html_stripped = sum(1 for t in raw_texts if "<" in t)
    contractions_expanded = sum(1 for t in raw_texts if "'" in t or "’" in t)
    cleaned_texts = [preprocess_text(t) for t in raw_texts]

    # Tokenization, stopword removal, top word frequency (sample cap keeps 150K super fast)
    word_counter: Counter[str] = Counter()
    freq_texts = cleaned_texts if len(cleaned_texts) <= 150000 else cleaned_texts[:150000]
    find_words = WORD_TOKEN_RE.findall
    sw = STOPWORDS
    for txt in freq_texts:
        for tok in find_words(txt.lower()):
            if len(tok) >= 3 and tok not in sw:
                word_counter[tok] += 1
    top_words = [{"word": w, "count": int(c)} for w, c in word_counter.most_common(top_n_words)]

    # Stage 5: Feature engineering & upgraded contrast-aware VADER scoring
    pol_arr = _fast_batch_vader(cleaned_texts)
    labels_arr = np.where(pol_arr >= 0.08, "Positive", np.where(pol_arr <= -0.08, "Negative", "Neutral"))
    text_series = pd.Series(cleaned_texts, dtype="string")

    df_clean = df_clean.reset_index(drop=True)
    df_clean["review_text"] = text_series
    df_clean["rating"] = df_clean["rating"].astype(float)
    df_clean["review_length"] = text_series.str.len().fillna(0).astype(int)
    df_clean["word_count"] = text_series.str.split().str.len().fillna(0).astype(int)
    df_clean["sentiment_polarity"] = np.round(pol_arr, 4)
    df_clean["sentiment_label"] = labels_arr
    df_clean["aspects"] = [extract_aspects_fast(t) for t in cleaned_texts]
    df_clean["review_id"] = [f"REV_{i+1:06d}" for i in range(rows_after)]

    col_order = [
        "review_id", "review_text", "rating", "category", "timestamp",
        "product_id", "reviewer_id", "review_length", "word_count",
        "sentiment_polarity", "sentiment_label", "aspects",
    ]
    df_clean = df_clean[col_order]

    df_clean.to_parquet(CLEANED_PARQUET_PATH, index=False)
    df_clean.to_csv(CLEANED_CSV_PATH, index=False)

    partitions = max(1, min(os.cpu_count() or 8, max(1, rows_before // 10000)))
    elapsed = time.perf_counter() - t0
    preprocessing_stats = {
        "summaries_combined": merge_stats["summaries_combined"],
        "html_reviews_cleaned": html_stripped,
        "contractions_normalized": contractions_expanded,
        "sentiment_method": "Negation-aware, Contrast-clause-weighted VADER (±0.08 neutral band)",
    }
    pipeline_stages = [
        {"stage": "Ingestion + Summary Merge", "rows": rows_before, "dropped": 0, "description": "Loaded raw Parquet & merged review headline/summary with body"},
        {"stage": "Null Filtering", "rows": after_null, "dropped": nulls_removed, "description": "Removed null/empty review text and ratings"},
        {"stage": "Rating Validation", "rows": after_rating, "dropped": invalid_ratings_removed, "description": "Retained valid star ratings in [1, 5]"},
        {"stage": "Deduplication", "rows": rows_after, "dropped": duplicates_removed, "description": "Removed duplicate reviews across text/rating/product/reviewer"},
        {"stage": "NLP Preprocess & Sentiment", "rows": rows_after, "dropped": 0, "description": "HTML strip, contraction expand, contrast-weighted VADER & ABSA"},
    ]
    return _build_metrics(
        df_clean=df_clean,
        engine="pandas_fallback",
        rows_before=rows_before,
        nulls_removed=nulls_removed,
        duplicates_removed=duplicates_removed,
        invalid_ratings_removed=invalid_ratings_removed,
        partitions=partitions,
        processing_time=elapsed,
        top_words=top_words,
        pipeline_stages=pipeline_stages,
        preprocessing_stats=preprocessing_stats,
        spark_note=spark_note,
    )


def run_cleaning_pipeline(
    use_pyspark: Optional[bool] = None,
    schema_map_override: Optional[Dict[str, Optional[str]]] = None,
    top_n_words: int = 30,
    actor_role: str = "Admin",
) -> Dict[str, Any]:
    meta = load_metadata()
    if meta is None or not RAW_PARQUET_PATH.exists():
        raise FileNotFoundError("No dataset loaded yet. Download or upload a dataset first.")

    schema_map = schema_map_override or meta.get("schema_map", {})
    runtime = detect_spark_runtime()
    can_spark = runtime["java_available"] and runtime["pyspark_available"]

    if use_pyspark is None:
        want_spark = USE_PYSPARK == "true" or (USE_PYSPARK == "auto" and can_spark)
    else:
        want_spark = bool(use_pyspark)

    spark_note: Optional[str] = None
    if want_spark and can_spark:
        try:
            metrics = _run_pyspark_pipeline(schema_map=schema_map, top_n_words=top_n_words)
        except Exception as exc:
            spark_note = f"PySpark execution failed ({exc}); automatically switched to Pandas fallback."
            metrics = _run_pandas_fallback_pipeline(
                schema_map=schema_map, top_n_words=top_n_words, spark_note=spark_note
            )
    else:
        if not runtime["java_available"] and not runtime["pyspark_available"]:
            spark_note = "Java & PySpark not installed in current runtime; executed via high-speed Pandas fallback."
        elif not runtime["java_available"]:
            spark_note = "Java runtime (JDK) not detected; executed via high-speed Pandas fallback."
        elif not runtime["pyspark_available"]:
            spark_note = "PySpark package not installed; executed via high-speed Pandas fallback."
        else:
            spark_note = "Executed via Pandas fallback by request."
        metrics = _run_pandas_fallback_pipeline(
            schema_map=schema_map, top_n_words=top_n_words, spark_note=spark_note
        )

    PIPELINE_METRICS_PATH.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

    log_event(
        action="pipeline_cleaned",
        module="Big Data Pipeline",
        actor_role=actor_role,
        details={
            "engine": metrics["engine"],
            "rows_before": metrics["rows_before"],
            "rows_after": metrics["rows_after"],
            "processing_time_sec": metrics["processing_time_sec"],
            "partitions": metrics["partitions"],
        },
    )
    return metrics


def get_pipeline_metrics() -> Dict[str, Any]:
    if not PIPELINE_METRICS_PATH.exists():
        raise FileNotFoundError(
            "Pipeline metrics not generated yet. Run POST /api/dataset/clean first."
        )
    return json.loads(PIPELINE_METRICS_PATH.read_text(encoding="utf-8"))
