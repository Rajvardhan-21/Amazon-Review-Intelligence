"""Overview KPIs and live dashboard chart aggregations."""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

import pandas as pd
from fastapi import APIRouter, HTTPException

from backend.services.data_loader import load_cleaned_df, load_metadata
from backend.services.spark_pipeline import get_pipeline_metrics

router = APIRouter(prefix="/api", tags=["Overview"])


@router.get("/overview")
def api_overview() -> Dict[str, Any]:
    try:
        df = load_cleaned_df()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    meta = load_metadata() or {}
    total = int(len(df))
    if total == 0:
        raise HTTPException(status_code=400, detail="Cleaned dataset has zero rows.")

    avg_rating = float(df["rating"].mean())
    avg_polarity = float(df["sentiment_polarity"].mean())

    sent_counts = df["sentiment_label"].value_counts().to_dict()
    pos_c = int(sent_counts.get("Positive", 0))
    neg_c = int(sent_counts.get("Negative", 0))
    neu_c = int(sent_counts.get("Neutral", 0))

    sentiment_distribution = [
        {"name": "Positive", "value": pos_c, "pct": round(pos_c / total * 100.0, 2), "color": "#10B981"},
        {"name": "Neutral", "value": neu_c, "pct": round(neu_c / total * 100.0, 2), "color": "#F59E0B"},
        {"name": "Negative", "value": neg_c, "pct": round(neg_c / total * 100.0, 2), "color": "#EF4444"},
    ]

    rating_counts = df["rating"].round().astype(int).value_counts().to_dict()
    rating_distribution = [
        {
            "rating": f"{star}★",
            "stars": star,
            "count": int(rating_counts.get(star, 0)),
            "pct": round(int(rating_counts.get(star, 0)) / total * 100.0, 2),
        }
        for star in [1, 2, 3, 4, 5]
    ]

    # Reviews over time (monthly or daily depending on span)
    reviews_over_time: List[Dict[str, Any]] = []
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        valid = df.loc[ts.notna()].copy()
        if not valid.empty:
            valid["_ts"] = ts.loc[ts.notna()]
            span_days = (valid["_ts"].max() - valid["_ts"].min()).days
            freq = "M" if span_days > 120 else ("W" if span_days > 21 else "D")
            fmt = "%Y-%m" if freq == "M" else "%Y-%m-%d"
            valid["period"] = valid["_ts"].dt.to_period(freq).dt.start_time.dt.strftime(fmt)
            time_grp = (
                valid.groupby("period")
                .agg(
                    total=("rating", "count"),
                    positive=("sentiment_label", lambda s: int((s == "Positive").sum())),
                    negative=("sentiment_label", lambda s: int((s == "Negative").sum())),
                    neutral=("sentiment_label", lambda s: int((s == "Neutral").sum())),
                    avg_rating=("rating", "mean"),
                )
                .reset_index()
                .sort_values("period")
            )
            if len(time_grp) > 60:
                time_grp = time_grp.tail(60)
            time_grp["avg_rating"] = time_grp["avg_rating"].round(2)
            reviews_over_time = time_grp.to_dict(orient="records")

    # Top categories with pos vs neg breakdown
    cat_grp = (
        df.groupby("category")
        .agg(
            count=("rating", "count"),
            avg_rating=("rating", "mean"),
            positive=("sentiment_label", lambda s: int((s == "Positive").sum())),
            negative=("sentiment_label", lambda s: int((s == "Negative").sum())),
            neutral=("sentiment_label", lambda s: int((s == "Neutral").sum())),
        )
        .reset_index()
        .sort_values("count", ascending=False)
        .head(10)
    )
    cat_grp["avg_rating"] = cat_grp["avg_rating"].round(2)
    top_categories = cat_grp.to_dict(orient="records")

    # Top products
    prod_grp = (
        df.groupby(["product_id", "category"])
        .agg(
            count=("rating", "count"),
            avg_rating=("rating", "mean"),
            avg_polarity=("sentiment_polarity", "mean"),
        )
        .reset_index()
        .sort_values("count", ascending=False)
        .head(10)
    )
    prod_grp["avg_rating"] = prod_grp["avg_rating"].round(2)
    prod_grp["avg_polarity"] = prod_grp["avg_polarity"].round(3)
    top_products = prod_grp.to_dict(orient="records")

    # Top keywords from cached pipeline metrics
    top_keywords: List[Dict[str, Any]] = []
    try:
        pm = get_pipeline_metrics()
        top_keywords = pm.get("top_words", [])[:15]
    except Exception:
        top_keywords = []

    return {
        "source_name": meta.get("source_name", "Loaded Dataset"),
        "kpis": {
            "total_reviews": total,
            "meets_50k_badge": total >= 50000,
            "avg_rating": round(avg_rating, 2),
            "positive_pct": round(pos_c / total * 100.0, 2),
            "negative_pct": round(neg_c / total * 100.0, 2),
            "neutral_pct": round(neu_c / total * 100.0, 2),
            "avg_polarity": round(avg_polarity, 4),
            "unique_products": int(df["product_id"].nunique()),
            "unique_categories": int(df["category"].nunique()),
        },
        "sentiment_distribution": sentiment_distribution,
        "rating_distribution": rating_distribution,
        "reviews_over_time": reviews_over_time,
        "top_categories": top_categories,
        "top_products": top_products,
        "top_keywords": top_keywords,
    }
