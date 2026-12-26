"""Aspect-Based Sentiment Analysis (ABSA) engine and trigger-word highlighter."""
from __future__ import annotations

import re
from typing import Any, Dict, List

import pandas as pd

from backend.services.spark_pipeline import (
    ASPECT_KEYWORDS,
    compute_vader_score,
    polarity_to_label,
)

SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[.!?;])\s+|\n+|\s+[,;]?\s*\b(?:but|however|although|though|yet|while|except|whereas)\b\s+",
    re.IGNORECASE,
)
TOKEN_RE = re.compile(r"[A-Za-z']+")

# Try VADER lexicon for accurate trigger-word attribution
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer  # type: ignore

    _ANALYZER = SentimentIntensityAnalyzer()
    _LEXICON = _ANALYZER.lexicon
except Exception:
    _ANALYZER = None
    _LEXICON = {
        "great": 3.1, "good": 1.9, "excellent": 3.2, "amazing": 2.8, "love": 3.2,
        "loved": 2.9, "best": 3.2, "awesome": 3.1, "perfect": 2.7, "fast": 1.5,
        "sturdy": 1.8, "happy": 2.7, "worth": 1.4, "recommend": 1.5, "durable": 1.6,
        "solid": 1.2, "reliable": 1.8, "smooth": 1.3, "bad": -2.5, "worst": -3.1,
        "terrible": -2.1, "awful": -2.0, "hate": -2.7, "broken": -2.1, "poor": -2.1,
        "cheap": -0.8, "slow": -1.2, "delay": -1.3, "refund": -0.7, "disappointed": -2.1,
        "useless": -1.8, "defect": -2.0, "defective": -2.1, "damaged": -1.9, "flimsy": -1.6,
        "overpriced": -1.4, "late": -0.9, "broke": -1.8,
    }


def extract_trigger_words(text: str) -> Dict[str, List[Dict[str, Any]]]:
    """Identify positive and negative trigger words driving sentiment."""
    seen_pos: Dict[str, float] = {}
    seen_neg: Dict[str, float] = {}

    for match in TOKEN_RE.finditer(text or ""):
        word = match.group(0).lower()
        if word in _LEXICON:
            val = float(_LEXICON[word])
            if val >= 0.6 and word not in seen_pos:
                seen_pos[word] = round(val, 2)
            elif val <= -0.6 and word not in seen_neg:
                seen_neg[word] = round(val, 2)

    positive = [
        {"word": w, "score": s}
        for w, s in sorted(seen_pos.items(), key=lambda x: x[1], reverse=True)
    ]
    negative = [
        {"word": w, "score": s}
        for w, s in sorted(seen_neg.items(), key=lambda x: x[1])
    ]
    return {"positive": positive[:15], "negative": negative[:15]}


def analyze_text_aspects(text: str) -> List[Dict[str, Any]]:
    """Compute aspect-level polarity from the sentence(s) mentioning each aspect."""
    if not text:
        return []
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if not sentences:
        sentences = [text]

    results: List[Dict[str, Any]] = []
    for aspect, keywords in ASPECT_KEYWORDS.items():
        matched_sents = [
            sent for sent in sentences if any(kw in sent.lower() for kw in keywords)
        ]
        if not matched_sents:
            continue
        scores = [compute_vader_score(sent) for sent in matched_sents]
        avg_score = sum(scores) / len(scores)
        results.append(
            {
                "aspect": aspect,
                "polarity": round(avg_score, 4),
                "sentiment": polarity_to_label(avg_score),
                "evidence": matched_sents[0][:240],
            }
        )
    return results


def compute_dataset_absa(df: pd.DataFrame, max_rows: int = 25000) -> Dict[str, Any]:
    """Aggregate sentiment counts and average polarity across all 7 core product aspects."""
    if df.empty:
        return {"total_analyzed": 0, "aspects": []}

    work = df if len(df) <= max_rows else df.sample(n=max_rows, random_state=42)
    texts = work["review_text"].fillna("").astype(str).tolist()
    polarities = work["sentiment_polarity"].fillna(0.0).astype(float).tolist()
    labels = work["sentiment_label"].fillna("Neutral").astype(str).tolist()
    ratings = work["rating"].fillna(0.0).astype(float).tolist()

    stats_by_aspect: Dict[str, Dict[str, Any]] = {
        asp: {
            "aspect": asp,
            "keywords": kws[:5],
            "mentions": 0,
            "positive": 0,
            "neutral": 0,
            "negative": 0,
            "polarity_sum": 0.0,
            "rating_sum": 0.0,
            "sample_positive": None,
            "sample_negative": None,
        }
        for asp, kws in ASPECT_KEYWORDS.items()
    }

    # Sentence-level fast matching only when keyword hits the review
    for txt, pol, lbl, rat in zip(texts, polarities, labels, ratings):
        low = txt.lower()
        sentences = None
        for asp, kws in ASPECT_KEYWORDS.items():
            if not any(kw in low for kw in kws):
                continue
            entry = stats_by_aspect[asp]
            if sentences is None:
                sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(txt) if s.strip()] or [txt]
            matched = [s for s in sentences if any(kw in s.lower() for kw in kws)]
            asp_pol = compute_vader_score(matched[0]) if matched else pol
            asp_lbl = polarity_to_label(asp_pol)

            entry["mentions"] += 1
            entry["polarity_sum"] += asp_pol
            entry["rating_sum"] += rat
            if asp_lbl == "Positive":
                entry["positive"] += 1
                if entry["sample_positive"] is None and matched:
                    entry["sample_positive"] = matched[0][:180]
            elif asp_lbl == "Negative":
                entry["negative"] += 1
                if entry["sample_negative"] is None and matched:
                    entry["sample_negative"] = matched[0][:180]
            else:
                entry["neutral"] += 1

    output: List[Dict[str, Any]] = []
    for asp, e in stats_by_aspect.items():
        m = e["mentions"]
        output.append(
            {
                "aspect": asp,
                "aspect_title": asp.title(),
                "keywords": e["keywords"],
                "mentions": m,
                "positive": e["positive"],
                "neutral": e["neutral"],
                "negative": e["negative"],
                "positive_pct": round(e["positive"] / m * 100.0, 1) if m else 0.0,
                "neutral_pct": round(e["neutral"] / m * 100.0, 1) if m else 0.0,
                "negative_pct": round(e["negative"] / m * 100.0, 1) if m else 0.0,
                "avg_polarity": round(e["polarity_sum"] / m, 4) if m else 0.0,
                "avg_rating": round(e["rating_sum"] / m, 2) if m else 0.0,
                "sample_positive": e["sample_positive"],
                "sample_negative": e["sample_negative"],
            }
        )

    output.sort(key=lambda x: x["mentions"], reverse=True)
    return {
        "total_analyzed": int(len(work)),
        "total_dataset_rows": int(len(df)),
        "aspects": output,
    }
