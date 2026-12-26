"""Hypothesis testing engine using scipy.stats and statsmodels on cleaned data."""
from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportion_confint


def _interpret_corr(r: float) -> str:
    ar = abs(r)
    if ar >= 0.7:
        strength = "strong"
    elif ar >= 0.4:
        strength = "moderate"
    elif ar >= 0.2:
        strength = "weak"
    else:
        strength = "very weak / negligible"
    direction = "positive" if r >= 0 else "negative"
    return f"{strength} {direction}"


def compute_correlation(df: pd.DataFrame, max_scatter_points: int = 500) -> Dict[str, Any]:
    """Pearson & Spearman correlation between star rating (1-5) and VADER polarity [-1, 1]."""
    sub = df[["rating", "sentiment_polarity", "sentiment_label"]].dropna()
    n = int(len(sub))
    if n < 5:
        raise ValueError("Need at least 5 cleaned reviews to compute correlation.")

    ratings = sub["rating"].astype(float).to_numpy()
    polarity = sub["sentiment_polarity"].astype(float).to_numpy()

    pearson_r, pearson_p = stats.pearsonr(ratings, polarity)
    spearman_r, spearman_p = stats.spearmanr(ratings, polarity)

    # Fisher z-transform 95% CI for Pearson r
    ci_low, ci_high = None, None
    if abs(pearson_r) < 0.9999 and n > 3:
        z = np.arctanh(pearson_r)
        se = 1.0 / math.sqrt(n - 3)
        ci_low = round(float(np.tanh(z - 1.96 * se)), 4)
        ci_high = round(float(np.tanh(z + 1.96 * se)), 4)

    # Rating-level summary for clean visualization
    by_rating = (
        sub.assign(rating_int=sub["rating"].round().astype(int))
        .groupby("rating_int", as_index=False)
        .agg(
            count=("sentiment_polarity", "count"),
            mean_polarity=("sentiment_polarity", "mean"),
            std_polarity=("sentiment_polarity", "std"),
            median_polarity=("sentiment_polarity", "median"),
        )
        .sort_values("rating_int")
    )
    by_rating["std_polarity"] = by_rating["std_polarity"].fillna(0.0).round(4)
    by_rating["mean_polarity"] = by_rating["mean_polarity"].round(4)
    by_rating["median_polarity"] = by_rating["median_polarity"].round(4)

    # Downsample scatter points for smooth frontend rendering
    sample_df = sub.sample(n=min(n, max_scatter_points), random_state=42)
    rng = np.random.default_rng(42)
    scatter = [
        {
            "rating": float(r),
            "rating_jitter": round(float(r + rng.uniform(-0.18, 0.18)), 3),
            "polarity": round(float(p), 4),
            "sentiment": str(lbl),
        }
        for r, p, lbl in zip(
            sample_df["rating"], sample_df["sentiment_polarity"], sample_df["sentiment_label"]
        )
    ]

    p_sig = bool(pearson_p < 0.05)
    s_sig = bool(spearman_p < 0.05)
    strength = _interpret_corr(float(pearson_r))

    return {
        "n": n,
        "hypotheses": {
            "H0": "There is no statistically significant monotonic or linear relationship between star ratings and VADER sentiment polarity (r = 0).",
            "H1": "There is a statistically significant relationship between star ratings and VADER sentiment polarity (r ≠ 0).",
        },
        "alpha": 0.05,
        "pearson": {
            "r": round(float(pearson_r), 4),
            "r_squared": round(float(pearson_r ** 2), 4),
            "p_value": float(pearson_p),
            "p_value_display": "< 0.0001" if pearson_p < 0.0001 else f"{pearson_p:.4f}",
            "ci_95": [ci_low, ci_high],
            "significant": p_sig,
            "strength": strength,
        },
        "spearman": {
            "rho": round(float(spearman_r), 4),
            "p_value": float(spearman_p),
            "p_value_display": "< 0.0001" if spearman_p < 0.0001 else f"{spearman_p:.4f}",
            "significant": s_sig,
            "strength": _interpret_corr(float(spearman_r)),
        },
        "interpretation": (
            f"A {strength} relationship was detected between star ratings and VADER sentiment polarity "
            f"(Pearson r = {pearson_r:.4f}, p {'< 0.0001' if pearson_p < 0.0001 else f'= {pearson_p:.4f}'}; "
            f"Spearman ρ = {spearman_r:.4f}). "
            + ("We reject H0 at α = 0.05." if p_sig else "We fail to reject H0 at α = 0.05.")
        ),
        "rating_summary": by_rating.to_dict(orient="records"),
        "scatter_sample": scatter,
    }


def compute_category_comparison(df: pd.DataFrame, max_categories: int = 12) -> Dict[str, Any]:
    """One-Way ANOVA with automatic assumption checks and Kruskal-Wallis fallback."""
    sub = df[["category", "rating"]].dropna()
    counts = sub["category"].value_counts()
    valid_cats = counts[counts >= 5].head(max_categories).index.tolist()

    if len(valid_cats) < 2:
        return {
            "available": False,
            "message": (
                "At least 2 product categories with ≥ 5 reviews each are required for ANOVA / Kruskal-Wallis. "
                f"Currently found {len(valid_cats)} qualifying category."
            ),
            "available_categories": counts.to_dict(),
        }

    groups = [
        sub.loc[sub["category"] == cat, "rating"].astype(float).to_numpy()
        for cat in valid_cats
    ]
    total_n = int(sum(len(g) for g in groups))
    k = len(groups)

    # Assumption 1: Normality (Shapiro-Wilk on capped sample per group)
    normality_details: List[Dict[str, Any]] = []
    normal_all = True
    for cat, arr in zip(valid_cats, groups):
        sample_arr = arr if len(arr) <= 500 else np.random.default_rng(42).choice(arr, size=500, replace=False)
        if np.std(sample_arr) == 0:
            stat_w, p_w, passed = 1.0, 0.0, False
        else:
            stat_w, p_w = stats.shapiro(sample_arr)
            passed = bool(p_w >= 0.05)
        if not passed:
            normal_all = False
        normality_details.append(
            {
                "category": str(cat),
                "n_tested": int(len(sample_arr)),
                "shapiro_w": round(float(stat_w), 4),
                "p_value": float(p_w),
                "passed": passed,
            }
        )

    # Assumption 2: Homogeneity of variances (Levene's test)
    levene_stat, levene_p = stats.levene(*groups)
    homogeneity_passed = bool(levene_p >= 0.05)

    # Always compute both tests for full transparency
    f_stat, anova_p = stats.f_oneway(*groups)
    kw_stat, kw_p = stats.kruskal(*groups)

    # Effect sizes
    grand_mean = float(np.concatenate(groups).mean())
    ss_between = sum(len(g) * ((float(g.mean()) - grand_mean) ** 2) for g in groups)
    ss_total = float(sum(((g - grand_mean) ** 2).sum() for g in groups))
    eta_squared = float(ss_between / ss_total) if ss_total > 0 else 0.0
    epsilon_squared = (
        float((kw_stat - k + 1) / (total_n - k)) if total_n > k else 0.0
    )

    assumptions_met = normal_all and homogeneity_passed
    if assumptions_met:
        test_used = "One-Way ANOVA"
        statistic = float(f_stat)
        p_val = float(anova_p)
        effect_name = "Eta-Squared (η²)"
        effect_value = eta_squared
        fallback_reason = None
    else:
        test_used = "Kruskal-Wallis H-Test (Non-parametric Fallback)"
        statistic = float(kw_stat)
        p_val = float(kw_p)
        effect_name = "Epsilon-Squared (ε²)"
        effect_value = max(0.0, epsilon_squared)
        reasons = []
        if not normal_all:
            reasons.append("Shapiro-Wilk normality violated (ordinal 1–5 ratings)")
        if not homogeneity_passed:
            reasons.append("Levene's equal-variance assumption violated")
        fallback_reason = "; ".join(reasons)

    significant = bool(p_val < 0.05)

    # Group summary table with 95% CIs
    group_stats: List[Dict[str, Any]] = []
    for cat, arr in zip(valid_cats, groups):
        n_g = len(arr)
        mean_g = float(arr.mean())
        std_g = float(arr.std(ddof=1)) if n_g > 1 else 0.0
        sem_g = std_g / math.sqrt(n_g) if n_g > 0 else 0.0
        if n_g > 1 and sem_g > 0:
            ci_l, ci_h = stats.t.interval(0.95, df=n_g - 1, loc=mean_g, scale=sem_g)
        else:
            ci_l, ci_h = mean_g, mean_g
        group_stats.append(
            {
                "category": str(cat),
                "count": int(n_g),
                "mean": round(mean_g, 4),
                "std": round(std_g, 4),
                "median": round(float(np.median(arr)), 4),
                "ci_low": round(float(ci_l), 4),
                "ci_high": round(float(ci_h), 4),
            }
        )
    group_stats.sort(key=lambda x: x["mean"], reverse=True)

    p_disp = "< 0.0001" if p_val < 0.0001 else f"{p_val:.4f}"
    interpretation = (
        f"Because {'parametric assumptions held' if assumptions_met else fallback_reason}, "
        f"we used **{test_used}**. "
        f"Result: statistic = {statistic:.4f}, p {p_disp} across {k} categories (N = {total_n:,}). "
        + (
            "We reject H0: at least one category has a significantly different rating distribution."
            if significant
            else "We fail to reject H0: no statistically significant difference in ratings across categories."
        )
    )

    return {
        "available": True,
        "hypotheses": {
            "H0": "Mean/median customer star ratings are equal across all product categories.",
            "H1": "At least one product category has a significantly different rating distribution.",
        },
        "alpha": 0.05,
        "test_used": test_used,
        "fallback_triggered": not assumptions_met,
        "fallback_reason": fallback_reason,
        "statistic": round(statistic, 4),
        "p_value": p_val,
        "p_value_display": p_disp,
        "significant": significant,
        "effect_size_name": effect_name,
        "effect_size_value": round(effect_value, 4),
        "total_n": total_n,
        "num_categories": k,
        "assumption_checks": {
            "normality_passed": normal_all,
            "homogeneity_passed": homogeneity_passed,
            "levene_stat": round(float(levene_stat), 4),
            "levene_p_value": float(levene_p),
            "shapiro_by_category": normality_details,
        },
        "alternate_results": {
            "anova_f": round(float(f_stat), 4),
            "anova_p": float(anova_p),
            "kruskal_h": round(float(kw_stat), 4),
            "kruskal_p": float(kw_p),
        },
        "group_stats": group_stats,
        "interpretation": interpretation,
    }


def _mean_ci_95(arr: np.ndarray) -> Dict[str, float]:
    n = len(arr)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    sem = std / math.sqrt(n) if n > 0 else 0.0
    if n > 1 and sem > 0:
        low, high = stats.t.interval(0.95, df=n - 1, loc=mean, scale=sem)
    else:
        low, high = mean, mean
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "margin_error": round(float((high - low) / 2.0), 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
    }


def _prop_ci_95(count: int, n: int) -> Dict[str, float]:
    if n == 0:
        return {"pct": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    low, high = proportion_confint(count, n, alpha=0.05, method="wilson")
    return {
        "pct": round(count / n * 100.0, 2),
        "ci_low": round(float(low * 100.0), 2),
        "ci_high": round(float(high * 100.0), 2),
    }


def compute_sampling_ci(
    df: pd.DataFrame,
    sample_sizes: List[int] | None = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare random samples (500, 1000, 5000) with 95% CIs against full population values."""
    sizes = sample_sizes or [500, 1000, 5000]
    sub = df[["rating", "sentiment_polarity", "sentiment_label"]].dropna()
    pop_n = int(len(sub))
    if pop_n < 10:
        raise ValueError("Need at least 10 cleaned reviews for sampling & CI analysis.")

    pop_rating_mean = float(sub["rating"].mean())
    pop_rating_std = float(sub["rating"].std(ddof=1))
    pop_pol_mean = float(sub["sentiment_polarity"].mean())
    pop_pos_pct = float((sub["sentiment_label"] == "Positive").mean() * 100.0)
    pop_neg_pct = float((sub["sentiment_label"] == "Negative").mean() * 100.0)
    pop_neu_pct = float((sub["sentiment_label"] == "Neutral").mean() * 100.0)

    results: List[Dict[str, Any]] = []
    for idx, req_n in enumerate(sizes):
        actual_n = min(max(int(req_n), 10), pop_n)
        samp = sub.sample(n=actual_n, random_state=seed + idx)
        r_ci = _mean_ci_95(samp["rating"].to_numpy(dtype=float))
        p_ci = _mean_ci_95(samp["sentiment_polarity"].to_numpy(dtype=float))
        pos_ci = _prop_ci_95(int((samp["sentiment_label"] == "Positive").sum()), actual_n)
        neg_ci = _prop_ci_95(int((samp["sentiment_label"] == "Negative").sum()), actual_n)
        neu_ci = _prop_ci_95(int((samp["sentiment_label"] == "Neutral").sum()), actual_n)

        results.append(
            {
                "requested_n": int(req_n),
                "actual_n": actual_n,
                "clamped_to_population": actual_n < int(req_n),
                "rating": {
                    **r_ci,
                    "abs_error": round(abs(r_ci["mean"] - pop_rating_mean), 4),
                    "captures_population": bool(r_ci["ci_low"] <= pop_rating_mean <= r_ci["ci_high"]),
                },
                "polarity": {
                    **p_ci,
                    "abs_error": round(abs(p_ci["mean"] - pop_pol_mean), 4),
                    "captures_population": bool(p_ci["ci_low"] <= pop_pol_mean <= p_ci["ci_high"]),
                },
                "positive_pct": {
                    **pos_ci,
                    "captures_population": bool(pos_ci["ci_low"] <= pop_pos_pct <= pos_ci["ci_high"]),
                },
                "negative_pct": {
                    **neg_ci,
                    "captures_population": bool(neg_ci["ci_low"] <= pop_neg_pct <= neg_ci["ci_high"]),
                },
                "neutral_pct": {
                    **neu_ci,
                    "captures_population": bool(neu_ci["ci_low"] <= pop_neu_pct <= neu_ci["ci_high"]),
                },
            }
        )

    return {
        "confidence_level": 0.95,
        "seed": seed,
        "population": {
            "n": pop_n,
            "rating_mean": round(pop_rating_mean, 4),
            "rating_std": round(pop_rating_std, 4),
            "polarity_mean": round(pop_pol_mean, 4),
            "positive_pct": round(pop_pos_pct, 2),
            "negative_pct": round(pop_neg_pct, 2),
            "neutral_pct": round(pop_neu_pct, 2),
        },
        "samples": results,
        "interpretation": (
            f"As sample size grows across {len(results)} experiments, 95% confidence interval widths shrink "
            f"by approximately 1/√n (Central Limit Theorem) and converge tightly toward the population mean "
            f"rating of {pop_rating_mean:.3f} (N = {pop_n:,})."
        ),
    }
