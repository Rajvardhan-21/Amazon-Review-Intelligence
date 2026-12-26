"""Executive PDF summary generator powered by ReportLab."""
from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any, Dict, List
from xml.sax.saxutils import escape as xml_escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


_GLYPH_MAP = {
    "ρ": "rho",
    "α": "alpha",
    "η²": "eta²",
    "η": "eta",
    "ε²": "epsilon²",
    "ε": "epsilon",
    "≥": ">=",
    "≤": "<=",
    "≠": "!=",
    "√": "sqrt",
    "→": "->",
}


def _pdf_text(val: Any) -> str:
    """Normalize symbols unsupported by ReportLab's built-in Helvetica font."""
    text = str(val if val is not None else "")
    for src, dst in _GLYPH_MAP.items():
        text = text.replace(src, dst)
    # Replace any remaining characters outside cp1252 (WinAnsi) safely
    return text.encode("cp1252", errors="replace").decode("cp1252")


def _pdf_para_text(val: Any) -> str:
    """Sanitize and XML-escape dynamic text for ReportLab Paragraph markup."""
    return xml_escape(_pdf_text(val))


def _styled_table(data: List[List[Any]], col_widths=None) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8FAFC")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def generate_pdf_report(
    overview: Dict[str, Any],
    pipeline: Dict[str, Any] | None,
    corr: Dict[str, Any] | None,
    anova: Dict[str, Any] | None,
    sampling: Dict[str, Any] | None,
    absa: Dict[str, Any] | None,
    ml_results: Dict[str, Any] | None,
    ism: Dict[str, Any] | None,
) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.5 * inch,
        bottomMargin=0.5 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Title"],
        fontSize=20,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "SubCustom",
        parent=styles["Normal"],
        fontSize=9.5,
        textColor=colors.HexColor("#475569"),
        spaceAfter=14,
    )
    h2_style = ParagraphStyle(
        "H2Custom",
        parent=styles["Heading2"],
        fontSize=12.5,
        textColor=colors.HexColor("#1D4ED8"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyCustom",
        parent=styles["Normal"],
        fontSize=9,
        leading=12.5,
        textColor=colors.HexColor("#1E293B"),
    )

    story: List[Any] = []
    story.append(Paragraph("Amazon Review Intelligence — Executive Analytics Report", title_style))
    story.append(
        Paragraph(
            f"Group 10 Mini Project • Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} • "
            "Big Data | Hypothesis Testing | AI/ML & ABSA | ISM Governance",
            subtitle_style,
        )
    )

    # 1. Overview KPIs
    kpis = overview.get("kpis", {})
    story.append(Paragraph("1. Executive Overview KPIs", h2_style))
    story.append(
        _styled_table(
            [
                ["Metric", "Value", "Metric", "Value"],
                ["Total Cleaned Reviews", f"{kpis.get('total_reviews', 0):,}", "Average Star Rating", f"{kpis.get('avg_rating', 0):.2f} / 5.0"],
                ["Positive Sentiment %", f"{kpis.get('positive_pct', 0):.1f}%", "Negative Sentiment %", f"{kpis.get('negative_pct', 0):.1f}%"],
                ["Neutral Sentiment %", f"{kpis.get('neutral_pct', 0):.1f}%", "Overall Sentiment Polarity", f"{kpis.get('avg_polarity', 0):+.4f}"],
            ],
            col_widths=[1.9 * inch, 1.4 * inch, 2.0 * inch, 1.4 * inch],
        )
    )

    # 2. Big Data Pipeline
    if pipeline:
        story.append(Paragraph("2. Big Data Pipeline Summary", h2_style))
        story.append(
            _styled_table(
                [
                    ["Engine", "Rows Before", "Rows After", "Retention %", "Partitions", "Time (s)"],
                    [
                        pipeline.get("engine_label", pipeline.get("engine", "N/A")),
                        f"{pipeline.get('rows_before', 0):,}",
                        f"{pipeline.get('rows_after', 0):,}",
                        f"{pipeline.get('retention_rate_pct', 0):.2f}%",
                        str(pipeline.get("partitions", 0)),
                        str(pipeline.get("processing_time_sec", 0)),
                    ],
                ],
                col_widths=[2.65 * inch, 1.0 * inch, 1.0 * inch, 0.95 * inch, 0.85 * inch, 0.85 * inch],
            )
        )

    # 3. Hypothesis Testing
    if corr or anova or sampling:
        story.append(Paragraph("3. Statistical Hypothesis Testing", h2_style))
        if corr:
            p = corr["pearson"]
            s = corr["spearman"]
            p_disp = _pdf_para_text(p["p_value_display"])
            s_disp = _pdf_para_text(s["p_value_display"])
            story.append(
                Paragraph(
                    f"<b>Rating vs. Sentiment Correlation:</b> Pearson r = {p['r']} (p {p_disp}), "
                    f"Spearman rho = {s['rho']} (p {s_disp}). {_pdf_para_text(corr.get('interpretation', ''))}",
                    body_style,
                )
            )
            story.append(Spacer(1, 5))
        if anova and anova.get("available"):
            story.append(
                Paragraph(
                    f"<b>Category Comparison ({_pdf_para_text(anova['test_used'])}):</b> statistic = {anova['statistic']}, "
                    f"p {_pdf_para_text(anova['p_value_display'])}, {_pdf_para_text(anova['effect_size_name'])} = {anova['effect_size_value']}. "
                    f"{_pdf_para_text(anova.get('interpretation', '').replace('**', ''))}",
                    body_style,
                )
            )
            story.append(Spacer(1, 5))
        if sampling and sampling.get("samples"):
            rows = [["Sample Size (n)", "Rating Mean (95% CI)", "Positive % (95% CI)", "Abs Error vs Pop"]]
            for sp in sampling["samples"]:
                r = sp["rating"]
                pp = sp["positive_pct"]
                rows.append(
                    [
                        f"{sp['actual_n']:,}",
                        f"{r['mean']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]",
                        f"{pp['pct']:.1f}% [{pp['ci_low']:.1f}%, {pp['ci_high']:.1f}%]",
                        f"{r['abs_error']:.4f}",
                    ]
                )
            story.append(_styled_table(rows, col_widths=[1.2 * inch, 2.1 * inch, 2.0 * inch, 1.4 * inch]))

    # 4. ABSA Breakdown
    if absa and absa.get("aspects"):
        story.append(Paragraph("4. Aspect-Based Sentiment Analysis (ABSA)", h2_style))
        rows = [["Aspect", "Mentions", "Positive %", "Neutral %", "Negative %", "Avg Polarity"]]
        for a in absa["aspects"]:
            rows.append(
                [
                    a["aspect_title"],
                    f"{a['mentions']:,}",
                    f"{a['positive_pct']:.1f}%",
                    f"{a['neutral_pct']:.1f}%",
                    f"{a['negative_pct']:.1f}%",
                    f"{a['avg_polarity']:+.3f}",
                ]
            )
        story.append(_styled_table(rows, col_widths=[1.5 * inch, 0.9 * inch, 1.0 * inch, 1.0 * inch, 1.0 * inch, 1.3 * inch]))

    # 5. ML Model Comparison
    if ml_results and ml_results.get("models"):
        story.append(Paragraph("5. Leak-Free ML Model Comparison", h2_style))
        rows = [["Model", "Status", "Accuracy", "Precision", "Recall", "Macro F1"]]
        for m in ml_results["models"]:
            if str(m.get("status", "")).lower() in {"trained", "completed", "successfully executed"}:
                rows.append(
                    [
                        m["name"],
                        "Completed",
                        f"{m['accuracy']:.4f}",
                        f"{m['precision_macro']:.4f}",
                        f"{m['recall_macro']:.4f}",
                        f"{m['macro_f1']:.4f}",
                    ]
                )
            else:
                rows.append([m["name"], m.get("status", "skipped").title(), "—", "—", "—", "—"])
        story.append(_styled_table(rows, col_widths=[2.1 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch, 1.0 * inch]))

    # 6. ISM Governance & Risk
    if ism:
        story.append(Paragraph("6. ISM Governance, Privacy & Risk Matrix", h2_style))
        s = ism.get("summary", {})
        priv = ism.get("privacy", {})
        story.append(
            Paragraph(
                f"Flagged Anomalies: <b>{s.get('flagged_anomalies', 0):,}</b> ({s.get('anomaly_rate_pct', 0)}%) • "
                f"Duplicates: {s.get('duplicate_text_count', 0):,} • Burst Reviews: {s.get('burst_timestamp_count', 0):,} • "
                f"SHA-256 Coverage: <b>{priv.get('anonymized_coverage_pct', 0)}%</b> • PII Masked: {priv.get('total_pii_masked', 0):,}",
                body_style,
            )
        )
        story.append(Spacer(1, 5))
        rows = [["ID", "Threat", "L×I Score", "Level", "Evidence", "Owner"]]
        for rm in ism.get("risk_matrix", []):
            rows.append(
                [
                    _pdf_text(rm["id"]),
                    _pdf_text(rm["threat"]),
                    f"{rm['likelihood']}×{rm['impact']} = {rm['risk_score']}",
                    _pdf_text(rm["level"]),
                    f"{rm['evidence_count']:,} ({rm['evidence_pct']}%)",
                    _pdf_text(rm["owner"]),
                ]
            )
        story.append(_styled_table(rows, col_widths=[0.55 * inch, 2.05 * inch, 0.9 * inch, 0.75 * inch, 1.35 * inch, 1.7 * inch]))

    story.append(Spacer(1, 14))
    story.append(
        Paragraph(
            "<b>Group 10 Team:</b> Rajvardhan Lalitkumar Yadav (Big Data Lead) • "
            "Aryan Pradeep Singh (Hypothesis Testing Lead) • "
            "Vaibhav Saroj Sharma (AI/ML Lead) • "
            "Darshan Rajmal Jain (ISM & Documentation Lead)",
            subtitle_style,
        )
    )

    doc.build(story)
    return buf.getvalue()
