"""
modules/report_generator.py

Generates a downloadable PDF summary report of a prediction session:
merged skill profile, Top-5 role predictions with confidence, scores
(AI Skill Score, ATS Score, Career Readiness Score), the top role's
matched/missing skills, category-wise skill gap, and the learning roadmap.

Built with reportlab (pure-Python, no system dependency like wkhtmltopdf),
returns an in-memory BytesIO buffer so it can be wired straight into
st.download_button without touching disk.
"""

import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, ListFlowable, ListItem
)

import config


def _build_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="CCTitle", fontSize=20, leading=24, textColor=colors.HexColor("#34517d"),
        spaceAfter=6, fontName="Helvetica-Bold",
    ))
    styles.add(ParagraphStyle(
        name="CCSubtitle", fontSize=11, leading=14, textColor=colors.HexColor("#5a6472"),
        spaceAfter=14,
    ))
    styles.add(ParagraphStyle(
        name="CCSection", fontSize=14, leading=18, textColor=colors.HexColor("#34517d"),
        spaceBefore=16, spaceAfter=8, fontName="Helvetica-Bold",
    ))
    styles.add(ParagraphStyle(
        name="CCBody", fontSize=10, leading=14, textColor=colors.HexColor("#222222"),
    ))
    styles.add(ParagraphStyle(
        name="CCSmall", fontSize=8.5, leading=11, textColor=colors.HexColor("#5a6472"),
    ))
    return styles


def generate_pdf_report(merged_skills, predictions, scores, top_role_explanation,
                         gap_analysis, roadmap, resume_match=None):
    """
    Build the full PDF report and return it as a BytesIO buffer.

    Parameters
    ----------
    merged_skills : list[str]
    predictions : list of {"role", "confidence"} (Top-N, highest first)
    scores : dict with keys ai_skill_score, ats_score, career_readiness_score, readiness_label
    top_role_explanation : dict, output of modules.explainability.explain_recommendation(...)
    gap_analysis : dict, output of modules.skill_gap.analyze_skill_gap(...)
    roadmap : dict, output of modules.roadmap.generate_learning_roadmap(...)
    resume_match : dict or None, output of modules.scoring.resume_vs_industry_match(...)

    Returns
    -------
    io.BytesIO positioned at 0, ready for st.download_button(data=buffer.getvalue()).
    """
    styles = _build_styles()
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm,
    )
    story = []

    # ---- Header ----
    story.append(Paragraph(f"{config.APP_TITLE}", styles["CCTitle"]))
    story.append(Paragraph(
        f"{config.APP_SUBTITLE} &mdash; Career Recommendation Report", styles["CCSubtitle"]
    ))
    story.append(Paragraph(
        f"Generated on {datetime.now().strftime('%d %B %Y, %H:%M')}", styles["CCSmall"]
    ))
    story.append(Spacer(1, 10))

    # ---- Skill Profile ----
    story.append(Paragraph("Your Skill Profile", styles["CCSection"]))
    skill_text = ", ".join(merged_skills) if merged_skills else "No skills entered."
    story.append(Paragraph(skill_text, styles["CCBody"]))
    story.append(Paragraph(f"Total skills considered: {len(merged_skills)}", styles["CCSmall"]))

    # ---- Top-5 Predictions ----
    story.append(Paragraph("Top Career Recommendations", styles["CCSection"]))
    table_data = [["Rank", "Career Role", "Confidence"]]
    for i, p in enumerate(predictions, start=1):
        table_data.append([str(i), p["role"], f"{p['confidence']:.1f}%"])
    pred_table = Table(table_data, colWidths=[2 * cm, 10 * cm, 3.5 * cm])
    pred_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4C72B0")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f4f8")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e6e9ef")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(pred_table)
    story.append(Spacer(1, 10))

    # ---- Scores ----
    story.append(Paragraph("Scores", styles["CCSection"]))
    score_rows = [
        ["Metric", "Value"],
        ["AI Skill Score", f"{scores.get('ai_skill_score', 0):.1f} / 100"],
        ["ATS (Resume Keyword) Score", f"{scores.get('ats_score', 0):.1f} / 100"],
        ["Career Readiness Score", f"{scores.get('career_readiness_score', 0):.1f} / 100 "
                                    f"({scores.get('readiness_label', '')})"],
    ]
    if resume_match is not None:
        score_rows.append([
            f"Resume vs Industry Match ({predictions[0]['role']})",
            f"{resume_match.get('match_percent', 0):.1f}%",
        ])
    score_table = Table(score_rows, colWidths=[9 * cm, 6.5 * cm])
    score_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4C72B0")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f4f8")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e6e9ef")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(score_table)

    # ---- Explainable AI for the top role ----
    story.append(Paragraph(f"Why {predictions[0]['role']}? (Explainable AI)", styles["CCSection"]))
    story.append(Paragraph(top_role_explanation.get("narrative", ""), styles["CCBody"]))
    story.append(Spacer(1, 6))

    matched = top_role_explanation.get("matched_skills", [])
    missing = top_role_explanation.get("missing_skills", [])
    story.append(Paragraph(
        f"<b>Matched skills ({len(matched)}):</b> " + (", ".join(matched) if matched else "None"),
        styles["CCBody"],
    ))
    story.append(Paragraph(
        f"<b>Missing skills ({len(missing)}):</b> " + (", ".join(missing) if missing else "None"),
        styles["CCBody"],
    ))

    # ---- Category-wise Skill Gap ----
    story.append(Paragraph(f"Category-wise Skill Gap -- {gap_analysis.get('role', '')}", styles["CCSection"]))
    gap_rows = [["Category", "Coverage", "Missing Skills"]]
    for category, entry in gap_analysis.get("by_category", {}).items():
        if entry["total"] == 0:
            continue
        display_name = config.CATEGORY_DISPLAY_NAMES.get(category, category)
        missing_str = ", ".join(entry["missing"]) if entry["missing"] else "-- fully covered --"
        gap_rows.append([display_name, f"{entry['closure_percent']:.0f}%", missing_str])
    gap_table = Table(gap_rows, colWidths=[4 * cm, 2.5 * cm, 9 * cm])
    gap_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4C72B0")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f4f8")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#e6e9ef")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(gap_table)

    # ---- Learning Roadmap ----
    story.append(Paragraph(f"Personalized Learning Roadmap -- {roadmap.get('role', '')}", styles["CCSection"]))
    if not roadmap.get("phases"):
        story.append(Paragraph(
            "No skill gaps detected -- your profile already covers the core skill set for this role.",
            styles["CCBody"],
        ))
    else:
        for phase in roadmap["phases"]:
            story.append(Paragraph(phase["phase"], styles["CCBody"]))
            items = [
                ListItem(Paragraph(
                    f"<b>{item['skill']}</b> ({item['category']}) -- {item['tip']}", styles["CCSmall"]
                ))
                for item in phase["items"]
            ]
            story.append(ListFlowable(items, bulletType="bullet", leftIndent=14))
            story.append(Spacer(1, 4))

    story.append(Spacer(1, 14))
    story.append(Paragraph(
        f"{config.APP_TITLE} v{config.APP_VERSION} &middot; Random Forest classifier &middot; "
        f"Report is generated automatically and intended as career guidance, not a guarantee.",
        styles["CCSmall"],
    ))

    doc.build(story)
    buffer.seek(0)
    return buffer
