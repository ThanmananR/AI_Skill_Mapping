"""
modules/explainability.py

Explainable AI: for each recommended role, explains *why* it was
recommended using two complementary views:

1. Local explanation  -- this specific user's matched vs. missing skills
                          against that role's ideal skill set.
2. Global explanation  -- which of the user's matched skills are, model-wide,
                          the most influential (highest Random Forest feature
                          importance) for predictions in general.

No Streamlit dependency -- pure functions, independently testable.
"""

import config


def explain_recommendation(role, merged_skills, role_skill_map, feature_importance, top_k=6):
    """
    Build a full explanation payload for one recommended role.

    Returns
    -------
    dict with:
        role
        matched_skills   : sorted list of ideal skills the user already has
        missing_skills   : sorted list of ideal skills the user doesn't have yet
        top_matched_drivers : up to `top_k` of the matched skills, ranked by
                              global feature importance (the skills doing the
                              most work in the model's decision)
        top_missing_opportunities : up to `top_k` of the missing skills, ranked
                              by global feature importance (learning these would
                              likely move the needle most)
        narrative : a short, human-readable "why this role" paragraph
    """
    ideal_skills = set(role_skill_map.get(role, []))
    merged_set = set(merged_skills)

    matched = sorted(ideal_skills & merged_set)
    missing = sorted(ideal_skills - merged_set)

    top_matched_drivers = sorted(
        matched, key=lambda s: feature_importance.get(s, 0.0), reverse=True
    )[:top_k]
    top_missing_opportunities = sorted(
        missing, key=lambda s: feature_importance.get(s, 0.0), reverse=True
    )[:top_k]

    if len(ideal_skills) > 0:
        coverage_pct = round((len(matched) / len(ideal_skills)) * 100, 1)
    else:
        coverage_pct = 0.0

    if matched:
        driver_text = ", ".join(top_matched_drivers[:3])
        narrative = (
            f"You already cover {len(matched)} of the {len(ideal_skills)} core skills "
            f"typically seen in a {role} profile ({coverage_pct}% coverage), with "
            f"{driver_text} being especially influential to this recommendation."
        )
    else:
        narrative = (
            f"Very few of your current skills overlap with the core skill set for "
            f"{role} ({coverage_pct}% coverage). The confidence score for this role "
            f"reflects broader patterns across your overall profile."
        )

    if missing:
        narrative += (
            f" Building {', '.join(top_missing_opportunities[:3])} would strengthen "
            f"this match further."
        )

    return {
        "role": role,
        "matched_skills": matched,
        "missing_skills": missing,
        "top_matched_drivers": top_matched_drivers,
        "top_missing_opportunities": top_missing_opportunities,
        "coverage_percent": coverage_pct,
        "narrative": narrative,
    }


def category_breakdown_for_role(role, merged_skills, role_skill_map, skill_category_map):
    """
    Group a role's matched/missing skills by category -- used to render the
    per-role explanation with category tags (e.g. "Missing: TensorFlow (AI/ML)").

    Returns
    -------
    dict {category: {"matched": [...], "missing": [...]}}
    """
    ideal_skills = role_skill_map.get(role, [])
    merged_set = set(merged_skills)

    breakdown = {}
    for skill in ideal_skills:
        category = skill_category_map.get(skill, "Uncategorized")
        breakdown.setdefault(category, {"matched": [], "missing": []})
        if skill in merged_set:
            breakdown[category]["matched"].append(skill)
        else:
            breakdown[category]["missing"].append(skill)

    return breakdown
