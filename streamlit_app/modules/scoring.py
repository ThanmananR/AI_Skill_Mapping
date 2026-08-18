"""
modules/scoring.py

All numeric scoring used by the Career Recommendations page:

- category_wise_scores      : coverage % per skill category (feeds the radar chart)
- ai_skill_score            : one overall score (0-100) weighted by each skill's
                               model feature-importance, rewarding high-impact skills
- ats_score                 : % of entered/extracted skills that are recognized,
                               standard industry-vocabulary skills (a proxy for how
                               "ATS/resume-parser friendly" the skill wording is)
- resume_vs_industry_match  : % overlap between the user's merged skills and a
                               given role's ideal skill set (role_skill_map), computed
                               per recommended role
- career_readiness_score    : single composite score combining the top role's
                               confidence, its resume-vs-industry match, and the
                               overall AI skill score

No Streamlit dependency -- pure functions, independently testable.
"""

import config


def category_wise_scores(merged_skills, master_skills, skill_category_map):
    """
    Coverage % per skill category: (skills the user has in that category) /
    (total skills that exist in that category in the master taxonomy) * 100.

    Returns
    -------
    dict {category: rounded percentage (0-100)}, in config.CATEGORY_DISPLAY_ORDER.
    """
    merged_set = set(merged_skills)
    totals = {}
    matched = {}

    for skill in master_skills:
        category = skill_category_map.get(skill, "Uncategorized")
        totals[category] = totals.get(category, 0) + 1
        if skill in merged_set:
            matched[category] = matched.get(category, 0) + 1

    scores = {}
    for category in config.CATEGORY_DISPLAY_ORDER:
        total = totals.get(category, 0)
        have = matched.get(category, 0)
        scores[category] = round((have / total) * 100, 1) if total > 0 else 0.0

    return scores


def ai_skill_score(merged_skills, feature_importance):
    """
    Overall AI Skill Score (0-100): sum of feature-importance weights for the
    user's recognized skills, normalized against the total importance mass
    of every skill the model knows about. Rewards having high-signal skills,
    not just a raw skill count.
    """
    total_importance = sum(feature_importance.values())
    if total_importance == 0:
        return 0.0

    user_importance = sum(
        feature_importance.get(skill, 0.0) for skill in merged_skills
    )
    score = (user_importance / total_importance) * 100
    return round(min(score, 100.0), 1)


def ats_score(merged_skills, recognized_skills):
    """
    ATS (Applicant Tracking System) friendliness score (0-100): the
    percentage of the user's total entered/extracted skills that matched
    the model's known, standardized industry-skill vocabulary. A low score
    suggests the resume/input uses non-standard wording that automated
    resume screeners are less likely to pick up.
    """
    if not merged_skills:
        return 0.0
    return round((len(recognized_skills) / len(merged_skills)) * 100, 1)


def resume_vs_industry_match(merged_skills, role, role_skill_map):
    """
    % overlap between the user's merged skills and `role`'s ideal skill set.

    Returns
    -------
    dict with: match_percent, matched_count, ideal_count, matched_skills (list)
    """
    ideal_skills = set(role_skill_map.get(role, []))
    if not ideal_skills:
        return {"match_percent": 0.0, "matched_count": 0, "ideal_count": 0, "matched_skills": []}

    merged_set = set(merged_skills)
    matched = ideal_skills & merged_set
    match_percent = round((len(matched) / len(ideal_skills)) * 100, 1)

    return {
        "match_percent": match_percent,
        "matched_count": len(matched),
        "ideal_count": len(ideal_skills),
        "matched_skills": sorted(matched),
    }


def career_readiness_score(top_role_confidence, top_role_match_percent, overall_ai_skill_score):
    """
    Single composite Career Readiness Score (0-100), weighted:
      45% model confidence in the top role
      35% resume-vs-industry match for the top role
      20% overall AI skill score
    """
    score = (
        0.45 * top_role_confidence
        + 0.35 * top_role_match_percent
        + 0.20 * overall_ai_skill_score
    )
    return round(min(score, 100.0), 1)


def readiness_label(score):
    """Human-readable band for a 0-100 readiness score."""
    if score >= 80:
        return "Excellent Fit"
    if score >= 60:
        return "Strong Fit"
    if score >= 40:
        return "Moderate Fit -- Some Gaps"
    if score >= 20:
        return "Early Stage -- Significant Gaps"
    return "Just Getting Started"
