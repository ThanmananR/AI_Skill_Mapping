"""
modules/skill_gap.py

Category-wise Skill Gap Analysis for a chosen target role: for every skill
category (Programming, AI/ML, Cloud, ...), shows what the user already has
vs. what's still missing relative to that role's ideal skill set, plus an
overall gap-closure percentage.

No Streamlit dependency -- pure functions, independently testable.
"""

import config


def analyze_skill_gap(role, merged_skills, role_skill_map, skill_category_map):
    """
    Full category-wise gap analysis for one target role.

    Returns
    -------
    dict with:
        role
        total_ideal_skills
        total_matched
        total_missing
        overall_gap_closure_percent
        by_category : dict, ordered by config.CATEGORY_DISPLAY_ORDER, each entry:
            {"matched": [...], "missing": [...], "total": int, "closure_percent": float}
        fully_covered_categories : categories with 0 missing skills (and >=1 ideal skill)
        weakest_categories : up to 3 categories with the lowest closure_percent
                             (only among categories that actually have ideal skills)
    """
    ideal_skills = role_skill_map.get(role, [])
    merged_set = set(merged_skills)

    raw_by_category = {}
    for skill in ideal_skills:
        category = skill_category_map.get(skill, "Uncategorized")
        raw_by_category.setdefault(category, {"matched": [], "missing": []})
        if skill in merged_set:
            raw_by_category[category]["matched"].append(skill)
        else:
            raw_by_category[category]["missing"].append(skill)

    by_category = {}
    ordered_categories = list(config.CATEGORY_DISPLAY_ORDER)
    for category in ordered_categories:
        if category not in raw_by_category:
            continue
        entry = raw_by_category[category]
        total = len(entry["matched"]) + len(entry["missing"])
        closure = round((len(entry["matched"]) / total) * 100, 1) if total > 0 else 0.0
        by_category[category] = {
            "matched": sorted(entry["matched"]),
            "missing": sorted(entry["missing"]),
            "total": total,
            "closure_percent": closure,
        }
    # any category not in the display-order list (defensive)
    for category, entry in raw_by_category.items():
        if category in by_category:
            continue
        total = len(entry["matched"]) + len(entry["missing"])
        closure = round((len(entry["matched"]) / total) * 100, 1) if total > 0 else 0.0
        by_category[category] = {
            "matched": sorted(entry["matched"]),
            "missing": sorted(entry["missing"]),
            "total": total,
            "closure_percent": closure,
        }

    total_matched = sum(len(v["matched"]) for v in by_category.values())
    total_missing = sum(len(v["missing"]) for v in by_category.values())
    total_ideal = total_matched + total_missing
    overall_closure = round((total_matched / total_ideal) * 100, 1) if total_ideal > 0 else 0.0

    fully_covered = [
        cat for cat, v in by_category.items() if v["total"] > 0 and v["closure_percent"] == 100.0
    ]
    weakest = sorted(
        [(cat, v["closure_percent"]) for cat, v in by_category.items() if v["total"] > 0],
        key=lambda kv: kv[1],
    )[:3]

    return {
        "role": role,
        "total_ideal_skills": total_ideal,
        "total_matched": total_matched,
        "total_missing": total_missing,
        "overall_gap_closure_percent": overall_closure,
        "by_category": by_category,
        "fully_covered_categories": fully_covered,
        "weakest_categories": weakest,
    }
