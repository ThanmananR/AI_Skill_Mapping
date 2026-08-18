"""
modules/roadmap.py

Generates a personalized, prioritized learning roadmap for closing the gap
towards a target role. Missing skills are ranked by global Random Forest
feature importance (skills that matter most to the model first) and grouped
into three learning phases so the recommendation feels actionable rather
than just a flat list.

No Streamlit dependency -- pure functions, independently testable.
"""

import config

# Short, generic (non-brand-specific) guidance per category, shown alongside
# each roadmap item so the output feels like real career advice rather than
# a bare skill name.
_CATEGORY_LEARNING_TIPS = {
    "Programming": "Practice with small real projects and coding katas.",
    "Database": "Build a project that involves designing and querying a schema.",
    "Frontend": "Recreate a real-world UI to practice component design.",
    "Backend": "Build and deploy a small REST API end-to-end.",
    "AI_ML": "Work through a Kaggle-style dataset from EDA to model evaluation.",
    "Cloud": "Deploy a personal project on a free-tier cloud account.",
    "DevOps": "Set up a CI/CD pipeline for one of your existing repos.",
    "Cybersecurity": "Practice on a legal, sandboxed platform (e.g. a CTF range).",
    "Mobile": "Build and publish a simple app to a personal device/emulator.",
    "Testing_QA": "Write automated test suites for an existing personal project.",
    "Design": "Redesign an existing screen and document your design decisions.",
    "Business_Analytics": "Analyze a public dataset and present findings visually.",
    "Soft_Skills": "Seek deliberate practice -- team projects, presentations, mentoring.",
}


def generate_learning_roadmap(role, missing_skills_by_category, feature_importance, max_items=12):
    """
    Build a prioritized, phased learning roadmap.

    Parameters
    ----------
    role : str -- the target role
    missing_skills_by_category : dict, as produced by
        modules.skill_gap.analyze_skill_gap(...)["by_category"], i.e.
        {category: {"matched":[...], "missing":[...], ...}}
    feature_importance : dict {skill: importance}
    max_items : int -- cap on total roadmap items returned

    Returns
    -------
    dict with:
        role
        phases : list of {"phase": str, "items": [ {skill, category, tip, priority_score} ]}
        total_missing_skills
    """
    flat_missing = []
    for category, entry in missing_skills_by_category.items():
        for skill in entry.get("missing", []):
            flat_missing.append((skill, category))

    # Rank globally by feature importance (fallback 0.0 for anything unseen).
    flat_missing.sort(key=lambda sc: feature_importance.get(sc[0], 0.0), reverse=True)
    flat_missing = flat_missing[:max_items]

    total = len(flat_missing)
    if total == 0:
        return {"role": role, "phases": [], "total_missing_skills": 0}

    # Split into three phases: top third = Foundation (highest-impact first),
    # middle third = Intermediate, final third = Advanced/Nice-to-have.
    phase_size = max(1, -(-total // 3))  # ceil division
    phase_defs = [
        ("Phase 1 -- Foundation (highest impact first)", flat_missing[0:phase_size]),
        ("Phase 2 -- Intermediate", flat_missing[phase_size:phase_size * 2]),
        ("Phase 3 -- Advanced / Nice-to-have", flat_missing[phase_size * 2:]),
    ]

    phases = []
    for phase_name, items in phase_defs:
        if not items:
            continue
        phase_items = []
        for skill, category in items:
            phase_items.append({
                "skill": skill,
                "category": config.CATEGORY_DISPLAY_NAMES.get(category, category),
                "tip": _CATEGORY_LEARNING_TIPS.get(category, "Practice with a small hands-on project."),
                "priority_score": round(feature_importance.get(skill, 0.0), 4),
            })
        phases.append({"phase": phase_name, "items": phase_items})

    return {"role": role, "phases": phases, "total_missing_skills": total}
