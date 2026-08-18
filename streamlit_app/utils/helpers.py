"""
utils/helpers.py

Small, generic, reusable functions shared across the app. Nothing in this
file is specific to one page/module -- anything page-specific (resume
parsing, prediction, skill-gap analysis, etc.) belongs in modules/ instead.
"""

import streamlit as st

import config


def inject_custom_css():
    """Load assets/style.css (if present) and inject it into the page."""
    if config.CUSTOM_CSS_FILE.exists():
        with open(config.CUSTOM_CSS_FILE, "r") as f:
            css = f.read()
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def get_skills_by_category(master_skills, skill_category_map):
    """
    Group the master skill list by category.

    Returns
    -------
    dict: {category_name: sorted list of skills in that category}
    Only categories that actually appear in skill_category_map are included,
    and only in the order given by config.CATEGORY_DISPLAY_ORDER (any
    unexpected category not in that list is appended at the end so nothing
    is silently dropped).
    """
    grouped = {}
    for skill in master_skills:
        category = skill_category_map.get(skill, "Uncategorized")
        grouped.setdefault(category, []).append(skill)

    for category in grouped:
        grouped[category].sort()

    ordered = {}
    for category in config.CATEGORY_DISPLAY_ORDER:
        if category in grouped:
            ordered[category] = grouped.pop(category)
    # Append any leftover categories (defensive: keeps new/unknown categories visible
    # instead of silently dropping them if the taxonomy ever grows).
    for category, skills in grouped.items():
        ordered[category] = skills

    return ordered


def get_category_counts(master_skills, skill_category_map):
    """Return {category_name: number_of_skills} in config's display order."""
    grouped = get_skills_by_category(master_skills, skill_category_map)
    return {category: len(skills) for category, skills in grouped.items()}


def get_supported_roles(label_encoder):
    """Return the sorted list of career roles the model can predict."""
    return sorted(label_encoder.classes_.tolist())


def display_category_name(category):
    """Human-friendly label for a raw category key, e.g. 'AI_ML' -> 'AI / Machine Learning'."""
    return config.CATEGORY_DISPLAY_NAMES.get(category, category.replace("_", " "))


def search_skills(master_skills, query):
    """
    Case-insensitive substring search over the master skill list.
    Returns a sorted list of matches; an empty/whitespace query returns [].
    """
    if not query or not query.strip():
        return []
    q = query.strip().lower()
    return sorted(s for s in master_skills if q in s.lower())


def score_color(value):
    """Return a hex color for a 0-100 score: red -> amber -> green."""
    if value >= 70:
        return "#55A868"
    if value >= 40:
        return "#CCB974"
    return "#C44E52"
