"""
modules/charts.py

Builds matplotlib figures for the Career Recommendations page:
- radar chart of category-wise skill coverage
- horizontal bar chart of Top-N role confidence percentages
- horizontal bar chart of category-wise skill-gap closure for a target role

Matplotlib is used (rather than a JS-based charting library) because it has
no extra runtime/network dependency beyond what scikit-learn/pandas already
pull in, and renders cleanly via st.pyplot(). Returns Figure objects; no
Streamlit dependency in this module itself.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config


def radar_chart(category_scores: dict, title="Skill Coverage by Category"):
    """
    Render a radar/spider chart of category-wise skill coverage (0-100 each).

    Parameters
    ----------
    category_scores : dict {category_key: percentage}, e.g. output of
        modules.scoring.category_wise_scores(...)
    """
    categories = [c for c in config.CATEGORY_DISPLAY_ORDER if c in category_scores]
    labels = [config.CATEGORY_DISPLAY_NAMES.get(c, c) for c in categories]
    values = [category_scores[c] for c in categories]

    num_vars = len(categories)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    values_closed = values + values[:1]
    angles_closed = angles + angles[:1]

    fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw=dict(polar=True))
    ax.plot(angles_closed, values_closed, color="#4C72B0", linewidth=2)
    ax.fill(angles_closed, values_closed, color="#4C72B0", alpha=0.25)

    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=7, color="gray")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=20, color="#34517d")
    fig.tight_layout()
    return fig


def confidence_bar_chart(predictions: list, title="Top Career Role Matches"):
    """
    Horizontal bar chart of Top-N predicted roles and their confidence %.

    Parameters
    ----------
    predictions : list of {"role": str, "confidence": float}, highest first.
    """
    roles = [p["role"] for p in predictions][::-1]
    confidences = [p["confidence"] for p in predictions][::-1]

    fig, ax = plt.subplots(figsize=(7, 0.6 * len(roles) + 1.2))
    bars = ax.barh(roles, confidences, color="#4C72B0")
    for bar, conf in zip(bars, confidences):
        ax.text(
            bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
            f"{conf:.1f}%", va="center", fontsize=9, color="#34517d", fontweight="bold",
        )
    ax.set_xlim(0, max(confidences + [10]) * 1.2)
    ax.set_xlabel("Confidence (%)")
    ax.set_title(title, fontsize=13, fontweight="bold", color="#34517d")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def category_gap_chart(by_category: dict, title="Category-wise Skill Gap Closure"):
    """
    Horizontal bar chart of closure_percent per category for a skill-gap
    analysis result (only categories that have at least one ideal skill).

    Parameters
    ----------
    by_category : dict, as produced by modules.skill_gap.analyze_skill_gap(...)["by_category"]
    """
    ordered = [
        (cat, data) for cat, data in
        sorted(by_category.items(), key=lambda kv: config.CATEGORY_DISPLAY_ORDER.index(kv[0])
               if kv[0] in config.CATEGORY_DISPLAY_ORDER else 999)
        if data["total"] > 0
    ]
    labels = [config.CATEGORY_DISPLAY_NAMES.get(cat, cat) for cat, _ in ordered][::-1]
    closures = [data["closure_percent"] for _, data in ordered][::-1]

    colors = ["#55A868" if c >= 70 else "#CCB974" if c >= 40 else "#C44E52" for c in closures]

    fig, ax = plt.subplots(figsize=(7, 0.55 * len(labels) + 1.2))
    bars = ax.barh(labels, closures, color=colors)
    for bar, c in zip(bars, closures):
        ax.text(
            bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
            f"{c:.0f}%", va="center", fontsize=9, color="#34517d", fontweight="bold",
        )
    ax.set_xlim(0, 110)
    ax.set_xlabel("Coverage (%)")
    ax.set_title(title, fontsize=13, fontweight="bold", color="#34517d")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig
