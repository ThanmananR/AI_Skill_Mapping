"""
modules/skill_merger.py

Combines manually-selected skills with resume-extracted skills into one
final, de-duplicated skill profile, while preserving the breakdown of
where each skill came from (manual only / resume only / both) so the UI
can show an honest 3-way comparison.
"""


def merge_skills(manual_skills: list, resume_skills: list) -> dict:
    """
    Merge and de-duplicate manual + resume skill lists.

    Parameters
    ----------
    manual_skills : list[str]
    resume_skills : list[str]

    Returns
    -------
    dict with:
        manual   : sorted unique manual skills
        resume   : sorted unique resume-extracted skills
        merged   : sorted unique union of both (this is what's fed to the model)
        only_manual : skills present only in manual input
        only_resume : skills present only in the resume
        overlap     : skills present in both
    """
    manual_set = {s.strip() for s in manual_skills if s and s.strip()}
    resume_set = {s.strip() for s in resume_skills if s and s.strip()}

    merged = manual_set | resume_set
    overlap = manual_set & resume_set
    only_manual = manual_set - resume_set
    only_resume = resume_set - manual_set

    return {
        "manual": sorted(manual_set),
        "resume": sorted(resume_set),
        "merged": sorted(merged),
        "only_manual": sorted(only_manual),
        "only_resume": sorted(only_resume),
        "overlap": sorted(overlap),
    }
