"""
modules/skill_extractor.py

Extracts known skills (from master_skills_list.pkl) out of raw resume text
using case-insensitive, boundary-aware keyword matching, plus a small alias
dictionary for common abbreviations/synonyms (e.g. "JS" -> "JavaScript").

Kept dependency-free from Streamlit so it can be unit tested directly.
"""

import re

# ------------------------------------------------------------------------------
# ALIASES
# Common abbreviations / alternate spellings people actually write on resumes,
# mapped to the exact canonical skill name used in master_skills_list.pkl.
# Only applied when the canonical skill exists in the master list supplied
# to the function, so this stays safe even if the taxonomy changes later.
# ------------------------------------------------------------------------------
SKILL_ALIASES = {
    "js": "JavaScript",
    "javascript es6": "JavaScript",
    "ts": "TypeScript",
    "py": "Python",
    "ml": "Machine Learning",
    "dl": "Deep Learning",
    "ai": "Machine Learning",
    "cv": "Computer Vision",
    "nlp": "NLP",
    "natural language processing": "NLP",
    "reactjs": "React.js",
    "react js": "React.js",
    "react": "React.js",
    "vuejs": "Vue.js",
    "vue": "Vue.js",
    "nodejs": "Node.js",
    "node": "Node.js",
    "nextjs": "Next.js",
    "next js": "Next.js",
    "expressjs": "Express.js",
    "express": "Express.js",
    "postgres": "PostgreSQL",
    "mongo": "MongoDB",
    "mongo db": "MongoDB",
    "aws lambda functions": "AWS Lambda",
    "amazon web services": "AWS",
    "gcp": "Google Cloud Platform",
    "google cloud": "Google Cloud Platform",
    "azure": "Microsoft Azure",
    "ms azure": "Microsoft Azure",
    "k8s": "Kubernetes",
    "ci/cd pipelines": "CI/CD",
    "cicd": "CI/CD",
    "continuous integration": "CI/CD",
    "git hub actions": "GitHub Actions",
    "rest api": "REST API Design",
    "rest apis": "REST API Design",
    "restful api": "REST API Design",
    "restful apis": "REST API Design",
    "power bi": "Power BI",
    "powerbi": "Power BI",
    "sklearn": "Scikit-learn",
    "scikit learn": "Scikit-learn",
    "tensor flow": "TensorFlow",
    "pytorch lightning": "PyTorch",
    "android": "Android Development",
    "ios": "iOS Development",
    "react native": "React Native",
    "ui/ux research": "User Research",
    "ux research": "User Research",
    "adobe illustrator": "Adobe Photoshop",
    "qa": "Manual Testing",
    "quality assurance": "Manual Testing",
    "automation": "Automation Testing",
    "unit testing": "JUnit",
    "penetration testing (pentest)": "Penetration Testing",
    "pentest": "Penetration Testing",
    "pentesting": "Penetration Testing",
    "ethical hacker": "Ethical Hacking",
    "ceh": "Ethical Hacking",
    "cyber security": "Network Security",
    "cybersecurity": "Network Security",
    "infosec": "Network Security",
    "linux": "Linux Administration",
    "unix": "Linux Administration",
    "sql server": "SQL",
    "mysql db": "MySQL",
    "communication skills": "Communication",
    "team work": "Teamwork",
    "team player": "Teamwork",
    "problem-solving": "Problem Solving",
    "critical-thinking": "Critical Thinking",
    "time-management": "Time Management",
    "leadership skills": "Leadership",
    ".net": "ASP.NET",
    "dot net": "ASP.NET",
    "c sharp": "C#",
    "c plus plus": "C++",
    "golang": "Go",
}


def _build_pattern_for_skill(skill: str) -> re.Pattern:
    """
    Build a case-insensitive regex pattern that matches `skill` as a whole
    token/phrase inside free text. Special regex characters in skill names
    (C++, C#, ASP.NET, Node.js ...) are escaped. Word boundaries are relaxed
    around punctuation-heavy skills (they don't play well with \\b) and use
    lookaround on whitespace/punctuation instead.
    """
    escaped = re.escape(skill)
    # Loosen escaped whitespace back to \s+ so "Machine Learning" also matches
    # "Machine  Learning" or "Machine-Learning" style text.
    escaped = escaped.replace(r"\ ", r"[\s\-]+")
    pattern = rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])"
    return re.compile(pattern, re.IGNORECASE)


def extract_skills_from_text(text: str, master_skills: list) -> list:
    """
    Find which skills from `master_skills` appear in free-form `text`.

    Parameters
    ----------
    text : str -- raw resume text (e.g. from resume_parser.extract_resume_text)
    master_skills : list[str] -- the canonical skill vocabulary
                    (master_skills_list.pkl)

    Returns
    -------
    list[str] : sorted list of unique canonical skill names found in the text
                (aliases are resolved to their canonical form).
    """
    if not text:
        return []

    master_set = set(master_skills)
    normalized_text = " " + re.sub(r"\s+", " ", text) + " "
    lower_text = normalized_text.lower()

    found = set()

    # 1. Direct matches against the canonical master skill list.
    for skill in master_skills:
        pattern = _build_pattern_for_skill(skill)
        if pattern.search(normalized_text):
            found.add(skill)

    # 2. Alias matches -- only accepted if the canonical target is actually
    #    part of this project's master skill list.
    for alias, canonical in SKILL_ALIASES.items():
        if canonical not in master_set or canonical in found:
            continue
        alias_pattern = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", re.IGNORECASE
        )
        if alias_pattern.search(lower_text):
            found.add(canonical)

    return sorted(found)


def get_extraction_summary(text: str, extracted_skills: list) -> dict:
    """
    Build a small summary describing the extraction quality, useful for the
    UI to show the user how much of their resume was understood.
    """
    word_count = len(text.split()) if text else 0
    return {
        "word_count": word_count,
        "skills_found": len(extracted_skills),
        "text_preview": (text[:500] + "...") if text and len(text) > 500 else (text or ""),
    }
