"""
config.py

Central configuration for the AI-Based Intelligent Skill Mapping and Career
Recommendation System (Streamlit application).

Every path, filename, and app-wide constant lives here so that every other
module (resume_parser, skill_extractor, predictor, skill_gap_analyzer, ...)
imports from this single source of truth instead of hardcoding strings.
Keeping this centralized is what lets Modules 6-13 be built independently
while staying compatible with each other and with the Colab-trained
artifacts from Modules 1-4.
"""

from pathlib import Path

# ------------------------------------------------------------------------------
# BASE PATHS
# ------------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
MODULES_DIR = BASE_DIR / "modules"
UTILS_DIR = BASE_DIR / "utils"

# ------------------------------------------------------------------------------
# MODEL / MAPPING ARTIFACT FILE PATHS
# (produced by Colab Modules 1-4; dropped into models/ as exported_models/)
# ------------------------------------------------------------------------------
MODEL_FILE = MODELS_DIR / "career_model.pkl"
VECTORIZER_FILE = MODELS_DIR / "skill_vectorizer.pkl"
LABEL_ENCODER_FILE = MODELS_DIR / "label_encoder.pkl"
MASTER_SKILLS_FILE = MODELS_DIR / "master_skills_list.pkl"
SKILL_CATEGORY_FILE = MODELS_DIR / "skill_category_map.pkl"
ROLE_SKILL_MAP_FILE = MODELS_DIR / "role_skill_map.pkl"
FEATURE_IMPORTANCE_FILE = MODELS_DIR / "feature_importance.pkl"
MANIFEST_FILE = MODELS_DIR / "artifacts_manifest.json"

# Maps the manifest's filename keys to the actual Path objects above, so the
# artifact loader can iterate this dict and hash-check every file generically
# without repeating each name twice.
REQUIRED_ARTIFACTS = {
    "career_model.pkl": MODEL_FILE,
    "skill_vectorizer.pkl": VECTORIZER_FILE,
    "label_encoder.pkl": LABEL_ENCODER_FILE,
    "master_skills_list.pkl": MASTER_SKILLS_FILE,
    "skill_category_map.pkl": SKILL_CATEGORY_FILE,
    "role_skill_map.pkl": ROLE_SKILL_MAP_FILE,
    "feature_importance.pkl": FEATURE_IMPORTANCE_FILE,
}

# ------------------------------------------------------------------------------
# ASSETS
# ------------------------------------------------------------------------------
CUSTOM_CSS_FILE = ASSETS_DIR / "style.css"

# ------------------------------------------------------------------------------
# APP METADATA
# ------------------------------------------------------------------------------
APP_TITLE = "AI Career Compass"
APP_SUBTITLE = "Intelligent Skill Mapping & Career Recommendation System"
APP_ICON = "\U0001F9ED"  # compass emoji
APP_LAYOUT = "wide"
APP_VERSION = "1.0.0"

# ------------------------------------------------------------------------------
# PREDICTION / SCORING SETTINGS  (consumed starting Module 10 onward)
# ------------------------------------------------------------------------------
TOP_N_RECOMMENDATIONS = 5
MIN_CONFIDENCE_TO_DISPLAY = 1.0  # percent; recommendations below this are hidden from the Top-N list

# ------------------------------------------------------------------------------
# SKILL CATEGORY DISPLAY ORDER & LABELS
# (used by the Radar Chart, Skill Score, and Skill Gap Analysis modules;
#  must exactly match the 13 category values inside skill_category_map.pkl)
# ------------------------------------------------------------------------------
CATEGORY_DISPLAY_ORDER = [
    "Programming",
    "Database",
    "Frontend",
    "Backend",
    "AI_ML",
    "Cloud",
    "DevOps",
    "Cybersecurity",
    "Mobile",
    "Testing_QA",
    "Design",
    "Business_Analytics",
    "Soft_Skills",
]

CATEGORY_DISPLAY_NAMES = {
    "Programming": "Programming",
    "Database": "Database",
    "Frontend": "Frontend Development",
    "Backend": "Backend Development",
    "AI_ML": "AI / Machine Learning",
    "Cloud": "Cloud Computing",
    "DevOps": "DevOps",
    "Cybersecurity": "Cybersecurity",
    "Mobile": "Mobile Development",
    "Testing_QA": "Testing / QA",
    "Design": "UI / UX Design",
    "Business_Analytics": "Business Analytics",
    "Soft_Skills": "Soft Skills",
}

CATEGORY_COLORS = {
    "Programming": "#4C72B0",
    "Database": "#55A868",
    "Frontend": "#C44E52",
    "Backend": "#8172B2",
    "AI_ML": "#CCB974",
    "Cloud": "#64B5CD",
    "DevOps": "#B47CC7",
    "Cybersecurity": "#D65F5F",
    "Mobile": "#82C6E2",
    "Testing_QA": "#EE854A",
    "Design": "#6ACC64",
    "Business_Analytics": "#D5BB67",
    "Soft_Skills": "#999999",
}

# ------------------------------------------------------------------------------
# RESUME UPLOAD SETTINGS
# ------------------------------------------------------------------------------
SUPPORTED_RESUME_TYPES = ["pdf", "docx"]
MAX_RESUME_SIZE_MB = 10

# ------------------------------------------------------------------------------
# REPORT SETTINGS
# ------------------------------------------------------------------------------
REPORT_FILE_NAME = "career_recommendation_report.pdf"

# ------------------------------------------------------------------------------
# ROADMAP SETTINGS
# ------------------------------------------------------------------------------
ROADMAP_MAX_ITEMS = 12

# ------------------------------------------------------------------------------
# NAVIGATION  (sidebar pages)
# ------------------------------------------------------------------------------
NAV_HOME = "Home"
NAV_INPUT = "Skill Input"
NAV_RESULTS = "Career Recommendations"
NAV_INTERVIEW = "\U0001F3A4 AI Interview Coach"
NAV_ABOUT = "About"

NAV_PAGES = [NAV_HOME, NAV_INPUT, NAV_RESULTS, NAV_INTERVIEW, NAV_ABOUT]

# ------------------------------------------------------------------------------
# AI INTERVIEW COACH SETTINGS
# ------------------------------------------------------------------------------
INTERVIEW_DIFFICULTIES = ["Easy", "Medium", "Hard"]
INTERVIEW_QUESTION_COUNTS = [5, 10, 20]
INTERVIEW_MOCK_ROUND_OPTIONS = [3, 5, 8, 10]
