"""
modules/interview_coach.py

AI Interview Preparation Assistant -- fully self-contained feature module
that plugs into the existing prediction pipeline without touching it.

This module owns:

    1. Role-aware question generation (Technical / HR / Scenario-based),
       covering all 15 career roles the model already supports, built
       directly from the real `role_skill_map` / `skill_category_map`
       artifacts so question quality tracks the same taxonomy used
       everywhere else in the app.
    2. A rule-based "AI Answer Evaluator" that scores a free-text answer
       (0-10), lists strengths / missing points / improvement tips, and
       produces a dynamically-composed ideal sample answer.
    3. Mock Interview aggregation (technical / communication / confidence /
       overall readiness scores) built from a sequence of evaluated rounds.

Deliberately kept free of Streamlit and network dependencies -- pure
functions, independently testable, and safe to run fully offline (no
external API keys required), exactly like every other module in modules/.
"""

import hashlib
import random
import re

# ------------------------------------------------------------------------------
# ROLE -> RELEVANT TECHNICAL SKILL CATEGORIES
# Used to build a broad, role-appropriate technical skill pool by unioning
# the role's ideal skills (role_skill_map) with entire skill categories that
# are naturally relevant to that role (skill_category_map). This guarantees
# every role has a large enough technical vocabulary to generate 50+ unique
# technical questions, even for roles with a short role_skill_map entry.
# ------------------------------------------------------------------------------
ROLE_CATEGORY_MAP = {
    "Data Scientist": ["AI_ML", "Programming", "Database", "Business_Analytics"],
    "Machine Learning Engineer": ["AI_ML", "Programming", "Cloud", "DevOps"],
    "AI Engineer": ["AI_ML", "Programming", "Backend", "Cloud"],
    "Frontend Developer": ["Frontend", "Programming", "Design"],
    "Backend Developer": ["Backend", "Programming", "Database", "Cloud"],
    "Full Stack Developer": ["Frontend", "Backend", "Database", "Programming"],
    "Data Analyst": ["Business_Analytics", "Database", "Programming"],
    "Data Engineer": ["Database", "Programming", "Cloud", "DevOps"],
    "DevOps Engineer": ["DevOps", "Cloud", "Programming"],
    "Cloud Engineer": ["Cloud", "DevOps", "Programming"],
    "Cybersecurity Analyst": ["Cybersecurity", "DevOps", "Programming"],
    "Mobile App Developer": ["Mobile", "Programming", "Frontend"],
    "Software Tester (QA Engineer)": ["Testing_QA", "Programming"],
    "Business Analyst": ["Business_Analytics", "Database", "Programming"],
    "UI/UX Designer": ["Design", "Frontend"],
}

# ------------------------------------------------------------------------------
# ROLE -> SCENARIO CONTEXT PHRASES (10 per role)
# Short, concrete "on the job" situations used to build Scenario-Based
# questions. Combined with SCENARIO_TEMPLATES below.
# ------------------------------------------------------------------------------
ROLE_SCENARIO_CONTEXTS = {
    "Data Scientist": [
        "building a predictive model for customer churn",
        "cleaning a large, messy dataset before modeling",
        "presenting model results to non-technical stakeholders",
        "choosing between two competing machine learning algorithms",
        "validating a model before it goes into production",
        "handling missing or biased data in a training set",
        "explaining a black-box model's predictions to a client",
        "scaling a data pipeline to handle a much larger data volume",
        "collaborating with engineers to deploy a trained model",
        "monitoring a deployed model for performance drift over time",
    ],
    "Machine Learning Engineer": [
        "deploying a newly trained model to production",
        "optimizing a model's inference latency for a live service",
        "setting up an automated model training pipeline",
        "debugging a model that underperforms once it reaches production",
        "retraining a model after new data becomes available",
        "integrating a model into an existing application",
        "monitoring a model's performance after deployment",
        "reducing the compute cost of training a large model",
        "handling version control for models and datasets",
        "collaborating with data scientists on feature engineering",
    ],
    "AI Engineer": [
        "integrating a computer vision model into a mobile application",
        "building an API to serve an AI model to other teams",
        "reducing the inference time of a deployed AI model",
        "handling a model that performs poorly on rare edge cases",
        "combining multiple AI models into a single pipeline",
        "shipping an AI feature under a tight product deadline",
        "ensuring an AI system behaves reliably once it is in production",
        "explaining an AI-driven decision to business stakeholders",
        "scaling an AI service to handle a sudden spike in requests",
        "keeping a deployed AI model up to date as new data arrives",
    ],
    "Frontend Developer": [
        "building a responsive UI that must work across many devices",
        "fixing a bug that only appears in one specific browser",
        "improving a page's load performance",
        "integrating the frontend with a newly changed backend API",
        "refactoring a large, legacy frontend codebase",
        "handling state management as an application keeps growing",
        "making an existing interface accessible to screen readers",
        "collaborating with designers on a new feature's implementation",
        "debugging a UI issue reported by only a subset of users",
        "optimizing a component that re-renders far too often",
    ],
    "Backend Developer": [
        "designing a REST API for a brand-new feature",
        "optimizing a database query that has become very slow",
        "responding to a production service outage",
        "scaling an API to handle a large increase in traffic",
        "securing an endpoint that handles sensitive user data",
        "resolving a race condition in concurrent requests",
        "migrating a service from one database to another",
        "integrating a third-party payment gateway",
        "debugging an intermittent server error in production",
        "designing a backend system for high availability",
    ],
    "Full Stack Developer": [
        "building a new feature end-to-end, from database to UI",
        "coordinating frontend and backend changes for a single release",
        "fixing a bug that spans both the client and the server",
        "designing a database schema for a new module",
        "improving performance across the entire application stack",
        "adding authentication consistently across frontend and backend",
        "handling a production incident that affects the whole application",
        "onboarding a new developer onto an unfamiliar codebase",
        "deciding between server-side and client-side rendering",
        "planning a migration to a different framework",
    ],
    "Data Analyst": [
        "building a dashboard that leadership will rely on weekly",
        "cleaning inconsistent data pulled from multiple sources",
        "explaining a surprising trend that shows up in the data",
        "prioritizing several urgent, competing data requests at once",
        "validating a report before it goes out to stakeholders",
        "automating a repetitive manual reporting process",
        "reconciling conflicting numbers from two different systems",
        "presenting data insights to a non-technical audience",
        "choosing the right chart type for a particular dataset",
        "responding to a stakeholder who disagrees with your analysis",
    ],
    "Data Engineer": [
        "building a data pipeline for a brand-new data source",
        "fixing a data pipeline that failed overnight in production",
        "optimizing an ETL job that has become too slow",
        "designing a data warehouse schema for a new domain",
        "ensuring data quality across several interdependent pipelines",
        "migrating existing data infrastructure to the cloud",
        "handling an unannounced schema change from an upstream system",
        "scaling a pipeline to handle a much larger data volume",
        "setting up monitoring and alerting for a critical pipeline",
        "collaborating with data scientists on their data requirements",
    ],
    "DevOps Engineer": [
        "setting up a CI/CD pipeline for a new project",
        "responding to a production outage in the middle of the night",
        "automating a deployment process that is still done manually",
        "managing secrets and credentials securely across environments",
        "scaling infrastructure quickly to handle a sudden traffic spike",
        "rolling back a bad deployment as fast as possible",
        "improving deployment frequency without sacrificing stability",
        "containerizing a legacy application",
        "setting up monitoring and alerting for a newly launched service",
        "coordinating a zero-downtime migration",
    ],
    "Cloud Engineer": [
        "migrating an on-premise application to the cloud",
        "designing a cost-efficient cloud architecture for a new product",
        "responding to an unexpected spike in monthly cloud costs",
        "setting up auto-scaling for a customer-facing service",
        "securing cloud infrastructure against unauthorized access",
        "designing a disaster-recovery plan for a critical system",
        "troubleshooting a networking issue between two cloud services",
        "automating infrastructure provisioning with code",
        "planning a multi-region deployment for reliability",
        "optimizing cloud storage usage to reduce waste",
    ],
    "Cybersecurity Analyst": [
        "responding to a suspected security breach",
        "investigating a phishing attempt reported by an employee",
        "performing a vulnerability assessment on a new system",
        "hardening a server against common attack vectors",
        "explaining a security risk in plain terms to non-technical management",
        "triaging a SIEM alert that could be a false positive",
        "designing an incident response plan for the organization",
        "reviewing a new application for security flaws before launch",
        "balancing security requirements against a tight business deadline",
        "responding to an active ransomware incident",
    ],
    "Mobile App Developer": [
        "building a feature that must work well on both iOS and Android",
        "fixing a crash that only happens on certain devices",
        "optimizing an app's battery and memory usage",
        "handling offline functionality inside a mobile app",
        "publishing an app update to the app stores",
        "integrating push notifications into an existing app",
        "improving an app's cold-start time",
        "handling many different screen sizes and resolutions",
        "debugging an issue reported by only a small group of users",
        "planning a migration to a different mobile framework",
    ],
    "Software Tester (QA Engineer)": [
        "designing test cases for a brand-new feature",
        "finding a critical bug close to a release deadline",
        "automating a test suite that is still run manually",
        "handling a bug that cannot be reproduced consistently",
        "prioritizing which tests to run under a strict time limit",
        "collaborating with developers to reproduce and fix a defect",
        "testing an application's behavior under heavy load",
        "deciding whether a build is truly ready for release",
        "improving test coverage on a large legacy application",
        "reporting a critical defect clearly to stakeholders",
    ],
    "Business Analyst": [
        "gathering requirements from stakeholders with conflicting needs",
        "documenting a complex, cross-team business process",
        "translating business requirements into technical specifications",
        "presenting a project's expected ROI to leadership",
        "handling scope creep during an ongoing project",
        "resolving a disagreement between business and technical teams",
        "using data to support a business recommendation",
        "creating a proposal for a process improvement",
        "managing stakeholder expectations during an unavoidable delay",
        "validating that a delivered feature truly meets the business need",
    ],
    "UI/UX Designer": [
        "designing a user flow for a brand-new feature",
        "conducting user research ahead of a redesign",
        "reconciling conflicting stakeholder feedback on a design",
        "creating a design system for consistency across products",
        "testing a prototype with real users",
        "balancing visual polish against usability constraints",
        "redesigning a feature after seeing low user engagement",
        "working closely with developers so a design ships accurately",
        "defending a design decision a stakeholder disagrees with",
        "improving the accessibility of an existing design",
    ],
}

# ------------------------------------------------------------------------------
# SCENARIO TEMPLATES
# First 3 -> Easy, next 3 -> Medium, last 2 -> Hard (see _difficulty_band).
# Combined with the 10 role contexts above => 80 scenario questions/role,
# split 30 / 30 / 20 across Easy / Medium / Hard.
# ------------------------------------------------------------------------------
SCENARIO_TEMPLATES = [
    "Imagine you are {context}. What would your first three steps be?",
    "You have just started {context}. How would you make sure you're solving the right problem?",
    "A new team member asks you to explain your approach to {context}. What would you tell them?",
    "While {context}, a teammate pushes back on your approach in front of others. How do you respond?",
    "You are {context}, but a stakeholder keeps changing requirements halfway through. How do you manage it?",
    "Two colleagues disagree about the right way of {context}. As the person responsible, how would you resolve it?",
    "You realize close to a deadline that {context} will not be finished on time and the impact is significant. What do you do?",
    "You are {context} for a high-visibility project, and midway through you discover the original plan has a serious flaw that nobody has noticed yet. Walk me through exactly how you would handle it.",
]


def _difficulty_band(template_index):
    """Map a SCENARIO_TEMPLATES index to its difficulty band."""
    if template_index < 3:
        return "Easy"
    if template_index < 6:
        return "Medium"
    return "Hard"


# ------------------------------------------------------------------------------
# TECHNICAL QUESTION TEMPLATES (per difficulty)
# ------------------------------------------------------------------------------
TECHNICAL_TEMPLATES = {
    "Easy": [
        "What is {skill} and why is it commonly used in real-world projects?",
        "How would you explain {skill} in simple terms to someone new to the field?",
        "What problem does {skill} help solve?",
        "What are the main features or benefits of {skill}?",
        "Name one advantage and one limitation of {skill}.",
        "In what kind of project would you choose to use {skill}?",
    ],
    "Medium": [
        "Describe a project where you used {skill}. What was your specific contribution?",
        "How does {skill} compare to similar alternatives you have worked with?",
        "Walk me through how you would set up or configure {skill} for a new project.",
        "What best practices do you follow when working with {skill}?",
        "How do you test or validate work that involves {skill}?",
        "What common mistakes do people make when using {skill}, and how do you avoid them?",
    ],
    "Hard": [
        "Design a solution using {skill} for a system that needs to scale to a large number of users. What trade-offs would you consider?",
        "Describe a difficult bug or performance issue you faced while using {skill}, and how you diagnosed and resolved it.",
        "How would you optimize a system built with {skill} for both performance and long-term maintainability?",
        "If {skill} were suddenly unavailable in production, what alternative approach would you use, and why?",
        "How do you decide when {skill} is the right choice versus another technology for a given requirement?",
        "Explain an advanced or lesser-known aspect of {skill} and describe a scenario where it becomes essential.",
    ],
}

# ------------------------------------------------------------------------------
# HR QUESTION BANK -- role-agnostic (career readiness / behavioral questions
# apply the same way regardless of the target role), tagged with a topic
# (used by the evaluator) and a difficulty.
# ------------------------------------------------------------------------------
HR_QUESTIONS = [
    {"text": "Tell me about yourself and your professional background.", "topic": "introduction", "difficulty": "Easy"},
    {"text": "Why are you interested in this particular career path?", "topic": "motivation", "difficulty": "Easy"},
    {"text": "What do you consider to be your greatest strength?", "topic": "strength", "difficulty": "Easy"},
    {"text": "What is one area you are currently working to improve?", "topic": "weakness", "difficulty": "Easy"},
    {"text": "How do you usually prefer to work: independently, or as part of a team?", "topic": "teamwork", "difficulty": "Easy"},
    {"text": "What motivates you to do your best work?", "topic": "motivation", "difficulty": "Easy"},
    {"text": "How do you keep your technical or professional skills up to date?", "topic": "goals", "difficulty": "Easy"},
    {"text": "Describe your ideal working environment.", "topic": "introduction", "difficulty": "Easy"},
    {"text": "What are you hoping to achieve in the next couple of years of your career?", "topic": "goals", "difficulty": "Easy"},
    {"text": "How do you typically organize your day-to-day work?", "topic": "prioritization", "difficulty": "Easy"},
    {"text": "What do you enjoy most about working in this field?", "topic": "motivation", "difficulty": "Easy"},
    {"text": "How would a former manager or teammate describe working with you?", "topic": "teamwork", "difficulty": "Easy"},
    {"text": "What kind of tasks make you lose track of time because you enjoy them so much?", "topic": "motivation", "difficulty": "Easy"},
    {"text": "How do you make sure you understand what is expected of you before starting a task?", "topic": "communication", "difficulty": "Easy"},
    {"text": "What does good communication look like to you in a work setting?", "topic": "communication", "difficulty": "Easy"},
    {"text": "Tell me about a time you had to work closely with a difficult teammate.", "topic": "teamwork", "difficulty": "Medium"},
    {"text": "Describe a situation where you disagreed with a decision made by your team or manager.", "topic": "conflict", "difficulty": "Medium"},
    {"text": "Tell me about a time you had to learn a new skill quickly to complete a task.", "topic": "adaptability", "difficulty": "Medium"},
    {"text": "Describe a time you received critical feedback. How did you respond to it?", "topic": "feedback", "difficulty": "Medium"},
    {"text": "Tell me about a time you had to manage multiple priorities at once.", "topic": "prioritization", "difficulty": "Medium"},
    {"text": "Describe a time you took the initiative on something without being asked.", "topic": "leadership", "difficulty": "Medium"},
    {"text": "Tell me about a time you had to explain something technical to a non-technical person.", "topic": "communication", "difficulty": "Medium"},
    {"text": "Describe a situation where your plans changed suddenly and you had to adapt.", "topic": "adaptability", "difficulty": "Medium"},
    {"text": "Tell me about a time you had to work under a tight deadline.", "topic": "pressure", "difficulty": "Medium"},
    {"text": "Describe a time you helped resolve a disagreement between two other people.", "topic": "conflict", "difficulty": "Medium"},
    {"text": "Tell me about a project you are especially proud of and why.", "topic": "introduction", "difficulty": "Medium"},
    {"text": "How do you handle a situation where you don't know the answer to something you're expected to know?", "topic": "adaptability", "difficulty": "Medium"},
    {"text": "Describe a time you had to give feedback to someone else. How did you approach it?", "topic": "feedback", "difficulty": "Medium"},
    {"text": "Tell me about a time you went above and beyond what was expected of you.", "topic": "motivation", "difficulty": "Medium"},
    {"text": "How do you decide what to prioritize when everything feels urgent?", "topic": "prioritization", "difficulty": "Medium"},
    {"text": "Tell me about the biggest professional failure or mistake you've made, and what you learned from it.", "topic": "failure", "difficulty": "Hard"},
    {"text": "Describe a time you had to make a difficult decision with incomplete information.", "topic": "pressure", "difficulty": "Hard"},
    {"text": "Tell me about a time you had to push back on a request from someone more senior than you.", "topic": "conflict", "difficulty": "Hard"},
    {"text": "Describe a time you had to lead a team or project through a significant setback.", "topic": "leadership", "difficulty": "Hard"},
    {"text": "Tell me about a time your work was criticized publicly. How did you handle it in the moment?", "topic": "feedback", "difficulty": "Hard"},
    {"text": "Describe an ethical dilemma you faced professionally, and how you approached it.", "topic": "ethics", "difficulty": "Hard"},
    {"text": "Tell me about a time you had to deliver bad news to a stakeholder or client.", "topic": "communication", "difficulty": "Hard"},
    {"text": "Describe a time you completely changed your opinion after hearing another perspective.", "topic": "adaptability", "difficulty": "Hard"},
    {"text": "Where do you see yourself professionally in five years, and what would need to happen for you to get there?", "topic": "goals", "difficulty": "Hard"},
    {"text": "Tell me about a time you had to say no to a request, and how you handled the conversation.", "topic": "prioritization", "difficulty": "Hard"},
    {"text": "Describe a time you had to hold a teammate accountable for missed work without damaging the relationship.", "topic": "leadership", "difficulty": "Hard"},
    {"text": "Tell me about the most complex problem you have solved so far in your career or studies.", "topic": "introduction", "difficulty": "Hard"},
]

HR_TOPIC_KEYWORDS = {
    "introduction": ["experience", "background", "passion", "career", "studied", "worked on"],
    "strength": ["strength", "good at", "excel", "strong", "best at"],
    "weakness": ["weakness", "improve", "working on", "struggle", "area of growth"],
    "teamwork": ["team", "collaborat", "together", "group", "colleague"],
    "conflict": ["disagree", "conflict", "resolve", "compromise", "different opinion", "push back"],
    "leadership": ["lead", "mentor", "guide", "ownership", "initiative", "responsib"],
    "failure": ["fail", "mistake", "learned", "wrong", "setback"],
    "motivation": ["motivat", "passion", "drive", "interest", "enjoy", "excite"],
    "pressure": ["deadline", "pressure", "stress", "urgent", "time constraint"],
    "communication": ["communicat", "explain", "present", "clarify", "simple terms"],
    "adaptability": ["adapt", "change", "flexible", "new situation", "quickly learn"],
    "feedback": ["feedback", "criticism", "review", "improve", "constructive"],
    "goals": ["goal", "future", "five years", "growth", "plan", "aspire"],
    "ethics": ["ethic", "honest", "integrity", "confidential", "right thing"],
    "prioritization": ["priorit", "urgent", "important", "manage time", "focus on"],
}

STAR_KEYWORDS = ["situation", "task", "action", "result", "outcome", "so i", "i decided", "in the end"]

GENERIC_PROBLEM_SOLVING_KEYWORDS = [
    "prioriti", "communicat", "stakeholder", "root cause", "escalate", "mitigat",
    "plan", "risk", "impact", "trade-off", "collaborat", "document",
]

_STOPWORDS = {
    "a", "an", "the", "and", "or", "to", "for", "of", "in", "on", "with", "at",
    "your", "you", "that", "this", "into", "than", "is", "are", "be", "will",
    "new", "very", "close", "as", "it", "an", "an", "based",
}


def make_id(text):
    """Stable short id for a question string (used for dedup / session tracking)."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


def get_technical_skill_pool(role, skill_category_map, role_skill_map, soft_skills_category="Soft_Skills"):
    """
    Build the technical skill vocabulary for `role`: the role's ideal skills
    (minus soft skills) unioned with every skill belonging to the technical
    categories associated with that role.
    """
    pool = set()

    for skill in role_skill_map.get(role, []):
        if skill_category_map.get(skill) != soft_skills_category:
            pool.add(skill)

    relevant_categories = ROLE_CATEGORY_MAP.get(role, [])
    for skill, category in skill_category_map.items():
        if category in relevant_categories:
            pool.add(skill)

    return sorted(pool)


def _build_technical_questions(role, skill_pool, difficulty):
    templates = TECHNICAL_TEMPLATES[difficulty]
    questions = []
    for skill in skill_pool:
        for template in templates:
            text = template.format(skill=skill)
            questions.append({
                "id": make_id(text),
                "text": text,
                "category": "Technical",
                "difficulty": difficulty,
                "role": role,
                "skill": skill,
                "topic": None,
            })
    return questions


def _build_hr_questions(difficulty):
    return [
        {
            "id": make_id(q["text"]),
            "text": q["text"],
            "category": "HR",
            "difficulty": q["difficulty"],
            "role": None,
            "skill": None,
            "topic": q["topic"],
        }
        for q in HR_QUESTIONS
        if q["difficulty"] == difficulty
    ]


def _build_scenario_questions(role, difficulty):
    contexts = ROLE_SCENARIO_CONTEXTS.get(role, [])
    questions = []
    for idx, template in enumerate(SCENARIO_TEMPLATES):
        if _difficulty_band(idx) != difficulty:
            continue
        for context in contexts:
            text = template.format(context=context, role=role)
            questions.append({
                "id": make_id(text),
                "text": text,
                "category": "Scenario",
                "difficulty": difficulty,
                "role": role,
                "skill": None,
                "topic": context,
            })
    return questions


def get_question_bank(role, difficulty, skill_category_map, role_skill_map):
    """
    Return the FULL question bank for `role` at `difficulty`, split by
    category. Every role at every difficulty is guaranteed (by construction)
    to have at least 50 Technical, 20 HR (shared bank), and 20 Scenario
    questions available across the three difficulties combined.
    """
    skill_pool = get_technical_skill_pool(role, skill_category_map, role_skill_map)
    return {
        "Technical": _build_technical_questions(role, skill_pool, difficulty),
        "HR": _build_hr_questions(difficulty),
        "Scenario": _build_scenario_questions(role, difficulty),
    }


def get_bank_stats(role, skill_category_map, role_skill_map):
    """Total available question counts per category, across all difficulties."""
    stats = {"Technical": 0, "HR": 0, "Scenario": 0}
    for difficulty in ("Easy", "Medium", "Hard"):
        bank = get_question_bank(role, difficulty, skill_category_map, role_skill_map)
        for category, questions in bank.items():
            stats[category] += len(questions)
    return stats


def _split_counts(total):
    """Split `total` questions across Technical / HR / Scenario (roughly 50/25/25)."""
    if total <= 0:
        return 0, 0, 0
    hr = max(1, total // 4)
    scenario = max(1, total // 4)
    technical = max(1, total - hr - scenario)
    return technical, hr, scenario


def generate_question_set(role, difficulty, num_questions, skill_category_map, role_skill_map, exclude_ids=None):
    """
    Generate a fresh, randomized mix of Technical / HR / Scenario questions
    for `role` at `difficulty`. Calling this again returns a different set
    (random.sample re-shuffles each call), which satisfies "questions should
    be different every time".
    """
    exclude_ids = exclude_ids or set()
    bank = get_question_bank(role, difficulty, skill_category_map, role_skill_map)

    tech_count, hr_count, scenario_count = _split_counts(num_questions)

    def sample(pool, count):
        available = [q for q in pool if q["id"] not in exclude_ids]
        if len(available) < count:
            available = pool  # fall back to full pool if exclusions shrink it too much
        count = min(count, len(available))
        return random.sample(available, count) if available else []

    selected = (
        sample(bank["Technical"], tech_count)
        + sample(bank["HR"], hr_count)
        + sample(bank["Scenario"], scenario_count)
    )

    # If any category came up short, top up from the largest remaining pool.
    shortfall = num_questions - len(selected)
    if shortfall > 0:
        chosen_ids = {q["id"] for q in selected}
        leftovers = [
            q for cat in bank.values() for q in cat
            if q["id"] not in chosen_ids and q["id"] not in exclude_ids
        ]
        random.shuffle(leftovers)
        selected += leftovers[:shortfall]

    random.shuffle(selected)
    return selected


# ------------------------------------------------------------------------------
# AI ANSWER EVALUATOR
# ------------------------------------------------------------------------------
def _word_count(text):
    return len(re.findall(r"[A-Za-z0-9']+", text))


def _contains_any(text_lower, keywords):
    return any(k in text_lower for k in keywords)


def _context_keywords(context_phrase):
    words = re.findall(r"[a-zA-Z]+", context_phrase.lower())
    return [w for w in words if len(w) > 3 and w not in _STOPWORDS]


def evaluate_answer(question, answer_text):
    """
    Rule-based "AI" evaluation of a free-text interview answer.

    Returns a dict with:
        score          : float 0-10
        rating         : short label for the score
        strengths      : list[str]
        missing        : list[str]
        improvements   : list[str]
        ideal_answer   : str (dynamically composed model answer)
    """
    answer_text = (answer_text or "").strip()
    word_count = _word_count(answer_text)
    text_lower = answer_text.lower()

    if word_count == 0:
        return {
            "score": 0.0,
            "rating": "No Answer",
            "strengths": [],
            "missing": ["No answer was provided."],
            "improvements": ["Attempt an answer, even a partial one -- interviewers value effort and reasoning over silence."],
            "ideal_answer": _build_ideal_answer(question),
        }

    strengths = []
    missing = []

    # ---- Length / depth component (max 3) ----
    if word_count < 10:
        length_score = 0.5
        missing.append("The answer is very short -- there isn't enough detail to judge depth of knowledge.")
    elif word_count < 25:
        length_score = 1.5
        missing.append("The answer could be developed further with more supporting detail.")
    elif word_count <= 130:
        length_score = 3.0
        strengths.append("Good, well-proportioned length -- detailed without rambling.")
    else:
        length_score = 2.2
        strengths.append("Thorough answer.")
        missing.append("The answer runs long -- in a real interview, aim to be a little more concise.")

    # ---- Relevance / keyword component (max 3) ----
    relevance_score = 0.0
    if question["category"] == "Technical":
        skill_lower = (question["skill"] or "").lower()
        if skill_lower and skill_lower in text_lower:
            relevance_score += 2.0
            strengths.append(f"Directly addressed {question['skill']} rather than answering in generalities.")
        else:
            missing.append(f"The answer doesn't clearly reference {question['skill']} by name -- be explicit about the technology being discussed.")
        if _contains_any(text_lower, ["for example", "e.g.", "in my project", "instance", "when i", "i built", "i worked on"]):
            relevance_score += 1.0
            strengths.append("Backed the answer with a concrete example.")
        else:
            missing.append("No concrete example or project reference was given.")
    elif question["category"] == "HR":
        topic_keywords = HR_TOPIC_KEYWORDS.get(question["topic"], [])
        if _contains_any(text_lower, topic_keywords):
            relevance_score += 1.5
            strengths.append("Answer stayed on-topic and addressed what was actually asked.")
        else:
            missing.append("The answer could tie back more directly to the specific question asked.")
        if _contains_any(text_lower, STAR_KEYWORDS) or _contains_any(text_lower, ["when i", "i was", "my team", "the result", "as a result"]):
            relevance_score += 1.5
            strengths.append("Used a story-driven structure (situation/action/result), which is exactly what interviewers look for.")
        else:
            missing.append("Consider structuring the answer as a short story: what was the situation, what did you do, and what was the result?")
    else:  # Scenario
        context_kw = _context_keywords(question.get("topic") or "")
        if _contains_any(text_lower, context_kw):
            relevance_score += 1.5
            strengths.append("Engaged directly with the specifics of the scenario rather than answering generically.")
        else:
            missing.append("The answer feels generic -- tie it more closely to the specific situation described.")
        if _contains_any(text_lower, GENERIC_PROBLEM_SOLVING_KEYWORDS):
            relevance_score += 1.5
            strengths.append("Demonstrated a structured, methodical approach to problem-solving.")
        else:
            missing.append("Mention how you'd prioritize, communicate with stakeholders, or manage risk -- interviewers want to see your process, not just the outcome.")

    # ---- Reasoning / structure component (max 2) ----
    reasoning_score = 0.0
    if _contains_any(text_lower, ["because", "therefore", "as a result", "since", "which meant", "so that"]):
        reasoning_score += 1.0
        strengths.append("Explained the reasoning behind decisions, not just what was done.")
    else:
        missing.append("Explain *why* you made the choices you describe, not only *what* you did.")
    if _contains_any(text_lower, ["first", "second", "then", "next", "finally", "after that"]):
        reasoning_score += 1.0
        strengths.append("Answer followed a clear, logical sequence.")

    # ---- Evidence / metrics component (max 2) ----
    evidence_score = 0.0
    if re.search(r"\d", answer_text) or _contains_any(text_lower, ["percent", "%", "reduced", "increased", "improved", "faster", "fewer"]):
        evidence_score += 2.0
        strengths.append("Quantified the impact of the work, which makes the answer far more convincing.")
    else:
        missing.append("Where possible, add a measurable outcome (e.g., a percentage, time saved, or scale) to make the impact concrete.")

    # ---- Hedging penalty ----
    hedge_count = sum(text_lower.count(h) for h in ["i think", "maybe", "not sure", "probably", "i guess", "kind of"])
    penalty = 0.0
    if hedge_count >= 2:
        penalty = 1.0
        missing.append("Try to speak with more confidence -- phrases like 'I think' or 'not sure' repeated often can undercut a strong answer.")

    raw_score = length_score + relevance_score + reasoning_score + evidence_score - penalty
    score = round(max(0.0, min(10.0, raw_score)), 1)

    improvements = _improvements_from_missing(missing)

    return {
        "score": score,
        "rating": _score_rating(score),
        "strengths": strengths or ["Answer was received and addresses the question."],
        "missing": missing,
        "improvements": improvements,
        "ideal_answer": _build_ideal_answer(question),
    }


def _score_rating(score):
    if score >= 8.5:
        return "Excellent"
    if score >= 7.0:
        return "Strong"
    if score >= 5.0:
        return "Adequate"
    if score >= 3.0:
        return "Needs Work"
    return "Weak"


def _improvements_from_missing(missing):
    """Turn the raw 'missing' notes into a short, prioritized improvement list."""
    if not missing:
        return ["Keep answering with this level of structure, evidence, and confidence."]
    # De-duplicate while preserving order, cap at 4 actionable tips.
    seen = set()
    tips = []
    for m in missing:
        if m not in seen:
            seen.add(m)
            tips.append(m)
    return tips[:4]


def _build_ideal_answer(question):
    """Dynamically compose a model-answer scaffold tailored to this question."""
    if question["category"] == "Technical":
        skill = question["skill"]
        return (
            f"A strong answer would clearly define {skill} and the problem it solves, then walk through a "
            f"specific project where you applied it -- for example, 'In my project, I used {skill} to ...' -- "
            f"naming the concrete role it played. It would mention a measurable outcome (e.g., improved "
            f"performance, reduced errors, or faster delivery), briefly compare {skill} with an alternative to "
            f"show depth of understanding, and end by noting a best practice or lesson learned from using it."
        )
    if question["category"] == "HR":
        topic = question["topic"]
        return (
            f"A strong answer follows a brief story arc: set up the situation and task related to '{topic}' in "
            "one or two sentences, describe the specific action you personally took (using 'I', not just 'we'), "
            "and close with the measurable result and what you learned from it. Keep it concise, stay honest "
            "and specific, and tie the story back to a quality relevant to the role you're applying for."
        )
    context = question.get("topic") or "the situation described"
    return (
        f"A strong answer addresses the specifics of {context} directly rather than answering generically. "
        "It would explain how you'd clarify the real problem first, outline a short, prioritized plan of "
        "action, mention how you'd communicate with stakeholders or teammates along the way, call out the "
        "key risk or trade-off you're managing, and describe how you would confirm the outcome was successful."
    )


# ------------------------------------------------------------------------------
# MOCK INTERVIEW AGGREGATION
# ------------------------------------------------------------------------------
def aggregate_mock_interview(history):
    """
    Aggregate a list of {question, answer, evaluation} rounds into final
    Mock Interview scores.

    Returns dict with:
        interview_score        (0-100)
        technical_score        (0-100)
        communication_score    (0-100)
        confidence_score       (0-100)
        readiness_percent      (0-100)
        readiness_label        (str)
        rounds_completed       (int)
    """
    if not history:
        return {
            "interview_score": 0.0,
            "technical_score": 0.0,
            "communication_score": 0.0,
            "confidence_score": 0.0,
            "readiness_percent": 0.0,
            "readiness_label": "No Rounds Completed",
            "rounds_completed": 0,
        }

    all_scores = [r["evaluation"]["score"] for r in history]
    interview_score = round((sum(all_scores) / len(all_scores)) * 10, 1)

    technical_rounds = [r["evaluation"]["score"] for r in history if r["question"]["category"] == "Technical"]
    technical_score = round((sum(technical_rounds) / len(technical_rounds)) * 10, 1) if technical_rounds else interview_score

    communication_rounds = [
        r["evaluation"]["score"] for r in history if r["question"]["category"] in ("HR", "Scenario")
    ]
    communication_score = round((sum(communication_rounds) / len(communication_rounds)) * 10, 1) if communication_rounds else interview_score

    # Confidence: rewards longer, assertive, low-hedging answers across all rounds.
    confidence_points = []
    for r in history:
        answer = (r["answer"] or "").lower()
        wc = _word_count(answer)
        hedges = sum(answer.count(h) for h in ["i think", "maybe", "not sure", "probably", "i guess"])
        point = 6.0
        if wc >= 25:
            point += 2.0
        if wc >= 60:
            point += 1.0
        if re.search(r"\d", answer):
            point += 1.0
        point -= hedges * 1.5
        confidence_points.append(max(0.0, min(10.0, point)))
    confidence_score = round((sum(confidence_points) / len(confidence_points)) * 10, 1)

    readiness_percent = round(
        0.40 * interview_score + 0.30 * technical_score + 0.20 * communication_score + 0.10 * confidence_score,
        1,
    )
    readiness_percent = min(readiness_percent, 100.0)

    if readiness_percent >= 80:
        label = "Interview Ready"
    elif readiness_percent >= 60:
        label = "Nearly Ready -- Minor Polish Needed"
    elif readiness_percent >= 40:
        label = "Developing -- Keep Practicing"
    else:
        label = "Early Stage -- Focus on Fundamentals"

    return {
        "interview_score": interview_score,
        "technical_score": technical_score,
        "communication_score": communication_score,
        "confidence_score": confidence_score,
        "readiness_percent": readiness_percent,
        "readiness_label": label,
        "rounds_completed": len(history),
    }
