"""
modules/

Feature modules for the AI-Based Intelligent Skill Mapping and Career
Recommendation System. All modules below are fully implemented:

    resume_parser.py      - PDF/DOCX text extraction
    skill_extractor.py    - NLP/keyword-based skill extraction from resume text
    skill_merger.py        - combine manual + resume skills, 3-way breakdown
    predictor.py            - load model & predict career, Top-5 + confidence
    scoring.py              - AI Skill Score, ATS Score, Career Readiness Score,
                              Resume vs Industry Match
    explainability.py       - matched/missing skills, feature importance (XAI)
    skill_gap.py            - category-wise skill gap analysis
    roadmap.py              - personalized learning roadmap for missing skills
    charts.py               - radar chart, confidence bar chart, gap chart
    report_generator.py     - downloadable PDF prediction report
    interview_coach.py       - AI Interview Coach: role-aware question
                              generation (Technical/HR/Scenario), rule-based
                              AI answer evaluation, and mock-interview scoring

Deliberately kept free of Streamlit imports so every module can be unit
tested directly against the real Module 1-4 artifacts without spinning up
the app.
"""
