"""
app.py

Main entry point for the AI-Based Intelligent Skill Mapping and Career
Recommendation System.

This is the final, complete application. Every feature is fully
implemented and wired end-to-end against the real Module 1-4 artifacts:

    - Manual skill selection (category-wise multiselect + live search)
    - Resume upload (PDF/DOCX) with text extraction and skill extraction
    - Manual + resume skill merging with a 3-way breakdown
    - Top-5 career prediction with confidence percentages
    - Explainable AI (matched vs. missing skills, feature-importance drivers)
    - Resume vs Industry Match score per recommended role
    - AI Skill Score, ATS Score, Career Readiness Score
    - Category-wise radar chart
    - Category-wise Skill Gap Analysis for any target role
    - Personalized, phased learning roadmap
    - Downloadable PDF prediction report
    - Robust error handling, loading spinners, and session-state management

Run with:  streamlit run app.py
"""

import streamlit as st

import config
from utils.artifact_loader import verify_artifacts, load_all_artifacts
from utils.helpers import (
    inject_custom_css,
    get_category_counts,
    get_skills_by_category,
    get_supported_roles,
    display_category_name,
    search_skills,
    score_color,
)
from modules.resume_parser import extract_resume_text, ResumeParsingError
from modules.skill_extractor import extract_skills_from_text, get_extraction_summary
from modules.skill_merger import merge_skills
from modules.predictor import predict_careers, PredictionError
from modules.scoring import (
    category_wise_scores,
    ai_skill_score,
    ats_score,
    resume_vs_industry_match,
    career_readiness_score,
    readiness_label,
)
from modules.explainability import explain_recommendation
from modules.skill_gap import analyze_skill_gap
from modules.roadmap import generate_learning_roadmap
from modules.charts import radar_chart, confidence_bar_chart, category_gap_chart
from modules.report_generator import generate_pdf_report
from modules.interview_coach import (
    get_technical_skill_pool,
    get_bank_stats,
    generate_question_set,
    evaluate_answer,
    aggregate_mock_interview,
)

# ------------------------------------------------------------------------------
# PAGE CONFIG (must be the first Streamlit call)
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon=config.APP_ICON,
    layout=config.APP_LAYOUT,
    initial_sidebar_state="expanded",
)

inject_custom_css()

# ------------------------------------------------------------------------------
# ARTIFACT VALIDATION & LOADING
# Fail fast with a clear, actionable message rather than a confusing
# mid-page crash if models/ is missing files or something got corrupted.
# ------------------------------------------------------------------------------
is_valid, validation_errors, manifest = verify_artifacts()

if not is_valid:
    st.markdown(
        f"""<div class="cc-header">
        <h1>{config.APP_ICON} {config.APP_TITLE}</h1>
        <p>{config.APP_SUBTITLE}</p>
        </div>""",
        unsafe_allow_html=True,
    )
    st.error(
        "The application could not start because one or more required model "
        "artifacts are missing or invalid. Copy the complete `exported_models/` "
        "folder produced by Module 4 into `streamlit_app/models/` and reload."
    )
    with st.expander("Show validation details", expanded=True):
        for err in validation_errors:
            st.write(f"- {err}")
    st.stop()

artifacts = load_all_artifacts()

model = artifacts["model"]
vectorizer = artifacts["vectorizer"]
label_encoder = artifacts["label_encoder"]
master_skills = artifacts["master_skills"]
skill_category_map = artifacts["skill_category_map"]
role_skill_map = artifacts["role_skill_map"]
feature_importance = artifacts["feature_importance"]

# ------------------------------------------------------------------------------
# SESSION STATE DEFAULTS
# ------------------------------------------------------------------------------
if "manual_skills" not in st.session_state:
    st.session_state.manual_skills = []
if "resume_skills" not in st.session_state:
    st.session_state.resume_skills = []
if "merged_skills" not in st.session_state:
    st.session_state.merged_skills = []
if "prediction_results" not in st.session_state:
    st.session_state.prediction_results = None
if "resume_text" not in st.session_state:
    st.session_state.resume_text = ""
if "last_resume_filename" not in st.session_state:
    st.session_state.last_resume_filename = None
if "resume_parse_error" not in st.session_state:
    st.session_state.resume_parse_error = None
if "gap_selected_role" not in st.session_state:
    st.session_state.gap_selected_role = None

# ---- AI Interview Coach session state (fully independent of the above) ----
if "interview_role" not in st.session_state:
    st.session_state.interview_role = None
if "interview_generated_questions" not in st.session_state:
    st.session_state.interview_generated_questions = []
if "interview_eval_results" not in st.session_state:
    st.session_state.interview_eval_results = {}
if "mock_active" not in st.session_state:
    st.session_state.mock_active = False
if "mock_role" not in st.session_state:
    st.session_state.mock_role = None
if "mock_difficulty" not in st.session_state:
    st.session_state.mock_difficulty = "Medium"
if "mock_questions" not in st.session_state:
    st.session_state.mock_questions = []
if "mock_index" not in st.session_state:
    st.session_state.mock_index = 0
if "mock_history" not in st.session_state:
    st.session_state.mock_history = []
if "mock_total_rounds" not in st.session_state:
    st.session_state.mock_total_rounds = 5
if "mock_current_evaluation" not in st.session_state:
    st.session_state.mock_current_evaluation = None
if "mock_finished" not in st.session_state:
    st.session_state.mock_finished = False

CATEGORY_SKILLS = get_skills_by_category(master_skills, skill_category_map)

# ------------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ------------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f'<div class="cc-sidebar-title">{config.APP_ICON} {config.APP_TITLE}</div>',
        unsafe_allow_html=True,
    )
    st.caption(config.APP_SUBTITLE)
    st.divider()

    page = st.radio("Navigate", config.NAV_PAGES, label_visibility="collapsed")

    st.divider()
    st.caption(f"Version {config.APP_VERSION}")
    st.caption(
        f"Model: Random Forest \u00b7 {len(label_encoder.classes_)} roles \u00b7 "
        f"{len(master_skills)} skills"
    )
    if st.session_state.merged_skills:
        st.divider()
        st.caption(f"Current profile: **{len(st.session_state.merged_skills)}** skills selected")


# ==============================================================================
# PAGE: HOME
# ==============================================================================
def render_home():
    st.markdown(
        f"""<div class="cc-header">
        <h1>{config.APP_ICON} {config.APP_TITLE}</h1>
        <p>{config.APP_SUBTITLE}</p>
        </div>""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="cc-section-title">How It Works</div>', unsafe_allow_html=True)

    steps = [
        ("Enter your skills", "Pick skills manually from the category-organized list, "
                               "and/or upload your resume (PDF/DOCX) for automatic extraction."),
        ("Skills are merged", "Manually entered and resume-extracted skills are combined "
                               "and de-duplicated into one final skill profile."),
        ("The model predicts", "A trained Random Forest model scores your profile against "
                                "15 career roles and returns the Top-5 matches with confidence %."),
        ("You see why", "Explainable AI shows matched vs. missing skills for each "
                         "recommended role, plus a Resume vs Industry Match score."),
        ("You get a roadmap", "Skill-gap analysis, category-wise radar chart, and a learning "
                               "roadmap show exactly what to learn next -- downloadable as a PDF."),
    ]
    for i, (title, desc) in enumerate(steps, start=1):
        st.markdown(
            f"""<div class="cc-step">
                <div class="cc-step-number">{i}</div>
                <div class="cc-step-text"><b>{title}.</b> {desc}</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="cc-section-title">System Status</div>', unsafe_allow_html=True)

    category_counts = get_category_counts(master_skills, skill_category_map)
    supported_roles = get_supported_roles(label_encoder)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="cc-card"><h3>Skills Tracked</h3><p>{len(master_skills)}</p></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="cc-card"><h3>Career Roles</h3><p>{len(supported_roles)}</p></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="cc-card"><h3>Skill Categories</h3><p>{len(category_counts)}</p></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            '<div class="cc-card"><h3>Model</h3><p style="font-size:1.15rem;">Random Forest</p></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="cc-section-title">Skills by Category</div>', unsafe_allow_html=True)
    chart_data = {
        display_category_name(cat): count
        for cat, count in category_counts.items()
    }
    st.bar_chart(chart_data)

    st.markdown('<div class="cc-section-title">Supported Career Roles</div>', unsafe_allow_html=True)
    role_cols = st.columns(3)
    for i, role in enumerate(supported_roles):
        with role_cols[i % 3]:
            st.markdown(f"- {role}")

    st.markdown('<div class="cc-section-title">Get Started</div>', unsafe_allow_html=True)
    st.info("Head to the **Skill Input** page in the sidebar to enter your skills or upload your resume.")

    st.markdown(
        f"""<div class="cc-footer">
        {config.APP_TITLE} v{config.APP_VERSION} &middot;
        Trained on a Random Forest classifier &middot;
        Artifacts validated against Module 4 manifest ({len(manifest['artifacts'])} files, SHA-256 verified)
        </div>""",
        unsafe_allow_html=True,
    )


# ==============================================================================
# PAGE: SKILL INPUT
# ==============================================================================
def render_skill_input():
    st.markdown(
        """<div class="cc-header">
        <h1>Skill Input</h1>
        <p>Select skills manually and/or upload your resume</p>
        </div>""",
        unsafe_allow_html=True,
    )

    # ---- 1. Manual skill selection: search ----
    st.markdown('<div class="cc-section-title">Manual Skill Selection</div>', unsafe_allow_html=True)
    st.caption("Search for a specific skill, or browse and select by category below.")

    search_query = st.text_input("Search skills", placeholder="e.g. Python, Docker, Figma...")
    search_matches = search_skills(master_skills, search_query)

    search_selected = []
    if search_query.strip():
        if search_matches:
            existing_selection = [s for s in st.session_state.manual_skills if s in search_matches]
            search_selected = st.multiselect(
                f"Matches for '{search_query.strip()}' ({len(search_matches)} found)",
                options=search_matches,
                default=existing_selection,
                key="search_result_select",
            )
        else:
            st.warning(f"No skills matching '{search_query.strip()}' in the master skill list.")

    # ---- Category-wise multiselects ----
    with st.expander("Browse skills by category", expanded=not bool(search_query.strip())):
        category_selected_union = []
        tabs = st.tabs([display_category_name(c) for c in CATEGORY_SKILLS.keys()])
        for tab, (category, skills_in_category) in zip(tabs, CATEGORY_SKILLS.items()):
            with tab:
                default_for_category = [
                    s for s in st.session_state.manual_skills if s in skills_in_category
                ]
                chosen = st.multiselect(
                    f"{display_category_name(category)} skills",
                    options=skills_in_category,
                    default=default_for_category,
                    key=f"cat_select_{category}",
                )
                category_selected_union.extend(chosen)

    # Recompute the full manual skill set from every widget's current state.
    manual_union = set(search_selected) | set(category_selected_union)
    st.session_state.manual_skills = sorted(manual_union)

    st.success(f"**{len(st.session_state.manual_skills)}** skill(s) selected manually.")

    # ---- 2. Resume upload ----
    st.markdown('<div class="cc-section-title">Resume Upload</div>', unsafe_allow_html=True)
    st.caption("Upload a PDF or DOCX resume. Skills will be automatically extracted and "
               "combined with your manual selections.")

    uploaded_file = st.file_uploader(
        "Upload resume", type=config.SUPPORTED_RESUME_TYPES, accept_multiple_files=False,
    )

    if uploaded_file is not None:
        file_size_mb = uploaded_file.size / (1024 * 1024)
        if file_size_mb > config.MAX_RESUME_SIZE_MB:
            st.error(
                f"File is {file_size_mb:.1f} MB, which exceeds the "
                f"{config.MAX_RESUME_SIZE_MB} MB limit. Please upload a smaller file."
            )
        elif uploaded_file.name != st.session_state.last_resume_filename:
            with st.spinner("Parsing resume and extracting skills..."):
                try:
                    resume_text = extract_resume_text(uploaded_file, filename=uploaded_file.name)
                    extracted = extract_skills_from_text(resume_text, master_skills)
                    st.session_state.resume_text = resume_text
                    st.session_state.resume_skills = extracted
                    st.session_state.last_resume_filename = uploaded_file.name
                    st.session_state.resume_parse_error = None
                except ResumeParsingError as e:
                    st.session_state.resume_skills = []
                    st.session_state.resume_text = ""
                    st.session_state.last_resume_filename = uploaded_file.name
                    st.session_state.resume_parse_error = str(e)

    if st.session_state.resume_parse_error:
        st.error(f"Could not process resume: {st.session_state.resume_parse_error}")
    elif st.session_state.resume_skills:
        summary = get_extraction_summary(st.session_state.resume_text, st.session_state.resume_skills)
        st.success(
            f"Extracted **{summary['skills_found']}** recognized skill(s) from "
            f"**{st.session_state.last_resume_filename}** ({summary['word_count']} words scanned)."
        )
        with st.expander("View extracted skills and resume text preview"):
            st.write(", ".join(st.session_state.resume_skills))
            st.text_area("Resume text preview", summary["text_preview"], height=150, disabled=True)
        if st.button("Clear resume skills"):
            st.session_state.resume_skills = []
            st.session_state.resume_text = ""
            st.session_state.last_resume_filename = None
            st.session_state.resume_parse_error = None
            st.rerun()

    # ---- 3. Merge manual + resume skills ----
    st.markdown('<div class="cc-section-title">Final Merged Skill Profile</div>', unsafe_allow_html=True)

    merge_result = merge_skills(st.session_state.manual_skills, st.session_state.resume_skills)
    st.session_state.merged_skills = merge_result["merged"]

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            f'<div class="cc-card"><h3>Manual Skills</h3><p>{len(merge_result["manual"])}</p></div>',
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            f'<div class="cc-card"><h3>Resume Skills</h3><p>{len(merge_result["resume"])}</p></div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="cc-card"><h3>Merged Total</h3><p>{len(merge_result["merged"])}</p></div>',
            unsafe_allow_html=True,
        )

    with st.expander("View 3-way skill breakdown"):
        st.write(f"**Only manual ({len(merge_result['only_manual'])}):** "
                 + (", ".join(merge_result["only_manual"]) or "None"))
        st.write(f"**Only resume ({len(merge_result['only_resume'])}):** "
                 + (", ".join(merge_result["only_resume"]) or "None"))
        st.write(f"**In both ({len(merge_result['overlap'])}):** "
                 + (", ".join(merge_result["overlap"]) or "None"))
        st.write(f"**Final merged set ({len(merge_result['merged'])}):** "
                 + (", ".join(merge_result["merged"]) or "None"))

    st.markdown("---")
    if not merge_result["merged"]:
        st.warning("Select at least one skill (manually or via resume upload) to generate recommendations.")
    else:
        if st.button("Generate Career Recommendations", type="primary"):
            with st.spinner("Analyzing your skill profile and generating predictions..."):
                try:
                    st.session_state.prediction_results = predict_careers(
                        st.session_state.merged_skills, vectorizer, model, label_encoder,
                        top_n=config.TOP_N_RECOMMENDATIONS,
                    )
                    st.session_state.gap_selected_role = (
                        st.session_state.prediction_results["predictions"][0]["role"]
                    )
                    st.success("Recommendations generated! Open the **Career Recommendations** "
                               "page from the sidebar to view your results.")
                except PredictionError as e:
                    st.session_state.prediction_results = None
                    st.error(str(e))


# ==============================================================================
# PAGE: CAREER RECOMMENDATIONS
# ==============================================================================
def render_results():
    st.markdown(
        """<div class="cc-header">
        <h1>Career Recommendations</h1>
        <p>Predictions, scores, explanations, and your learning roadmap</p>
        </div>""",
        unsafe_allow_html=True,
    )

    if not st.session_state.merged_skills:
        st.warning(
            "No skills entered yet. Go to the **Skill Input** page, select skills manually "
            "and/or upload a resume, then click **Generate Career Recommendations**."
        )
        return

    if st.session_state.prediction_results is None:
        st.info("Skills are ready but recommendations haven't been generated yet.")
        if st.button("Generate Career Recommendations", type="primary"):
            with st.spinner("Analyzing your skill profile and generating predictions..."):
                try:
                    st.session_state.prediction_results = predict_careers(
                        st.session_state.merged_skills, vectorizer, model, label_encoder,
                        top_n=config.TOP_N_RECOMMENDATIONS,
                    )
                    st.session_state.gap_selected_role = (
                        st.session_state.prediction_results["predictions"][0]["role"]
                    )
                except PredictionError as e:
                    st.error(str(e))
                    return
        else:
            return

    if st.button("Refresh Recommendations (use latest skill selection)"):
        with st.spinner("Re-analyzing your skill profile..."):
            try:
                st.session_state.prediction_results = predict_careers(
                    st.session_state.merged_skills, vectorizer, model, label_encoder,
                    top_n=config.TOP_N_RECOMMENDATIONS,
                )
                st.session_state.gap_selected_role = (
                    st.session_state.prediction_results["predictions"][0]["role"]
                )
            except PredictionError as e:
                st.error(str(e))
                return

    results = st.session_state.prediction_results
    predictions = results["predictions"]
    merged = st.session_state.merged_skills
    top_role = predictions[0]["role"]

    if results["unrecognized_skills"]:
        st.warning(
            f"{len(results['unrecognized_skills'])} entered skill(s) were not recognized by the "
            f"model and were excluded from prediction: " + ", ".join(results["unrecognized_skills"])
        )

    # ---- Top-5 predictions ----
    st.markdown('<div class="cc-section-title">Top Career Role Matches</div>', unsafe_allow_html=True)
    col_chart, col_table = st.columns([3, 2])
    with col_chart:
        st.pyplot(confidence_bar_chart(predictions), use_container_width=True)
    with col_table:
        for i, p in enumerate(predictions, start=1):
            st.markdown(
                f"""<div class="cc-card" style="margin-bottom:0.6rem;">
                <h3>#{i} &middot; {p['role']}</h3><p style="font-size:1.3rem;">{p['confidence']:.1f}%</p>
                </div>""",
                unsafe_allow_html=True,
            )

    # ---- Scores ----
    st.markdown('<div class="cc-section-title">Scores</div>', unsafe_allow_html=True)
    skscore = ai_skill_score(merged, feature_importance)
    atsscore = ats_score(merged, results["recognized_skills"])
    top_match = resume_vs_industry_match(merged, top_role, role_skill_map)
    readiness = career_readiness_score(predictions[0]["confidence"], top_match["match_percent"], skscore)
    r_label = readiness_label(readiness)

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown(
            f'<div class="cc-card"><h3>AI Skill Score</h3>'
            f'<p style="color:{score_color(skscore)};">{skscore:.1f}</p></div>',
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            f'<div class="cc-card"><h3>ATS Score</h3>'
            f'<p style="color:{score_color(atsscore)};">{atsscore:.1f}</p></div>',
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            f'<div class="cc-card"><h3>Resume vs Industry ({top_role})</h3>'
            f'<p style="color:{score_color(top_match["match_percent"])};">{top_match["match_percent"]:.1f}%</p></div>',
            unsafe_allow_html=True,
        )
    with s4:
        st.markdown(
            f'<div class="cc-card"><h3>Career Readiness</h3>'
            f'<p style="color:{score_color(readiness)};">{readiness:.1f}</p>'
            f'<p style="font-size:0.8rem;font-weight:600;color:#5a6472;">{r_label}</p></div>',
            unsafe_allow_html=True,
        )

    # ---- Radar chart ----
    st.markdown('<div class="cc-section-title">Category-wise Skill Coverage</div>', unsafe_allow_html=True)
    cat_scores = category_wise_scores(merged, master_skills, skill_category_map)
    rc1, rc2 = st.columns([2, 3])
    with rc1:
        st.pyplot(radar_chart(cat_scores), use_container_width=True)
    with rc2:
        for category in config.CATEGORY_DISPLAY_ORDER:
            if category not in cat_scores:
                continue
            st.write(f"**{display_category_name(category)}**")
            st.progress(int(cat_scores[category]) / 100 if cat_scores[category] <= 100 else 1.0)

    # ---- Explainable AI per recommended role ----
    st.markdown('<div class="cc-section-title">Why These Roles? (Explainable AI)</div>', unsafe_allow_html=True)
    for p in predictions:
        role = p["role"]
        match = resume_vs_industry_match(merged, role, role_skill_map)
        explanation = explain_recommendation(role, merged, role_skill_map, feature_importance)
        with st.expander(f"{role} -- {p['confidence']:.1f}% confidence \u00b7 "
                          f"{match['match_percent']:.1f}% resume-vs-industry match"):
            st.write(explanation["narrative"])
            ec1, ec2 = st.columns(2)
            with ec1:
                st.markdown(f"**Matched skills ({len(explanation['matched_skills'])})**")
                st.write(", ".join(explanation["matched_skills"]) or "None")
            with ec2:
                st.markdown(f"**Missing skills ({len(explanation['missing_skills'])})**")
                st.write(", ".join(explanation["missing_skills"]) or "None")
            if explanation["top_matched_drivers"]:
                st.caption(
                    "Top influencing skills (highest model feature importance among your matches): "
                    + ", ".join(explanation["top_matched_drivers"])
                )

    # ---- Skill Gap Analysis ----
    st.markdown('<div class="cc-section-title">Category-wise Skill Gap Analysis</div>', unsafe_allow_html=True)
    role_options = [p["role"] for p in predictions]
    default_index = (
        role_options.index(st.session_state.gap_selected_role)
        if st.session_state.gap_selected_role in role_options else 0
    )
    selected_role = st.selectbox(
        "Target role for gap analysis and roadmap", options=role_options, index=default_index,
    )
    st.session_state.gap_selected_role = selected_role

    gap = analyze_skill_gap(selected_role, merged, role_skill_map, skill_category_map)

    gcol1, gcol2 = st.columns([3, 2])
    with gcol1:
        st.pyplot(category_gap_chart(gap["by_category"]), use_container_width=True)
    with gcol2:
        st.markdown(
            f'<div class="cc-card"><h3>Overall Gap Closure</h3>'
            f'<p style="color:{score_color(gap["overall_gap_closure_percent"])};">'
            f'{gap["overall_gap_closure_percent"]:.1f}%</p></div>',
            unsafe_allow_html=True,
        )
        st.write(f"**{gap['total_matched']}** of **{gap['total_ideal_skills']}** ideal skills covered.")
        if gap["fully_covered_categories"]:
            st.write("**Fully covered:** " + ", ".join(display_category_name(c) for c in gap["fully_covered_categories"]))
        if gap["weakest_categories"]:
            st.write("**Weakest areas:** " + ", ".join(
                f"{display_category_name(c)} ({v:.0f}%)" for c, v in gap["weakest_categories"]
            ))

    with st.expander("Full category-by-category breakdown"):
        for category in config.CATEGORY_DISPLAY_ORDER:
            if category not in gap["by_category"] or gap["by_category"][category]["total"] == 0:
                continue
            entry = gap["by_category"][category]
            st.write(f"**{display_category_name(category)}** -- {entry['closure_percent']:.0f}% covered")
            st.write(f"- Matched: {', '.join(entry['matched']) or 'None'}")
            st.write(f"- Missing: {', '.join(entry['missing']) or 'None'}")

    # ---- Learning Roadmap ----
    st.markdown('<div class="cc-section-title">Personalized Learning Roadmap</div>', unsafe_allow_html=True)
    roadmap = generate_learning_roadmap(
        selected_role, gap["by_category"], feature_importance, max_items=config.ROADMAP_MAX_ITEMS,
    )
    if not roadmap["phases"]:
        st.success(f"No skill gaps detected for {selected_role} -- your profile already covers the core skill set!")
    else:
        for phase in roadmap["phases"]:
            st.markdown(f"**{phase['phase']}**")
            for item in phase["items"]:
                st.markdown(f"- **{item['skill']}** _{item['category']}_ -- {item['tip']}")

    # ---- Downloadable PDF report ----
    st.markdown('<div class="cc-section-title">Download Report</div>', unsafe_allow_html=True)
    scores_dict = {
        "ai_skill_score": skscore,
        "ats_score": atsscore,
        "career_readiness_score": readiness,
        "readiness_label": r_label,
    }
    top_role_explanation = explain_recommendation(top_role, merged, role_skill_map, feature_importance)
    try:
        pdf_buffer = generate_pdf_report(
            merged, predictions, scores_dict, top_role_explanation, gap, roadmap, top_match,
        )
        st.download_button(
            label="Download Career Recommendation Report (PDF)",
            data=pdf_buffer,
            file_name=config.REPORT_FILE_NAME,
            mime="application/pdf",
        )
    except Exception as e:
        st.error(f"Could not generate the PDF report: {e}")


# ==============================================================================
# PAGE: AI INTERVIEW COACH
# ==============================================================================
def render_interview_coach():
    st.markdown(
        f"""<div class="cc-header">
        <h1>{config.NAV_INTERVIEW}</h1>
        <p>Role-aware interview questions, AI answer evaluation, and a full mock interview -- built on your predicted career role</p>
        </div>""",
        unsafe_allow_html=True,
    )

    supported_roles = get_supported_roles(label_encoder)

    # ---- Determine the role to prep for: predicted role takes priority ----
    predicted_role = None
    if st.session_state.prediction_results:
        predicted_role = st.session_state.prediction_results["predictions"][0]["role"]
    elif st.session_state.gap_selected_role:
        predicted_role = st.session_state.gap_selected_role

    if predicted_role:
        st.success(
            f"Using your predicted career role from **Career Recommendations**: **{predicted_role}**. "
            "You can override it below if you'd like to practice for a different role."
        )
        default_index = supported_roles.index(predicted_role) if predicted_role in supported_roles else 0
    else:
        st.info(
            "No career prediction found yet. Go to **Skill Input** and generate recommendations first, "
            "or just pick a role below to start practicing right away."
        )
        default_index = 0

    selected_role = st.selectbox(
        "Target role for this interview prep session", options=supported_roles, index=default_index,
        key="interview_role_select",
    )
    st.session_state.interview_role = selected_role

    bank_stats = get_bank_stats(selected_role, skill_category_map, role_skill_map)
    st.caption(
        f"Question bank for **{selected_role}**: {bank_stats['Technical']} Technical \u00b7 "
        f"{bank_stats['HR']} HR \u00b7 {bank_stats['Scenario']} Scenario questions available."
    )

    tab1, tab2, tab3 = st.tabs(
        ["\U0001F4DD Interview Question Generator", "\U0001F916 AI Answer Evaluator", "\U0001F3AC Mock Interview Mode"]
    )

    # --------------------------------------------------------------------
    # TAB 1 -- Interview Question Generator
    # --------------------------------------------------------------------
    with tab1:
        st.markdown('<div class="cc-section-title">Generate Interview Questions</div>', unsafe_allow_html=True)
        gc1, gc2 = st.columns(2)
        with gc1:
            difficulty = st.select_slider(
                "Difficulty", options=config.INTERVIEW_DIFFICULTIES, value="Medium", key="gen_difficulty",
            )
        with gc2:
            num_questions = st.select_slider(
                "Number of questions", options=config.INTERVIEW_QUESTION_COUNTS, value=10, key="gen_num_questions",
            )

        if st.button("Generate Questions", type="primary", key="generate_questions_btn"):
            st.session_state.interview_generated_questions = generate_question_set(
                selected_role, difficulty, num_questions, skill_category_map, role_skill_map,
            )
            st.session_state.interview_eval_results = {}

        questions = st.session_state.interview_generated_questions
        if not questions:
            st.warning("Click **Generate Questions** to create a fresh, randomized question set for this role.")
        else:
            st.success(f"**{len(questions)}** questions generated for **{selected_role}** ({difficulty} difficulty).")
            icon_map = {"Technical": "\U0001F527", "HR": "\U0001F464", "Scenario": "\U0001F3AF"}
            for i, q in enumerate(questions, start=1):
                icon = icon_map.get(q["category"], "\u2753")
                st.markdown(
                    f"""<div class="cc-card" style="margin-bottom:0.6rem;">
                    <h3>{icon} Q{i} &middot; {q['category']} &middot; {q['difficulty']}</h3>
                    <p style="font-size:1rem;color:#2b2f36;">{q['text']}</p>
                    </div>""",
                    unsafe_allow_html=True,
                )

    # --------------------------------------------------------------------
    # TAB 2 -- AI Answer Evaluator
    # --------------------------------------------------------------------
    with tab2:
        st.markdown('<div class="cc-section-title">AI Answer Evaluator</div>', unsafe_allow_html=True)
        st.caption(
            "Pick any question -- from the generator above, or write your own -- and get a professional, "
            "interview-oriented evaluation: score, strengths, missing points, improvements, and an ideal sample answer."
        )

        eval_source = st.radio(
            "Question source", ["Pick from generated questions", "Write my own question"],
            horizontal=True, key="eval_source",
        )

        eval_question = None
        if eval_source == "Pick from generated questions":
            questions = st.session_state.interview_generated_questions
            if not questions:
                st.info("No questions generated yet -- go to the **Interview Question Generator** tab first, "
                        "or switch to **Write my own question** below.")
            else:
                options = [f"Q{i+1}. [{q['category']}] {q['text']}" for i, q in enumerate(questions)]
                choice_idx = st.selectbox(
                    "Choose a question to answer", options=list(range(len(options))),
                    format_func=lambda i: options[i], key="eval_question_choice",
                )
                eval_question = questions[choice_idx]
        else:
            custom_text = st.text_input(
                "Type your own interview question", key="eval_custom_question_text",
                placeholder=f"e.g. What is the most important skill for a {selected_role}?",
            )
            custom_category = st.selectbox("Question type", ["Technical", "HR", "Scenario"], key="eval_custom_category")
            if custom_text.strip():
                skill_pool = get_technical_skill_pool(selected_role, skill_category_map, role_skill_map)
                eval_question = {
                    "id": "custom",
                    "text": custom_text.strip(),
                    "category": custom_category,
                    "difficulty": "Medium",
                    "role": selected_role,
                    "skill": skill_pool[0] if skill_pool else selected_role,
                    "topic": "introduction" if custom_category == "HR" else "custom scenario",
                }

        if eval_question:
            st.markdown(
                f"""<div class="cc-card"><h3>Question</h3><p style="font-size:1.05rem;">{eval_question['text']}</p></div>""",
                unsafe_allow_html=True,
            )
            answer_text = st.text_area(
                "Your answer", height=180, key=f"answer_text_{eval_question['id']}",
                placeholder="Type your answer as you would say it in a real interview...",
            )
            if st.button("Evaluate My Answer", type="primary", key="evaluate_answer_btn"):
                result = evaluate_answer(eval_question, answer_text)
                st.session_state.interview_eval_results[eval_question["id"]] = result

            result = st.session_state.interview_eval_results.get(eval_question["id"])
            if result:
                st.markdown('<div class="cc-section-title">Evaluation</div>', unsafe_allow_html=True)
                sc1, sc2 = st.columns([1, 3])
                with sc1:
                    st.markdown(
                        f'<div class="cc-card"><h3>Score</h3>'
                        f'<p style="color:{score_color(result["score"] * 10)};font-size:1.8rem;">{result["score"]}/10</p>'
                        f'<p style="font-weight:600;">{result["rating"]}</p></div>',
                        unsafe_allow_html=True,
                    )
                with sc2:
                    st.markdown("**Strengths**")
                    for s in result["strengths"]:
                        st.write(f"- {s}")
                    if result["missing"]:
                        st.markdown("**Missing Points**")
                        for m in result["missing"]:
                            st.write(f"- {m}")

                st.markdown("**Suggested Improvements**")
                for imp in result["improvements"]:
                    st.write(f"- {imp}")

                st.markdown("**Ideal Sample Answer**")
                st.info(result["ideal_answer"])

    # --------------------------------------------------------------------
    # TAB 3 -- Mock Interview Mode
    # --------------------------------------------------------------------
    with tab3:
        st.markdown('<div class="cc-section-title">Mock Interview Mode</div>', unsafe_allow_html=True)
        st.caption(
            "A full simulated interview for the selected role: one question at a time, immediate AI feedback, "
            "and a complete readiness report at the end."
        )

        if not st.session_state.mock_active and not st.session_state.mock_finished:
            mc1, mc2 = st.columns(2)
            with mc1:
                mock_difficulty = st.select_slider(
                    "Difficulty", options=config.INTERVIEW_DIFFICULTIES, value="Medium", key="mock_difficulty_select",
                )
            with mc2:
                mock_rounds = st.select_slider(
                    "Number of rounds", options=config.INTERVIEW_MOCK_ROUND_OPTIONS, value=5, key="mock_rounds_select",
                )
            if st.button("Start Mock Interview", type="primary", key="start_mock_btn"):
                st.session_state.mock_questions = generate_question_set(
                    selected_role, mock_difficulty, mock_rounds, skill_category_map, role_skill_map,
                )
                st.session_state.mock_role = selected_role
                st.session_state.mock_difficulty = mock_difficulty
                st.session_state.mock_total_rounds = len(st.session_state.mock_questions)
                st.session_state.mock_index = 0
                st.session_state.mock_history = []
                st.session_state.mock_current_evaluation = None
                st.session_state.mock_active = True
                st.rerun()

        elif st.session_state.mock_active:
            total = st.session_state.mock_total_rounds
            idx = st.session_state.mock_index
            st.progress(idx / total if total else 0.0)
            st.caption(f"Round {min(idx + 1, total)} of {total} \u00b7 Role: {st.session_state.mock_role} "
                       f"\u00b7 Difficulty: {st.session_state.mock_difficulty}")

            if idx >= total:
                st.session_state.mock_active = False
                st.session_state.mock_finished = True
                st.rerun()
            else:
                current_q = st.session_state.mock_questions[idx]
                icon_map = {"Technical": "\U0001F527", "HR": "\U0001F464", "Scenario": "\U0001F3AF"}
                st.markdown(
                    f"""<div class="cc-card"><h3>{icon_map.get(current_q['category'], '')} {current_q['category']} Question</h3>
                    <p style="font-size:1.05rem;">{current_q['text']}</p></div>""",
                    unsafe_allow_html=True,
                )
                mock_answer = st.text_area("Your answer", height=160, key=f"mock_answer_{idx}")

                if st.session_state.mock_current_evaluation is None:
                    if st.button("Submit Answer", type="primary", key=f"submit_mock_{idx}"):
                        evaluation = evaluate_answer(current_q, mock_answer)
                        st.session_state.mock_current_evaluation = evaluation
                        st.session_state.mock_history.append(
                            {"question": current_q, "answer": mock_answer, "evaluation": evaluation}
                        )
                        st.rerun()
                else:
                    evaluation = st.session_state.mock_current_evaluation
                    st.markdown(
                        f'<div class="cc-card"><h3>Round Feedback</h3>'
                        f'<p style="color:{score_color(evaluation["score"] * 10)};font-size:1.5rem;">'
                        f'{evaluation["score"]}/10 -- {evaluation["rating"]}</p></div>',
                        unsafe_allow_html=True,
                    )
                    for s in evaluation["strengths"]:
                        st.write(f"\u2705 {s}")
                    for m in evaluation["missing"]:
                        st.write(f"\u26A0\uFE0F {m}")

                    next_label = "Next Question" if idx + 1 < total else "Finish Mock Interview"
                    if st.button(next_label, type="primary", key=f"next_mock_{idx}"):
                        st.session_state.mock_index += 1
                        st.session_state.mock_current_evaluation = None
                        st.rerun()

        if st.session_state.mock_finished:
            st.markdown('<div class="cc-section-title">Mock Interview Summary</div>', unsafe_allow_html=True)
            summary = aggregate_mock_interview(st.session_state.mock_history)

            r1, r2, r3, r4 = st.columns(4)
            with r1:
                st.markdown(
                    f'<div class="cc-card"><h3>Interview Score</h3>'
                    f'<p style="color:{score_color(summary["interview_score"])};">{summary["interview_score"]}</p></div>',
                    unsafe_allow_html=True,
                )
            with r2:
                st.markdown(
                    f'<div class="cc-card"><h3>Technical Score</h3>'
                    f'<p style="color:{score_color(summary["technical_score"])};">{summary["technical_score"]}</p></div>',
                    unsafe_allow_html=True,
                )
            with r3:
                st.markdown(
                    f'<div class="cc-card"><h3>Communication Score</h3>'
                    f'<p style="color:{score_color(summary["communication_score"])};">{summary["communication_score"]}</p></div>',
                    unsafe_allow_html=True,
                )
            with r4:
                st.markdown(
                    f'<div class="cc-card"><h3>Confidence Score</h3>'
                    f'<p style="color:{score_color(summary["confidence_score"])};">{summary["confidence_score"]}</p></div>',
                    unsafe_allow_html=True,
                )

            st.markdown(
                f'<div class="cc-card" style="margin-top:0.8rem;"><h3>Overall Interview Readiness</h3>'
                f'<p style="color:{score_color(summary["readiness_percent"])};font-size:1.8rem;">'
                f'{summary["readiness_percent"]}%</p><p style="font-weight:600;">{summary["readiness_label"]}</p></div>',
                unsafe_allow_html=True,
            )

            st.markdown("**Round-by-Round Summary**")
            for i, r in enumerate(st.session_state.mock_history, start=1):
                with st.expander(f"Round {i} \u00b7 {r['question']['category']} \u00b7 Score: {r['evaluation']['score']}/10"):
                    st.write(f"**Question:** {r['question']['text']}")
                    st.write(f"**Your answer:** {r['answer'] or '_(no answer given)_'}")
                    st.write(f"**Strengths:** " + (", ".join(r['evaluation']['strengths']) or "None"))
                    st.write(f"**Missing:** " + (", ".join(r['evaluation']['missing']) or "None"))

            if st.button("Restart Mock Interview", key="restart_mock_btn"):
                st.session_state.mock_active = False
                st.session_state.mock_finished = False
                st.session_state.mock_questions = []
                st.session_state.mock_history = []
                st.session_state.mock_index = 0
                st.session_state.mock_current_evaluation = None
                st.rerun()


# ==============================================================================
# PAGE: ABOUT
# ==============================================================================
def render_about():
    st.markdown(
        """<div class="cc-header">
        <h1>About This Project</h1>
        <p>Final-year AI/ML project documentation</p>
        </div>""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="cc-section-title">Project</div>', unsafe_allow_html=True)
    st.write(
        "**AI-Based Intelligent Skill Mapping and Career Recommendation System** "
        "maps a candidate's skills -- entered manually and/or extracted from an "
        "uploaded resume -- to the most suitable career role(s), with confidence "
        "scores, matched/missing skill explanations, category-wise skill gap "
        "analysis, and a personalized learning roadmap."
    )

    st.markdown('<div class="cc-section-title">Machine Learning Pipeline</div>', unsafe_allow_html=True)
    st.write(
        "A synthetic-but-realistic dataset of 5,100 candidate profiles across 15 career "
        f"roles was generated, cleaned, and encoded ({len(master_skills)}-dimensional "
        "multi-hot skill vector via `MultiLabelBinarizer`), then used to train a "
        "`RandomForestClassifier` (200 trees, fixed hyperparameters -- no tuning, "
        "kept lightweight for deployment). The model reached 97.75% test accuracy "
        "and 96.99% 5-fold cross-validation accuracy."
    )

    st.markdown('<div class="cc-section-title">Application Features</div>', unsafe_allow_html=True)
    st.write(
        "- Category-organized, searchable manual skill selection\n"
        "- Resume upload (PDF/DOCX) with automatic text and skill extraction\n"
        "- Manual + resume skill merging with a transparent 3-way breakdown\n"
        "- Top-5 career prediction with confidence percentages\n"
        "- Explainable AI: matched vs. missing skills and feature-importance drivers\n"
        "- Resume vs Industry Match score per recommended role\n"
        "- AI Skill Score, ATS Score, and Career Readiness Score\n"
        "- Category-wise radar chart and skill gap analysis\n"
        "- Personalized, phased learning roadmap\n"
        "- Downloadable PDF prediction report\n"
        "- AI Interview Coach: role-aware question generation, an AI answer evaluator, "
        "and a full Mock Interview mode with an overall readiness score"
    )

    st.markdown('<div class="cc-section-title">Tech Stack</div>', unsafe_allow_html=True)
    st.write("Python, pandas, NumPy, scikit-learn, Streamlit, Matplotlib, pdfplumber, "
             "python-docx, ReportLab, Google Colab.")

    st.markdown('<div class="cc-section-title">Loaded Artifacts</div>', unsafe_allow_html=True)
    for entry in manifest["artifacts"]:
        st.write(f"- **{entry['filename']}** -- {entry['description']}")


# ------------------------------------------------------------------------------
# ROUTER
# ------------------------------------------------------------------------------
if page == config.NAV_HOME:
    render_home()
elif page == config.NAV_INPUT:
    render_skill_input()
elif page == config.NAV_RESULTS:
    render_results()
elif page == config.NAV_INTERVIEW:
    render_interview_coach()
elif page == config.NAV_ABOUT:
    render_about()
