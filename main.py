import streamlit as st
import tempfile
import os
from graph import run_pipeline
from utils.tracker import log_run

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .score-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 2.5rem;
        font-weight: bold;
        margin-bottom: 20px;
    }
    .score-excellent { background-color: #d4edda; color: #155724; }
    .score-good      { background-color: #cce5ff; color: #004085; }
    .score-average   { background-color: #fff3cd; color: #856404; }
    .score-poor      { background-color: #f8d7da; color: #721c24; }
    .bullet-card {
        background-color: transparent;
        border: 1px solid #444;
        border-left: 4px solid #4a9eff;
        color: #f0f0f0 !important;
        padding: 12px;
        margin-bottom: 12px;
        border-radius: 4px;
        line-height: 1.6;
    }
    .keyword-tag {
        display: inline-block;
        background-color: transparent;
        border: 1px solid #888;
        color: #f0f0f0 !important;
        padding: 4px 12px;
        border-radius: 20px;
        margin: 3px;
        font-size: 0.85rem;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)


# ── Header ─────────────────────────────────────────────────────────────────────
st.title("📄 AI Resume Analyzer & ATS Optimizer")
st.caption("Powered by LangGraph + LLaMA 3.3 + BGE Embeddings")
st.divider()


# ── Sidebar — Inputs ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📥 Upload & Configure")

    uploaded_file = st.file_uploader(
        "Upload Resume (PDF)",
        type=["pdf"],
        help="Upload your resume in PDF format"
    )

    st.divider()

    mode = st.radio(
        "Analysis Mode",
        ["🎯 Target Role", "📋 Paste Job Description"],
        help="Choose how to analyze your resume"
    )

    target_role = ""
    job_description = ""

    if mode == "🎯 Target Role":
        target_role = st.text_input(
            "Target Role",
            placeholder="e.g. Machine Learning Engineer",
        )
        if target_role:
            st.caption(f"🤖 LLM will auto-generate a JD for: **{target_role}**")

    else:
        job_description = st.text_area(
            "Paste Job Description",
            height=250,
            placeholder="Paste the full job description here...",
        )

    st.divider()
    analyze_btn = st.button("🚀 Analyze Resume", use_container_width=True)


# ── Main content ───────────────────────────────────────────────────────────────
if analyze_btn:

    # ── Validation ─────────────────────────────────────────────────────────────
    if not uploaded_file:
        st.error("Please upload a resume PDF first.")
        st.stop()

    if mode == "🎯 Target Role" and not target_role:
        st.error("Please enter a target role.")
        st.stop()

    if mode == "📋 Paste Job Description" and not job_description:
        st.error("Please paste a job description.")
        st.stop()

    # ── Save uploaded PDF to temp file ─────────────────────────────────────────
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    # ── Run pipeline ───────────────────────────────────────────────────────────
    with st.spinner("🔍 Analyzing your resume... this may take 30–60 seconds"):
        try:
            report = run_pipeline(
                resume_path=tmp_path,
                job_description=job_description,
                target_role=target_role,
            )
        except Exception as e:
            st.error(f"Pipeline error: {e}")
            st.stop()
        finally:
            os.unlink(tmp_path)

    # ── Log to MLflow (non-critical) ───────────────────────────────────────────
    try:
        log_run(
            report=report,
            resume_name=uploaded_file.name,
            role=target_role or "custom_jd",
        )
    except Exception as e:
        print(f"MLflow logging failed (non-critical): {e}")

    if not report:
        st.error("Analysis failed — no report generated.")
        st.stop()

    # ══════════════════════════════════════════════════════════════════════════
    # RESULTS
    # ══════════════════════════════════════════════════════════════════════════

    st.success("✅ Analysis complete!")

    # ── Row 1: ATS Score + Quick Stats ─────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)

    ats_score = report["ats"]["score"]
    label     = report["ats"]["label"]

    score_class = (
        "score-excellent" if ats_score >= 80 else
        "score-good"      if ats_score >= 65 else
        "score-average"   if ats_score >= 50 else
        "score-poor"
    )

    with col1:
        st.markdown(f"""
        <div class="score-box {score_class}">
            {ats_score}/100<br>
            <span style="font-size:1rem">{label}</span>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.metric("Missing Hard Skills", len(report["keyword_gaps"]["missing_hard_skills"]))

    with col3:
        st.metric("Bullets Improved",
                  f"{report['bullets']['improved']}/{report['bullets']['total']}")

    with col4:
        st.metric("Total Keyword Gaps", report["keyword_gaps"]["total_gaps"])

    st.divider()

    # ── Tabs ───────────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 ATS Breakdown",
        "🔑 Keyword Gaps",
        "✍️ Rewritten Bullets",
        "📋 Summary",
    ])

    # ── Tab 1: ATS Breakdown ───────────────────────────────────────────────────
    with tab1:
        st.subheader("Section-wise ATS Scores")
        for bd in report["ats"]["breakdown"]:
            col_a, col_b = st.columns([1, 3])
            with col_a:
                st.metric(bd["section"].capitalize(), f"{bd['score']}/100")
            with col_b:
                st.progress(bd["score"] / 100)
                st.caption(bd["reason"])

    # ── Tab 2: Keyword Gaps ────────────────────────────────────────────────────
    with tab2:
        st.subheader("Missing Hard Skills")
        hard_skills = report["keyword_gaps"]["missing_hard_skills"]
        if hard_skills:
            tags = "".join([f'<span class="keyword-tag">❌ {s}</span>' for s in hard_skills])
            st.markdown(tags, unsafe_allow_html=True)
        else:
            st.success("No missing hard skills detected!")

        st.divider()

        st.subheader("Missing Soft Skills")
        soft_skills = report["keyword_gaps"]["missing_soft_skills"]
        if soft_skills:
            tags = "".join([f'<span class="keyword-tag">💡 {s}</span>' for s in soft_skills])
            st.markdown(tags, unsafe_allow_html=True)
        else:
            st.success("No missing soft skills detected!")

        st.divider()

        st.subheader("JD-Specific Gaps")
        jd_gaps = report["keyword_gaps"]["jd_specific_gaps"]
        if jd_gaps:
            tags = "".join([f'<span class="keyword-tag">⚠️ {g}</span>' for g in jd_gaps])
            st.markdown(tags, unsafe_allow_html=True)
        else:
            st.success("No JD-specific gaps detected!")

    # ── Tab 3: Rewritten Bullets ───────────────────────────────────────────────
    with tab3:
        st.subheader("AI-Improved Bullet Points")
        rewrites = report["bullets"]["rewrites"]

        if not rewrites:
            st.info("No bullets to display.")
        else:
            for i, r in enumerate(rewrites):
                with st.expander(f"Bullet {i+1} — {r['original'][:60]}..."):
                    st.markdown("**Before:**")
                    st.markdown(f"> {r['original']}")
                    st.markdown("**After:**")
                    st.markdown(
                        f'<div class="bullet-card">{r["rewritten"]}</div>',
                        unsafe_allow_html=True,
                    )
                    if r["keywords_added"]:
                        st.markdown("**Keywords added:**")
                        tags = "".join([
                            f'<span class="keyword-tag">✅ {k}</span>'
                            for k in r["keywords_added"]
                        ])
                        st.markdown(tags, unsafe_allow_html=True)

    # ── Tab 4: Summary ─────────────────────────────────────────────────────────
    with tab4:
        col_s, col_i = st.columns(2)

        with col_s:
            st.subheader("✅ Strengths")
            for s in report["summary"]["strengths"]:
                st.success(s)

        with col_i:
            st.subheader("⚠️ Areas to Improve")
            for imp in report["summary"]["improvements"]:
                st.warning(imp)

        if report["summary"]["errors"]:
            st.divider()
            st.subheader("❌ Errors")
            for err in report["summary"]["errors"]:
                st.error(err)

else:
    # ── Empty state ────────────────────────────────────────────────────────────
    st.info("👈 Upload your resume and configure the analysis in the sidebar, then click **Analyze Resume**.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 📊 ATS Scoring\nGet a section-wise score showing how well your resume matches the role")
    with col2:
        st.markdown("### 🔑 Keyword Gap Analysis\nDiscover missing skills and keywords that ATS systems look for")
    with col3:
        st.markdown("### ✍️ AI Bullet Rewriter\nGet AI-improved versions of your bullet points with relevant keywords")