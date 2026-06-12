from state import ResumeState, ATSBreakdown
from utils.embeddings import get_embedding, cosine_similarity


# ── Weights for each section in final ATS score ────────────────────────────────
SECTION_WEIGHTS = {
    "skills":     0.35,
    "experience": 0.30,
    "projects":   0.20,
    "education":  0.10,
    "other":      0.05,
}


def score_section(
    section_text: str,
    jd_text: str,
    section_name: str,
) -> ATSBreakdown:
    """
    Score a single resume section against the JD.
    Returns an ATSBreakdown with score + reason.
    """
    if not section_text or not section_text.strip():
        return ATSBreakdown(
            section=section_name,
            score=0.0,
            reason="Section not found in resume",
        )

    section_vec = get_embedding(section_text)
    jd_vec = get_embedding(jd_text)
    score = cosine_similarity(section_vec, jd_vec)

    # Generate a human-readable reason based on score range
    if score >= 0.75:
        reason = f"Strong match — {section_name} aligns well with JD requirements"
    elif score >= 0.60:
        reason = f"Moderate match — {section_name} partially covers JD requirements"
    elif score >= 0.45:
        reason = f"Weak match — {section_name} needs more relevant keywords"
    else:
        reason = f"Poor match — {section_name} content is largely unrelated to JD"

    return ATSBreakdown(
        section=section_name,
        score=round(score, 4),
        reason=reason,
    )


def compute_overall_score(breakdowns: list[ATSBreakdown]) -> float:
    """
    Weighted average of section scores → final ATS score out of 100.
    """
    total_weight = 0.0
    weighted_sum = 0.0

    for bd in breakdowns:
        weight = SECTION_WEIGHTS.get(bd.section, 0.05)
        weighted_sum += bd.score * weight
        total_weight += weight

    if total_weight == 0:
        return 0.0

    # Normalize to 0–100
    raw = weighted_sum / total_weight
    return round(raw * 100, 2)


def ats_scorer_node(state: ResumeState) -> dict:
    """
    LangGraph Node 2 — ATS Scorer

    Reads:  state["resume_sections"], state["job_description"]
    Writes: state["ats_score"], state["ats_breakdown"]
    """
    print("📊 [ATS Scorer Node] Scoring resume against JD...")

    errors = state.get("errors", []) or []

    try:
        sections = state["resume_sections"]
        jd_text = state["job_description"]

        if not sections:
            raise ValueError("resume_sections is empty — parser node may have failed")

        if not jd_text or not jd_text.strip():
            raise ValueError("job_description is empty — please provide a JD")

        # ── Score each section individually ───────────────────────────────────
        breakdowns = []
        for section_name, weight in SECTION_WEIGHTS.items():
            section_text = sections.get(section_name, "")
            bd = score_section(section_text, jd_text, section_name)
            breakdowns.append(bd)
            print(f"   {section_name}: {bd.score} — {bd.reason}")

        # ── Compute weighted overall score ────────────────────────────────────
        overall = compute_overall_score(breakdowns)
        print(f"✅ [ATS Scorer Node] Overall ATS Score: {overall}/100")

        return {
            "ats_score": overall,
            "ats_breakdown": breakdowns,
            "errors": errors,
        }

    except Exception as e:
        print(f"❌ [ATS Scorer Node] Error: {e}")
        errors.append(f"ATS scorer error: {str(e)}")
        return {"errors": errors}