from state import ResumeState


def generate_score_label(score: float) -> str:
    """Convert numeric ATS score to a human-readable label."""
    if score >= 80:
        return "Excellent ✅"
    elif score >= 65:
        return "Good 👍"
    elif score >= 50:
        return "Needs Improvement ⚠️"
    else:
        return "Poor ❌"


def report_generator_node(state: ResumeState) -> dict:
    """
    LangGraph Node 5 — Report Generator

    Reads:  everything in state
    Writes: state["final_report"]
    """
    print("📝 [Report Generator Node] Generating final report...")

    errors = state.get("errors", []) or []

    try:
        # ── ATS Score Section ──────────────────────────────────────────────────
        ats_score = state.get("ats_score") or 0.0
        ats_breakdown = state.get("ats_breakdown") or []
        score_label = generate_score_label(ats_score)

        # ── Keyword Gap Section ────────────────────────────────────────────────
        missing_hard = state.get("missing_hard_skills") or []
        missing_soft = state.get("missing_soft_skills") or []
        jd_gaps = state.get("keyword_suggestions") or []

        # ── Rewritten Bullets Section ──────────────────────────────────────────
        rewritten_bullets = state.get("rewritten_bullets") or []

        # Count how many bullets actually got keywords added
        bullets_improved = [
            b for b in rewritten_bullets if b.keywords_added
        ]

        # ── Build structured report dict ───────────────────────────────────────
        report = {

            "ats": {
                "score": ats_score,
                "label": score_label,
                "breakdown": [
                    {
                        "section": bd.section,
                        "score": round(bd.score * 100, 1),   # convert to 0-100
                        "reason": bd.reason,
                    }
                    for bd in ats_breakdown
                ],
            },

            "keyword_gaps": {
                "missing_hard_skills": missing_hard[:10],
                "missing_soft_skills": missing_soft[:5],
                "jd_specific_gaps": jd_gaps[:10],
                "total_gaps": len(missing_hard) + len(missing_soft),
            },

            "bullets": {
                "total": len(rewritten_bullets),
                "improved": len(bullets_improved),
                "rewrites": [
                    {
                        "original": b.original,
                        "rewritten": b.rewritten,
                        "keywords_added": b.keywords_added,
                    }
                    for b in rewritten_bullets
                ],
            },

            "summary": {
                "strengths": _identify_strengths(state),
                "improvements": _identify_improvements(state),
                "errors": errors,
            },
        }

        print(f"✅ [Report Generator Node] Report ready — ATS Score: {ats_score}/100 ({score_label})")

        return {"final_report": report, "errors": errors}

    except Exception as e:
        print(f"❌ [Report Generator Node] Error: {e}")
        errors.append(f"Report generator error: {str(e)}")
        return {"errors": errors}


def _identify_strengths(state: ResumeState) -> list[str]:
    """Pull out positive signals from the state."""
    strengths = []

    ats_breakdown = state.get("ats_breakdown") or []
    for bd in ats_breakdown:
        if bd.score >= 0.70:
            strengths.append(f"Strong {bd.section} section — scores {round(bd.score*100, 1)}/100")

    rewritten = state.get("rewritten_bullets") or []
    if len(rewritten) >= 5:
        strengths.append(f"Good bullet point coverage — {len(rewritten)} bullets found")

    if not strengths:
        strengths.append("Resume successfully parsed and analyzed")

    return strengths


def _identify_improvements(state: ResumeState) -> list[str]:
    """Pull out areas needing work from the state."""
    improvements = []

    ats_score = state.get("ats_score") or 0.0
    if ats_score < 65:
        improvements.append(f"Overall ATS score is low ({ats_score}/100) — add more JD-relevant keywords")

    missing_hard = state.get("missing_hard_skills") or []
    if missing_hard:
        top3 = ", ".join(missing_hard[:3])
        improvements.append(f"Add missing hard skills: {top3}")

    missing_soft = state.get("missing_soft_skills") or []
    if missing_soft:
        improvements.append(f"Add soft skills: {', '.join(missing_soft[:2])}")

    ats_breakdown = state.get("ats_breakdown") or []
    for bd in ats_breakdown:
        if bd.score < 0.50:
            improvements.append(f"Weak {bd.section} section — rewrite with more JD-relevant content")

    return improvements