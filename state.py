from typing import TypedDict,Optional
from pydantic import BaseModel

class BulletRewrite(BaseModel):
    original:str
    rewritten:str
    keywords_added: list[str]

class ATSBreakdown(BaseModel):
    section:str
    score:float
    reason:str


# ── Main LangGraph State ───────────────────────────────────────────────────────
class ResumeState(TypedDict):

    # ── Inputs ─────────────────────────────────────────────────────────────────
    resume_path: str                        # path to uploaded PDF
    job_description: str       # raw JD text
    target_role:      Optional[str]      # ← ADD THIS — e.g. "ML Engineer"
    jd_auto_generated: Optional[bool] 

    # ── Parser Node output ─────────────────────────────────────────────────────
    resume_text: Optional[str]              # raw extracted text
    resume_sections: Optional[dict]         # {skills, experience, education, projects}

    # ── ATS Scorer Node output ─────────────────────────────────────────────────
    ats_score: Optional[float]              # overall 0–100
    ats_breakdown: Optional[list[ATSBreakdown]]

    # ── Keyword Gap Node output ────────────────────────────────────────────────
    missing_hard_skills: Optional[list[str]]
    missing_soft_skills: Optional[list[str]]
    keyword_suggestions: Optional[list[str]]

    # ── Bullet Rewriter Node output ────────────────────────────────────────────
    rewritten_bullets: Optional[list[BulletRewrite]]

    # ── Report Node output ─────────────────────────────────────────────────────
    final_report: Optional[dict]

    # ── Metadata ───────────────────────────────────────────────────────────────
    errors: Optional[list[str]]             # any node-level errors logged here