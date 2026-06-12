from langgraph.graph import StateGraph, END
from state import ResumeState
from nodes.parser import parser_node
from nodes.ats_scorer import ats_scorer_node
from nodes.keyword_gap import keyword_gap_node
from nodes.bullet_rewriter import bullet_rewriter_node
from nodes.report_generator import report_generator_node
import os
from dotenv import load_dotenv
load_dotenv()

# LangSmith auto-instruments all LangGraph nodes
os.environ["LANGCHAIN_TRACING_V2"]  = os.getenv("LANGCHAIN_TRACING_V2", "false")
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")
os.environ["LANGCHAIN_PROJECT"]     = os.getenv("LANGCHAIN_PROJECT", "ai-resume-analyzer")

from utils.jd_generator import generate_jd_from_role

def jd_generator_node(state: ResumeState) -> dict:
    """
    Node 0 — JD Generator (runs only if job_description is empty)

    Reads:  state["job_description"], state["target_role"]
    Writes: state["job_description"], state["jd_auto_generated"]
    """
    jd = state.get("job_description", "").strip()
    role = state.get("target_role", "").strip()

    # If JD already provided — skip this node
    if jd:
        print("⏭️  [JD Generator Node] JD already provided, skipping...")
        return {"jd_auto_generated": False}

    # If no JD and no role — can't proceed
    if not role:
        return {
            "job_description": "",
            "jd_auto_generated": False,
            "errors": ["Please provide either a job description or a target role"],
        }

    generated_jd = generate_jd_from_role(role)
    return {
        "job_description": generated_jd,
        "jd_auto_generated": True,
    }


def should_continue(state: ResumeState) -> str:
    """
    Conditional edge — check if any critical errors occurred.
    If parser failed, no point running other nodes.
    """
    errors = state.get("errors") or []
    resume_text = state.get("resume_text")

    if not resume_text:
        print("⛔ Critical error — resume text missing, jumping to report")
        return "report"

    return "continue"


def build_graph() -> StateGraph:
    
    graph = StateGraph(ResumeState)

    # ── Register nodes ─────────────────────────────────────────────────────
    graph.add_node("jd_generator",    jd_generator_node)   # ← NEW
    graph.add_node("parser",          parser_node)
    graph.add_node("ats_scorer",      ats_scorer_node)
    graph.add_node("keyword_gap",     keyword_gap_node)
    graph.add_node("bullet_rewriter", bullet_rewriter_node)
    graph.add_node("report",          report_generator_node)

    # ── Entry point changes to jd_generator ───────────────────────────────
    graph.set_entry_point("jd_generator")             # ← CHANGED

    graph.add_edge("jd_generator", "parser")          # ← NEW

    # ── Rest stays the same ────────────────────────────────────────────────
    graph.add_conditional_edges(
        "parser",
        should_continue,
        {"continue": "ats_scorer", "report": "report"}
    )
    graph.add_edge("ats_scorer",      "keyword_gap")
    graph.add_edge("keyword_gap",     "bullet_rewriter")
    graph.add_edge("bullet_rewriter", "report")
    graph.add_edge("report",          END)

    return graph.compile()


# ── Convenience function ───────────────────────────────────────────────────────

def run_pipeline(
    resume_path: str,
    job_description: str = "",
    target_role: str = "",
) -> dict:

    app = build_graph()

    initial_state: ResumeState = {
        "resume_path":        resume_path,
        "job_description":    job_description,
        "target_role":        target_role,        # ← NEW
        "jd_auto_generated":  None,               # ← NEW
        "resume_text":        None,
        "resume_sections":    None,
        "ats_score":          None,
        "ats_breakdown":      None,
        "missing_hard_skills": None,
        "missing_soft_skills": None,
        "keyword_suggestions": None,
        "rewritten_bullets":  None,
        "final_report":       None,
        "errors":             [],
    }
    print("\n🚀 Starting Resume Analysis Pipeline...")
    print("=" * 50)

    final_state = app.invoke(initial_state)

    print("=" * 50)
    print("✅ Pipeline complete!\n")

    return final_state.get("final_report", {})
    