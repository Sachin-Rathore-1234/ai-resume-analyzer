import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
# NEW
from langchain_core.messages import SystemMessage, HumanMessage
from state import ResumeState, BulletRewrite

load_dotenv()


# ── Initialize Groq LLM once at module level ───────────────────────────────────
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.4,      # slight creativity but mostly consistent
    max_tokens=512,       # one rewritten bullet doesn't need more
)


SYSTEM_PROMPT = """You are an expert resume writer with deep knowledge of ATS systems and hiring practices.
Your job is to rewrite resume bullet points to:
1. Use strong action verbs at the start
2. Follow STAR format (Situation, Task, Action, Result) where possible
3. Add quantifiable metrics where they can be reasonably inferred
4. Naturally incorporate the provided missing keywords without keyword stuffing
5. Keep the rewritten bullet under 2 lines

Return your response in this exact format:
REWRITTEN: <the rewritten bullet>
KEYWORDS_ADDED: <comma separated list of keywords you added>

Do not add any explanation or extra text."""


def rewrite_single_bullet(
    bullet: str,
    missing_keywords: list[str],
    jd_context: str,
) -> BulletRewrite:
    """
    Rewrite a single bullet point using the LLM.
    Returns a BulletRewrite object with original, rewritten, keywords_added.
    """
    # Pick top 5 most relevant missing keywords to avoid overwhelming the prompt
    keywords_str = ", ".join(missing_keywords[:5])

    human_prompt = f"""Job Description Context:
{jd_context[:500]}

Missing Keywords to incorporate (if relevant):
{keywords_str}

Original Bullet:
{bullet}

Rewrite this bullet point."""

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=human_prompt),
    ]

    response = llm.invoke(messages)
    raw = response.content.strip()

    # ── Parse the structured response ─────────────────────────────────────────
    rewritten = bullet   # fallback to original if parsing fails
    keywords_added = []

    for line in raw.splitlines():
        if line.startswith("REWRITTEN:"):
            rewritten = line.replace("REWRITTEN:", "").strip()
        elif line.startswith("KEYWORDS_ADDED:"):
            kw_str = line.replace("KEYWORDS_ADDED:", "").strip()
            keywords_added = [k.strip() for k in kw_str.split(",") if k.strip()]

    return BulletRewrite(
        original=bullet,
        rewritten=rewritten,
        keywords_added=keywords_added,
    )


def bullet_rewriter_node(state: ResumeState) -> dict:
    """
    LangGraph Node 4 — Bullet Rewriter

    Reads:  state["resume_sections"], state["missing_hard_skills"],
            state["missing_soft_skills"], state["job_description"]
    Writes: state["rewritten_bullets"]
    """
    print("✍️  [Bullet Rewriter Node] Rewriting bullets with LLM...")

    errors = state.get("errors", []) or []

    try:
        sections = state["resume_sections"]
        bullets = sections.get("bullets", [])
        jd_text = state["job_description"]

        missing_hard = state.get("missing_hard_skills") or []
        missing_soft = state.get("missing_soft_skills") or []
        all_missing = missing_hard + missing_soft

        if not bullets:
            raise ValueError("No bullets found — parser node may have failed")

        # ── Rewrite each bullet ────────────────────────────────────────────────
        rewritten_bullets = []
        total = len(bullets)

        for i, bullet in enumerate(bullets):
            print(f"   Rewriting bullet {i+1}/{total}...")

            result = rewrite_single_bullet(
                bullet=bullet,
                missing_keywords=all_missing,
                jd_context=jd_text,
            )
            rewritten_bullets.append(result)

        print(f"✅ [Bullet Rewriter Node] Rewrote {len(rewritten_bullets)} bullets")

        return {
            "rewritten_bullets": rewritten_bullets,
            "errors": errors,
        }

    except Exception as e:
        print(f"❌ [Bullet Rewriter Node] Error: {e}")
        errors.append(f"Bullet rewriter error: {str(e)}")
        return {"errors": errors}