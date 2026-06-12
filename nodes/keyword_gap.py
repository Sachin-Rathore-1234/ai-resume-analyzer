import re
from state import ResumeState
from utils.embeddings import get_top_matching_keywords


# ── Common hard skills to look for ────────────────────────────────────────────
HARD_SKILLS_POOL = [
    "Python", "Java", "C++", "JavaScript", "TypeScript", "SQL", "NoSQL",
    "FastAPI", "Flask", "Django", "React", "Docker", "Kubernetes",
    "AWS", "GCP", "Azure", "Git", "Linux",
    "LangChain", "LangGraph", "LlamaIndex", "RAG", "Fine-tuning",
    "PyTorch", "TensorFlow", "Scikit-learn", "HuggingFace",
    "FAISS", "LanceDB", "Pinecone", "Weaviate",
    "Redis", "PostgreSQL", "MongoDB", "Kafka",
    "REST API", "GraphQL", "CI/CD", "Terraform",
    "Pandas", "NumPy", "Matplotlib", "Spark",
]

# ── Common soft skills to look for ────────────────────────────────────────────
SOFT_SKILLS_POOL = [
    "communication", "teamwork", "problem solving", "leadership",
    "time management", "critical thinking", "collaboration",
    "adaptability", "attention to detail", "ownership",
]


def extract_keywords_from_jd(jd_text: str) -> list[str]:
    """
    Simple keyword extractor from job description.
    Pulls out capitalized words and known technical terms.
    """
    # Split into words, keep meaningful ones
    words = re.findall(r'\b[A-Za-z][A-Za-z0-9+#._-]{1,30}\b', jd_text)

    # Deduplicate while preserving order
    seen = set()
    keywords = []
    for word in words:
        lower = word.lower()
        if lower not in seen and len(word) > 2:
            seen.add(lower)
            keywords.append(word)

    return keywords


def find_missing_skills(
    resume_text: str,
    skill_pool: list[str],
    threshold: float = 0.62,
    top_k: int = 15,
) -> list[str]:
    """
    Step 1 — exact/fuzzy text match (if skill literally appears in resume → not missing)
    Step 2 — embedding similarity for skills that didn't match exactly
    """
    resume_lower = resume_text.lower()
    missing = []

    # Skills that need embedding check (not found by text match)
    needs_embedding_check = []

    for skill in skill_pool:
        # ── Step 1: exact text match ───────────────────────────────────────
        # Check if skill or any variation appears literally in resume
        if skill.lower() in resume_lower:
            continue   # found → not missing

        # Handle common variations
        variations = _get_skill_variations(skill)
        found = any(v in resume_lower for v in variations)
        if found:
            continue   # found variation → not missing

        # Not found by text → needs embedding check
        needs_embedding_check.append(skill)

    # ── Step 2: embedding check for remaining skills ───────────────────────
    if needs_embedding_check:
        matches = get_top_matching_keywords(
            resume_text,
            needs_embedding_check,
            top_k=len(needs_embedding_check),
        )
        for skill, score in matches:
            if score < threshold:
                missing.append(skill)

    return missing[:top_k]


def _get_skill_variations(skill: str) -> list[str]:
    """
    Return common variations of a skill name to catch
    things like 'pytorch' vs 'torch', 'aws' vs 'amazon web services'
    """
    skill_lower = skill.lower()
    variations = [skill_lower]

    variation_map = {
        "pytorch":      ["torch", "pytorch"],
        "tensorflow":   ["tensorflow", "tf"],
        "aws":          ["aws", "amazon web services", "amazon cloud"],
        "gcp":          ["gcp", "google cloud", "google cloud platform"],
        "azure":        ["azure", "microsoft azure"],
        "postgresql":   ["postgresql", "postgres"],
        "mongodb":      ["mongodb", "mongo"],
        "rest api":     ["rest api", "restful", "rest"],
        "ci/cd":        ["ci/cd", "cicd", "github actions", "jenkins"],
        "scikit-learn": ["scikit-learn", "sklearn"],
        "huggingface":  ["huggingface", "hugging face", "transformers"],
        "langchain":    ["langchain", "lang chain"],
        "langgraph":    ["langgraph", "lang graph"],
        "javascript":   ["javascript", "js"],
        "typescript":   ["typescript", "ts"],
        "kubernetes":   ["kubernetes", "k8s"],
    }

    if skill_lower in variation_map:
        variations = variation_map[skill_lower]

    return variations


def keyword_gap_node(state: ResumeState) -> dict:
    """
    LangGraph Node 3 — Keyword Gap Analyzer

    Reads:  state["resume_text"], state["job_description"]
    Writes: state["missing_hard_skills"], state["missing_soft_skills"],
            state["keyword_suggestions"]
    """
    print("🔍 [Keyword Gap Node] Analyzing skill gaps...")

    errors = state.get("errors", []) or []

    try:
        resume_text = state["resume_text"]
        jd_text = state["job_description"]

        if not resume_text:
            raise ValueError("resume_text is empty — parser node may have failed")

        # ── Step 1: Find missing hard skills from our pool ─────────────────────
        missing_hard = find_missing_skills(
            resume_text,
            HARD_SKILLS_POOL,
            threshold=0.65,
        )

        # ── Step 2: Find missing soft skills ──────────────────────────────────
        missing_soft = find_missing_skills(
            resume_text,
            SOFT_SKILLS_POOL,
            threshold=0.55,   # lower threshold for soft skills
        )

        # ── Step 3: Extract keywords directly from JD ─────────────────────────
        jd_keywords = extract_keywords_from_jd(jd_text)
        jd_matches = get_top_matching_keywords(resume_text, jd_keywords, top_k=10)

        # Keywords from JD that don't match resume well
        jd_gaps = [kw for kw, score in jd_matches if score < 0.60]

        print(f"✅ [Keyword Gap Node] Missing hard skills: {missing_hard[:5]}")
        print(f"✅ [Keyword Gap Node] Missing soft skills: {missing_soft[:3]}")
        print(f"✅ [Keyword Gap Node] JD keyword gaps: {jd_gaps[:5]}")

        return {
            "missing_hard_skills": missing_hard,
            "missing_soft_skills": missing_soft,
            "keyword_suggestions": jd_gaps,
            "errors": errors,
        }

    except Exception as e:
        print(f"❌ [Keyword Gap Node] Error: {e}")
        errors.append(f"Keyword gap error: {str(e)}")
        return {"errors": errors}