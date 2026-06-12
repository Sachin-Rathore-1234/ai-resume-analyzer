from state import ResumeState
from utils.pdf_reader import parse_resume


def parser_node(state: ResumeState) -> dict:
    """
    LangGraph Node 1 — Resume Parser

    Reads:  state["resume_path"]
    Writes: state["resume_text"], state["resume_sections"]
    """
    print("🔍 [Parser Node] Starting resume parsing...")

    errors = state.get("errors", []) or []

    try:
        result = parse_resume(state["resume_path"])

        print(f"✅ [Parser Node] Sections found: {list(result['sections'].keys())}")
        print(f"✅ [Parser Node] Bullets found: {len(result['bullets'])}")

        return {
            "resume_text": result["raw_text"],
            "resume_sections": {
                **result["sections"],
                "bullets": result["bullets"],   # store bullets inside sections dict
            },
            "errors": errors,
        }

    except FileNotFoundError as e:
        print(f"❌ [Parser Node] File error: {e}")
        errors.append(f"Parser error: {str(e)}")
        return {"errors": errors}

    except Exception as e:
        print(f"❌ [Parser Node] Unexpected error: {e}")
        errors.append(f"Parser unexpected error: {str(e)}")
        return {"errors": errors}