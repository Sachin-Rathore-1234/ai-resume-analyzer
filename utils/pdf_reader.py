import pdfplumber
import re
from pathlib import Path

SECTION_HEADERS = {
    "experience": ["experience", "work experience", "employment", "internship"],
    "education": ["education", "academic", "qualification"],
    "skills": ["skills", "technical skills", "technologies", "tools"],
    "projects": ["projects", "personal projects", "key projects"],
    "summary": ["summary", "objective", "profile", "about"],
}

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract raw text from a PDF file."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    full_text = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                full_text.append(text.strip())

    return "\n".join(full_text)

def detect_section(line: str) -> str | None:
    """Return section name if line looks like a section header, else None."""
    cleaned = line.strip().lower()
    # headers are usually short (< 5 words) and may be uppercase or title case
    if len(cleaned.split()) > 5:
        return None
    for section, keywords in SECTION_HEADERS.items():
        if any(kw in cleaned for kw in keywords):
            return section
    return None

def split_into_sections(raw_text: str) -> dict:
    """
    Split raw resume text into labeled sections.
    Returns dict: {section_name: [list of text lines]}
    """
    sections = {key: [] for key in SECTION_HEADERS}
    sections["other"] = []

    current_section = "other"

    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        detected = detect_section(stripped)
        if detected:
            current_section = detected
            continue  # skip the header line itself

        sections[current_section].append(stripped)

    # Convert lists to joined strings
    return {k: "\n".join(v) for k, v in sections.items() if v}


def extract_bullets(sections: dict) -> list[str]:
    """
    Pull out bullet-point lines from experience and projects sections.
    These are the lines the rewriter node will improve.
    """
    bullets = []
    target_sections = ["experience", "projects"]

    for sec in target_sections:
        content = sections.get(sec, "")
        for line in content.splitlines():
            stripped = line.strip()
            # common bullet markers: •, -, *, or lines starting with a verb
            if stripped.startswith(("•", "-", "*", "–")):
                clean = stripped.lstrip("•-*– ").strip()
                if len(clean) > 10:  # skip very short noise lines
                    bullets.append(clean)
            elif len(stripped) > 30 and stripped[0].isupper():
                # likely a sentence-style bullet without a marker
                bullets.append(stripped)

    return bullets


def parse_resume(pdf_path: str) -> dict:
    """
    Master function — call this from the Parser Node.
    Returns: {raw_text, sections, bullets}
    """
    raw_text = extract_text_from_pdf(pdf_path)
    sections = split_into_sections(raw_text)
    bullets = extract_bullets(sections)

    return {
        "raw_text": raw_text,
        "sections": sections,
        "bullets": bullets,
    }
