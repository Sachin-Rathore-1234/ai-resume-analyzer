# 📄 AI Resume Analyzer & ATS Optimizer

A production-style **multi-agent resume analysis pipeline** built with LangGraph. Upload a resume and either paste a job description or just enter a target role — the system scores ATS compatibility, identifies missing skills, and rewrites bullet points using an open source LLM.

🔗 **Tech Stack:** LangGraph · LangChain · Groq (LLaMA 3.3 70B) · BGE Embeddings · MLflow · Streamlit

---

## ✨ Features

- **Auto JD Generation** — no job description? Just enter a role like "ML Engineer" and an LLM generates a realistic JD
- **Section-wise ATS Scoring** — weighted cosine similarity across skills, experience, projects, education
- **Two-Stage Keyword Gap Detection** — exact text matching + embedding similarity fallback, with skill variation handling (`pytorch` ↔ `torch`, `k8s` ↔ `kubernetes`)
- **AI Bullet Rewriter** — STAR-format rewrites with missing keywords naturally incorporated
- **Model Fallback Chain** — 4 Groq models in sequence so rate limits don't break the pipeline
- **MLflow Experiment Tracking** — every run logged with ATS scores, gap counts, and section breakdowns
- **LangSmith Tracing** — full observability into every node execution

---

## 🏗️ Architecture

┌──────────────────┐
                │   JD Generator   │  (skipped if JD provided)
                └────────┬─────────┘
                         ▼
                ┌──────────────────┐
                │      Parser      │  PDF → structured sections
                └────────┬─────────┘
                         ▼
              ┌──────────────────────┐
              │ failed? → Report End │
              └──────────┬───────────┘
                         ▼ (success)
                ┌──────────────────┐
                │   ATS Scorer     │  weighted section scoring
                └────────┬─────────┘
                         ▼
                ┌──────────────────┐
                │  Keyword Gap     │  exact match + embedding fallback
                └────────┬─────────┘
                         ▼
                ┌──────────────────┐
                │ Bullet Rewriter  │  LLM rewrite + keyword injection
                └────────┬─────────┘
                         ▼
                ┌──────────────────┐
                │ Report Generator │  final structured report
                └──────────────────┘

Each node is a pure function reading from and writing to a shared **typed LangGraph state** (`ResumeState`). The graph has one conditional edge — if parsing fails, it short-circuits directly to the report node instead of crashing the pipeline.

---

## 📂 Project Structure

ai-resume-analyzer/

├── main.py                    # Streamlit UI

├── graph.py                   # LangGraph pipeline wiring

├── state.py                   # Shared state schema

├── nodes/

│   ├── parser.py               # PDF → structured sections

│   ├── ats_scorer.py           # Weighted semantic scoring

│   ├── keyword_gap.py          # Two-stage gap detection

│   ├── bullet_rewriter.py      # LLM rewriting with fallback chain

│   └── report_generator.py     # Final report aggregation

├── utils/

│   ├── pdf_reader.py            # pdfplumber extraction + section detection

│   ├── embeddings.py            # BGE embedding utilities

│   ├── jd_generator.py          # Auto JD generation from role name

│   └── tracker.py               # MLflow logging

└── requirements.txt

---

## 🚀 Setup

```bash
git clone https://github.com/Sachin-Rathore-1234/ai-resume-analyzer.git
cd ai-resume-analyzer

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

Create a `.env` file:

GROQ_API_KEY=your_groq_key_here

LANGCHAIN_TRACING_V2=true

LANGCHAIN_API_KEY=your_langsmith_key_here

LANGCHAIN_PROJECT=ai-resume-analyzer

Get a free Groq key at [console.groq.com](https://console.groq.com) and a free LangSmith key at [smith.langchain.com](https://smith.langchain.com).

Run the app:
```bash
streamlit run main.py
```

Optionally run MLflow dashboard alongside:
```bash
mlflow ui
```

---

## 🧠 Key Engineering Decisions

**Why two-stage keyword detection?**
Comparing a full resume's embedding against a single keyword like `"Python"` produces misleadingly low similarity scores due to scale mismatch — a 500-word document vector vs. a 1-word vector rarely scores high even when the skill is clearly present. The fix: check for exact text match (and common variations) first; only fall back to embedding similarity for skills not found via text matching.

**Why a model fallback chain?**
Free-tier LLM APIs have daily token limits. Rather than letting the whole pipeline fail on a 429 error, each bullet rewrite tries up to 4 Groq models in sequence (`llama-3.3-70b-versatile` → `llama-3.1-8b-instant` → `gemma2-9b-it` → `mixtral-8x7b-32768`), falling back gracefully to the original bullet if all models fail.

**Why LangGraph over a simple chain?**
Typed shared state removes the need to pass variables across 5 layers of function calls. Conditional edges allow the pipeline to short-circuit on failure instead of crashing. This mirrors how production multi-agent systems are structured.

---

## 📊 Observability

Every analysis run is logged to **MLflow** with:
- ATS score (overall + per-section)
- Missing skill counts
- Bullets improved / total bullets

Every LLM call is traced via **LangSmith** — prompts, responses, latency, and token usage per node.

---

## 🔮 Future Improvements

- Fine-tune a DistilBERT classifier on labeled resume-JD pairs for more accurate ATS scoring (vs. pure cosine similarity)
- Parallelize ATS scoring and keyword gap nodes using LangGraph's `Send()` API
- Replace heuristic section detection with a fine-tuned NER model for non-standard resume formats
- Add a vector store (LanceDB) for chunk-level JD retrieval instead of full-text comparison

---

## 👤 Author

**Sachin Rathore** — B.Tech Civil Engineering, IIT (BHU) Varanasi
[Portfolio](https://sachin-rathore-1234.github.io) · [GitHub](https://github.com/Sachin-Rathore-1234) · [Hugging Face](https://huggingface.co/Radhe09)
