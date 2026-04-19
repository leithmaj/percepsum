# PercepSum

**Adaptive summarization pipeline for dense analytical reports.**

Dense analytical reports are rigorous by design — but that same density
creates a transmission problem. A strategic decision-maker, a creative
director, and a defense analyst need different signals from the same
document. Generic summarization loses this distinction.

PercepSum routes each report through profile-specific prompting and
measures whether the LLM stayed faithful to the source — or drifted
into narrative interpretation not present in the original.

---

## What it does

Takes a dense perceptive instruction report and automatically produces
three condensed, actionable summaries tailored to different reader
profiles, alongside a semantic neutrality score for each output.

## Profiles

| Profile | Focus |
|---------|-------|
| `decision_maker` | Risk indicators, threshold alerts, decision pivots |
| `creative` | Unresolved perceptive tensions, ambiguities, underperformance |
| `analyst` | Perceptive fragilities, influence vectors, exploitable weaknesses |

## Architecture
Source report
→ Structural chunking (3 blocs)
→ Embedding + FAISS index
→ Profile router
→ LLM call × 3 (Gemini 2.0 Flash, profile-specific prompts)
→ Neutrality evaluation (cosine similarity + NLI entailment)
→ Summary + fidelity score

## Stack

| Layer | Technology |
|-------|-----------|
| LLM | Gemini 3.0 Flash |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector store | FAISS (in-memory) |
| NLI model | cross-encoder/nli-MiniLM2-L6-H768 |
| API | FastAPI + Uvicorn |
| Infra | Docker + docker-compose |

## Project structure
```text
percepsum/
├── notebooks/      # Step-by-step exploration (01 → 05)
├── percepsum/      # Core Python package
├── data/           # Sample reports
├── api/            # FastAPI app
└── tests/
```

## Quickstart

```bash
git clone https://github.com/leithmaj/percepsum
cd percepsum
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your GEMINI_API_KEY to .env
```

Run the notebooks in order:

```bash
jupyter notebook notebooks/
# 01_preprocessing → 02_embedding_rag → 03_summarization
# → 04_neutrality_eval → 05_full_pipeline_demo
```

Or run the API directly:

```bash
uvicorn api.main:app --reload
# POST /summarize/{profile}  →  summary + neutrality score
```

## On LLM limitations and the Bayesian path

A core output of this project is a structured analysis of where LLMs
fail at neutral summarization — hallucination, narrative bias,
overconfidence — and why Bayesian inference offers a more principled
direction for perceptive uncertainty modeling at horizon 2027.

See `notebooks/04_neutrality_eval.ipynb` for the full argument.

---

*Built by Leith Majdoub*