# PercepSum

**Pipeline de résumé adaptatif pour rapports d'instruction perceptive Lynx_Argos.**

Développé dans le cadre d'une candidature chez MuseIA — deeptech française
d'intelligence perceptive augmentée par l'IA.

## Problème adressé

Les rapports d'instruction perceptive produits par Lynx_Argos sont denses et
rigoureux. PercepSum les condense automatiquement en 3 formats actionnables
selon le profil du destinataire, tout en mesurant la neutralité sémantique
du résumé produit (absence de sur-interprétation LLM).

## Profils supportés

| Profil | Focus |
|--------|-------|
| `décideur` | Risques, KPIs d'alerte, arbitrages |
| `créatif` | Tensions perceptives, ambiguïtés, sous-performance |
| `analyste` | Fragilités perceptives, vecteurs d'influence |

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
| LLM | Gemini 2.0 Flash |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| Vector store | FAISS (in-memory) |
| NLI model | cross-encoder/nli-deberta-v3-small |
| API | FastAPI + Uvicorn |
| Infra | Docker + docker-compose |

## Project structure
percepsum/
├── notebooks/          # Step-by-step exploration (01 → 05)
├── percepsum/          # Core Python package
├── data/               # Sample reports
├── api/                # FastAPI app
└── tests/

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

A core output of this project is a structured analysis of where LLMs fail
at neutral summarization — hallucination, narrative bias, overconfidence —
and why Bayesian inference offers a more principled direction for
perceptive uncertainty modeling at horizon 2027.

See `notebooks/04_neutrality_eval.ipynb` for the full argument.

---

*Built by Leith Majdoub*