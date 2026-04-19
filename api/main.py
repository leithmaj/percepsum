import os
from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from percepsum import (
    segment_report,
    clean_chunk,
    build_vector_store,
    Summarizer,
    NeutralityEvaluator,
    VALID_PROFILES,
)

load_dotenv()

# ---------------------------------------------------------------------------
# Lifespan — chargement des modèles au démarrage, une seule fois
# ---------------------------------------------------------------------------

app_state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Charge les modèles lourds au démarrage du serveur.
    Evite de les recharger à chaque requête.
    """
    print("Chargement des modèles...")

    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    app_state["embed_model"] = embed_model
    app_state["evaluator"] = NeutralityEvaluator(embed_model)
    app_state["summarizer"] = Summarizer()

    # Charger le rapport sample par défaut
    sample_path = Path("data/sample_report.txt")
    if sample_path.exists():
        raw = sample_path.read_text(encoding="utf-8")
        chunks = {k: clean_chunk(v)
                  for k, v in segment_report(raw).items()}
        app_state["default_chunks"] = chunks
        app_state["default_source"] = "\n\n".join(chunks.values())
        app_state["default_store"] = build_vector_store(
            chunks, model_name="all-MiniLM-L6-v2"
        )
        print("Rapport sample chargé")
    else:
        print("Aucun rapport sample trouvé — upload requis")

    print("API prête")
    yield
    app_state.clear()


app = FastAPI(
    title="PercepSum API",
    description="Adaptive summarization for perceptive instruction reports.",
    version="1.0.0",
    lifespan=lifespan
)


# ---------------------------------------------------------------------------
# Schémas Pydantic
# ---------------------------------------------------------------------------

class SummarizeRequest(BaseModel):
    report_text: str | None = None
    # Si None, utilise le rapport sample chargé au démarrage


class SentenceScore(BaseModel):
    sentence: str
    best_chunk: str
    entailment: float
    neutral: float
    contradiction: float


class NeutralityResult(BaseModel):
    composite_score: float
    status: str
    alert: bool
    cosine_similarity: float
    nli_entailment: float
    nli_neutral: float
    nli_contradiction: float
    sentence_scores: list[SentenceScore]


class SummarizeResponse(BaseModel):
    profile: str
    summary: str
    model: str
    temperature: float
    elapsed_seconds: float
    input_tokens: int
    output_tokens: int
    neutrality: NeutralityResult


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": "embed_model" in app_state,
        "sample_report_loaded": "default_chunks" in app_state
    }


@app.post("/summarize/{profile}", response_model=SummarizeResponse)
def summarize(profile: str, request: SummarizeRequest):
    """
    Génère un résumé adaptatif pour le profil donné.

    Profils valides : decision_maker, creative, analyst

    Si report_text est fourni dans le body, il est utilisé.
    Sinon, le rapport sample chargé au démarrage est utilisé.
    """
    if profile not in VALID_PROFILES:
        raise HTTPException(
            status_code=422,
            detail=f"Profil invalide : {profile}. "
                   f"Valeurs valides : {VALID_PROFILES}"
        )

    # Résoudre la source
    if request.report_text:
        raw_chunks = segment_report(request.report_text)
        chunks = {k: clean_chunk(v) for k, v in raw_chunks.items()}
        source_full = "\n\n".join(chunks.values())
    elif "default_chunks" in app_state:
        chunks = app_state["default_chunks"]
        source_full = app_state["default_source"]
    else:
        raise HTTPException(
            status_code=400,
            detail="Aucun rapport disponible. "
                   "Fournir report_text dans le body."
        )

    # Résumé
    try:
        summary_data = app_state["summarizer"].summarize(
            profile=profile,
            chunks=chunks
        )
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"Erreur Gemini API : {str(e)}"
        )

    # Évaluation neutralité
    neutrality = app_state["evaluator"].evaluate(
        source_full=source_full,
        chunks=chunks,
        summary=summary_data["summary"]
    )

    return SummarizeResponse(
        **summary_data,
        neutrality=NeutralityResult(**neutrality)
    )


@app.get("/profiles")
def list_profiles():
    """Liste les profils disponibles avec leur description."""
    return {
        "profiles": {
            "decision_maker": "Risk indicators, threshold alerts, decision pivots",
            "creative": "Unresolved perceptive tensions, ambiguities, underperformance",
            "analyst": "Perceptive fragilities, influence vectors, exploitable weaknesses"
        }
    }