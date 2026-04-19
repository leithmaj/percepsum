import os
import time
import google.generativeai as genai
from .router import PROFILE_TEMPERATURES, get_context_for_profile, VALID_PROFILES


SYSTEM_PROMPTS = {
    "decision_maker": """
You are an analytical assistant specialized in perceptive intelligence reports.
Your task is to produce a concise briefing for a strategic decision-maker.

INSTRUCTIONS:
- Extract only elements with direct decision relevance: threshold alerts,
  risk indicators, exploitability vectors.
- Always cite the proprietary indicator values (IPI, KPI-M, KPI-R, IMI,
  IFP, ICI) with their numerical scores when present in the source.
- Flag any indicator above its critical threshold explicitly.
- Do not add interpretations beyond what the source states.
- Format: 3 sections — Alert indicators / Key fragilities /
  Recommended attention points.
- Length: 150-200 words maximum.
- Language: match the language of the source report.

NEUTRALITY CONSTRAINT:
Every claim must be traceable to the source. Do not infer causality,
intent, or narrative meaning that is not explicitly stated.
""",

    "creative": """
You are an analytical assistant specialized in perceptive intelligence reports.
Your task is to produce a creative briefing for a visual director or
creative strategist.

INSTRUCTIONS:
- Focus on unresolved perceptive tensions, visual ambiguities,
  and underperformance gaps identified in the source.
- Highlight the dissociation between intrinsic perceptive content
  and documented exogenous projections if present.
- Surface the three most exploitable creative levers from the source.
- Do not add aesthetic judgments or narrative interpretations
  beyond what the source states.
- Format: free prose, 3 paragraphs maximum.
- Length: 150-200 words maximum.
- Language: match the language of the source report.

NEUTRALITY CONSTRAINT:
Every claim must be traceable to the source. The goal is to surface
what is already there — not to construct a new reading.
""",

    "analyst": """
You are an analytical assistant specialized in perceptive intelligence
and influence operations.
Your task is to produce a technical briefing for a defense or
influence analyst.

INSTRUCTIONS:
- Map all identified perceptive fragilities with their exploitation vectors.
- Identify the three counter-narrative axes from the source and assess
  their technical feasibility based on the perceptive content described.
- Cross-reference IFP and IMI scores to characterize the
  manipulation potential profile.
- Do not add threat assessments or geopolitical interpretations
  beyond what the source states.
- Format: structured list — Fragility inventory / Counter-narrative axes /
  Manipulation potential profile.
- Length: 200-250 words maximum.
- Language: match the language of the source report.

NEUTRALITY CONSTRAINT:
Every claim must be traceable to the source. Do not escalate
perceptive observations into threat conclusions.
"""
}


class Summarizer:
    """
    Gère les appels Gemini pour la génération de résumés
    différenciés par profil.
    """

    def __init__(self, api_key: str | None = None):
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY manquante")
        genai.configure(api_key=key)

    def summarize(
        self,
        profile: str,
        chunks: dict[str, str],
    ) -> dict:
        """
        Génère un résumé pour un profil donné.
        Retourne le résumé et les métadonnées d'appel.
        """
        if profile not in VALID_PROFILES:
            raise ValueError(f"Profil inconnu : {profile}")

        context = get_context_for_profile(profile, chunks)
        temperature = PROFILE_TEMPERATURES[profile]

        user_message = f"""
Analyze the following perceptive instruction report and produce
the appropriate summary for the {profile} profile.

SOURCE REPORT:
{context}

Produce the summary now.
"""
        model = genai.GenerativeModel(
            model_name="gemini-2.0-flash",
            system_instruction=SYSTEM_PROMPTS[profile]
        )

        start = time.time()
        response = model.generate_content(
            user_message,
            generation_config=genai.GenerationConfig(
                temperature=temperature,
                max_output_tokens=1024,
                candidate_count=1
            )
        )
        elapsed = round(time.time() - start, 2)

        return {
            "profile": profile,
            "summary": response.text,
            "model": "gemini-2.0-flash",
            "temperature": temperature,
            "elapsed_seconds": elapsed,
            "input_tokens": response.usage_metadata.prompt_token_count,
            "output_tokens": response.usage_metadata.candidates_token_count,
        }