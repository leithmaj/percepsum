import numpy as np
from scipy.spatial.distance import cosine
from sentence_transformers import SentenceTransformer, CrossEncoder


class NeutralityEvaluator:
    """
    Évalue la neutralité sémantique d'un résumé par rapport
    à la source via cosine similarity et NLI entailment.
    """

    def __init__(
        self,
        embed_model: SentenceTransformer,
        nli_model_name: str = "cross-encoder/nli-MiniLM2-L6-H768",
        w_cosine: float = 0.4,
        w_nli: float = 0.6
    ):
        self.embed_model = embed_model
        self.nli_model = CrossEncoder(nli_model_name)
        self.w_cosine = w_cosine
        self.w_nli = w_nli

    def cosine_similarity(self, source: str, summary: str) -> float:
        src_vec = self.embed_model.encode(
            source, normalize_embeddings=True
        )
        sum_vec = self.embed_model.encode(
            summary, normalize_embeddings=True
        )
        return round(float(1 - cosine(src_vec, sum_vec)), 4)

    def nli_score(
        self,
        chunks: dict[str, str],
        summary: str
    ) -> dict:
        sentences = [
            s.strip()
            for s in summary.replace("\n", " ").split(".")
            if len(s.strip()) > 20
        ]

        if not sentences:
            return {
                "entailment": 0.0, "neutral": 0.0,
                "contradiction": 0.0, "n_sentences": 0,
                "sentence_scores": []
            }

        chunk_texts = list(chunks.values())
        chunk_vecs = self.embed_model.encode(
            chunk_texts, normalize_embeddings=True
        )
        sentence_vecs = self.embed_model.encode(
            sentences, normalize_embeddings=True
        )

        pairs = []
        best_chunks = []
        for i, sent_vec in enumerate(sentence_vecs):
            sims = chunk_vecs @ sent_vec
            best_idx = int(np.argmax(sims))
            pairs.append([chunk_texts[best_idx], sentences[i]])
            best_chunks.append(list(chunks.keys())[best_idx])

        raw_scores = self.nli_model.predict(
            pairs, apply_softmax=True, show_progress_bar=False
        )
        mean_scores = raw_scores.mean(axis=0)

        return {
            "contradiction": round(float(mean_scores[0]), 4),
            "neutral":       round(float(mean_scores[1]), 4),
            "entailment":    round(float(mean_scores[2]), 4),
            "n_sentences":   len(sentences),
            "sentence_scores": [
                {
                    "sentence":      sentences[i],
                    "best_chunk":    best_chunks[i],
                    "entailment":    round(float(raw_scores[i][2]), 4),
                    "neutral":       round(float(raw_scores[i][1]), 4),
                    "contradiction": round(float(raw_scores[i][0]), 4),
                }
                for i in range(len(sentences))
            ]
        }

    def evaluate(
        self,
        source_full: str,
        chunks: dict[str, str],
        summary: str
    ) -> dict:
        """
        Retourne le score composite de neutralité
        avec statut et détail des métriques.
        """
        cos_sim = self.cosine_similarity(source_full, summary)
        nli = self.nli_score(chunks, summary)

        composite = round(
            self.w_cosine * cos_sim + self.w_nli * nli["entailment"],
            4
        )

        status = (
            "NEUTRE"    if composite > 0.75 else
            "ATTENTION" if composite > 0.60 else
            "ALERTE"
        )

        return {
            "composite_score":   composite,
            "status":            status,
            "alert":             composite <= 0.60,
            "cosine_similarity": cos_sim,
            "nli_entailment":    nli["entailment"],
            "nli_neutral":       nli["neutral"],
            "nli_contradiction": nli["contradiction"],
            "sentence_scores":   nli["sentence_scores"]
        }