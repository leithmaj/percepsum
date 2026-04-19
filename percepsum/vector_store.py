import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from dataclasses import dataclass, field


@dataclass
class VectorStore:
    """
    Encapsule l'index FAISS et les métadonnées associées.
    Permet la recherche sémantique sur les chunks du rapport.
    """
    index: faiss.Index
    chunk_names: list[str]
    chunks: dict[str, str]
    model_name: str
    dim: int
    _model: SentenceTransformer = field(init=False, repr=False)

    def __post_init__(self):
        self._model = SentenceTransformer(self.model_name)

    def search(self, query: str, top_k: int = 2) -> list[dict]:
        """Recherche sémantique — retourne les top_k chunks."""
        vec = self._model.encode(
            query, normalize_embeddings=True
        ).reshape(1, -1).astype(np.float32)

        scores, indices = self.index.search(vec, k=top_k)

        return [
            {
                "chunk_name": self.chunk_names[idx],
                "text": self.chunks[self.chunk_names[idx]],
                "score": float(scores[0][i])
            }
            for i, idx in enumerate(indices[0])
        ]

    def get_embedding_model(self) -> SentenceTransformer:
        return self._model


def build_vector_store(
    chunks: dict[str, str],
    model_name: str = "all-MiniLM-L6-v2"
) -> VectorStore:
    """
    Construit un VectorStore depuis un dict de chunks.
    """
    model = SentenceTransformer(model_name)
    chunk_names = list(chunks.keys())

    vectors = np.array(
        [
            model.encode(chunks[name], normalize_embeddings=True)
            for name in chunk_names
        ],
        dtype=np.float32
    )

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    return VectorStore(
        index=index,
        chunk_names=chunk_names,
        chunks=chunks,
        model_name=model_name,
        dim=dim
    )