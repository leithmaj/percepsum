FROM python:3.11-slim

# Répertoire de travail
WORKDIR /app

# Dépendances système minimales
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Dépendances Python d'abord — layer caché si requirements.txt ne change pas
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Code source
COPY percepsum/ ./percepsum/
COPY api/ ./api/
COPY data/sample_report.txt ./data/sample_report.txt

# Pré-télécharger les modèles au build — pas au runtime
# Evite un cold start de 2-3 minutes au premier appel
RUN python -c "\
from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('all-MiniLM-L6-v2'); \
CrossEncoder('cross-encoder/nli-MiniLM2-L6-H768'); \
print('Modèles téléchargés')"

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]