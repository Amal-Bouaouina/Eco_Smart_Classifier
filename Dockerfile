FROM python:3.11-slim

WORKDIR /app

# Dépendances système
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copier les requirements et installer
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Télécharger les ressources NLTK
RUN python -c "\
import nltk; \
[nltk.download(r, quiet=True) for r in \
 ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']]"

# Copier le code source
COPY src/ ./src/
COPY data/processed/ ./data/processed/
COPY models/ ./models/

# Créer les dossiers nécessaires
RUN mkdir -p reports/figures reports/metrics

# Fichier __init__.py pour les packages
RUN touch src/__init__.py src/api/__init__.py \
    src/data/__init__.py src/models/__init__.py \
    src/nlp/__init__.py

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]