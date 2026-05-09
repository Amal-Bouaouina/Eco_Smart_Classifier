FROM python:3.11-slim

WORKDIR /app

# Dépendances système
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copier requirements
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# NLTK downloads
RUN python -c "\
import nltk; \
nltk.download('punkt', quiet=True); \
nltk.download('punkt_tab', quiet=True); \
nltk.download('stopwords', quiet=True); \
nltk.download('wordnet', quiet=True); \
nltk.download('omw-1.4', quiet=True)"

# Copier le code source seulement
COPY src/ ./src/

# Créer les dossiers vides
RUN mkdir -p data/processed models reports/figures logs

# Créer __init__.py
RUN touch src/__init__.py \
    src/api/__init__.py \
    src/application/__init__.py \
    src/module_1_pretraitement/__init__.py \
    src/module_2_class_reg/__init__.py \
    src/module_3_clustering/__init__.py \
    src/module_4_NLP/__init__.py \
    src/module_5_multimodal/__init__.py \
    src/monitoring/__init__.py

EXPOSE 8000 8001

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"]