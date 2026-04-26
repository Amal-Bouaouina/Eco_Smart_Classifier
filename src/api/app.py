# =============================================================================
# API REST — Eco-Smart Classifier
# Projet : Eco-Smart Classifier
# =============================================================================

import os
import numpy as np
import pandas as pd
import joblib
import scipy.sparse as sp

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Import en tête de fichier (correction critique : pas dans la fonction)
from src.module_4_NLP.text_classifier import preprocess_text

app = FastAPI(
    title="Eco-Smart Classifier",
    description="API de classification de déchets et estimation du prix de revente.",
    version="1.0.0",
)

# =============================================================================
# CHARGEMENT DES ARTEFACTS AU DÉMARRAGE
# =============================================================================
PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"

try:
    scaler = joblib.load(os.path.join(PROCESSED_DIR, "scaler.pkl"))
    ohe = joblib.load(os.path.join(PROCESSED_DIR, "onehot_encoder.pkl"))
    le = joblib.load(os.path.join(PROCESSED_DIR, "label_encoder.pkl"))
    classifier = joblib.load(os.path.join(MODELS_DIR, "multimodal_classifier.pkl"))
    vectorizer = joblib.load(os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"))
except FileNotFoundError as e:
    # En mode test (avant l'entraînement), on tolère l'absence des artefacts
    print(f"[WARNING] Artefact introuvable : {e}")
    scaler = ohe = le = classifier = vectorizer = None

# Régresseur optionnel
regressor = None
regressor_path = os.path.join(MODELS_DIR, "best_regressor.pkl")
if os.path.exists(regressor_path):
    try:
        regressor = joblib.load(regressor_path)
    except Exception:
        pass

# Colonnes numériques utilisées lors du fit du scaler
ORIG_NUM_COLS = ["Poids", "Volume", "Conductivite", "Opacite", "Rigidite", "Prix_Revente"]


# =============================================================================
# SCHÉMA DE L'ENTRÉE
# =============================================================================

class WasteInput(BaseModel):
    Poids: float = Field(..., gt=0, description="Poids en kg")
    Volume: float = Field(..., gt=0, description="Volume en litres")
    Conductivite: float = Field(..., ge=0, le=1, description="Conductivité [0-1]")
    Opacite: float = Field(..., ge=0, le=1, description="Opacité [0-1]")
    Rigidite: float = Field(..., gt=0, description="Rigidité")
    Source: str = Field(..., description="Source de collecte")
    Rapport_Collecte: str = Field(..., min_length=1,
                                   description="Description textuelle du lot")

    model_config = {
        "json_schema_extra": {
            "example": {
                "Poids": 50.0,
                "Volume": 100.0,
                "Conductivite": 0.5,
                "Opacite": 0.8,
                "Rigidite": 5.0,
                "Source": "Usine_A",
                "Rapport_Collecte": "Lot de plastique récupéré, bonne qualité.",
            }
        }
    }


class PredictionResponse(BaseModel):
    categorie_predite: str
    prix_estime: float | None = None


# =============================================================================
# ENDPOINTS
# =============================================================================

@app.get("/", tags=["health"])
def health():
    """Vérification que l'API est en ligne."""
    return {"status": "ok", "version": "1.0.0"}


@app.get("/health", tags=["health"])
def health_check():
    """Health check détaillé."""
    models_loaded = all([
        classifier is not None,
        vectorizer is not None,
        scaler is not None,
        ohe is not None,
        le is not None,
    ])
    return {
        "status": "ok" if models_loaded else "degraded",
        "models_loaded": models_loaded,
        "regressor_available": regressor is not None,
    }


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(waste: WasteInput):
    """
    Prédit la catégorie de déchet et estime le prix de revente.

    Pipeline :
    1. Normalisation des features numériques
    2. One-Hot Encoding de Source
    3. Prétraitement + TF-IDF du texte
    4. Concaténation sparse (hstack)
    5. Prédiction par le modèle multimodal
    """
    if classifier is None:
        raise HTTPException(
            status_code=503,
            detail="Modèle non disponible. Veuillez d'abord entraîner le pipeline.",
        )

    try:
        # 1. Features numériques — on met 0.0 pour Prix_Revente (pas utilisé)
        num_df = pd.DataFrame([[
            waste.Poids, waste.Volume, waste.Conductivite,
            waste.Opacite, waste.Rigidite, 0.0,
        ]], columns=ORIG_NUM_COLS)

        num_scaled = scaler.transform(num_df)
        num_no_price = num_scaled[:, :-1]  # on retire Prix_Revente (shape 1×5)

        # 2. One-Hot Encoding de Source
        src_df = pd.DataFrame([[waste.Source]], columns=["Source"])
        src_encoded = ohe.transform(src_df)
        src_array = (src_encoded.toarray()
                     if hasattr(src_encoded, "toarray") else src_encoded)

        # 3. TF-IDF sur le texte prétraité
        text_clean = preprocess_text(waste.Rapport_Collecte)
        text_vec = vectorizer.transform([text_clean])  # sparse

        # 4. Concaténation sparse
        X_final = sp.hstack([
            sp.csr_matrix(num_no_price),
            sp.csr_matrix(src_array),
            text_vec,
        ], format="csr")

        # 5. Prédiction de la catégorie
        cat_enc = classifier.predict(X_final)[0]
        categorie = le.inverse_transform([int(cat_enc)])[0]

        # 6. Estimation du prix (si régresseur disponible)
        prix = None
        if regressor is not None:
            prix_val = regressor.predict(X_final)[0]
            prix = round(float(prix_val), 2)

        return PredictionResponse(categorie_predite=categorie, prix_estime=prix)

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# =============================================================================
# POINT D'ENTRÉE
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)