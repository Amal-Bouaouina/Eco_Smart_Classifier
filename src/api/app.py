# =============================================================================
# API Eco-Smart Classifier - FastAPI
# =============================================================================

import os
import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
from contextlib import asynccontextmanager
import warnings
warnings.filterwarnings("ignore")

# =============================================================================
# PATHS
# =============================================================================
PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"

# Modèles chargés globalement
models = {}
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge les modèles au démarrage"""
    print("=" * 60)
    print("CHARGEMENT DES MODÈLES")
    print("=" * 60)
    
    try:
        # Modèles du preprocessing
        models["scaler"] = joblib.load(os.path.join(PROCESSED_DIR, "scaler.pkl"))
        models["ohe"] = joblib.load(os.path.join(PROCESSED_DIR, "onehot_encoder.pkl"))
        models["le"] = joblib.load(os.path.join(PROCESSED_DIR, "label_encoder.pkl"))
        print("  ✓ Preprocessing models loaded")
        
        # Modèle multimodal (classification)
        classifier_path = os.path.join(MODELS_DIR, "multimodal_classifier.pkl")
        if os.path.exists(classifier_path):
            models["classifier"] = joblib.load(classifier_path)
            print("  ✓ Multimodal classifier loaded")
        else:
            models["classifier"] = None
            print("  ✗ Multimodal classifier not found")
        
        # Vectoriseur TF-IDF
        vectorizer_path = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
        if os.path.exists(vectorizer_path):
            models["vectorizer"] = joblib.load(vectorizer_path)
            print("  ✓ TF-IDF vectorizer loaded")
        else:
            models["vectorizer"] = None
            print("  ✗ TF-IDF vectorizer not found")
        
        # === NOUVEAU : Régresseur multimodal ===
        regressor_path = os.path.join(MODELS_DIR, "multimodal_regressor.pkl")
        if os.path.exists(regressor_path):
            models["regressor"] = joblib.load(regressor_path)
            print("  ✓ Multimodal regressor loaded")
        else:
            models["regressor"] = None
            print("  ⚠ Multimodal regressor not found (price estimation disabled)")
        
        # Noms des features
        feature_names_path = os.path.join(MODELS_DIR, "num_feature_names.pkl")
        if os.path.exists(feature_names_path):
            models["feature_names"] = joblib.load(feature_names_path)
            print("  ✓ Feature names loaded")
        
        print("=" * 60)
    except Exception as e:
        print(f"  ✗ Error loading models: {e}")
    
    yield
    print("Fermeture de l'API...")
# Création de l'application
app = FastAPI(
    title="Eco-Smart Classifier API",
    description="""
    ## API de classification et estimation de déchets
    
    Cette API permet de :
    - **Classifier** un déchet dans une catégorie (Papier, Plastique, Verre, Métal)
    - **Estimer** son prix de revente
    - Utiliser une description textuelle pour améliorer la prédiction
    
    ### Catégories disponibles
    - Papier
    - Plastique
    - Verre
    - Métal
    """,
    version="1.0.0",
    lifespan=lifespan
)

# =============================================================================
# MODÈLES DE DONNÉES
# =============================================================================

class WasteInput(BaseModel):
    """
    Entrée pour la prédiction
    """
    Poids: float = Field(..., ge=0, le=1000, description="Poids du déchet en kg")
    Volume: float = Field(..., ge=0, le=10000, description="Volume du déchet en litres")
    Conductivite: float = Field(..., ge=0, le=1, description="Conductivité électrique (0-1)")
    Opacite: float = Field(..., ge=0, le=1, description="Opacité du matériau (0-1)")
    Rigidite: float = Field(..., ge=1, le=10, description="Rigidité (1=très souple, 10=très rigide)")
    Source: str = Field(..., description="Source du déchet (Usine_A, Usine_B, Centre_Tri, Collecte_Citoyenne)")
    Rapport_Collecte: str = Field(..., min_length=3, description="Description textuelle du déchet")
    
    class Config:
        json_schema_extra = {
            "example": {
                "Poids": 50.0,
                "Volume": 100.0,
                "Conductivite": 0.5,
                "Opacite": 0.8,
                "Rigidite": 5.0,
                "Source": "Usine_A",
                "Rapport_Collecte": "Lot de plastique récupéré. Poids moyen, volume important. Matériau recyclable."
            }
        }

class PredictionResponse(BaseModel):
    """
    Réponse de l'API
    """
    categorie_predite: str = Field(..., description="Catégorie prédite")
    prix_estime: Optional[float] = Field(None, description="Prix de revente estimé (€)")
    probabilites: Optional[Dict[str, float]] = Field(None, description="Probabilités par catégorie")
    confidence: Optional[float] = Field(None, description="Niveau de confiance (0-1)")
    
    class Config:
        json_schema_extra = {
            "example": {
                "categorie_predite": "Plastique",
                "prix_estime": 4.50,
                "probabilites": {
                    "Métal": 0.05,
                    "Papier": 0.02,
                    "Plastique": 0.90,
                    "Verre": 0.03
                },
                "confidence": 0.90
            }
        }

# =============================================================================
# FONCTIONS UTILITAIRES
# =============================================================================

def preprocess_text(text: str) -> str:
    """Prétraitement du texte (identique au Module 4)"""
    import re
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize
    
    # Télécharger les ressources si nécessaire
    try:
        stop_words = set(stopwords.words('french'))
        lemmatizer = WordNetLemmatizer()
    except:
        import nltk
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        stop_words = set(stopwords.words('french'))
        lemmatizer = WordNetLemmatizer()
    
    # Ajout de stopwords spécifiques
    stop_words.update(["lot", "kg", "l", "matériau", "déchet"])
    
    text = text.lower()
    text = re.sub(r'[^a-zàâçéèêëïîôùûüÿ\s]', '', text)
    tokens = word_tokenize(text, language='french')
    tokens = [lemmatizer.lemmatize(token) for token in tokens 
              if token not in stop_words and len(token) > 2]
    return " ".join(tokens)

# =============================================================================
# ENDPOINTS
# =============================================================================

@app.get("/", response_class=HTMLResponse)
async def root():
    """Page d'accueil HTML"""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Eco-Smart Classifier API</title>
        <style>
            body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
                   max-width: 800px; margin: 50px auto; padding: 20px;
                   background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                   color: white; }
            .container { background: rgba(255,255,255,0.95); padding: 30px; border-radius: 15px;
                        box-shadow: 0 10px 30px rgba(0,0,0,0.2); color: #333; }
            h1 { color: #667eea; }
            .endpoint { background: #f0f0f0; padding: 10px; border-radius: 5px; 
                       font-family: monospace; margin: 10px 0; }
            code { background: #e0e0e0; padding: 2px 5px; border-radius: 3px; }
            a { color: #667eea; text-decoration: none; }
            a:hover { text-decoration: underline; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>♻️ Eco-Smart Classifier API</h1>
            <p>API de classification automatique des déchets et estimation du prix de revente.</p>
            
            <h2>📡 Endpoints disponibles</h2>
            <div class="endpoint">
                <strong>POST /predict</strong> - Prédire la catégorie et le prix
            </div>
            <div class="endpoint">
                <strong>GET /health</strong> - Vérifier l'état de l'API
            </div>
            <div class="endpoint">
                <strong>GET /docs</strong> - Documentation interactive (Swagger)
            </div>
            <div class="endpoint">
                <strong>GET /redoc</strong> - Documentation alternative (ReDoc)
            </div>
            
            <h2>🚀 Exemple d'utilisation</h2>
            <code>
            curl -X POST "http://localhost:8000/predict" \\
                 -H "Content-Type: application/json" \\
                 -d '{"Poids":50.0,"Volume":100.0,"Conductivite":0.5,"Opacite":0.8,
                      "Rigidite":5.0,"Source":"Usine_A",
                      "Rapport_Collecte":"Lot de plastique récupéré."}'
            </code>
            
            <p style="margin-top: 30px;">
                <a href="/docs">📖 Voir la documentation Swagger</a> |
                <a href="/redoc">📚 Voir ReDoc</a>
            </p>
        </div>
    </body>
    </html>
    """

@app.get("/health")
async def health():
    """Vérification de l'état de l'API"""
    status = {
        "status": "healthy",
        "models_loaded": list(models.keys()),
        "multimodal_available": models.get("classifier") is not None
    }
    return status

@app.post("/predict", response_model=PredictionResponse)
async def predict(waste: WasteInput):
    """
    Prédiction de la catégorie et du prix de revente
    
    ### Entrée
    - **Poids** : poids en kg (0-1000)
    - **Volume** : volume en litres (0-10000)
    - **Conductivite** : conductivité électrique (0-1)
    - **Opacite** : opacité du matériau (0-1)
    - **Rigidite** : rigidité (1-10)
    - **Source** : source du déchet
    - **Rapport_Collecte** : description textuelle
    
    ### Sortie
    - **categorie_predite** : catégorie prédite
    - **prix_estime** : prix estimé en euros
    - **probabilites** : probabilités par catégorie
    - **confidence** : niveau de confiance
    """
    try:
        # Vérification des modèles
        if models.get("classifier") is None:
            raise HTTPException(status_code=503, detail="Modèle non disponible")
        
        # 1. Préparer les données numériques (6 colonnes)
        num_data = pd.DataFrame([[
            waste.Poids,
            waste.Volume,
            waste.Conductivite,
            waste.Opacite,
            waste.Rigidite,
            0.0  # placeholder pour Prix_Revente
        ]], columns=["Poids", "Volume", "Conductivite", "Opacite", "Rigidite", "Prix_Revente"])
        
        # Normalisation
        num_scaled = models["scaler"].transform(num_data)
        # Supprimer la colonne Prix_Revente_scaled (dernière colonne)
        num_scaled = num_scaled[:, :-1]  # shape (1, 5)
        
        # 2. One-hot encoding de Source
        src_df = pd.DataFrame([[waste.Source]], columns=["Source"])
        src_encoded = models["ohe"].transform(src_df)
        if hasattr(src_encoded, "toarray"):
            src_array = src_encoded.toarray()
        else:
            src_array = src_encoded
        
        # 3. Concaténer les features numériques
        num_feat = np.hstack([num_scaled, src_array])
        
        # 4. Prétraitement du texte
        text_clean = preprocess_text(waste.Rapport_Collecte)
        text_vec = models["vectorizer"].transform([text_clean]).toarray()
        
        # 5. Fusion
        X_final = np.hstack([num_feat, text_vec])
        
        # 6. Prédiction de la catégorie
        cat_enc = models["classifier"].predict(X_final)[0]
        categorie = models["le"].inverse_transform([cat_enc])[0]
        
        # 7. Probabilités (si disponible)
        probabilites = None
        confidence = None
        if hasattr(models["classifier"], "predict_proba"):
            probas = models["classifier"].predict_proba(X_final)[0]
            classes = models["le"].classes_
            probabilites = {cls: float(prob) for cls, prob in zip(classes, probas)}
            confidence = float(max(probas))
        
        # 8. Prédiction du prix (si régresseur disponible)
        prix = None
        if models.get("regressor") is not None:
            prix_val = models["regressor"].predict(X_final)[0]
            prix = round(float(prix_val), 2)
        
        # 9. Retourner la réponse
        return PredictionResponse(
            categorie_predite=categorie,
            prix_estime=prix,
            probabilites=probabilites,
            confidence=confidence
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# =============================================================================
# POUR LANCER L'API (si exécution directe)
# =============================================================================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )