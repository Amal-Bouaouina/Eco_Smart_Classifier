# =============================================================================
# tests/test_api.py
# Tests de l'API FastAPI — endpoint /predict et /health
# =============================================================================

import pytest
import numpy as np
import os
import joblib
import sys
import tempfile

# =============================================================================
# FIXTURE : CLIENT DE TEST AVEC MODÈLES MOCKÉS
# =============================================================================

@pytest.fixture(scope="module")
def api_client(fitted_classifier, fitted_scaler, fitted_ohe, fitted_le,
               fitted_tfidf, fitted_regressor, tmp_path_factory):
    """
    Crée un TestClient FastAPI avec des modèles légers (fixtures synthétiques).
    Injecte les artefacts dans les répertoires attendus par l'API.
    """
    tmp_path = tmp_path_factory.mktemp("api_test")

    # Créer la structure de dossiers
    processed_dir = tmp_path / "data" / "processed"
    models_dir = tmp_path / "models"
    processed_dir.mkdir(parents=True)
    models_dir.mkdir(parents=True)

    # Sauvegarder les artefacts
    joblib.dump(fitted_scaler, processed_dir / "scaler.pkl")
    joblib.dump(fitted_ohe, processed_dir / "onehot_encoder.pkl")
    joblib.dump(fitted_le, processed_dir / "label_encoder.pkl")
    joblib.dump(fitted_classifier, models_dir / "multimodal_classifier.pkl")
    joblib.dump(fitted_tfidf, models_dir / "tfidf_vectorizer.pkl")
    joblib.dump(fitted_regressor, models_dir / "best_regressor.pkl")

    # Changer le répertoire de travail vers tmp_path pour que l'API
    # trouve ses artefacts (les chemins sont relatifs dans app.py)
    original_dir = os.getcwd()
    os.chdir(tmp_path)

    # Importer l'app après avoir changé le cwd
    # On recharge le module pour qu'il charge les nouveaux artefacts
    if "src.api.app" in sys.modules:
        del sys.modules["src.api.app"]

    os.chdir(original_dir)  # Revenir pour que l'import fonctionne

    # On injecte directement les artefacts dans l'app
    from fastapi.testclient import TestClient
    import src.api.app as app_module

    # Injection des mocks
    app_module.scaler = fitted_scaler
    app_module.ohe = fitted_ohe
    app_module.le = fitted_le
    app_module.classifier = fitted_classifier
    app_module.vectorizer = fitted_tfidf
    app_module.regressor = fitted_regressor

    client = TestClient(app_module.app)
    yield client

    # Nettoyage
    app_module.scaler = None
    app_module.ohe = None
    app_module.le = None
    app_module.classifier = None
    app_module.vectorizer = None
    app_module.regressor = None


# Payload valide de référence
VALID_PAYLOAD = {
    "Poids": 50.0,
    "Volume": 100.0,
    "Conductivite": 0.5,
    "Opacite": 0.8,
    "Rigidite": 5.0,
    "Source": "Usine_A",
    "Rapport_Collecte": "Lot de plastique récupéré en bon état.",
}


# =============================================================================
# 1. TESTS DE L'ENDPOINT HEALTH
# =============================================================================

class TestHealthEndpoints:

    def test_root_returns_ok(self, api_client):
        """GET / doit retourner status ok."""
        response = api_client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"

    def test_health_endpoint(self, api_client):
        """GET /health doit retourner le statut détaillé."""
        response = api_client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "models_loaded" in data

    def test_root_has_version(self, api_client):
        """GET / doit inclure le champ version."""
        response = api_client.get("/")
        assert "version" in response.json()


# =============================================================================
# 2. TESTS DE L'ENDPOINT /predict — CAS NOMINAUX
# =============================================================================

class TestPredictEndpoint:

    def test_predict_returns_200(self, api_client):
        """POST /predict avec payload valide → 200."""
        response = api_client.post("/predict", json=VALID_PAYLOAD)
        assert response.status_code == 200

    def test_predict_has_categorie_predite(self, api_client):
        """La réponse doit contenir categorie_predite."""
        response = api_client.post("/predict", json=VALID_PAYLOAD)
        assert "categorie_predite" in response.json()

    def test_predict_has_prix_estime(self, api_client):
        """La réponse doit contenir prix_estime (peut être None)."""
        response = api_client.post("/predict", json=VALID_PAYLOAD)
        data = response.json()
        assert "prix_estime" in data

    def test_predict_categorie_is_string(self, api_client):
        """categorie_predite doit être une chaîne."""
        response = api_client.post("/predict", json=VALID_PAYLOAD)
        cat = response.json()["categorie_predite"]
        assert isinstance(cat, str)
        assert len(cat) > 0

    def test_predict_prix_is_float_or_none(self, api_client):
        """prix_estime doit être un float ou None."""
        response = api_client.post("/predict", json=VALID_PAYLOAD)
        prix = response.json()["prix_estime"]
        assert prix is None or isinstance(prix, float)

    def test_predict_different_sources(self, api_client):
        """L'API doit accepter toutes les sources connues."""
        sources = ["Usine_A", "Usine_B", "Centre_Tri", "Collecte_Citoyenne"]
        for src in sources:
            payload = {**VALID_PAYLOAD, "Source": src}
            response = api_client.post("/predict", json=payload)
            assert response.status_code == 200, f"Erreur pour Source={src}"

    def test_predict_unknown_source(self, api_client):
        """Une source inconnue doit être gérée (handle_unknown='ignore' dans OHE)."""
        payload = {**VALID_PAYLOAD, "Source": "Source_Inconnue_XYZ"}
        response = api_client.post("/predict", json=payload)
        # L'OHE avec handle_unknown='ignore' ne doit pas faire planter l'API
        assert response.status_code == 200

    def test_predict_long_text(self, api_client):
        """Un texte long dans Rapport_Collecte doit être géré sans erreur."""
        long_text = "Lot de plastique recyclé. " * 50
        payload = {**VALID_PAYLOAD, "Rapport_Collecte": long_text}
        response = api_client.post("/predict", json=payload)
        assert response.status_code == 200

    def test_predict_special_chars_in_text(self, api_client):
        """Les caractères spéciaux dans le texte ne doivent pas faire planter."""
        payload = {**VALID_PAYLOAD, "Rapport_Collecte": "Déchets à 50€/tonne — qualité A+!"}
        response = api_client.post("/predict", json=payload)
        assert response.status_code == 200

    def test_predict_is_deterministic(self, api_client):
        """La même requête doit toujours retourner la même prédiction."""
        r1 = api_client.post("/predict", json=VALID_PAYLOAD).json()
        r2 = api_client.post("/predict", json=VALID_PAYLOAD).json()
        assert r1["categorie_predite"] == r2["categorie_predite"]


# =============================================================================
# 3. TESTS DE VALIDATION DES ENTRÉES — CAS D'ERREUR
# =============================================================================

class TestInputValidation:

    def test_missing_field_returns_422(self, api_client):
        """Un champ obligatoire manquant → 422 Unprocessable Entity."""
        payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "Poids"}
        response = api_client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_negative_poids_returns_422(self, api_client):
        """Poids négatif doit être rejeté par la validation Pydantic."""
        payload = {**VALID_PAYLOAD, "Poids": -10.0}
        response = api_client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_zero_volume_returns_422(self, api_client):
        """Volume = 0 doit être rejeté (gt=0)."""
        payload = {**VALID_PAYLOAD, "Volume": 0.0}
        response = api_client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_conductivite_out_of_range_returns_422(self, api_client):
        """Conductivite > 1 doit être rejeté (le=1)."""
        payload = {**VALID_PAYLOAD, "Conductivite": 1.5}
        response = api_client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_empty_rapport_returns_422(self, api_client):
        """Rapport_Collecte vide doit être rejeté (min_length=1)."""
        payload = {**VALID_PAYLOAD, "Rapport_Collecte": ""}
        response = api_client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_empty_body_returns_422(self, api_client):
        """Corps vide → 422."""
        response = api_client.post("/predict", json={})
        assert response.status_code == 422

    def test_wrong_type_poids_returns_422(self, api_client):
        """Poids de type string → 422."""
        payload = {**VALID_PAYLOAD, "Poids": "lourds"}
        response = api_client.post("/predict", json=payload)
        assert response.status_code == 422


# =============================================================================
# 4. TEST D'INTÉGRATION COMPLET
# =============================================================================

class TestFullIntegration:

    def test_predict_response_structure(self, api_client):
        """Vérifie la structure complète de la réponse."""
        response = api_client.post("/predict", json=VALID_PAYLOAD)
        assert response.status_code == 200
        data = response.json()

        # Champs obligatoires
        assert "categorie_predite" in data
        assert "prix_estime" in data

        # Types
        assert isinstance(data["categorie_predite"], str)
        assert data["prix_estime"] is None or isinstance(data["prix_estime"], (int, float))

    def test_predict_multiple_requests(self, api_client):
        """Plusieurs requêtes successives ne doivent pas dégrader les performances."""
        for i in range(5):
            payload = {**VALID_PAYLOAD, "Poids": float(10 + i * 10)}
            response = api_client.post("/predict", json=payload)
            assert response.status_code == 200