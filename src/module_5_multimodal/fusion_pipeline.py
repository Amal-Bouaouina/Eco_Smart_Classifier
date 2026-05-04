# MODULE 5 — PIPELINE MULTIMODAL (VERSION CORRIGÉE)
# Projet : Eco-Smart Classifier
# =============================================================================

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import numpy as np
import pandas as pd
import joblib
import warnings
import scipy.sparse as sp

from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                              mean_squared_error, r2_score)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier, XGBRegressor

import mlflow
import mlflow.sklearn

from src.module_4_NLP.text_classifier import preprocess_text

warnings.filterwarnings("ignore")

# Chemins
CLEAN_DATA_PATH = "data/processed/clean_data.csv"
PROCESSED_DIR   = "data/processed"
MODELS_DIR      = "models"
FIGURES_DIR     = "reports/figures"
NLP_MODELS_DIR  = os.path.join(MODELS_DIR, "nlp")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(NLP_MODELS_DIR, exist_ok=True)

ORIG_NUM_COLS = ["Poids", "Volume", "Conductivite", "Opacite", "Rigidite", "Prix_Revente"]


def build_multimodal_features(df: pd.DataFrame, scaler, ohe, tfidf_vec) -> np.ndarray:
    df = df.copy()
    df["Source"] = df["Source"].fillna("Inconnu")
    num_scaled = scaler.transform(df[ORIG_NUM_COLS])
    num_no_price = num_scaled[:, :-1]
    src_encoded = ohe.transform(df[["Source"]])
    src_array = src_encoded.toarray() if hasattr(src_encoded, "toarray") else src_encoded
    texts_clean = [preprocess_text(str(t)) for t in df["Rapport_Collecte"].values]
    text_vec = tfidf_vec.transform(texts_clean).toarray()
    X_final = np.hstack([num_no_price, src_array, text_vec])
    return X_final


def run_multimodal_pipeline():
    print("=" * 60)
    print("MODULE 5 — PIPELINE MULTIMODAL (CORRIGÉ)")
    print("=" * 60)

    # 1. CHARGEMENT
    print("\n1. CHARGEMENT DES DONNÉES")
    print("-" * 40)
    df = pd.read_csv(CLEAN_DATA_PATH)
    df_labeled = df.dropna(subset=["Categorie_enc"]).copy()
    print(f"Lignes avec label : {df_labeled.shape[0]}")
    print("\nDistribution des catégories:")
    print(df_labeled["Categorie"].value_counts())

    # 2. ENCODEURS
    print("\n2. CHARGEMENT DES ENCODEURS")
    print("-" * 40)
    scaler = joblib.load(os.path.join(PROCESSED_DIR, "scaler.pkl"))
    ohe = joblib.load(os.path.join(PROCESSED_DIR, "onehot_encoder.pkl"))
    le = joblib.load(os.path.join(PROCESSED_DIR, "label_encoder.pkl"))
   
    tfidf_path = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
    if os.path.exists(tfidf_path):
        tfidf_vec = joblib.load(tfidf_path)
        print(f"  ✓ TF-IDF vectorizer chargé")
    else:
        raise FileNotFoundError("Vectoriseur TF-IDF non trouvé !")

    # 3. FEATURES
    print("\n3. CONSTRUCTION DES FEATURES")
    print("-" * 40)
    X = build_multimodal_features(df_labeled, scaler, ohe, tfidf_vec)
    y = df_labeled["Categorie_enc"].astype(int).values
    y_reg = df_labeled["Prix_Revente"].values
    print(f"Shape X: {X.shape}")

    # 4. SPLIT
    print("\n4. SPLIT TRAIN / VAL / TEST")
    print("-" * 40)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    tv_idx, te_idx = next(sss1.split(X, y))
    X_tv, X_te = X[tv_idx], X[te_idx]
    y_tv, y_te = y[tv_idx], y[te_idx]
    y_reg_tv, y_reg_te = y_reg[tv_idx], y_reg[te_idx]

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.17647, random_state=42)
    tr_idx, va_idx = next(sss2.split(X_tv, y_tv))
    X_train, X_val = X_tv[tr_idx], X_tv[va_idx]
    y_train, y_val = y_tv[tr_idx], y_tv[va_idx]
    y_reg_train, y_reg_val = y_reg_tv[tr_idx], y_reg_tv[va_idx]

    print(f"Train: {X_train.shape[0]} | Val: {X_val.shape[0]} | Test: {X_te.shape[0]}")

    # 5. CLASSIFICATION
    print("\n" + "=" * 60)
    print("5. CLASSIFICATION MULTIMODALE")
    print("=" * 60)

    classifiers = {
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=15, min_samples_split=5, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            eval_metric="logloss", random_state=42),
    }

    best_clf = None
    best_f1 = 0.0
    best_name = ""

    for name, clf in classifiers.items():
        print(f"\n--- {name} ---")
        clf.fit(X_train, y_train)
        y_pred_val = clf.predict(X_val)
        acc = accuracy_score(y_val, y_pred_val)
        f1 = f1_score(y_val, y_pred_val, average="weighted")
        print(f"  Validation — Accuracy: {acc:.4f} | F1: {f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_clf = clf
            best_name = name

    # Test
    y_pred_test = best_clf.predict(X_te)
    test_acc = accuracy_score(y_te, y_pred_test)
    test_f1 = f1_score(y_te, y_pred_test, average="weighted")
    print(f"\nTest — Accuracy: {test_acc:.4f} | F1: {test_f1:.4f}")
    print("\nRapport de classification:")
    print(classification_report(y_te, y_pred_test, target_names=le.classes_))

    # 6. RÉGRESSION (avec filtrage des prix négatifs)
    print("\n" + "=" * 60)
    print("6. RÉGRESSION MULTIMODALE")
    print("=" * 60)

    # Filtrer les prix négatifs
    pos_mask_train = y_reg_train >= 0
    pos_mask_val = y_reg_val >= 0
    pos_mask_test = y_reg_te >= 0
   
    X_reg_train, y_reg_train_clean = X_train[pos_mask_train], y_reg_train[pos_mask_train]
    X_reg_val, y_reg_val_clean = X_val[pos_mask_val], y_reg_val[pos_mask_val]
    X_reg_test, y_reg_test_clean = X_te[pos_mask_test], y_reg_te[pos_mask_test]
   
    print(f"  Prix négatifs filtrés: Train={np.sum(~pos_mask_train)}, Test={np.sum(~pos_mask_test)}")

    reg = RandomForestRegressor(
        n_estimators=200, max_depth=15, min_samples_split=5,
        random_state=42, n_jobs=-1
    )
    reg.fit(X_reg_train, y_reg_train_clean)
   
    y_pred_reg = reg.predict(X_reg_test)
    y_pred_reg = np.maximum(y_pred_reg, 0)  # Forcer prix non négatifs
   
    rmse = np.sqrt(mean_squared_error(y_reg_test_clean, y_pred_reg))
    r2 = r2_score(y_reg_test_clean, y_pred_reg)
    print(f"Test — RMSE: {rmse:.4f} | R²: {r2:.4f}")

    # 7. SAUVEGARDE
    print("\n7. SAUVEGARDE")
    print("-" * 40)
    joblib.dump(best_clf, os.path.join(MODELS_DIR, "multimodal_classifier.pkl"))
    joblib.dump(reg, os.path.join(MODELS_DIR, "multimodal_regressor.pkl"))
    joblib.dump(tfidf_vec, os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"))
    print("  ✓ Modèles sauvegardés")

    # 8. TEST FINAL - Exemple Plastique (CORRIGÉ)
    print("\n8. TEST FINAL - Exemple Plastique")
    print("-" * 40)
    
    # Tester avec un plastique (6 colonnes pour le scaler)
    test_num = pd.DataFrame([[33.0, 95.0, 0.02, 0.4, 4.0, 0.0]], 
                            columns=["Poids", "Volume", "Conductivite", "Opacite", "Rigidite", "Prix_Revente"])
    test_num_scaled = scaler.transform(test_num)[:, :-1]  # Supprime la dernière colonne
    
    test_src = pd.DataFrame([["Usine_B"]], columns=["Source"])
    test_src_enc = ohe.transform(test_src)
    # Vérifier si c'est une matrice sparse et la convertir si nécessaire
    if hasattr(test_src_enc, "toarray"):
        test_src_enc = test_src_enc.toarray()
    
    test_text = preprocess_text("Lot plastique collecté à l'usine. Semi-rigide, non conducteur, translucide.")
    test_text_vec = tfidf_vec.transform([test_text])
    if hasattr(test_text_vec, "toarray"):
        test_text_vec = test_text_vec.toarray()
    
    X_test_final = np.hstack([test_num_scaled, test_src_enc, test_text_vec])
    
    pred_class = le.inverse_transform([best_clf.predict(X_test_final)[0]])[0]
    pred_price = max(0, reg.predict(X_test_final)[0])
    
    print(f"  Résultat pour 'Plastique':")
    print(f"    Catégorie prédite: {pred_class}")
    print(f"    Prix estimé: {pred_price:.2f} €")
    return best_clf, reg

if __name__ == "__main__":
    run_multimodal_pipeline()