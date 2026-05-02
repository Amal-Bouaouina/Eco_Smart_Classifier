# =============================================================================
# MODULE 5 — PIPELINE MULTIMODAL (Fusion numérique + NLP)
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


# =============================================================================
# CONSTRUCTION DES FEATURES MULTIMODALES
# =============================================================================

def build_multimodal_features(df: pd.DataFrame, scaler, ohe, tfidf_vec) -> np.ndarray:
    """
    Construit la matrice de features multimodale à partir de données BRUTES
    (non scalées). Le scaler est appliqué ici une seule fois.

    Pipeline :
    1. Scaling des features numériques brutes
    2. One-Hot Encoding de Source
    3. TF-IDF sur Rapport_Collecte
    4. Concaténation

    IMPORTANT : df doit contenir les valeurs originales (non scalées).
    """
    df = df.copy()

    # ── 1. Vérification que les données ne sont PAS déjà scalées ────────────
    cond_mean = df["Conductivite"].mean()
    if cond_mean < 0.01 or cond_mean > 2.0:
        # Valeur suspecte : probablement déjà scalée
        raise ValueError(
            f"Conductivite mean = {cond_mean:.4f} — les données semblent déjà "
            "scalées. Vérifiez que clean_data.csv contient des valeurs brutes."
        )

    # ── 2. Remplir les NaN de Source avant OHE ──────────────────────────────
    df["Source"] = df["Source"].fillna("Inconnu")

    # ── 3. Scaling numérique ─────────────────────────────────────────────────
    num_scaled    = scaler.transform(df[ORIG_NUM_COLS])
    num_no_price  = num_scaled[:, :-1]          # enlever Prix_Revente_scaled

    # ── 4. One-Hot Encoding ──────────────────────────────────────────────────
    src_encoded = ohe.transform(df[["Source"]])
    src_array   = src_encoded.toarray() if hasattr(src_encoded, "toarray") else src_encoded

    # ── 5. TF-IDF ────────────────────────────────────────────────────────────
    texts_clean = [preprocess_text(str(t)) for t in df["Rapport_Collecte"].values]
    text_vec    = tfidf_vec.transform(texts_clean).toarray()

    # ── 6. Concaténation ─────────────────────────────────────────────────────
    X_final = np.hstack([num_no_price, src_array, text_vec])

    return X_final


# =============================================================================
# PIPELINE PRINCIPAL
# =============================================================================

def run_multimodal_pipeline():
    print("=" * 60)
    print("MODULE 5 — PIPELINE MULTIMODAL")
    print("=" * 60)

    # =========================================================================
    # 1. CHARGEMENT DES DONNÉES BRUTES
    # =========================================================================
    print("\n1. CHARGEMENT DES DONNÉES")
    print("-" * 40)

    df = pd.read_csv(CLEAN_DATA_PATH)

    # ── Vérification immédiate : les données doivent être BRUTES ─────────────
    cond_mean = df["Conductivite"].dropna().mean()
    print(f"  Conductivite mean (doit être entre 0.01 et 2.0) : {cond_mean:.4f}")
    if cond_mean < 0.01 or cond_mean > 2.0:
        raise RuntimeError(
            f"clean_data.csv semble contenir des données SCALÉES "
            f"(Conductivite mean = {cond_mean:.4f}).\n"
            "Relancez run_preprocessing() pour régénérer clean_data.csv "
            "avec des valeurs brutes."
        )

    print("\n  Moyennes par catégorie (sanity check) :")
    check = df.dropna(subset=["Categorie"])
    print(check.groupby("Categorie")[
        ["Conductivite", "Opacite", "Rigidite", "Poids"]
    ].mean().round(3))

    df_labeled = df.dropna(subset=["Categorie_enc"]).copy()
    print(f"\nLignes avec label : {df_labeled.shape[0]}")
    print("\nDistribution des catégories:")
    print(df_labeled["Categorie"].value_counts())

    # =========================================================================
    # 2. CHARGEMENT DES ENCODEURS
    # =========================================================================
    print("\n2. CHARGEMENT DES ENCODEURS")
    print("-" * 40)

    scaler = joblib.load(os.path.join(PROCESSED_DIR, "scaler.pkl"))
    ohe    = joblib.load(os.path.join(PROCESSED_DIR, "onehot_encoder.pkl"))
    le     = joblib.load(os.path.join(PROCESSED_DIR, "label_encoder.pkl"))

    print(f"  Scaler mean_ Conductivite : {scaler.mean_[2]:.4f}")
    print(f"  Scaler scale_ Conductivite : {scaler.scale_[2]:.4f}")

    # Charger le vectoriseur TF-IDF
    tfidf_path = os.path.join(NLP_MODELS_DIR, "tfidf_vectorizer.pkl")
    if os.path.exists(tfidf_path):
        tfidf_vec = joblib.load(tfidf_path)
        print(f"  ✓ TF-IDF vectorizer chargé depuis {tfidf_path}")
    else:
        tfidf_path_alt = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
        if os.path.exists(tfidf_path_alt):
            tfidf_vec = joblib.load(tfidf_path_alt)
            print(f"  ✓ TF-IDF vectorizer chargé depuis {tfidf_path_alt}")
        else:
            raise FileNotFoundError("Vectoriseur TF-IDF non trouvé !")

    # =========================================================================
    # 3. CONSTRUCTION DES FEATURES MULTIMODALES
    # =========================================================================
    print("\n3. CONSTRUCTION DES FEATURES MULTIMODALES")
    print("-" * 40)

    X     = build_multimodal_features(df_labeled, scaler, ohe, tfidf_vec)
    y     = df_labeled["Categorie_enc"].astype(int).values
    y_reg = df_labeled["Prix_Revente"].values

    print(f"Shape X fusionné   : {X.shape}")
    print(f"Shape y            : {y.shape}")
    print(f"Shape y_reg        : {y_reg.shape}")

    # Vérification du scaling
    print(f"\n  Sanity check après scaling :")
    print(f"  X[:, 2] (Conductivite scalée) — mean={X[:, 2].mean():.3f}  "
          f"std={X[:, 2].std():.3f}")

    # =========================================================================
    # 4. SPLIT STRATIFIÉ 70 / 15 / 15
    # =========================================================================
    print("\n4. SPLIT TRAIN / VAL / TEST (70/15/15)")
    print("-" * 40)

    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    tv_idx, te_idx = next(sss1.split(X, y))
    X_tv, X_te = X[tv_idx], X[te_idx]
    y_tv, y_te = y[tv_idx], y[te_idx]
    y_reg_tv, y_reg_te = y_reg[tv_idx], y_reg[te_idx]

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.17647, random_state=42)
    tr_idx, va_idx = next(sss2.split(X_tv, y_tv))
    X_train, X_val   = X_tv[tr_idx], X_tv[va_idx]
    y_train, y_val   = y_tv[tr_idx], y_tv[va_idx]
    y_reg_train, y_reg_val = y_reg_tv[tr_idx], y_reg_tv[va_idx]

    print(f"Train : {X_train.shape[0]} | Val : {X_val.shape[0]} | Test : {X_te.shape[0]}")

    # =========================================================================
    # 5. CLASSIFICATION MULTIMODALE
    # =========================================================================
    print("\n" + "=" * 60)
    print("5. CLASSIFICATION MULTIMODALE")
    print("=" * 60)

    mlflow.set_experiment("eco_smart_multimodal")

    classifiers = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, C=1.0, class_weight="balanced", random_state=42),
        "LinearSVC": LinearSVC(
            max_iter=2000, C=1.0, class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            eval_metric="logloss", random_state=42),
    }

    best_clf  = None
    best_f1   = 0.0
    best_name = ""

    for name, clf in classifiers.items():
        print(f"\n--- {name} ---")
        with mlflow.start_run(run_name=f"multimodal_{name}"):
            clf.fit(X_train, y_train)
            y_pred_val = clf.predict(X_val)
            acc = accuracy_score(y_val, y_pred_val)
            f1  = f1_score(y_val, y_pred_val, average="weighted")
            print(f"  Validation — Accuracy: {acc:.4f} | F1: {f1:.4f}")

            mlflow.log_param("model", name)
            mlflow.log_metric("val_accuracy", acc)
            mlflow.log_metric("val_f1_weighted", f1)
            mlflow.log_param("n_features", X_train.shape[1])

            if f1 > best_f1:
                best_f1   = f1
                best_clf  = clf
                best_name = name

    print(f"\n--- Meilleur classifieur : {best_name} (F1 val : {best_f1:.4f}) ---")
    y_pred_test = best_clf.predict(X_te)
    test_acc    = accuracy_score(y_te, y_pred_test)
    test_f1     = f1_score(y_te, y_pred_test, average="weighted")
    print(f"Test — Accuracy : {test_acc:.4f} | F1 : {test_f1:.4f}")
    print("\nRapport de classification :")
    print(classification_report(y_te, y_pred_test, target_names=le.classes_))

    # =========================================================================
    # 6. RÉGRESSION MULTIMODALE
    # =========================================================================
    print("\n" + "=" * 60)
    print("6. RÉGRESSION MULTIMODALE")
    print("=" * 60)

    regressors = {
        "RandomForestReg": RandomForestRegressor(
            n_estimators=100, random_state=42, n_jobs=-1),
        "XGBoostReg": XGBRegressor(
            n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42),
    }

    best_reg      = None
    best_rmse     = float("inf")
    best_reg_name = ""

    for name, reg in regressors.items():
        print(f"\n--- {name} ---")
        reg.fit(X_train, y_reg_train)
        y_pred_val = reg.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_reg_val, y_pred_val))
        r2   = r2_score(y_reg_val, y_pred_val)
        print(f"  Validation — RMSE : {rmse:.4f} | R² : {r2:.4f}")

        if rmse < best_rmse:
            best_rmse     = rmse
            best_reg      = reg
            best_reg_name = name

    print(f"\n--- Meilleur régresseur : {best_reg_name} (RMSE val : {best_rmse:.4f}) ---")
    y_pred_test_reg = best_reg.predict(X_te)
    rmse_test = np.sqrt(mean_squared_error(y_reg_te, y_pred_test_reg))
    r2_test   = r2_score(y_reg_te, y_pred_test_reg)
    print(f"Test — RMSE : {rmse_test:.4f} | R² : {r2_test:.4f}")

    # =========================================================================
    # 7. SAUVEGARDE
    # =========================================================================
    print("\n7. SAUVEGARDE DES MODÈLES")
    print("-" * 40)

    joblib.dump(best_clf, os.path.join(MODELS_DIR, "multimodal_classifier.pkl"))
    print(f"  ✓ Classifieur    : models/multimodal_classifier.pkl")

    joblib.dump(best_reg, os.path.join(MODELS_DIR, "multimodal_regressor.pkl"))
    print(f"  ✓ Régresseur     : models/multimodal_regressor.pkl")

    joblib.dump(tfidf_vec, os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"))
    joblib.dump(tfidf_vec, os.path.join(NLP_MODELS_DIR, "tfidf_vectorizer.pkl"))
    print(f"  ✓ TF-IDF         : models/tfidf_vectorizer.pkl")

    num_feature_names = [f"num_{i}" for i in range(X_train.shape[1])]
    joblib.dump(num_feature_names, os.path.join(MODELS_DIR, "num_feature_names.pkl"))
    print(f"  ✓ Feature names  : models/num_feature_names.pkl")

    # =========================================================================
    # 8. RÉSUMÉ
    # =========================================================================
    print("\n" + "=" * 60)
    print("RÉSUMÉ FINAL")
    print("=" * 60)
    print(f"""
  ┌─────────────────────────────────────────────────────────────┐
  │  MODULE 5 — PIPELINE MULTIMODAL TERMINÉ                     │
  ├─────────────────────────────────────────────────────────────┤
  │  Classification:                                            │
  │    - Meilleur modèle : {best_name:<34}│
  │    - F1 score (test) : {test_f1:.4f}                               │
  ├─────────────────────────────────────────────────────────────┤
  │  Régression:                                                │
  │    - Meilleur modèle : {best_reg_name:<34}│
  │    - RMSE (test)     : {rmse_test:.4f}                               │
  │    - R²   (test)     : {r2_test:.4f}                               │
  └─────────────────────────────────────────────────────────────┘
    """)

    print("=" * 60)
    print("MODULE 5 TERMINÉ")
    print("=" * 60)

    return best_clf, best_reg


if __name__ == "__main__":
    run_multimodal_pipeline()