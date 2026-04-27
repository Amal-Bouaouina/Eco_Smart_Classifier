# =============================================================================
# MODULE 5 — PIPELINE MULTIMODAL (Fusion numérique + NLP)
# Projet : Eco-Smart Classifier
# =============================================================================

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

# Maintenant seulement les autres imports
import numpy as np
import pandas as pd
import joblib
import warnings
import scipy.sparse as sp

from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature

from src.module_4_NLP.text_classifier import preprocess_text 

warnings.filterwarnings("ignore")


CLEAN_DATA_PATH = "data/processed/clean_data.csv"
PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"
FIGURES_DIR = "reports/figures"
os.makedirs(MODELS_DIR, exist_ok=True)

ORIG_NUM_COLS = ["Poids", "Volume", "Conductivite", "Opacite", "Rigidite", "Prix_Revente"]


def build_multimodal_features(df: pd.DataFrame,
                               scaler, ohe, tfidf_vec) -> sp.csr_matrix:
    """
    Construit la matrice de features multimodale par concaténation sparse :
    [features_numériques_scalées | OHE_Source | TF-IDF_Rapport_Collecte]

    Parameters
    ----------
    df : pd.DataFrame — dataset avec toutes les colonnes
    scaler : StandardScaler déjà fitté
    ohe : OneHotEncoder déjà fitté
    tfidf_vec : TfidfVectorizer déjà fitté

    Returns
    -------
    X_final : scipy.sparse.csr_matrix
    """
    # 1. Features numériques (sans Prix_Revente pour éviter la fuite)
    num_scaled = scaler.transform(df[ORIG_NUM_COLS])
    num_no_price = num_scaled[:, :-1]  # shape (n, 5)

    # 2. One-Hot Encoding de Source
    src_encoded = ohe.transform(df[["Source"]])  # sparse ou dense
    if hasattr(src_encoded, "toarray"):
        src_array = src_encoded
    else:
        src_array = sp.csr_matrix(src_encoded)

    # 3. TF-IDF sur Rapport_Collecte
    texts_clean = [preprocess_text(t) for t in df["Rapport_Collecte"].astype(str)]
    text_vec = tfidf_vec.transform(texts_clean)  # sparse

    # 4. Concaténation sparse (hstack)
    num_sparse = sp.csr_matrix(num_no_price)
    src_sparse = sp.csr_matrix(src_array)
    X_final = sp.hstack([num_sparse, src_sparse, text_vec], format="csr")

    return X_final


def run_multimodal_pipeline():
    """
    Pipeline multimodal complet :
    1. Charge le dataset et les encodeurs
    2. Construit les features fusionnées
    3. Split stratifié
    4. Compare plusieurs classificateurs
    5. Sauvegarde le meilleur modèle multimodal
    """
    print("=" * 60)
    print("MODULE 5 — PIPELINE MULTIMODAL")
    print("=" * 60)

    # --- Chargement ---
    df = pd.read_csv(CLEAN_DATA_PATH)
    df_labeled = df.dropna(subset=["Categorie_enc"]).copy()
    print(f"Lignes avec label : {df_labeled.shape[0]}")

    scaler = joblib.load(os.path.join(PROCESSED_DIR, "scaler.pkl"))
    ohe = joblib.load(os.path.join(PROCESSED_DIR, "onehot_encoder.pkl"))
    le = joblib.load(os.path.join(PROCESSED_DIR, "label_encoder.pkl"))
    tfidf_vec = joblib.load(os.path.join(MODELS_DIR, "nlp", "tfidf_vectorizer.pkl"))

    # --- Construction des features ---
    print("\nConstruction des features multimodales...")
    X = build_multimodal_features(df_labeled, scaler, ohe, tfidf_vec)
    y = df_labeled["Categorie_enc"].astype(int).values
    print(f"Shape X fusionné : {X.shape}")

    # --- Split stratifié 70/15/15 ---
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    tv_idx, te_idx = next(sss1.split(X, y))
    X_tv, X_te = X[tv_idx], X[te_idx]
    y_tv, y_te = y[tv_idx], y[te_idx]

    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.17647, random_state=42)
    tr_idx, va_idx = next(sss2.split(X_tv, y_tv))
    X_train, X_val = X_tv[tr_idx], X_tv[va_idx]
    y_train, y_val = y_tv[tr_idx], y_tv[va_idx]

    print(f"Train : {X_train.shape[0]} | Val : {X_val.shape[0]} | Test : {X_te.shape[0]}")

    # --- Comparaison des classificateurs ---
    print("\n--- Comparaison des classificateurs multimodaux ---")
    mlflow.set_experiment("eco_smart_multimodal")

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
        "LinearSVC": LinearSVC(max_iter=2000, C=1.0, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            eval_metric="logloss", random_state=42,
        ),
    }

    best_clf = None
    best_f1 = 0.0

    for name, clf in candidates.items():
        with mlflow.start_run(run_name=f"multimodal_{name}"):
            clf.fit(X_train, y_train)
            y_pred_val = clf.predict(X_val)
            acc = accuracy_score(y_val, y_pred_val)
            f1 = f1_score(y_val, y_pred_val, average="weighted")
            print(f"  {name:22s} — Acc: {acc:.4f} | F1: {f1:.4f}")

            mlflow.log_param("model", name)
            mlflow.log_metric("val_accuracy", acc)
            mlflow.log_metric("val_f1_weighted", f1)
            mlflow.log_metric("n_features", X_train.shape[1])

            if f1 > best_f1:
                best_f1 = f1
                best_clf = clf

    # --- Évaluation sur le test ---
    y_pred_test = best_clf.predict(X_te)
    test_acc = accuracy_score(y_te, y_pred_test)
    test_f1 = f1_score(y_te, y_pred_test, average="weighted")
    print(f"\nTest — Accuracy : {test_acc:.4f} | F1 : {test_f1:.4f}")
    print("\nRapport de classification :")
    print(classification_report(y_te, y_pred_test, target_names=le.classes_))

    # --- Sauvegarde du modèle multimodal ---
    joblib.dump(best_clf, os.path.join(MODELS_DIR, "multimodal_classifier.pkl"))
    print(f"\n  ✓ multimodal_classifier.pkl sauvegardé (F1 val : {best_f1:.4f})")

    print("\n" + "=" * 60)
    print("MODULE 5 TERMINÉ")
    print("=" * 60)

    return best_clf


if __name__ == "__main__":
    run_multimodal_pipeline()