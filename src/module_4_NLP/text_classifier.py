# =============================================================================
# MODULE 4 — NLP : EXTRACTION DE CARACTÉRISTIQUES TEXTUELLES
# Projet : Eco-Smart Classifier
# =============================================================================

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings

warnings.filterwarnings("ignore")

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from gensim.models import Word2Vec, FastText
from gensim.utils import simple_preprocess

# =============================================================================
# PATHS
# =============================================================================
CLEAN_DATA_PATH = "data/processed/clean_data.csv"
PROCESSED_DIR = "data/processed"
FIGURES_DIR = "reports/figures"
NLP_MODELS_DIR = "models/nlp"
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(NLP_MODELS_DIR, exist_ok=True)

# Téléchargement des ressources NLTK (silencieux)
for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(resource, quiet=True)

# =============================================================================
# STOPWORDS ET LEMMATIZER (initialisés une seule fois au niveau module)
# =============================================================================
_STOP_WORDS = set(stopwords.words("french"))
_STOP_WORDS.update(["lot", "kg", "matériau", "déchet", "collecte",
                     "récupéré", "récupérée", "type"])
_LEMMATIZER = WordNetLemmatizer()


# =============================================================================
# 1. PRÉTRAITEMENT TEXTUEL
# =============================================================================

def preprocess_text(text: str) -> str:
    """
    Nettoie, tokenise, supprime les stopwords et lemmatise un texte.

    Étapes :
    1. Mise en minuscules
    2. Suppression des chiffres ET de la ponctuation (via regex)
    3. Tokenisation (NLTK, langue française)
    4. Filtrage des stopwords + mots trop courts (≤ 2 chars)
    5. Lemmatisation

    Parameters
    ----------
    text : str — texte brut

    Returns
    -------
    str — texte prétraité, sans chiffres ni ponctuation
    """
    if not isinstance(text, str):
        return ""

    # 1. Minuscules
    text = text.lower()

    # 2. Suppression des chiffres ET de la ponctuation
    #    On ne garde que les lettres (accentuées comprises) et les espaces
    text = re.sub(r"[^a-zàâçéèêëïîôùûüÿ\s]", " ", text)

    # 3. Normalisation des espaces multiples
    text = re.sub(r"\s+", " ", text).strip()

    # 4. Tokenisation française
    try:
        tokens = word_tokenize(text, language="french")
    except Exception:
        tokens = text.split()

    # 5. Filtrage stopwords + longueur + lemmatisation
    tokens = [
        _LEMMATIZER.lemmatize(token)
        for token in tokens
        if token not in _STOP_WORDS and len(token) > 2
    ]

    return " ".join(tokens)


# =============================================================================
# 2. VECTORISATION
# =============================================================================

def text_to_embedding(text: str, model, vector_size: int = 100) -> np.ndarray:
    """Convertit un texte en vecteur moyen Word2Vec ou FastText."""
    tokens = simple_preprocess(text)
    vectors = [model.wv[w] for w in tokens if w in model.wv]
    if not vectors:
        return np.zeros(vector_size)
    return np.mean(vectors, axis=0)


# =============================================================================
# 3. PIPELINE D'ENTRAÎNEMENT NLP COMPLET
# =============================================================================

def run_nlp_pipeline(data_path: str = CLEAN_DATA_PATH) -> dict:
    """
    Exécute le pipeline NLP complet :
    - Charge les données
    - Prétraite les textes
    - Vectorise avec 4 méthodes (BoW, TF-IDF, Word2Vec, FastText)
    - Compare plusieurs classificateurs
    - Sauvegarde le meilleur modèle

    Returns
    -------
    dict — résultats {méthode: (accuracy, f1_weighted)}
    """
    print("=" * 60)
    print("MODULE 4 — PIPELINE NLP")
    print("=" * 60)

    # --- Chargement ---
    df = pd.read_csv(data_path)
    df = df.dropna(subset=["Categorie_enc"]).copy()
    print(f"Lignes avec catégorie : {df.shape[0]}")

    texts = df["Rapport_Collecte"].astype(str).values
    labels = df["Categorie_enc"].astype(int).values

    # --- Prétraitement ---
    print("\nPrétraitement des textes...")
    processed = [preprocess_text(t) for t in texts]
    print(f"Exemple : {processed[0]}")

    # --- Split ---
    X_train, X_test, y_train, y_test = train_test_split(
        processed, labels, test_size=0.2, stratify=labels, random_state=42
    )
    print(f"Train : {len(X_train)} | Test : {len(X_test)}")

    results = {}

    classifiers = {
        "MultinomialNB": MultinomialNB(),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "LinearSVC": LinearSVC(random_state=42, max_iter=2000),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    def _evaluate(clf, X_tr, X_te, y_tr, y_te, name):
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_te)
        acc = accuracy_score(y_te, y_pred)
        f1 = f1_score(y_te, y_pred, average="weighted")
        print(f"    {name:25s} — Acc: {acc:.4f} | F1: {f1:.4f}")
        return acc, f1

    # ------------------------------------------------------------------ BoW
    print("\n--- Bag of Words ---")
    bow_vec = CountVectorizer(max_features=5000)
    X_tr_bow = bow_vec.fit_transform(X_train)
    X_te_bow = bow_vec.transform(X_test)
    for name, clf in classifiers.items():
        results[f"BoW_{name}"] = _evaluate(clf, X_tr_bow, X_te_bow,
                                            y_train, y_test, name)

    # ---------------------------------------------------------------- TF-IDF
    print("\n--- TF-IDF (uni+bigrammes) ---")
    tfidf_vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_tr_tfidf = tfidf_vec.fit_transform(X_train)
    X_te_tfidf = tfidf_vec.transform(X_test)
    for name, clf in classifiers.items():
        results[f"TFIDF_{name}"] = _evaluate(clf, X_tr_tfidf, X_te_tfidf,
                                              y_train, y_test, name)

    # --------------------------------------------------------------- Word2Vec
    print("\n--- Word2Vec ---")
    train_sentences = [simple_preprocess(s) for s in X_train]
    w2v = Word2Vec(sentences=train_sentences, vector_size=100,
                   window=5, min_count=2, workers=4, epochs=10)
    X_tr_w2v = np.array([text_to_embedding(t, w2v) for t in X_train])
    X_te_w2v = np.array([text_to_embedding(t, w2v) for t in X_test])
    sc_w2v = StandardScaler()
    X_tr_w2v = sc_w2v.fit_transform(X_tr_w2v)
    X_te_w2v = sc_w2v.transform(X_te_w2v)
    for name, clf in classifiers.items():
        if name == "MultinomialNB":
            continue
        results[f"W2V_{name}"] = _evaluate(clf, X_tr_w2v, X_te_w2v,
                                            y_train, y_test, name)

    # --------------------------------------------------------------- FastText
    print("\n--- FastText ---")
    ft = FastText(sentences=train_sentences, vector_size=100,
                  window=5, min_count=2, workers=4, epochs=10)
    X_tr_ft = np.array([text_to_embedding(t, ft) for t in X_train])
    X_te_ft = np.array([text_to_embedding(t, ft) for t in X_test])
    sc_ft = StandardScaler()
    X_tr_ft = sc_ft.fit_transform(X_tr_ft)
    X_te_ft = sc_ft.transform(X_te_ft)
    for name, clf in classifiers.items():
        if name == "MultinomialNB":
            continue
        results[f"FastText_{name}"] = _evaluate(clf, X_tr_ft, X_te_ft,
                                                 y_train, y_test, name)

    # --- Comparaison et visualisation ---
    df_results = pd.DataFrame(
        [(k, v[0], v[1]) for k, v in results.items()],
        columns=["Méthode", "Accuracy", "F1_weighted"],
    ).sort_values("F1_weighted", ascending=False)

    print("\n" + "=" * 60)
    print("CLASSEMENT DES MÉTHODES (F1 weighted)")
    print("=" * 60)
    print(df_results.to_string(index=False))

    plt.figure(figsize=(12, 6))
    sns.barplot(data=df_results, x="F1_weighted", y="Méthode", palette="viridis")
    plt.title("Comparaison NLP — F1 weighted")
    plt.xlabel("F1 score")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig11_nlp_comparison.png"), dpi=120)
    plt.close()
    print("\n  ✓ fig11_nlp_comparison.png sauvegardé")

    # --- Sauvegarde du meilleur vectoriseur TF-IDF ---
    joblib.dump(tfidf_vec, os.path.join(NLP_MODELS_DIR, "tfidf_vectorizer.pkl"))
    # Réentraîner le meilleur classifieur (LinearSVC avec TF-IDF en général)
    best_clf = LinearSVC(random_state=42, max_iter=2000)
    best_clf.fit(X_tr_tfidf, y_train)
    joblib.dump(best_clf, os.path.join(NLP_MODELS_DIR, "best_nlp_classifier.pkl"))
    print("  ✓ tfidf_vectorizer.pkl et best_nlp_classifier.pkl sauvegardés")

    # Sauvegarde du vectoriseur principal pour l'API multimodale
    joblib.dump(tfidf_vec, "models/tfidf_vectorizer.pkl")

    return results


# =============================================================================
# POINT D'ENTRÉE
# =============================================================================
if __name__ == "__main__":
    run_nlp_pipeline()