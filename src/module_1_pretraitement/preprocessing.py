# =============================================================================
# MODULE 1 — EDA, NETTOYAGE ET PRÉTRAITEMENT
# Projet : Eco-Smart Classifier
# =============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import KNNImputer, IterativeImputer
from sklearn.model_selection import StratifiedShuffleSplit

warnings.filterwarnings("ignore")

# =============================================================================
# PATHS
# =============================================================================
RAW_DATA_PATH = "data/raw/dataset_ProjetML_2026.csv"
PROCESSED_DIR = "data/processed"
FIGURES_DIR = "reports/figures"
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# Colonnes numériques utilisées pour le scaling
NUM_COLS = ["Poids", "Volume", "Conductivite", "Opacite", "Rigidite", "Prix_Revente"]
CAT_COL = "Source"
TEXT_COL = "Rapport_Collecte"
TARGET_COL = "Categorie"


# =============================================================================
# 1. CHARGEMENT DES DONNÉES
# =============================================================================

def load_data(path: str = RAW_DATA_PATH, use_synthetic: bool = False) -> pd.DataFrame:
    """
    Charge le dataset depuis un CSV ou génère un dataset synthétique.

    Parameters
    ----------
    path : str
        Chemin vers le fichier CSV.
    use_synthetic : bool
        Si True, génère un dataset synthétique (pour les tests).

    Returns
    -------
    pd.DataFrame
    """
    if use_synthetic:
        return _generate_synthetic_dataset()

    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset introuvable : {path}")

    df = pd.read_csv(path)
    print(f"[load_data] Dataset chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes")
    return df


def _generate_synthetic_dataset(n: int = 300) -> pd.DataFrame:
    """Génère un dataset synthétique respectant le schéma du projet."""
    np.random.seed(42)
    categories = ["Papier", "Plastique", "Verre", "Métal", "Organique"]
    sources = ["Usine_A", "Usine_B", "Centre_Tri", "Collecte_Citoyenne"]

    labels = np.random.choice(categories, n)
    # Introduire des NaN sur Poids (~10%) et anomalies sur Volume
    poids = np.where(np.random.rand(n) < 0.10, np.nan, np.random.uniform(5, 200, n))
    volume = np.where(np.random.rand(n) < 0.05, np.random.uniform(1000, 5000, n),
                      np.random.uniform(10, 500, n))

    data = {
        "Poids": poids,
        "Volume": volume,
        "Conductivite": np.random.uniform(0, 1, n),
        "Opacite": np.random.uniform(0, 1, n),
        "Rigidite": np.random.uniform(1, 10, n),
        "Prix_Revente": np.random.uniform(0, 20, n),
        "Source": np.random.choice(sources + [None], n,
                                   p=[0.3, 0.3, 0.2, 0.15, 0.05]),
        "Rapport_Collecte": [
            f"Lot de {cat.lower()} collecté. Poids {p:.1f} kg."
            for cat, p in zip(labels, np.random.uniform(5, 200, n))
        ],
        "Categorie": np.where(np.random.rand(n) < 0.35, np.nan, labels),
    }
    df = pd.DataFrame(data)
    print(f"[load_data] Dataset synthétique généré : {df.shape}")
    return df


# =============================================================================
# 2. EXPLORATION (EDA)
# =============================================================================

def explore_dataset(df: pd.DataFrame) -> None:
    """Affiche les statistiques de base et sauvegarde les visualisations."""
    print("\n" + "=" * 60)
    print("EXPLORATION DU DATASET")
    print("=" * 60)
    print(f"\nShape : {df.shape}")
    print("\nTypes des colonnes :")
    print(df.dtypes)
    print("\nValeurs manquantes (%) :")
    missing = (df.isnull().sum() / len(df) * 100).round(2)
    print(missing[missing > 0])
    print("\nStatistiques descriptives :")
    print(df.describe())

    # Distribution de la variable cible
    if TARGET_COL in df.columns:
        plt.figure(figsize=(8, 4))
        df[TARGET_COL].value_counts(dropna=False).plot(kind="bar", color="steelblue")
        plt.title("Distribution de la variable cible (Categorie)")
        plt.xlabel("Catégorie")
        plt.ylabel("Effectif")
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, "fig01_target_distribution.png"), dpi=120)
        plt.close()
        print("\n  ✓ fig01_target_distribution.png sauvegardé")

    # Heatmap de corrélation
    numeric_df = df[NUM_COLS].copy().dropna()
    if not numeric_df.empty:
        plt.figure(figsize=(8, 6))
        sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
        plt.title("Matrice de corrélation")
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, "fig02_correlation.png"), dpi=120)
        plt.close()
        print("  ✓ fig02_correlation.png sauvegardé")

    # Boxplots pour détecter les outliers
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, col in zip(axes.flatten(), NUM_COLS):
        df[col].dropna().plot(kind="box", ax=ax, title=col)
    plt.suptitle("Boxplots des variables numériques")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig03_boxplots.png"), dpi=120)
    plt.close()
    print("  ✓ fig03_boxplots.png sauvegardé")


# =============================================================================
# 3. GESTION DES VALEURS MANQUANTES
# =============================================================================

def classify_missing(df: pd.DataFrame) -> None:
    """
    Analyse le mécanisme de manquance (MCAR / MAR / MNAR).
    Affiche pour chaque colonne avec NaN si la manquance est liée à d'autres variables.
    """
    print("\n" + "=" * 60)
    print("ANALYSE DES MÉCANISMES DE MANQUANCE")
    print("=" * 60)
    missing_cols = [c for c in df.columns if df[c].isnull().any()]
    for col in missing_cols:
        mask = df[col].isnull()
        print(f"\n  {col} — {mask.sum()} NaN ({mask.mean()*100:.1f}%)")
        # Comparer la moyenne des autres colonnes num. selon la manquance
        for num_col in NUM_COLS:
            if num_col == col:
                continue
            g1 = df.loc[mask, num_col].mean() if df.loc[mask, num_col].notna().any() else np.nan
            g2 = df.loc[~mask, num_col].mean() if df.loc[~mask, num_col].notna().any() else np.nan
            if not (np.isnan(g1) or np.isnan(g2)):
                print(f"    {num_col}: mean(NaN)={g1:.2f} vs mean(obs)={g2:.2f}")


def compare_imputation_strategies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare trois stratégies d'imputation sur les colonnes numériques :
    médiane, KNN Imputer, IterativeImputer.
    Retourne le DataFrame imputé avec la meilleure stratégie (IterativeImputer).
    """
    print("\n" + "=" * 60)
    print("COMPARAISON DES STRATÉGIES D'IMPUTATION")
    print("=" * 60)

    df_num = df[NUM_COLS].copy()

    # --- Stratégie 1 : Médiane ---
    df_median = df_num.copy()
    for col in NUM_COLS:
        df_median[col].fillna(df_median[col].median(), inplace=True)
    print(f"  Médiane — NaN restants : {df_median.isnull().sum().sum()}")

    # --- Stratégie 2 : KNN Imputer ---
    knn = KNNImputer(n_neighbors=5)
    df_knn = pd.DataFrame(knn.fit_transform(df_num), columns=NUM_COLS)
    print(f"  KNN     — NaN restants : {df_knn.isnull().sum().sum()}")

    # --- Stratégie 3 : IterativeImputer (MICE) ---
    it_imp = IterativeImputer(random_state=42, max_iter=10)
    df_iter = pd.DataFrame(it_imp.fit_transform(df_num), columns=NUM_COLS)
    print(f"  MICE    — NaN restants : {df_iter.isnull().sum().sum()}")

    print("\n  → Stratégie retenue : IterativeImputer (MICE)")
    return df_iter


# =============================================================================
# 4. TRAITEMENT DES OUTLIERS
# =============================================================================

def handle_outliers(df: pd.DataFrame, method: str = "iqr") -> pd.DataFrame:
    """
    Traite les outliers par la méthode IQR (clipping).

    Parameters
    ----------
    df : pd.DataFrame
    method : str — 'iqr' uniquement pour l'instant

    Returns
    -------
    pd.DataFrame avec outliers clippés
    """
    print("\n" + "=" * 60)
    print("TRAITEMENT DES OUTLIERS (IQR Clipping)")
    print("=" * 60)
    df_clean = df.copy()
    for col in NUM_COLS:
        if col not in df_clean.columns:
            continue
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        n_outliers = ((df_clean[col] < lower) | (df_clean[col] > upper)).sum()
        df_clean[col] = df_clean[col].clip(lower, upper)
        print(f"  {col}: [{lower:.2f}, {upper:.2f}] — {n_outliers} outliers clippés")
    return df_clean


# =============================================================================
# 5. ENCODAGE ET FEATURE ENGINEERING
# =============================================================================

def encode_and_scale(df: pd.DataFrame):
    """
    Encode les variables catégorielles et normalise les variables numériques.

    Returns
    -------
    df_final : pd.DataFrame — dataset prêt pour la modélisation
    scaler, ohe, le : objets encodeurs sauvegardés dans PROCESSED_DIR
    """
    print("\n" + "=" * 60)
    print("ENCODAGE ET NORMALISATION")
    print("=" * 60)
    df_enc = df.copy()

    # --- Label Encoding de la cible ---
    le = LabelEncoder()
    mask_labeled = df_enc[TARGET_COL].notna()
    df_enc["Categorie_enc"] = np.nan
    df_enc.loc[mask_labeled, "Categorie_enc"] = le.fit_transform(
        df_enc.loc[mask_labeled, TARGET_COL]
    )
    print(f"  Classes encodées : {list(le.classes_)}")

    # --- One-Hot Encoding de Source ---
    df_enc[CAT_COL] = df_enc[CAT_COL].fillna("Inconnu")
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    ohe.fit(df_enc[[CAT_COL]])
    print(f"  OHE Source — {len(ohe.categories_[0])} catégories")

    # --- Scaling des colonnes numériques ---
    scaler = StandardScaler()
    df_enc[NUM_COLS] = scaler.fit_transform(df_enc[NUM_COLS])
    print(f"  StandardScaler appliqué sur : {NUM_COLS}")

    # --- Sauvegarde des encodeurs ---
    joblib.dump(scaler, os.path.join(PROCESSED_DIR, "scaler.pkl"))
    joblib.dump(ohe, os.path.join(PROCESSED_DIR, "onehot_encoder.pkl"))
    joblib.dump(le, os.path.join(PROCESSED_DIR, "label_encoder.pkl"))
    print("  ✓ scaler.pkl, onehot_encoder.pkl, label_encoder.pkl sauvegardés")

    return df_enc, scaler, ohe, le


# =============================================================================
# 6. SPLIT TRAIN / VAL / TEST
# =============================================================================

def split_data(df: pd.DataFrame):
    """
    Split stratifié 70 / 15 / 15 sur les lignes labelisées.

    Returns
    -------
    Tuple (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    print("\n" + "=" * 60)
    print("SPLIT TRAIN / VAL / TEST (70 / 15 / 15)")
    print("=" * 60)

    df_labeled = df.dropna(subset=["Categorie_enc"]).copy()
    X = df_labeled.drop(columns=[TARGET_COL, "Categorie_enc"])
    y = df_labeled["Categorie_enc"].astype(int).values

    # 1er split : 85% train_val / 15% test
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    train_val_idx, test_idx = next(sss1.split(X, y))

    X_tv, X_test = X.iloc[train_val_idx], X.iloc[test_idx]
    y_tv, y_test = y[train_val_idx], y[test_idx]

    # 2ème split : 70% train / 15% val (≈ 0.1765 de train_val)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.17647, random_state=42)
    train_idx, val_idx = next(sss2.split(X_tv, y_tv))

    X_train, X_val = X_tv.iloc[train_idx], X_tv.iloc[val_idx]
    y_train, y_val = y_tv[train_idx], y_tv[val_idx]

    print(f"  Train : {X_train.shape[0]} | Val : {X_val.shape[0]} | Test : {X_test.shape[0]}")

    # Sauvegarde des splits
    X_train.to_csv(os.path.join(PROCESSED_DIR, "X_train.csv"), index=False)
    X_val.to_csv(os.path.join(PROCESSED_DIR, "X_val.csv"), index=False)
    X_test.to_csv(os.path.join(PROCESSED_DIR, "X_test.csv"), index=False)
    np.save(os.path.join(PROCESSED_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(PROCESSED_DIR, "y_val.npy"), y_val)
    np.save(os.path.join(PROCESSED_DIR, "y_test.npy"), y_test)
    print("  ✓ Splits sauvegardés dans data/processed/")

    return X_train, X_val, X_test, y_train, y_val, y_test


# =============================================================================
# 7. PIPELINE PRINCIPAL
# =============================================================================

def run_preprocessing(raw_path: str = RAW_DATA_PATH,
                      use_synthetic: bool = False) -> pd.DataFrame:
    """
    Exécute le pipeline complet de prétraitement :
    chargement → exploration → imputation → outliers → encodage → split.

    Returns
    -------
    df_final : pd.DataFrame prêt pour la modélisation
    """
    print("\n" + "=" * 60)
    print("PIPELINE COMPLET DE PRÉTRAITEMENT")
    print("=" * 60)

    # 1. Chargement
    df = load_data(path=raw_path, use_synthetic=use_synthetic)

    # 2. Exploration
    explore_dataset(df)

    # 3. Analyse des manquances
    classify_missing(df)

    # 4. Imputation des colonnes numériques
    df_imputed_num = compare_imputation_strategies(df)
    for col in NUM_COLS:
        df[col] = df_imputed_num[col].values

    # 5. Traitement des outliers
    df = handle_outliers(df)

    # 6. Encodage + scaling
    df_final, scaler, ohe, le = encode_and_scale(df)

    # 7. Split
    split_data(df_final)

    # 8. Sauvegarde du dataset propre
    clean_path = os.path.join(PROCESSED_DIR, "clean_data.csv")
    df_final.to_csv(clean_path, index=False)
    print(f"\n  ✓ Dataset nettoyé sauvegardé : {clean_path}")
    print(f"  Shape finale : {df_final.shape}")

    return df_final


# =============================================================================
# POINT D'ENTRÉE
# =============================================================================

if __name__ == "__main__":
    run_preprocessing()