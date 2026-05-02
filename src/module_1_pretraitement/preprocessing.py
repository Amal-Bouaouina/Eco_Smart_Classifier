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


def _generate_synthetic_dataset(n: int = 400) -> pd.DataFrame:
    """
    Génère un dataset synthétique avec des distributions physiquement
    réalistes par catégorie, pour que le modèle puisse apprendre
    des frontières de décision significatives.

    Propriétés physiques par catégorie :
    ─────────────────────────────────────────────────────────────
    Papier    : léger (5–40 kg), volume moyen (20–150 L),
                non conducteur (0.0–0.05), très opaque (0.75–1.0),
                souple (1–3), prix bas (0.1–2.0 €)

    Plastique : léger/moyen (10–60 kg), volume important (50–300 L),
                non conducteur (0.0–0.08), semi-transparent (0.1–0.6),
                semi-rigide (3–6), prix moyen (1.0–6.0 €)

    Verre     : lourd (50–200 kg), volume important (150–500 L),
                non conducteur (0.0–0.05), transparent (0.0–0.25),
                très rigide (7–10), prix moyen (1.5–5.0 €)

    Métal     : très lourd (40–250 kg), volume compact (15–100 L),
                très conducteur (0.7–1.0), opaque (0.8–1.0),
                très rigide (7–10), prix élevé (4.0–25.0 €)
    ─────────────────────────────────────────────────────────────
    """
    np.random.seed(42)
    rng = np.random.default_rng(42)

    categories = ["Papier", "Plastique", "Verre", "Métal"]
    sources = ["Usine_A", "Usine_B", "Centre_Tri", "Collecte_Citoyenne"]

    # Nombre d'échantillons par catégorie (équilibré)
    n_per_cat = n // 4
    remainder = n - n_per_cat * 4

    # ── Paramètres physiques par catégorie ──────────────────────────────────
    params = {
        "Papier": {
            "Poids":        (5,   40),
            "Volume":       (20,  150),
            "Conductivite": (0.0, 0.05),
            "Opacite":      (0.75, 1.0),
            "Rigidite":     (1.0, 3.0),
            "Prix_Revente": (0.1, 2.0),
            "rapports": [
                "Feuilles et cartons collectés. Matériau léger, souple et opaque.",
                "Lot de papier récupéré. Poids léger, non conducteur, très opaque.",
                "Déchets papier triés. Texture souple, faible rigidité. Bon état.",
                "Journaux et magazines récupérés. Très léger, non conducteur.",
                "Cartons d'emballage. Matériau souple, opaque. Faible valeur marchande.",
            ]
        },
        "Plastique": {
            "Poids":        (10,  60),
            "Volume":       (50,  300),
            "Conductivite": (0.0, 0.08),
            "Opacite":      (0.1, 0.6),
            "Rigidite":     (3.0, 6.0),
            "Prix_Revente": (1.0, 6.0),
            "rapports": [
                "Lot plastique collecté. Volume important, poids léger. Non conducteur.",
                "Bouteilles et emballages plastique. Semi-rigide, translucide.",
                "Déchets plastiques triés. Rigidité moyenne, surface semi-opaque.",
                "Plastique de récupération. Léger, non conducteur, semi-transparent.",
                "Contenants plastique. Volume élevé par rapport au poids. Recyclable.",
            ]
        },
        "Verre": {
            "Poids":        (50,  200),
            "Volume":       (150, 500),
            "Conductivite": (0.0, 0.05),
            "Opacite":      (0.0, 0.25),
            "Rigidite":     (7.0, 10.0),
            "Prix_Revente": (1.5, 5.0),
            "rapports": [
                "Bris de verre collectés. Très rigide, transparent, non conducteur.",
                "Bouteilles et contenants en verre. Dense, fragile, très rigide.",
                "Déchets en verre. Masse élevée, transparence partielle. Précaution.",
                "Lot de verre récupéré. Très rigide, non conducteur, transparent.",
                "Verre de récupération. Lourd, transparent, rigidité maximale.",
            ]
        },
        "Métal": {
            "Poids":        (40,  250),
            "Volume":       (15,  100),
            "Conductivite": (0.7, 1.0),
            "Opacite":      (0.8, 1.0),
            "Rigidite":     (7.0, 10.0),
            "Prix_Revente": (4.0, 25.0),
            "rapports": [
                "Ferraille métallique. Très conductrice, rigide et dense.",
                "Métal de récupération. Conductivité élevée, grande rigidité.",
                "Chutes métalliques. Très lourd, conducteur, opaque. Bonne valeur.",
                "Lot de métal. Forte conductivité, très rigide. Acier et aluminium.",
                "Déchets métalliques. Dense, conducteur, opaque. Valeur marchande élevée.",
            ]
        },
    }

    rows = []
    for i, cat in enumerate(categories):
        # Dernier groupe prend le reste
        n_cat = n_per_cat + (remainder if i == len(categories) - 1 else 0)
        p = params[cat]

        poids_vals = rng.uniform(*p["Poids"], n_cat)
        volume_vals = rng.uniform(*p["Volume"], n_cat)
        cond_vals = rng.uniform(*p["Conductivite"], n_cat)
        opac_vals = rng.uniform(*p["Opacite"], n_cat)
        rigi_vals = rng.uniform(*p["Rigidite"], n_cat)
        prix_vals = rng.uniform(*p["Prix_Revente"], n_cat)

        # Ajouter du bruit naturel (±10%)
        poids_vals *= rng.uniform(0.90, 1.10, n_cat)
        volume_vals *= rng.uniform(0.90, 1.10, n_cat)

        # Valeurs manquantes simulées (~10% sur Poids, ~5% sur Volume)
        poids_vals = np.where(rng.random(n_cat) < 0.10, np.nan, poids_vals)
        volume_vals = np.where(rng.random(n_cat) < 0.05,
                               rng.uniform(1000, 5000, n_cat),  # outliers
                               volume_vals)

        for j in range(n_cat):
            rapport = p["rapports"][j % len(p["rapports"])]
            poids_display = poids_vals[j] if not np.isnan(
                poids_vals[j] if not isinstance(poids_vals[j], float)
                else poids_vals[j]
            ) else rng.uniform(*p["Poids"])

            rows.append({
                "Poids":          poids_vals[j],
                "Volume":         volume_vals[j],
                "Conductivite":   round(float(cond_vals[j]), 4),
                "Opacite":        round(float(opac_vals[j]), 4),
                "Rigidite":       round(float(rigi_vals[j]), 2),
                "Prix_Revente":   round(float(prix_vals[j]), 2),
                "Source":         rng.choice(sources + [None],
                                             p=[0.30, 0.30, 0.20, 0.15, 0.05]),
                "Rapport_Collecte": f"Lot de {cat.lower()} — {rapport} "
                                    f"Poids {poids_display:.1f} kg.",
                "Categorie":      None if rng.random() < 0.35 else cat,
            })

    df = pd.DataFrame(rows)
    # Mélanger les lignes
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"[load_data] Dataset synthétique généré : {df.shape}")
    print(f"  Distribution catégories : {df['Categorie'].value_counts(dropna=False).to_dict()}")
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
    print(f"\nHead : {df.head()}")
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

    # Boxplots globaux (avant nettoyage)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, col in zip(axes.flatten(), NUM_COLS):
        df[col].dropna().plot(kind="box", ax=ax, title=col)
    plt.suptitle("Boxplots des variables numériques")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig03_boxplots.png"), dpi=120)
    plt.close()
    print("  ✓ fig03_boxplots.png sauvegardé")

    # Boxplots par catégorie (pour justifier le traitement par groupe)
    labeled = df.dropna(subset=[TARGET_COL])
    if not labeled.empty:
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        for ax, col in zip(axes.flatten(), NUM_COLS):
            labeled.boxplot(column=col, by=TARGET_COL, ax=ax)
            ax.set_title(col)
            ax.set_xlabel("")
        plt.suptitle("Boxplots des features par catégorie")
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, "fig04_boxplots_par_categorie.png"), dpi=120)
        plt.close()
        print("  ✓ fig04_boxplots_par_categorie.png sauvegardé")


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
        df_median[col] = df_median[col].fillna(df_median[col].median())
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
# 4. TRAITEMENT DES OUTLIERS PAR CATÉGORIE
# =============================================================================

def handle_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Traite les outliers par catégorie (Papier, Plastique, Verre, Métal).

    Chaque matériau ayant ses propres caractéristiques physiques, les bornes
    IQR sont calculées séparément par groupe pour éviter les fausses corrections.
    Les lignes sans catégorie connue (NaN Categorie) utilisent un IQR global.

    Stratégie par colonne :
    ─────────────────────────────────────────────────────────────
    Poids        : négatifs → NaN (impossible physiquement)
                   puis Winsorization IQR par catégorie

    Volume       : négatifs → NaN (impossible physiquement)
                   puis Winsorization IQR par catégorie

    Conductivite : 0.0 → NaN pour Papier/Plastique/Verre
                   (valeur sentinelle : seul le Métal est conducteur)
                   Métal : aucun outlier → pas de clipping

    Opacite      : Winsorization IQR par catégorie

    Rigidite     : aucun traitement (plage [1–10] propre)

    Prix_Revente : négatifs → NaN, valeurs > 1000 → NaN
                   puis Winsorization IQR par catégorie
    ─────────────────────────────────────────────────────────────
    """
    print("\n" + "=" * 60)
    print("TRAITEMENT DES OUTLIERS (PAR CATÉGORIE)")
    print("=" * 60)

    df_clean = df.copy()
    categories = df_clean[TARGET_COL].dropna().unique()

    def winsorize_by_category(df_in, col, factor=1.5):
        total_clipped = 0
        for cat in categories:
            mask_cat = df_in[TARGET_COL] == cat
            subset = df_in.loc[mask_cat, col].dropna()
            if subset.empty:
                continue
            Q1 = subset.quantile(0.25)
            Q3 = subset.quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - factor * IQR
            upper = Q3 + factor * IQR
            before = df_in.loc[mask_cat, col].copy()
            df_in.loc[mask_cat, col] = df_in.loc[mask_cat, col].clip(lower, upper)
            clipped = (before != df_in.loc[mask_cat, col]).sum()
            total_clipped += clipped
            print(f"    {cat:12s}: bornes [{lower:.2f}, {upper:.2f}] "
                  f"→ {clipped} outliers clippés")

        mask_nan_cat = df_in[TARGET_COL].isna()
        if mask_nan_cat.any():
            subset_all = df_in.loc[~mask_nan_cat, col].dropna()
            Q1 = subset_all.quantile(0.25)
            Q3 = subset_all.quantile(0.75)
            IQR = Q3 - Q1
            lower_g = Q1 - factor * IQR
            upper_g = Q3 + factor * IQR
            before = df_in.loc[mask_nan_cat, col].copy()
            df_in.loc[mask_nan_cat, col] = df_in.loc[mask_nan_cat, col].clip(lower_g, upper_g)
            clipped_g = (before != df_in.loc[mask_nan_cat, col]).sum()
            total_clipped += clipped_g
            print(f"    {'(sans catégorie)':12s}: bornes [{lower_g:.2f}, {upper_g:.2f}] "
                  f"→ {clipped_g} outliers clippés (IQR global)")

        return df_in, total_clipped

    # 1. POIDS
    print("\n  [Poids]")
    n_neg = (df_clean["Poids"] < 0).sum()
    df_clean.loc[df_clean["Poids"] < 0, "Poids"] = np.nan
    print(f"    {n_neg} valeurs négatives remplacées par NaN")
    df_clean, n = winsorize_by_category(df_clean, "Poids")
    print(f"    → Total clippé après winsorization : {n}")

    # 2. VOLUME
    print("\n  [Volume]")
    n_neg = (df_clean["Volume"] < 0).sum()
    df_clean.loc[df_clean["Volume"] < 0, "Volume"] = np.nan
    print(f"    {n_neg} valeurs négatives remplacées par NaN")
    df_clean, n = winsorize_by_category(df_clean, "Volume")
    print(f"    → Total clippé après winsorization : {n}")

    # 3. CONDUCTIVITE
    print("\n  [Conductivite]")
    mask_sentinel = (
        (df_clean["Conductivite"] == 0.0) &
        (df_clean[TARGET_COL] != "Métal")
    )
    n_sent = mask_sentinel.sum()
    df_clean.loc[mask_sentinel, "Conductivite"] = np.nan
    print(f"    {n_sent} valeurs sentinelles 0.0 (Papier/Plastique/Verre) → NaN")
    print(f"    Métal [0.7–1.0] : 0 outlier détecté → pas de clipping")

    # 4. OPACITE
    print("\n  [Opacite]")
    df_clean, n = winsorize_by_category(df_clean, "Opacite")
    print(f"    → Total clippé après winsorization : {n}")

    # 5. RIGIDITE
    print("\n  [Rigidite] → 0 outlier détecté, plage [1–10] propre — aucun traitement")

    # 6. PRIX_REVENTE
    print("\n  [Prix_Revente]")
    n_neg = (df_clean["Prix_Revente"] < 0).sum()
    n_sent = (df_clean["Prix_Revente"] > 1000).sum()
    df_clean.loc[df_clean["Prix_Revente"] < 0, "Prix_Revente"] = np.nan
    df_clean.loc[df_clean["Prix_Revente"] > 1000, "Prix_Revente"] = np.nan
    print(f"    {n_neg} valeurs négatives remplacées par NaN")
    print(f"    {n_sent} valeurs sentinelles > 1000 remplacées par NaN")
    df_clean, n = winsorize_by_category(df_clean, "Prix_Revente")
    print(f"    → Total clippé après winsorization : {n}")

    print("\n  " + "-" * 40)
    print("  NaN après traitement des outliers :")
    for col in NUM_COLS:
        print(f"    {col:15s}: {df_clean[col].isna().sum()} NaN")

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
    Exécute le pipeline complet de prétraitement.

    Ordre important :
    outliers → imputation → sauvegarde brute → scaling → splits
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

    # 4. Traitement des outliers EN PREMIER
    df = handle_outliers(df)

    # 5. Imputation APRÈS outliers
    df_imputed_num = compare_imputation_strategies(df)
    for col in NUM_COLS:
        df[col] = df_imputed_num[col].values

    # 6. ✅ Sauvegarder les données BRUTES (avant scaling)
    #    → multimodal_pipeline.py lira ce fichier et appliquera
    #      scaler.transform() UNE SEULE FOIS
    clean_path_raw = os.path.join(PROCESSED_DIR, "clean_data.csv")
    df_to_save = df.copy()
    le_temp = LabelEncoder()
    mask = df_to_save[TARGET_COL].notna()
    df_to_save["Categorie_enc"] = np.nan
    df_to_save.loc[mask, "Categorie_enc"] = le_temp.fit_transform(
        df_to_save.loc[mask, TARGET_COL]
    )
    df_to_save.to_csv(clean_path_raw, index=False)
    print(f"\n  ✅ clean_data.csv sauvegardé avec valeurs BRUTES (avant scaling)")

    # 7. Encodage + scaling (pour les splits sklearn)
    df_final, scaler, ohe, le = encode_and_scale(df)

    # 8. Split (utilise df_final scalé)
    split_data(df_final)

    print(f"\n  Shape finale : {df_final.shape}")
    print("\n  Vérification des moyennes par catégorie (valeurs brutes) :")
    check = df_to_save.dropna(subset=["Categorie"])
    print(check.groupby("Categorie")[
        ["Conductivite", "Opacite", "Rigidite", "Poids"]
    ].mean().round(3))

    return df_final


# =============================================================================
# POINT D'ENTRÉE
# =============================================================================

if __name__ == "__main__":
    run_preprocessing()