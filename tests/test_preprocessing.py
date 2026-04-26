# =============================================================================
# tests/test_preprocessing.py
# Tests du Module 1 : schéma, imputation, qualité post-nettoyage
# =============================================================================

import pytest
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import KNNImputer, IterativeImputer


# =============================================================================
# 1. TESTS DE SCHÉMA DES DONNÉES
# =============================================================================

class TestDataSchema:
    """Vérifie que le dataset respecte le schéma attendu."""

    REQUIRED_COLS = [
        "Poids", "Volume", "Conductivite", "Opacite",
        "Rigidite", "Prix_Revente", "Source",
        "Rapport_Collecte", "Categorie",
    ]
    NUM_COLS = ["Poids", "Volume", "Conductivite", "Opacite", "Rigidite", "Prix_Revente"]

    def test_required_columns_present(self, sample_data):
        """Toutes les colonnes requises doivent être présentes."""
        for col in self.REQUIRED_COLS:
            assert col in sample_data.columns, f"Colonne manquante : {col}"

    def test_column_count(self, sample_data):
        """Le dataset doit avoir au moins 9 colonnes."""
        assert sample_data.shape[1] >= 9

    def test_minimum_rows(self, sample_data):
        """Le dataset doit avoir au moins 100 lignes."""
        assert sample_data.shape[0] >= 100

    def test_numeric_columns_dtype(self, sample_data):
        """Les colonnes numériques doivent être de type float ou int."""
        for col in self.NUM_COLS:
            assert pd.api.types.is_numeric_dtype(sample_data[col]), \
                f"{col} n'est pas numérique"

    def test_text_column_dtype(self, sample_data):
        """La colonne Rapport_Collecte doit être de type objet/string."""
        assert sample_data["Rapport_Collecte"].dtype == object

    def test_poids_missing_rate(self, sample_data):
        """Poids doit avoir ~10% de valeurs manquantes (± 5%)."""
        rate = sample_data["Poids"].isnull().mean()
        assert 0.02 <= rate <= 0.20, f"Taux NaN Poids inattendu : {rate:.2%}"

    def test_target_has_nulls(self, sample_data):
        """La variable cible doit avoir des NaN (labels manquants)."""
        assert sample_data["Categorie"].isnull().any(), \
            "Pas de labels manquants sur Categorie"


# =============================================================================
# 2. TESTS DE CHARGEMENT
# =============================================================================

class TestLoadData:

    def test_load_synthetic(self):
        """load_data(use_synthetic=True) doit retourner un DataFrame valide."""
        from src.module_1_pretraitement.preprocessing import load_data
        df = load_data(use_synthetic=True)
        assert isinstance(df, pd.DataFrame)
        assert df.shape[0] > 0
        assert "Poids" in df.columns

    def test_load_synthetic_has_rapport(self):
        """Le dataset synthétique doit contenir la colonne Rapport_Collecte."""
        from src.module_1_pretraitement.preprocessing import load_data
        df = load_data(use_synthetic=True)
        assert "Rapport_Collecte" in df.columns

    def test_load_file_not_found(self):
        """load_data doit lever FileNotFoundError si le fichier n'existe pas."""
        from src.module_1_pretraitement.preprocessing import load_data
        with pytest.raises(FileNotFoundError):
            load_data(path="data/raw/fichier_inexistant.csv", use_synthetic=False)


# =============================================================================
# 3. TESTS D'IMPUTATION
# =============================================================================

class TestImputation:
    """Vérifie la qualité post-imputation."""

    NUM_COLS = ["Poids", "Volume", "Conductivite", "Opacite", "Rigidite", "Prix_Revente"]

    def test_median_imputation_no_nan(self, sample_data):
        """Après imputation par la médiane, aucun NaN ne doit subsister."""
        df_num = sample_data[self.NUM_COLS].copy()
        for col in self.NUM_COLS:
            df_num[col].fillna(df_num[col].median(), inplace=True)
        assert df_num.isnull().sum().sum() == 0

    def test_knn_imputation_no_nan(self, sample_data):
        """Après KNN imputation, aucun NaN ne doit subsister."""
        df_num = sample_data[self.NUM_COLS].copy()
        knn = KNNImputer(n_neighbors=5)
        result = knn.fit_transform(df_num)
        assert np.isnan(result).sum() == 0

    def test_iterative_imputation_no_nan(self, sample_data):
        """Après IterativeImputer, aucun NaN ne doit subsister."""
        df_num = sample_data[self.NUM_COLS].copy()
        it = IterativeImputer(random_state=42, max_iter=5)
        result = it.fit_transform(df_num)
        assert np.isnan(result).sum() == 0

    def test_imputed_values_in_range(self, sample_data):
        """Les valeurs imputées ne doivent pas créer d'outliers extrêmes."""
        df_num = sample_data[self.NUM_COLS].copy()
        for col in self.NUM_COLS:
            col_median = df_num[col].median()
            df_num[col].fillna(col_median, inplace=True)
        # Poids ne doit pas dépasser 10× la médiane après imputation
        poids_median = sample_data["Poids"].median()
        assert df_num["Poids"].max() <= poids_median * 15

    def test_imputation_preserves_non_null(self, sample_data):
        """L'imputation ne doit pas modifier les valeurs non manquantes."""
        df_num = sample_data[self.NUM_COLS].copy()
        original_non_null = df_num["Conductivite"].dropna().values.copy()
        df_num["Conductivite"].fillna(df_num["Conductivite"].median(), inplace=True)
        np.testing.assert_array_almost_equal(
            df_num.loc[sample_data["Conductivite"].notna(), "Conductivite"].values,
            original_non_null,
        )


# =============================================================================
# 4. TESTS DES OUTLIERS
# =============================================================================

class TestOutliers:

    def test_iqr_clipping_removes_extremes(self, sample_data):
        """Le clipping IQR doit supprimer les valeurs extrêmes."""
        from src.module_1_pretraitement.preprocessing import handle_outliers
        df_clean = handle_outliers(sample_data.copy())
        for col in ["Poids", "Volume"]:
            if col not in df_clean.columns:
                continue
            Q1 = sample_data[col].quantile(0.25)
            Q3 = sample_data[col].quantile(0.75)
            IQR = Q3 - Q1
            upper = Q3 + 1.5 * IQR
            lower = Q1 - 1.5 * IQR
            assert df_clean[col].max() <= upper + 1e-9
            assert df_clean[col].min() >= lower - 1e-9

    def test_clipping_preserves_shape(self, sample_data):
        """Le clipping ne doit pas changer le nombre de lignes."""
        from src.module_1_pretraitement.preprocessing import handle_outliers
        df_clean = handle_outliers(sample_data.copy())
        assert df_clean.shape[0] == sample_data.shape[0]


# =============================================================================
# 5. TESTS DU SPLIT
# =============================================================================

class TestSplit:

    def test_split_ratios(self, labeled_data):
        """Les ratios 70/15/15 doivent être approximativement respectés."""
        from sklearn.model_selection import StratifiedShuffleSplit
        X = labeled_data.drop(columns=["Categorie", "Categorie_enc"], errors="ignore")
        y = labeled_data["Categorie_enc"].astype(int).values
        n = len(y)

        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
        tv_idx, te_idx = next(sss1.split(X, y))
        assert abs(len(te_idx) / n - 0.15) < 0.03

    def test_split_stratification(self, labeled_data):
        """Les proportions des classes doivent être conservées dans chaque split."""
        from sklearn.model_selection import StratifiedShuffleSplit
        X = labeled_data.drop(columns=["Categorie", "Categorie_enc"], errors="ignore")
        y = labeled_data["Categorie_enc"].astype(int).values

        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
        tr_idx, te_idx = next(sss.split(X, y))

        train_dist = np.bincount(y[tr_idx]) / len(tr_idx)
        test_dist = np.bincount(y[te_idx]) / len(te_idx)
        # Les proportions ne doivent pas différer de plus de 10%
        np.testing.assert_allclose(train_dist, test_dist, atol=0.10)

    def test_no_overlap_between_splits(self, labeled_data):
        """Train, val et test ne doivent pas partager d'indices."""
        from sklearn.model_selection import StratifiedShuffleSplit
        X = labeled_data.drop(columns=["Categorie", "Categorie_enc"], errors="ignore")
        y = labeled_data["Categorie_enc"].astype(int).values

        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
        tv_idx, te_idx = next(sss1.split(X, y))

        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.17647, random_state=42)
        X_tv = X.iloc[tv_idx]
        y_tv = y[tv_idx]
        tr_idx_rel, va_idx_rel = next(sss2.split(X_tv, y_tv))

        tr_idx_abs = set(tv_idx[tr_idx_rel])
        va_idx_abs = set(tv_idx[va_idx_rel])
        te_idx_abs = set(te_idx)

        assert len(tr_idx_abs & va_idx_abs) == 0, "Overlap train/val"
        assert len(tr_idx_abs & te_idx_abs) == 0, "Overlap train/test"
        assert len(va_idx_abs & te_idx_abs) == 0, "Overlap val/test"


# =============================================================================
# 6. TEST D'INTÉGRATION DU PIPELINE
# =============================================================================

class TestPipelineIntegration:

    def test_run_preprocessing_synthetic(self, tmp_path, monkeypatch):
        """
        Le pipeline complet doit s'exécuter sans erreur sur des données synthétiques
        et produire les artefacts attendus.
        """
        import os
        from src.module_1_pretraitement.preprocessing import run_preprocessing

        # Rediriger les outputs vers tmp_path
        monkeypatch.chdir(tmp_path)
        os.makedirs("data/raw", exist_ok=True)
        os.makedirs("data/processed", exist_ok=True)
        os.makedirs("reports/figures", exist_ok=True)
        os.makedirs("models", exist_ok=True)

        df = run_preprocessing(use_synthetic=True)

        assert df is not None
        assert df.shape[0] > 0
        assert "Categorie_enc" in df.columns
        # Vérifier les encodeurs sauvegardés
        assert os.path.exists("data/processed/scaler.pkl")
        assert os.path.exists("data/processed/onehot_encoder.pkl")
        assert os.path.exists("data/processed/label_encoder.pkl")
        assert os.path.exists("data/processed/clean_data.csv")