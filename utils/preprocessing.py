"""
Étape 1 du pipeline : Data preprocessing.
Nettoyage, gestion des valeurs manquantes, normalisation.
"""
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.preprocessing import StandardScaler

from config import Config


class DataPreprocessor:
    """Nettoie et normalise les données brutes de ventes."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.scaler = StandardScaler()
        self._fitted = False

    def load_and_clean(self, path: str | None = None) -> pd.DataFrame:
        """
        Charge les données (CSV ou Excel SpringLane) et effectue le nettoyage.
        Pour Excel : agrège les transactions par jour/produit via load_excel.
        """
        path = path or self.cfg.data_path

        if self.cfg.data_format == "excel":
            from data.load_excel import load_springlane_excel
            df = load_springlane_excel(path, store_id=self.cfg.store_filter)
        else:
            df = pd.read_csv(path, parse_dates=[self.cfg.date_col])

        # Tri chronologique
        df = df.sort_values([self.cfg.product_col, self.cfg.date_col]).reset_index(drop=True)

        # Remplissage des jours manquants par produit (quantité = 0)
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        filled = []
        for product_id, group in df.groupby(self.cfg.product_col):
            date_range = pd.date_range(
                group[self.cfg.date_col].min(),
                group[self.cfg.date_col].max(),
                freq="D",
            )
            group = group.set_index(self.cfg.date_col).reindex(date_range)
            group[self.cfg.product_col] = product_id
            group[self.cfg.target_col] = group[self.cfg.target_col].fillna(0)
            # Les colonnes numériques manquantes → 0 (pas de vente ce jour)
            for col in numeric_cols:
                if col != self.cfg.target_col:
                    group[col] = group[col].fillna(0)
            # Forward-fill pour les colonnes non-numériques restantes
            group = group.ffill().bfill()
            group = group.rename_axis(self.cfg.date_col).reset_index()
            filled.append(group)

        df = pd.concat(filled, ignore_index=True)
        print(f"📋 Données nettoyées : {len(df)} lignes, {df[self.cfg.product_col].nunique()} produits")
        return df

    def fit_scaler(self, df: pd.DataFrame, feature_cols: list[str]) -> None:
        """Ajuste le scaler sur les données d'entraînement."""
        self.scaler.fit(df[feature_cols].values)
        self._fitted = True

    def transform(self, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        """Normalise les features."""
        if not self._fitted:
            raise RuntimeError("Appeler fit_scaler() d'abord")
        return self.scaler.transform(df[feature_cols].values)

    def inverse_transform_target(self, values: np.ndarray, target_idx: int = 0) -> np.ndarray:
        """Dé-normalise uniquement la colonne cible."""
        dummy = np.zeros((len(values), self.scaler.n_features_in_))
        dummy[:, target_idx] = values.flatten()
        return self.scaler.inverse_transform(dummy)[:, target_idx]

    def save(self, path: str | None = None) -> None:
        """Sauvegarde le scaler pour l'inférence."""
        path = path or self.cfg.scaler_save_path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.scaler, f)

    def load(self, path: str | None = None) -> None:
        """Charge un scaler pré-entraîné."""
        path = path or self.cfg.scaler_save_path
        with open(path, "rb") as f:
            self.scaler = pickle.load(f)
        self._fitted = True
