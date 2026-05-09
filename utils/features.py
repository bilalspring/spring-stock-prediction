"""
Étape 2 du pipeline : Feature engineering.
Création de features temporelles, lag features, rolling stats.
"""
import pandas as pd
import numpy as np

from config import Config


class FeatureEngineer:
    """Crée les features pertinentes pour la prédiction de stock."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.feature_cols: list[str] = []

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ajoute toutes les features au DataFrame."""
        df = df.copy()

        # --- Features calendaires ---
        df["day_of_week"] = df[self.cfg.date_col].dt.dayofweek
        df["day_of_month"] = df[self.cfg.date_col].dt.day
        df["month"] = df[self.cfg.date_col].dt.month
        df["week_of_year"] = df[self.cfg.date_col].dt.isocalendar().week.astype(int)
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

        # Encodage cyclique du mois et du jour de la semaine
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
        df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

        # --- Lag features (ventes passées) ---
        target = self.cfg.target_col
        product = self.cfg.product_col

        for lag in [1, 7, 14, 28]:
            df[f"lag_{lag}"] = df.groupby(product)[target].shift(lag)

        # --- Rolling statistics ---
        for window in [7, 14, 28]:
            rolled = df.groupby(product)[target].shift(1).groupby(df[product])
            df[f"rolling_mean_{window}"] = rolled.transform(
                lambda x: x.rolling(window, min_periods=1).mean()
            )
            df[f"rolling_std_{window}"] = rolled.transform(
                lambda x: x.rolling(window, min_periods=1).std()
            )

        # --- Tendance (diff sur 7 jours) ---
        df["trend_7d"] = df.groupby(product)[target].shift(1) - df.groupby(product)[target].shift(8)

        # Remplir les NaN restants
        df = df.fillna(0)

        # Définir les colonnes de features (base)
        self.feature_cols = [
            self.cfg.target_col,
            "month_sin", "month_cos", "dow_sin", "dow_cos", "is_weekend",
            "lag_1", "lag_7", "lag_14", "lag_28",
            "rolling_mean_7", "rolling_mean_14", "rolling_mean_28",
            "rolling_std_7", "rolling_std_14", "rolling_std_28",
            "trend_7d",
        ]

        # Features optionnelles (présentes dans les données Excel SpringLane)
        optional_cols = [
            "is_promo", "unit_price", "avg_discount",
            "n_transactions", "n_returns", "n_unique_customers",
            "n_new_customers", "app_ratio", "total_revenue",
        ]
        for col in optional_cols:
            if col in df.columns:
                self.feature_cols.append(col)

        print(f"🔧 Features créées : {len(self.feature_cols)} colonnes")
        return df
