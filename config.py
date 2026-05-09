"""
Configuration centralisée du pipeline de prédiction de stock.
Modifier les paramètres ici pour ajuster le comportement du pipeline.
"""
from dataclasses import dataclass, field
from typing import Literal
import torch


def get_device() -> torch.device:
    """Détecte automatiquement le meilleur device (MPS pour Mac M3, sinon CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class Config:
    # --- Données ---
    data_path: str = "data/SpringLane_Retail_Transactions_2025.xlsx"
    data_format: Literal["csv", "excel"] = "excel"
    target_col: str = "quantity_sold"
    date_col: str = "date"
    product_col: str = "product_id"
    store_filter: str | None = None  # Ex: 'STORE-PARIS-01' pour filtrer un magasin
    test_ratio: float = 0.2

    # --- Séquences temporelles ---
    sequence_length: int = 30       # Nombre de jours en entrée
    forecast_horizon: int = 7       # Nombre de jours à prédire

    # --- Modèle ---
    model_type: Literal["lstm", "transformer"] = "lstm"
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2

    # Paramètres spécifiques au Transformer
    n_heads: int = 4
    dim_feedforward: int = 128

    # --- Entraînement ---
    batch_size: int = 32
    learning_rate: float = 1e-3
    epochs: int = 50
    patience: int = 10              # Early stopping
    device: torch.device = field(default_factory=get_device)

    # --- Chemins de sauvegarde ---
    model_save_path: str = "checkpoints/best_model.pt"
    scaler_save_path: str = "checkpoints/scaler.pkl"
