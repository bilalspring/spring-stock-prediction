"""
Factory pour instancier le bon modèle selon la config.
"""
import torch.nn as nn

from config import Config
from models.lstm import LSTMForecaster
from models.transformer import TransformerForecaster


def build_model(cfg: Config, n_features: int) -> nn.Module:
    """Instancie le modèle selon cfg.model_type."""
    if cfg.model_type == "lstm":
        model = LSTMForecaster(cfg, n_features)
    elif cfg.model_type == "transformer":
        model = TransformerForecaster(cfg, n_features)
    else:
        raise ValueError(f"Modèle inconnu : {cfg.model_type}")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"🧠 Modèle : {cfg.model_type.upper()} | {n_params:,} paramètres")
    return model
