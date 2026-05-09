"""
Modèle LSTM pour la prédiction de stock.
Adapté pour les cas avec peu de données (architecture simple, régularisé).
"""
import torch
import torch.nn as nn

from config import Config


class LSTMForecaster(nn.Module):
    """
    LSTM multi-couches → projection linéaire vers l'horizon de prédiction.
    Recommandé quand on a < 10k séquences d'entraînement.
    """

    def __init__(self, cfg: Config, n_features: int):
        super().__init__()
        self.cfg = cfg

        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
            batch_first=True,
        )

        self.dropout = nn.Dropout(cfg.dropout)
        self.fc = nn.Linear(cfg.hidden_size, cfg.forecast_horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (batch, sequence_length, n_features)
        out : (batch, forecast_horizon)
        """
        # Passe LSTM complète
        lstm_out, (h_n, _) = self.lstm(x)

        # On prend le dernier hidden state de la dernière couche
        last_hidden = h_n[-1]  # (batch, hidden_size)

        out = self.dropout(last_hidden)
        out = self.fc(out)
        return out
