"""
Modèle Transformer pour la prédiction de stock.
À utiliser quand on dispose de suffisamment de données (> 10k séquences).
"""
import math
import torch
import torch.nn as nn

from config import Config


class PositionalEncoding(nn.Module):
    """Encodage positionnel sinusoïdal classique."""

    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)

        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerForecaster(nn.Module):
    """
    Encoder-only Transformer pour la prédiction de séries temporelles.
    Plus expressif que le LSTM mais nécessite plus de données.
    """

    def __init__(self, cfg: Config, n_features: int):
        super().__init__()
        self.cfg = cfg

        # Projection des features vers la dimension du modèle
        self.input_projection = nn.Linear(n_features, cfg.hidden_size)
        self.pos_encoder = PositionalEncoding(cfg.hidden_size, dropout=cfg.dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_size,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=cfg.num_layers
        )

        self.fc = nn.Sequential(
            nn.Linear(cfg.hidden_size, cfg.hidden_size // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_size // 2, cfg.forecast_horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (batch, sequence_length, n_features)
        out : (batch, forecast_horizon)
        """
        # Projection + positional encoding
        x = self.input_projection(x)
        x = self.pos_encoder(x)

        # Masque causal (optionnel, utile pour l'autoregression)
        mask = nn.Transformer.generate_square_subsequent_mask(
            x.size(1), device=x.device
        )

        x = self.transformer_encoder(x, mask=mask)

        # On prend la sortie du dernier token
        out = x[:, -1, :]  # (batch, hidden_size)
        out = self.fc(out)
        return out
