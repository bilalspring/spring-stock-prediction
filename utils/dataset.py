"""
Dataset PyTorch pour créer les séquences temporelles.
Transforme les features normalisées en paires (séquence_entrée, cible).
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from config import Config


class StockDataset(Dataset):
    """
    Crée des séquences glissantes pour l'entraînement.
    Input : séquence de `sequence_length` jours
    Target : quantité vendue sur les `forecast_horizon` prochains jours
    """

    def __init__(self, data: np.ndarray, cfg: Config, target_idx: int = 0):
        self.cfg = cfg
        self.target_idx = target_idx

        self.sequences = []
        self.targets = []

        total_len = cfg.sequence_length + cfg.forecast_horizon

        for i in range(len(data) - total_len + 1):
            seq = data[i : i + cfg.sequence_length]
            # La cible = colonne target sur l'horizon de prédiction
            target = data[i + cfg.sequence_length : i + total_len, target_idx]
            self.sequences.append(seq)
            self.targets.append(target)

        self.sequences = np.array(self.sequences, dtype=np.float32)
        self.targets = np.array(self.targets, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.sequences[idx]),
            torch.tensor(self.targets[idx]),
        )
