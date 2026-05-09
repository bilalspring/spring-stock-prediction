"""
Boucle d'entraînement avec early stopping et support MPS (Mac M3).
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path

from config import Config


class Trainer:
    """Entraîne et évalue le modèle avec early stopping."""

    def __init__(self, model: nn.Module, cfg: Config):
        self.model = model.to(cfg.device)
        self.cfg = cfg
        self.criterion = nn.MSELoss()
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.learning_rate, weight_decay=1e-4
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=5, verbose=True
        )

    def train(self, train_loader: DataLoader, val_loader: DataLoader) -> dict:
        """Boucle d'entraînement complète avec early stopping."""
        best_val_loss = float("inf")
        patience_counter = 0
        history = {"train_loss": [], "val_loss": []}

        for epoch in range(1, self.cfg.epochs + 1):
            # --- Train ---
            self.model.train()
            train_loss = 0.0
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.cfg.device)
                y_batch = y_batch.to(self.cfg.device)

                self.optimizer.zero_grad()
                preds = self.model(X_batch)
                loss = self.criterion(preds, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                train_loss += loss.item() * X_batch.size(0)

            train_loss /= len(train_loader.dataset)

            # --- Validation ---
            val_loss = self._evaluate(val_loader)
            self.scheduler.step(val_loss)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self._save_checkpoint()
            else:
                patience_counter += 1

            if epoch % 5 == 0 or patience_counter == 0:
                lr = self.optimizer.param_groups[0]["lr"]
                print(
                    f"  Epoch {epoch:3d}/{self.cfg.epochs} | "
                    f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
                    f"LR: {lr:.1e} | {'✓ best' if patience_counter == 0 else ''}"
                )

            if patience_counter >= self.cfg.patience:
                print(f"\n⏹ Early stopping à l'epoch {epoch} (patience={self.cfg.patience})")
                break

        # Recharger le meilleur modèle
        self._load_checkpoint()
        print(f"🏆 Meilleur val_loss : {best_val_loss:.4f}")
        return history

    @torch.no_grad()
    def _evaluate(self, loader: DataLoader) -> float:
        """Évalue la loss sur un DataLoader."""
        self.model.eval()
        total_loss = 0.0
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(self.cfg.device)
            y_batch = y_batch.to(self.cfg.device)
            preds = self.model(X_batch)
            total_loss += self.criterion(preds, y_batch).item() * X_batch.size(0)
        return total_loss / len(loader.dataset)

    @torch.no_grad()
    def predict(self, loader: DataLoader) -> tuple:
        """Renvoie (prédictions, cibles) sur un DataLoader."""
        self.model.eval()
        all_preds, all_targets = [], []
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(self.cfg.device)
            preds = self.model(X_batch)
            all_preds.append(preds.cpu())
            all_targets.append(y_batch)
        return torch.cat(all_preds), torch.cat(all_targets)

    def _save_checkpoint(self) -> None:
        path = self.cfg.model_save_path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def _load_checkpoint(self) -> None:
        state = torch.load(self.cfg.model_save_path, map_location=self.cfg.device, weights_only=True)
        self.model.load_state_dict(state)
