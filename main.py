"""
Pipeline principal : Data preprocessing → Feature engineering → Model → Stock forecast.
Usage :
    python main.py                              # Entraîner avec données Excel SpringLane
    python main.py --store STORE-PARIS-01       # Filtrer sur un magasin
    python main.py --model transformer          # Passer au Transformer
    python main.py --data data/sales.csv --format csv  # Utiliser un CSV classique
    python main.py --generate-data              # Générer et utiliser des données synthétiques
"""
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from pathlib import Path

from config import Config
from data.generate_synthetic import generate_synthetic_sales
from utils.preprocessing import DataPreprocessor
from utils.features import FeatureEngineer
from utils.dataset import StockDataset
from models import build_model
from train import Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pipeline de prédiction de stock")
    parser.add_argument("--model", type=str, default="lstm", choices=["lstm", "transformer"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=30)
    parser.add_argument("--horizon", type=int, default=7)
    parser.add_argument("--data", type=str, default=None, help="Chemin vers les données (CSV ou Excel)")
    parser.add_argument("--format", type=str, default=None, choices=["csv", "excel"],
                        help="Format des données (auto-détecté si non spécifié)")
    parser.add_argument("--store", type=str, default=None,
                        help="Filtrer sur un magasin (ex: STORE-PARIS-01)")
    parser.add_argument("--generate-data", action="store_true", help="Générer des données synthétiques")
    return parser.parse_args()


def main():
    args = parse_args()

    # --- Configuration ---
    # Détection auto du format si non spécifié
    data_path = args.data or None
    if args.format:
        data_format = args.format
    elif data_path and data_path.endswith((".xlsx", ".xls")):
        data_format = "excel"
    elif data_path and data_path.endswith(".csv"):
        data_format = "csv"
    else:
        data_format = "excel"  # Défaut = Excel SpringLane

    cfg_kwargs = dict(
        model_type=args.model,
        epochs=args.epochs,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        sequence_length=args.seq_len,
        forecast_horizon=args.horizon,
        data_format=data_format,
        store_filter=args.store,
    )
    if data_path:
        cfg_kwargs["data_path"] = data_path
    cfg = Config(**cfg_kwargs)

    print(f"🖥️  Device : {cfg.device}")
    print(f"📐 Séquence : {cfg.sequence_length}j → prédiction {cfg.forecast_horizon}j")
    print(f"📁 Données : {cfg.data_path} (format: {cfg.data_format})\n")

    # --- Étape 0 : Données synthétiques (seulement si demandé ou pas de fichier) ---
    if args.generate_data:
        print("=" * 60)
        print("ÉTAPE 0 — Génération de données synthétiques")
        print("=" * 60)
        cfg = Config(**{**cfg_kwargs, "data_path": "data/sales.csv", "data_format": "csv"})
        generate_synthetic_sales(output_path=cfg.data_path)
    elif not Path(cfg.data_path).exists():
        print(f"❌ Fichier introuvable : {cfg.data_path}")
        print("   Utilise --generate-data pour générer des données synthétiques")
        return

    # --- Étape 1 : Data preprocessing ---
    print("\n" + "=" * 60)
    print("ÉTAPE 1 — Data preprocessing")
    print("=" * 60)
    preprocessor = DataPreprocessor(cfg)
    df = preprocessor.load_and_clean()

    # --- Étape 2 : Feature engineering ---
    print("\n" + "=" * 60)
    print("ÉTAPE 2 — Feature engineering")
    print("=" * 60)
    fe = FeatureEngineer(cfg)
    df = fe.create_features(df)

    # --- Préparation des datasets par produit ---
    # On entraîne un modèle global sur tous les produits
    print("\n" + "=" * 60)
    print("ÉTAPE 3 — Création des séquences")
    print("=" * 60)

    all_train_seqs, all_val_seqs = [], []

    for product_id, group in df.groupby(cfg.product_col):
        data = group[fe.feature_cols].values.astype(np.float32)

        # Split train/val chronologiquement
        split_idx = int(len(data) * (1 - cfg.test_ratio))
        train_data = data[:split_idx]
        val_data = data[split_idx:]

        all_train_seqs.append(train_data)
        all_val_seqs.append(val_data)

    # Concaténer tous les produits pour le scaling global
    all_train = np.concatenate(all_train_seqs)
    preprocessor.fit_scaler(
        __import__("pandas").DataFrame(all_train, columns=fe.feature_cols),
        fe.feature_cols,
    )
    preprocessor.save()

    # Créer les datasets avec données normalisées
    train_datasets, val_datasets = [], []
    for train_data, val_data in zip(all_train_seqs, all_val_seqs):
        train_norm = preprocessor.scaler.transform(train_data)
        val_norm = preprocessor.scaler.transform(val_data)

        if len(train_norm) >= cfg.sequence_length + cfg.forecast_horizon:
            train_datasets.append(StockDataset(train_norm, cfg))
        if len(val_norm) >= cfg.sequence_length + cfg.forecast_horizon:
            val_datasets.append(StockDataset(val_norm, cfg))

    train_dataset = torch.utils.data.ConcatDataset(train_datasets)
    val_dataset = torch.utils.data.ConcatDataset(val_datasets)

    print(f"📊 Séquences train : {len(train_dataset)} | val : {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size)

    # --- Étape 3 : Deep learning model ---
    print("\n" + "=" * 60)
    print(f"ÉTAPE 3 — Entraînement du modèle ({cfg.model_type.upper()})")
    print("=" * 60)

    n_features = len(fe.feature_cols)
    model = build_model(cfg, n_features)
    trainer = Trainer(model, cfg)
    history = trainer.train(train_loader, val_loader)

    # --- Étape 4 : Stock forecast (évaluation) ---
    print("\n" + "=" * 60)
    print("ÉTAPE 4 — Stock forecast (évaluation)")
    print("=" * 60)

    preds, targets = trainer.predict(val_loader)
    preds_np = preds.numpy()
    targets_np = targets.numpy()

    # Dé-normaliser
    preds_denorm = preprocessor.inverse_transform_target(preds_np.flatten())
    targets_denorm = preprocessor.inverse_transform_target(targets_np.flatten())

    # Métriques
    mae = np.mean(np.abs(preds_denorm - targets_denorm))
    rmse = np.sqrt(np.mean((preds_denorm - targets_denorm) ** 2))

    # Éviter division par zéro pour MAPE
    mask = targets_denorm > 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((targets_denorm[mask] - preds_denorm[mask]) / targets_denorm[mask])) * 100
    else:
        mape = float("nan")

    print(f"\n📈 Résultats sur le jeu de validation :")
    print(f"   MAE  : {mae:.2f} unités")
    print(f"   RMSE : {rmse:.2f} unités")
    print(f"   MAPE : {mape:.1f}%")
    print(f"\n✅ Modèle sauvegardé → {cfg.model_save_path}")
    print(f"✅ Scaler sauvegardé → {cfg.scaler_save_path}")


if __name__ == "__main__":
    main()
