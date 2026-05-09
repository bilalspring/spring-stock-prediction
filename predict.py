"""
Inférence : prédit la demande pour les N prochains jours à partir de données récentes.
Usage :
    python predict.py --product tshirt_basic
    python predict.py --product jean_slim --model transformer
"""
import argparse
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from config import Config
from utils.preprocessing import DataPreprocessor
from utils.features import FeatureEngineer
from models import build_model


def predict_product(product_id: str, cfg: Config) -> pd.DataFrame:
    """Prédit la demande pour un produit donné."""

    # Charger les données et recréer les features
    preprocessor = DataPreprocessor(cfg)
    preprocessor.load()

    df = preprocessor.load_and_clean()
    fe = FeatureEngineer(cfg)
    df = fe.create_features(df)

    # Filtrer sur le produit demandé
    product_df = df[df[cfg.product_col] == product_id].copy()
    if len(product_df) < cfg.sequence_length:
        raise ValueError(
            f"Pas assez de données pour '{product_id}' "
            f"({len(product_df)} < {cfg.sequence_length} jours)"
        )

    # Prendre les N derniers jours comme séquence d'entrée
    recent = product_df.tail(cfg.sequence_length)
    data = recent[fe.feature_cols].values.astype(np.float32)
    data_norm = preprocessor.scaler.transform(data)

    # Charger le modèle
    model = build_model(cfg, n_features=len(fe.feature_cols))
    state = torch.load(cfg.model_save_path, map_location=cfg.device, weights_only=True)
    model.load_state_dict(state)
    model.to(cfg.device)
    model.eval()

    # Prédiction
    x = torch.tensor(data_norm, dtype=torch.float32).unsqueeze(0).to(cfg.device)
    with torch.no_grad():
        pred = model(x).cpu().numpy().flatten()

    # Dé-normaliser
    pred_denorm = preprocessor.inverse_transform_target(pred)
    pred_denorm = np.maximum(pred_denorm, 0).round().astype(int)

    # Créer le tableau de résultats
    last_date = recent[cfg.date_col].iloc[-1]
    forecast_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=cfg.forecast_horizon)

    results = pd.DataFrame({
        "date": forecast_dates,
        "product_id": product_id,
        "predicted_quantity": pred_denorm,
    })

    return results


def main():
    parser = argparse.ArgumentParser(description="Prédiction de stock")
    parser.add_argument("--product", type=str, required=True, help="ID ou ref du produit (ex: TOP-005)")
    parser.add_argument("--model", type=str, default="lstm", choices=["lstm", "transformer"])
    parser.add_argument("--store", type=str, default=None, help="Filtrer sur un magasin")
    parser.add_argument("--data", type=str, default=None, help="Chemin vers les données")
    args = parser.parse_args()

    cfg_kwargs = dict(model_type=args.model, store_filter=args.store)
    if args.data:
        cfg_kwargs["data_path"] = args.data
        if args.data.endswith((".xlsx", ".xls")):
            cfg_kwargs["data_format"] = "excel"
        else:
            cfg_kwargs["data_format"] = "csv"
    cfg = Config(**cfg_kwargs)

    if not Path(cfg.model_save_path).exists():
        print("❌ Aucun modèle trouvé. Lance d'abord : python main.py")
        return

    print(f"🔮 Prédiction pour '{args.product}' sur {cfg.forecast_horizon} jours...\n")
    results = predict_product(args.product, cfg)

    print(results.to_string(index=False))
    print(f"\n📦 Stock recommandé : {results['predicted_quantity'].sum()} unités pour les {cfg.forecast_horizon} prochains jours")


if __name__ == "__main__":
    main()
