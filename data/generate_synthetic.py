"""
Génération de données synthétiques de ventes de vêtements.
Utile pour tester le pipeline avant d'avoir de vraies données.
"""
import numpy as np
import pandas as pd
from pathlib import Path


def generate_synthetic_sales(
    n_days: int = 365 * 2,
    n_products: int = 10,
    start_date: str = "2024-01-01",
    output_path: str = "data/sales.csv",
) -> pd.DataFrame:
    """Génère des données de ventes réalistes pour un magasin de vêtements."""

    np.random.seed(42)
    dates = pd.date_range(start=start_date, periods=n_days, freq="D")

    # Noms de produits typiques vêtements
    products = [
        "tshirt_basic", "jean_slim", "pull_laine", "veste_cuir",
        "robe_ete", "chemise_lin", "short_sport", "manteau_hiver",
        "sneakers_blanc", "echarpe_cachemire"
    ][:n_products]

    rows = []
    for product in products:
        # Niveau de vente de base par produit
        base_demand = np.random.uniform(5, 30)

        for i, date in enumerate(dates):
            day_of_week = date.dayofweek
            month = date.month

            # Saisonnalité (vêtements d'hiver vs été)
            if product in ["manteau_hiver", "pull_laine", "echarpe_cachemire"]:
                seasonal = 8 * np.sin(2 * np.pi * (month - 1) / 12 + np.pi)  # Pic en hiver
            elif product in ["robe_ete", "short_sport", "tshirt_basic"]:
                seasonal = 8 * np.sin(2 * np.pi * (month - 1) / 12)  # Pic en été
            else:
                seasonal = 3 * np.sin(2 * np.pi * (month - 1) / 12)

            # Effet week-end (samedi = +40%, dimanche fermé)
            weekend_effect = 1.4 if day_of_week == 5 else (0.0 if day_of_week == 6 else 1.0)

            # Promos aléatoires (soldes janvier + juillet)
            promo = 1.0
            if month in [1, 7] and np.random.random() < 0.3:
                promo = 1.6

            # Tendance légère à la hausse
            trend = 0.005 * i

            # Bruit aléatoire
            noise = np.random.normal(0, 2)

            quantity = max(0, round(
                (base_demand + seasonal + trend + noise) * weekend_effect * promo
            ))

            # Prix unitaire (avec réduction pendant les promos)
            base_price = np.random.uniform(15, 120)
            price = base_price * (0.7 if promo > 1 else 1.0)

            rows.append({
                "date": date,
                "product_id": product,
                "quantity_sold": quantity,
                "unit_price": round(price, 2),
                "is_promo": int(promo > 1),
                "day_of_week": day_of_week,
            })

    df = pd.DataFrame(rows)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"✅ Données synthétiques générées : {len(df)} lignes → {output_path}")
    return df


if __name__ == "__main__":
    generate_synthetic_sales()
