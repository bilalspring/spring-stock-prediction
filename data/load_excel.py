"""
Chargeur de données Excel SpringLane.
Lit le fichier de transactions (12 onglets mensuels) et agrège
les ventes par jour / produit / magasin pour alimenter le pipeline.
"""
import pandas as pd
import numpy as np
from pathlib import Path


# Mapping des colonnes Excel vers les noms internes du pipeline
COLUMN_MAP = {
    "Date": "date",
    "Ref Produit": "product_id",
    "Nom Produit": "product_name",
    "Catégorie": "category",
    "Qté": "quantity_sold",
    "Prix Unitaire (€)": "unit_price",
    "Remise (%)": "discount_pct",
    "Total (€)": "total_amount",
    "Store ID": "store_id",
    "Canal": "channel",
    "Heure": "hour",
    "Jour de la semaine": "day_name",
    "Customer ID": "customer_id",
    "Nouveau client": "is_new_customer",
    "Genre": "gender",
    "Âge": "age",
    "Tranche d'âge": "age_group",
    "Couleur": "color",
    "Taille": "size",
    "Mode de Paiement": "payment_method",
    "Retour": "is_return",
}


def load_springlane_excel(path: str, store_id: str | None = None) -> pd.DataFrame:
    """
    Charge toutes les feuilles du fichier Excel SpringLane et retourne
    un DataFrame agrégé par (date, product_id) avec les colonnes attendues
    par le pipeline.

    Args:
        path: Chemin vers le fichier Excel
        store_id: Filtrer sur un magasin spécifique (ex: 'STORE-PARIS-01').
                  None = tous les magasins agrégés ensemble.

    Returns:
        DataFrame avec colonnes : date, product_id, quantity_sold,
        unit_price, is_promo, n_transactions, n_returns, n_unique_customers,
        avg_discount, total_revenue
    """
    xls = pd.ExcelFile(path)
    all_sheets = []

    for sheet_name in xls.sheet_names:
        df_sheet = pd.read_excel(xls, sheet_name=sheet_name)
        all_sheets.append(df_sheet)

    df = pd.concat(all_sheets, ignore_index=True)
    print(f"📄 {len(df)} transactions chargées depuis {len(xls.sheet_names)} onglets")

    # Renommer les colonnes
    df = df.rename(columns=COLUMN_MAP)

    # Parser la date (format DD/MM/YYYY)
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y")

    # Convertir les booléens texte
    df["is_return"] = df["is_return"].map({"Oui": True, "Non": False}).fillna(False)
    df["is_new_customer"] = df["is_new_customer"].map({"Oui": True, "Non": False}).fillna(False)

    # Filtrer par magasin si demandé
    if store_id is not None:
        df = df[df["store_id"] == store_id].copy()
        print(f"🏪 Filtre magasin : {store_id} → {len(df)} transactions")

    # Exclure les retours du comptage des ventes (mais on garde le nb de retours comme feature)
    df_sales = df[~df["is_return"]].copy()
    df_returns = df[df["is_return"]].copy()

    # --- Agrégation par (date, product_id) ---
    daily_sales = (
        df_sales.groupby(["date", "product_id"])
        .agg(
            quantity_sold=("quantity_sold", "sum"),
            unit_price=("unit_price", "mean"),
            avg_discount=("discount_pct", "mean"),
            max_discount=("discount_pct", "max"),
            total_revenue=("total_amount", "sum"),
            n_transactions=("quantity_sold", "count"),
            n_unique_customers=("customer_id", "nunique"),
            n_new_customers=("is_new_customer", "sum"),
            # Canaux
            n_app=("channel", lambda x: (x == "App SpringLane").sum()),
            n_caisse=("channel", lambda x: (x == "Caisse").sum()),
        )
        .reset_index()
    )

    # Comptage des retours par jour/produit
    daily_returns = (
        df_returns.groupby(["date", "product_id"])
        .agg(n_returns=("quantity_sold", "sum"))
        .reset_index()
    )

    # Merge retours
    daily_sales = daily_sales.merge(daily_returns, on=["date", "product_id"], how="left")
    daily_sales["n_returns"] = daily_sales["n_returns"].fillna(0).astype(int)

    # Feature is_promo : remise > 0%
    daily_sales["is_promo"] = (daily_sales["max_discount"] > 0).astype(int)

    # Ratio app vs caisse (part du canal digital)
    total_channel = daily_sales["n_app"] + daily_sales["n_caisse"]
    daily_sales["app_ratio"] = np.where(
        total_channel > 0,
        daily_sales["n_app"] / total_channel,
        0.5,
    )

    # Tri chronologique
    daily_sales = daily_sales.sort_values(["product_id", "date"]).reset_index(drop=True)

    n_products = daily_sales["product_id"].nunique()
    n_days = daily_sales["date"].nunique()
    date_range = f"{daily_sales['date'].min().strftime('%d/%m/%Y')} → {daily_sales['date'].max().strftime('%d/%m/%Y')}"
    print(f"📊 Agrégation : {len(daily_sales)} lignes | {n_products} produits | {n_days} jours")
    print(f"📅 Période : {date_range}")

    return daily_sales


if __name__ == "__main__":
    # Test rapide
    df = load_springlane_excel("SpringLane_Retail_Transactions_2025.xlsx")
    print("\nColonnes :", list(df.columns))
    print("\nAperçu :")
    print(df.head(10).to_string())
    print("\nProduits :", sorted(df["product_id"].unique()))
    print("\nStats par produit :")
    print(df.groupby("product_id")["quantity_sold"].agg(["sum", "mean", "count"]))
