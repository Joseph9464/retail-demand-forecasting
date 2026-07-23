"""Feature engineering pour l'apprentissage supervisé tabulaire (LightGBM).

Les features de lag/rolling sont calculées avec un décalage minimum de `horizon` jours
par rapport à la date cible (16 jours par défaut), pour rester valides quel que soit le
pas d'horizon prévu (1 à 16 jours) : lag_16 relatif à la date cible correspond toujours à
une date <= dernier jour connu, donc jamais de fuite d'information future.

Volontairement exclu : `transactions.csv` (fréquentation réelle du magasin), qui n'est
pas connue à l'avance et ne peut donc pas servir de feature pour une vraie prévision.
"""

import pandas as pd

from .data_loading import load_holidays, load_oil, load_stores

CATEGORICAL_COLUMNS = ["store_nbr", "family", "city", "state", "type", "cluster"]


def _add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["is_weekend"] = df["dow"].isin([5, 6]).astype(int)
    df["is_month_end"] = df["date"].dt.is_month_end.astype(int)
    df["is_payday"] = ((df["day"] == 15) | (df["is_month_end"] == 1)).astype(int)
    return df


def _add_lag_rolling_features(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    group_keys = [df["store_nbr"], df["family"]]

    shifted = df.groupby(["store_nbr", "family"], observed=True)["sales"].shift(horizon)
    df[f"lag_{horizon}"] = shifted
    df[f"lag_{horizon + 5}"] = df.groupby(["store_nbr", "family"], observed=True)["sales"].shift(horizon + 5)
    df[f"lag_{horizon + 12}"] = df.groupby(["store_nbr", "family"], observed=True)["sales"].shift(horizon + 12)

    df["roll_mean_7"] = (
        shifted.groupby(group_keys, observed=True).rolling(7, min_periods=3).mean().reset_index(level=[0, 1], drop=True)
    )
    df["roll_mean_28"] = (
        shifted.groupby(group_keys, observed=True).rolling(28, min_periods=7).mean().reset_index(level=[0, 1], drop=True)
    )
    df["roll_std_7"] = (
        shifted.groupby(group_keys, observed=True).rolling(7, min_periods=3).std().reset_index(level=[0, 1], drop=True)
    )
    return df


def build_feature_matrix(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Construit la table de features à partir de train.csv (ou test.csv) déjà chargé.

    `df` doit contenir au minimum : date, store_nbr, family, sales, onpromotion.
    """
    horizon = config["horizon"]

    stores = load_stores(config)
    oil = load_oil(config)
    holidays = load_holidays(config)

    feat = df.merge(stores, on="store_nbr", how="left")
    feat = feat.merge(oil, on="date", how="left")

    holidays_flag = (
        holidays[~holidays["transferred"]].groupby("date").size().rename("is_holiday").reset_index()
    )
    feat = feat.merge(holidays_flag, on="date", how="left")
    feat["is_holiday"] = feat["is_holiday"].fillna(0).astype(int).clip(upper=1)

    feat = _add_calendar_features(feat)
    feat = _add_lag_rolling_features(feat, horizon)

    for col in CATEGORICAL_COLUMNS:
        feat[col] = feat[col].astype("category")

    return feat


def feature_columns(horizon: int) -> list[str]:
    """Liste des colonnes de features, dépendante de l'horizon (noms des colonnes de lag)."""
    return [
        "store_nbr",
        "family",
        "city",
        "state",
        "type",
        "cluster",
        "onpromotion",
        "dcoilwtico",
        "is_holiday",
        "dow",
        "month",
        "day",
        "is_weekend",
        "is_month_end",
        "is_payday",
        f"lag_{horizon}",
        f"lag_{horizon + 5}",
        f"lag_{horizon + 12}",
        "roll_mean_7",
        "roll_mean_28",
        "roll_std_7",
    ]
