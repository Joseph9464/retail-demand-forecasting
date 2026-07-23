"""Chargement et jointure des fichiers bruts du dataset Store Sales (Corporación Favorita)."""

from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path = PROJECT_ROOT / "config" / "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _raw_dir(config: dict) -> Path:
    return PROJECT_ROOT / config["paths"]["raw"]


def load_train(config: dict) -> pd.DataFrame:
    df = pd.read_csv(_raw_dir(config) / "train.csv", parse_dates=["date"])
    df["family"] = df["family"].astype("category")
    return df


def load_test(config: dict) -> pd.DataFrame:
    df = pd.read_csv(_raw_dir(config) / "test.csv", parse_dates=["date"])
    df["family"] = df["family"].astype("category")
    return df


def load_stores(config: dict) -> pd.DataFrame:
    return pd.read_csv(_raw_dir(config) / "stores.csv")


def load_oil(config: dict) -> pd.DataFrame:
    df = pd.read_csv(_raw_dir(config) / "oil.csv", parse_dates=["date"])
    # oil.csv a des trous les week-ends/jours fériés -> ffill puis bfill pour le début de série
    df = df.set_index("date").asfreq("D")
    df["dcoilwtico"] = df["dcoilwtico"].ffill().bfill()
    return df.reset_index()


def load_holidays(config: dict) -> pd.DataFrame:
    return pd.read_csv(_raw_dir(config) / "holidays_events.csv", parse_dates=["date"])


def load_transactions(config: dict) -> pd.DataFrame:
    return pd.read_csv(_raw_dir(config) / "transactions.csv", parse_dates=["date"])


def build_master_table(config: dict, train: pd.DataFrame | None = None) -> pd.DataFrame:
    """Jointure de train.csv avec stores, oil, holidays et transactions sur (date, store_nbr)."""
    if train is None:
        train = load_train(config)

    stores = load_stores(config)
    oil = load_oil(config)
    holidays = load_holidays(config)
    transactions = load_transactions(config)

    df = train.merge(stores, on="store_nbr", how="left")
    df = df.merge(oil, on="date", how="left")
    df = df.merge(transactions, on=["date", "store_nbr"], how="left")

    # Jours fériés transférés (transferred=True) : le jour férié réel est un jour ouvré normal,
    # la vraie occasion est marquée type="Transfer" à une autre date. On ne garde qu'un flag simple ici ;
    # l'affinage (national/local/transfert) se fait dans l'EDA.
    holidays_flag = (
        holidays[~holidays["transferred"]]
        .groupby("date")
        .size()
        .rename("is_holiday")
        .reset_index()
    )
    df = df.merge(holidays_flag, on="date", how="left")
    df["is_holiday"] = df["is_holiday"].fillna(0).astype(int).clip(upper=1)

    return df
