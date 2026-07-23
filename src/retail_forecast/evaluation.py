"""Boucle d'évaluation multi-fenêtres (rolling-origin) pour les baselines statistiques."""

import numpy as np
import pandas as pd

from .baselines import holt_winters, moving_average, naive_seasonal
from .metrics import bias, mae, rmse, rmsle, wape
from .splits import rolling_origin_splits

BASELINES = {
    "naive_seasonal": naive_seasonal,
    "moving_average": moving_average,
    "holt_winters": holt_winters,
}


def build_series_frames(df: pd.DataFrame, series_keys) -> dict:
    """Construit un dict {(store_nbr, family): série quotidienne} pour un sous-ensemble de clés.

    Filtre `df` une seule fois (au lieu de refiltrer à chaque fenêtre), les trous de
    calendrier sont remplis à 0 (absence de vente, pas donnée manquante pour ce dataset).
    """
    keys_index = pd.MultiIndex.from_tuples(series_keys, names=["store_nbr", "family"])
    mask = pd.MultiIndex.from_arrays([df["store_nbr"], df["family"]]).isin(keys_index)
    sample = df.loc[mask]

    frames = {}
    for key, g in sample.groupby(["store_nbr", "family"], observed=True):
        frames[key] = g.set_index("date")["sales"].asfreq("D").fillna(0.0)
    return frames


def build_total_series(df: pd.DataFrame) -> dict:
    total = df.groupby("date")["sales"].sum().asfreq("D").fillna(0.0)
    return {"TOTAL": total}


def evaluate_baselines(series_frames: dict, config: dict, granularity: str) -> pd.DataFrame:
    """Évalue les 3 baselines sur `series_frames` avec un découpage rolling-origin.

    Les métriques sont poolées (toutes les séries concaténées) par fenêtre x modèle,
    pas moyennées série par série, pour ne pas sur-pondérer les petites séries.
    """
    horizon = config["horizon"]
    n_windows = config["rolling_origins"]["n_windows"]
    step_days = config["rolling_origins"]["step_days"]

    all_dates = pd.concat([pd.Series(s.index) for s in series_frames.values()])
    windows = rolling_origin_splits(all_dates, n_windows, horizon, step_days)

    rows = []
    for w_idx, (train_end, test_start, test_end) in enumerate(windows):
        preds = {name: [] for name in BASELINES}
        actuals = []

        for key, full in series_frames.items():
            history = full.loc[:train_end]
            actual = full.loc[test_start:test_end].to_numpy()
            if len(actual) != horizon or len(history) < 14:
                continue
            actuals.append(actual)
            for name, fn in BASELINES.items():
                preds[name].append(fn(history, horizon))

        if not actuals:
            continue

        y_true = np.concatenate(actuals)
        for name in BASELINES:
            y_pred = np.concatenate(preds[name])
            rows.append(
                {
                    "granularity": granularity,
                    "window": w_idx,
                    "train_end": train_end.date(),
                    "model": name,
                    "rmsle": rmsle(y_true, y_pred),
                    "mae": mae(y_true, y_pred),
                    "rmse": rmse(y_true, y_pred),
                    "wape": wape(y_true, y_pred),
                    "bias": bias(y_true, y_pred),
                    "n_series": len(actuals),
                }
            )

    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """Moyenne ± écart-type du RMSLE (et autres métriques) par granularité x modèle sur les fenêtres."""
    return (
        results.groupby(["granularity", "model"])
        .agg(
            rmsle_mean=("rmsle", "mean"),
            rmsle_std=("rmsle", "std"),
            wape_mean=("wape", "mean"),
            bias_mean=("bias", "mean"),
        )
        .reset_index()
        .sort_values(["granularity", "rmsle_mean"])
    )
