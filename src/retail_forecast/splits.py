"""Découpage temporel rolling-origin — jamais de validation croisée aléatoire sur séries temporelles."""

import pandas as pd


def rolling_origin_splits(dates, n_windows: int, horizon: int, step_days: int):
    """Retourne une liste de (train_end, test_start, test_end) triée du plus ancien au plus récent.

    Chaque fenêtre de test fait `horizon` jours et démarre juste après `train_end`.
    Les origines reculent de `step_days` à chaque fenêtre précédente, en partant de la
    dernière origine possible (max_date - horizon) pour rester dans les données disponibles.
    """
    max_date = pd.Timestamp(pd.Series(dates).max())
    last_origin = max_date - pd.Timedelta(days=horizon)

    windows = []
    for i in range(n_windows):
        train_end = last_origin - pd.Timedelta(days=step_days * i)
        test_start = train_end + pd.Timedelta(days=1)
        test_end = train_end + pd.Timedelta(days=horizon)
        windows.append((train_end, test_start, test_end))

    return sorted(windows, key=lambda w: w[0])
