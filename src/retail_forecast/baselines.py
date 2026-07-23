"""Baselines de prévision : naïve saisonnière, moyenne mobile, Holt-Winters.

Règle du brief : toute complexité ajoutée en Phase 3+ doit battre ces baselines,
en particulier la moyenne mobile 4 semaines qui est la méthode actuelle de RetailChain.
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def naive_seasonal(history: pd.Series, horizon: int, season: int = 7) -> np.ndarray:
    """Vente du même jour la semaine passée, répétée cycliquement sur l'horizon."""
    last_season = history.iloc[-season:].to_numpy()
    reps = int(np.ceil(horizon / season))
    return np.tile(last_season, reps)[:horizon]


def moving_average(history: pd.Series, horizon: int, window: int = 28) -> np.ndarray:
    """Moyenne des `window` derniers jours (méthode actuelle de RetailChain = 4 semaines)."""
    avg = history.iloc[-window:].mean()
    return np.full(horizon, avg)


def holt_winters(history: pd.Series, horizon: int, seasonal_periods: int = 7) -> np.ndarray:
    """Lissage exponentiel triple. Repli sur moyenne mobile si l'historique est trop court
    ou constant (cas fréquent sur les séries très intermittentes, Holt-Winters ne converge pas)."""
    series = history.to_numpy(dtype=float)
    if len(series) < 2 * seasonal_periods or series.std() == 0:
        return moving_average(history, horizon, window=min(28, len(series)))
    try:
        model = ExponentialSmoothing(
            series,
            trend="add",
            seasonal="add",
            seasonal_periods=seasonal_periods,
            initialization_method="estimated",
        ).fit()
        return np.asarray(model.forecast(horizon))
    except Exception:
        return moving_average(history, horizon, window=min(28, len(series)))
