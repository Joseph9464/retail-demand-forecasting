"""Simulation d'une politique de stock simple pilotée par les prévisions.

Politique = commande unique par (série, jour) égale à la quantité prévue (éventuellement
augmentée d'une marge de sécurité type P90). Coût = rupture (vente perdue, non satisfaite)
+ surstock (capital immobilisé / démarque). Unités monétaires arbitraires normalisées,
documentées et justifiées dans le notebook business (06_business_simulation.ipynb).
"""

import numpy as np
import pandas as pd


def simulate_stock_policy(y_true, order_qty, cost_stockout: float, cost_overstock: float) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    order_qty = np.asarray(order_qty, dtype=float)

    stockout_units = np.clip(y_true - order_qty, 0, None)
    overstock_units = np.clip(order_qty - y_true, 0, None)

    total_cost = stockout_units.sum() * cost_stockout + overstock_units.sum() * cost_overstock

    return {
        "total_cost": total_cost,
        "stockout_units": stockout_units.sum(),
        "overstock_units": overstock_units.sum(),
        "stockout_rate": float((y_true > order_qty).mean()),
        "n_obs": len(y_true),
    }


def compare_policies(
    y_true,
    orders_by_policy: dict,
    cost_stockout: float,
    cost_overstock: float,
    baseline_name: str = "moyenne_mobile_4_semaines",
) -> pd.DataFrame:
    rows = []
    for name, order_qty in orders_by_policy.items():
        result = simulate_stock_policy(y_true, order_qty, cost_stockout, cost_overstock)
        result["policy"] = name
        rows.append(result)

    df = pd.DataFrame(rows).set_index("policy")
    baseline_cost = df.loc[baseline_name, "total_cost"]
    df["gain_pct_vs_baseline"] = (baseline_cost - df["total_cost"]) / baseline_cost * 100
    return df
