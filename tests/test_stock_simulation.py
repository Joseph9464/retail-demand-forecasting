import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from retail_forecast.stock_simulation import compare_policies, simulate_stock_policy


def test_simulate_stock_policy_perfect_order_has_zero_cost():
    result = simulate_stock_policy([10, 20, 30], [10, 20, 30], cost_stockout=2.0, cost_overstock=1.0)
    assert result["total_cost"] == 0.0
    assert result["stockout_rate"] == 0.0


def test_simulate_stock_policy_stockout_and_overstock():
    # demande 10, commande 6 -> rupture de 4 ; demande 5, commande 8 -> surstock de 3
    result = simulate_stock_policy([10, 5], [6, 8], cost_stockout=2.0, cost_overstock=1.0)
    assert result["total_cost"] == 4 * 2.0 + 3 * 1.0
    assert result["stockout_units"] == 4
    assert result["overstock_units"] == 3


def test_compare_policies_gain_positive_when_better_than_baseline():
    y_true = [10, 10, 10, 10]
    orders = {
        "moyenne_mobile_4_semaines": [5, 5, 5, 5],
        "model": [10, 10, 10, 10],
    }
    df = compare_policies(y_true, orders, cost_stockout=2.0, cost_overstock=1.0)
    assert df.loc["model", "total_cost"] == 0.0
    assert df.loc["model", "gain_pct_vs_baseline"] == 100.0
    assert df.loc["moyenne_mobile_4_semaines", "gain_pct_vs_baseline"] == 0.0
