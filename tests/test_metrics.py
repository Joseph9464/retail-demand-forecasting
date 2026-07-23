import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from retail_forecast.metrics import bias, mae, rmse, rmsle, wape


def test_rmsle_perfect_prediction_is_zero():
    assert rmsle([1, 2, 3], [1, 2, 3]) == 0.0


def test_rmsle_clips_negative_predictions():
    # une prédiction négative ne doit pas produire nan
    assert rmsle([1, 2, 3], [-1, 2, 3]) > 0.0


def test_mae_rmse_basic():
    assert mae([1, 2, 3], [1, 2, 4]) == 1 / 3
    assert rmse([0, 0], [3, 4]) == 3.5355339059327378


def test_wape_zero_true_sum_is_nan():
    result = wape([0, 0], [1, 1])
    assert result != result  # nan check


def test_bias_sign():
    assert bias([10], [12]) == 2.0
    assert bias([10], [8]) == -2.0
