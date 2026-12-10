import numpy as np
import pandas as pd
import pytest

from pmcal.analyze import add_volume_tercile, by_horizon, favourite_longshot


def test_by_horizon_reports_known_scores_at_minimum_sample_size():
    frame = pd.DataFrame(
        {
            "horizon_days": [7] * 30 + [1] * 29,
            "market_id": np.arange(59),
            "price": [0.25] * 16 + [0.75] * 14 + [0.5] * 29,
            "outcome": [1] * 4 + [0] * 12 + [1] * 10 + [0] * 4 + [0] * 29,
        }
    )

    (row,) = by_horizon(frame).to_dict("records")

    assert row["horizon_days"] == 7
    assert row["n"] == 30
    assert row["base_rate"] == pytest.approx(14 / 30)
    assert row["brier"] == pytest.approx((22 * 0.25**2 + 8 * 0.75**2) / 30)
    assert row["brier_climatology"] == pytest.approx((14 / 30) * (16 / 30))


def test_favourite_longshot_keeps_internal_and_final_edges_in_the_right_bins():
    frame = pd.DataFrame(
        {
            "horizon_days": [7] * 89 + [1],
            "price": [0.0] * 29 + [0.05] * 30 + [1.0] * 30 + [0.0],
            "outcome": [0] * 29 + [1] * 6 + [0] * 24 + [1] * 27 + [0] * 3 + [1],
        }
    )

    result = favourite_longshot(frame, horizon=7)

    assert result["bucket"].tolist() == ["[0.05, 0.10)", "[0.95, 1.00]"]
    assert result["n"].tolist() == [30, 30]
    assert result["gap"].tolist() == pytest.approx([0.15, -0.10])


def test_volume_terciles_give_each_market_equal_weight_across_horizons():
    frame = pd.DataFrame(
        {
            "market_id": ["a"] * 8 + ["b", "c", "d"],
            "volume": [10] * 8 + [20, 30, 40],
        }
    )

    result = add_volume_tercile(frame)

    assert result["volume_tercile"].tolist() == ["T1 low"] * 9 + ["T2 mid", "T3 high"]
