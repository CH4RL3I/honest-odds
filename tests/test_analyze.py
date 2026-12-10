from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from pmcal import analyze
from pmcal.analyze import add_volume_tercile, breakdown, by_horizon, favourite_longshot, score_row
from pmcal.metrics import LogitFit
from pmcal.strategy import Costs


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


@pytest.mark.parametrize(("slope", "separated"), [(-16.0, True), (15.0, False)])
def test_score_row_omits_separated_fit_but_keeps_binned_scores(monkeypatch, slope, separated):
    frame = pd.DataFrame(
        {
            "market_id": ["a", "a", "b", "b"],
            "price": [0.21, 0.28, 0.72, 0.75],
            "outcome": [0, 1, 1, 0],
        }
    )
    fit = LogitFit(0.1, slope, 0.2, 0.3, 0.04, 0.07, n=4)

    def clustered_fit(price, outcome, groups):
        assert price.equals(frame["price"])
        assert outcome.equals(frame["outcome"])
        assert groups.equals(frame["market_id"])
        return fit

    monkeypatch.setattr("pmcal.analyze.fit_recalibration", clustered_fit)

    row = score_row(frame)

    assert row["reliability"] == pytest.approx(((0.245 - 0.5) ** 2 + (0.735 - 0.5) ** 2) / 2)
    assert row["resolution"] == 0.0
    assert row["uncertainty"] == 0.25
    assert row["log_loss"] == pytest.approx(-np.log([0.79, 0.28, 0.72, 0.25]).mean())
    fit_fields = ("intercept", "slope", "se_slope", "p_slope_eq_1", "p_joint")
    if separated:
        assert all(np.isnan(row[field]) for field in fit_fields)
    else:
        assert [row[field] for field in fit_fields] == [getattr(fit, field) for field in fit_fields]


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


def test_breakdown_filters_ineligible_cells_before_adjusting_p_values(monkeypatch):
    def cell(category, n=30, horizon=7, mixed=True):
        return pd.DataFrame(
            {
                "category": category,
                "horizon_days": horizon,
                "outcome": np.arange(n) % 2 if mixed else np.ones(n, dtype=int),
            }
        )

    frame = pd.concat(
        [
            cell("a"),
            cell("b"),
            cell("separated"),
            cell("too few", n=29),
            cell("one outcome", mixed=False),
            cell("another horizon", horizon=1),
        ],
        ignore_index=True,
    )

    def score(group):
        p = {"a": 0.01, "b": 0.20, "separated": np.nan}[group["category"].iloc[0]]
        return {"n": len(group), "p_slope_eq_1": p}

    monkeypatch.setattr(analyze, "score_row", score)

    result = breakdown(frame, horizon=7, col="category").set_index("category")

    assert set(result.index) == {"a", "b", "separated"}
    assert result.loc["a", "p_holm"] == pytest.approx(0.02)
    assert result.loc["b", "p_holm"] == pytest.approx(0.20)
    assert np.isnan(result.loc["separated", "p_holm"])


def test_analysis_reports_calibration_and_temporally_eligible_strategy(tmp_path, monkeypatch):
    markets = np.arange(100)
    day = 86_400
    first = int(pd.Timestamp("2024-01-01", tz="UTC").timestamp())
    data = pd.DataFrame(
        {
            "market_id": markets,
            "category": "sports",
            "volume": markets + 1,
            "price": np.where(markets % 2 == 0, 0.10, 0.85),
            "outcome": np.where(markets % 2 == 0, markets % 8 == 0, markets % 10 < 6).astype(int),
            "horizon_days": 7,
            "t_res": first + markets * day,
            "price_ts": first + (markets - 7) * day,
        }
    )
    sparse = data.iloc[:29].assign(horizon_days=1, price_ts=lambda df: df.t_res - day)
    parquet = tmp_path / "markets.parquet"
    pd.concat([data, sparse], ignore_index=True).to_parquet(parquet, index=False)
    out = tmp_path / "reports"
    plots = {name: Mock() for name in ("fig_calibration", "fig_slopes", "fig_strategy")}
    for name, plot in plots.items():
        monkeypatch.setattr(analyze, name, plot)

    def strategy(train, test, threshold, costs):
        assert train.market_id.tolist() == list(range(60))
        assert test.market_id.tolist() == list(range(67, 100))
        return {
            "threshold": threshold,
            "n_test": len(test),
            "n_bets": 7,
            "hit_rate": 0.5,
            "mean_pnl": 0.05,
            "ci_lo": -0.02,
            "ci_hi": 0.15,
            "roi": 0.1,
            "total_pnl": 0.35,
            "fit_slope": 0.8,
            "pnl": np.zeros(7),
            "bet_rows": test.iloc[:7],
        }

    run_strategy = Mock(side_effect=strategy)
    monkeypatch.setattr(analyze, "run_strategy", run_strategy)

    report = analyze.run(parquet, out, log=Mock())

    assert report["n_markets"] == 100
    assert report["hz"]["horizon_days"].tolist() == [7]
    assert report["split_info"] == {7: ("2024-02-29", 60, 33)}
    assert report["strat"]["horizon_days"].tolist() == [7] * 5
    assert report["strat"]["costs"].tolist() == ["1c spread + 2% fee"] * 4 + ["frictionless"]
    assert {"pnl", "bet_rows"}.isdisjoint(report["strat"].columns)
    assert [call.args[2:] for call in run_strategy.call_args_list] == [
        (0.0, Costs()),
        (0.02, Costs()),
        (0.05, Costs()),
        (0.10, Costs()),
        (0.02, Costs(0.0, 0.0)),
    ]
    for name, plot in plots.items():
        plot.assert_called_once()
        assert plot.call_args.args[-1] == out / f"{name.removeprefix('fig_')}.png"
    edges = plots["fig_strategy"].call_args.args[0]
    assert set(edges) == {"edge > 0.02", "edge > 0.05"}

    markdown = (out / "results.md").read_text()
    assert (
        "100 markets resolving 2024-01-01 to 2024-04-09; 129 market-horizon snapshots" in markdown
    )
    assert "**7 days before resolution**" in markdown
    assert "**1 days before resolution**" not in markdown
    assert "7-day horizon: split 2024-02-29; 60 training markets, 33 test markets" in markdown
    assert "| 7 | frictionless | 0.02 | 33 | 7 |" in markdown
