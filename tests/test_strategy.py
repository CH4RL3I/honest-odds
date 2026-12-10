from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from pmcal.metrics import expit, logit
from pmcal.strategy import Costs, expected_and_realised_pnl, run_strategy, time_split


def _frame(n=600, seed=0, slope=0.6):
    rng = np.random.default_rng(seed)
    price = rng.uniform(0.05, 0.95, n)
    y = (rng.random(n) < expit(slope * logit(price))).astype(int)
    t_res = np.sort(rng.integers(1_700_000_000, 1_760_000_000, n))
    lead = rng.integers(3600, 20 * 86400, n)
    return pd.DataFrame(
        {
            "market_id": [str(i) for i in range(n)],
            "price": price,
            "outcome": y,
            "t_res": t_res,
            "price_ts": t_res - lead,
            "horizon_days": 7,
        }
    )


def test_time_split_no_training_data_after_split():
    df = _frame()
    train, test, split = time_split(df, 0.6)
    assert (train["t_res"] < split).all()  # outcomes all public before the split
    assert (test["t_res"] >= split).all()
    assert (test["price_ts"] >= split).all()  # bets placed after the split as well
    assert set(train["market_id"]).isdisjoint(test["market_id"])
    assert len(train) > 0 and len(test) > 0


def test_time_split_drops_straddling_markets():
    df = _frame()
    train, test, split = time_split(df, 0.6)
    straddle = df[(df["t_res"] >= split) & (df["price_ts"] < split)]
    assert len(straddle) > 0
    assert set(straddle["market_id"]).isdisjoint(test["market_id"])


def test_time_split_weights_markets_once_and_includes_exact_test_boundary():
    df = pd.DataFrame(
        {
            "market_id": ["a", "a", "a", "a", "b", "b", "c"],
            "t_res": [10, 10, 10, 10, 20, 20, 30],
            "price_ts": [1, 2, 3, 4, 19, 20, 25],
        }
    )

    train, test, split = time_split(df, train_frac=0.5)

    assert split == 20
    assert train.index.tolist() == [0, 1, 2, 3]
    assert test.index.tolist() == [5, 6]


def test_fit_uses_training_rows_only():
    """Changing test outcomes must not change the fitted mapping; changing train must."""
    df = _frame()
    train, test, _ = time_split(df)
    base = run_strategy(train, test, 0.02, Costs())
    flipped = test.assign(outcome=1 - test["outcome"])
    assert run_strategy(train, flipped, 0.02, Costs())["fit_slope"] == base["fit_slope"]
    train2 = train.assign(outcome=1 - train["outcome"])
    assert run_strategy(train2, test, 0.02, Costs())["fit_slope"] != base["fit_slope"]


def test_pnl_arithmetic():
    c = Costs(half_spread=0.01, fee_on_profit=0.02)
    ev_y, ev_n, pnl_y, pnl_n = expected_and_realised_pnl([0.40], [1], np.array([0.5]), c)
    ask = 0.41
    assert pnl_y[0] == pytest.approx((1 - ask) * 0.98)
    assert pnl_n[0] == pytest.approx(-(0.60 + 0.01))
    assert ev_y[0] == pytest.approx(0.5 * (1 - ask) * 0.98 - 0.5 * ask)


def test_pnl_clips_endpoint_prices_and_charges_fees_on_both_sides():
    costs = Costs(half_spread=0.0, fee_on_profit=0.2)

    ev_yes, ev_no, pnl_yes, pnl_no = expected_and_realised_pnl(
        [0.0, 1.0], [0, 1], np.array([0.25, 0.75]), costs
    )

    np.testing.assert_allclose(ev_yes, [0.19905, -0.24915])
    np.testing.assert_allclose(ev_no, [-0.24915, 0.19905])
    np.testing.assert_allclose(pnl_yes, [-0.001, 0.0008])
    np.testing.assert_allclose(pnl_no, [0.0008, -0.001])


def test_strategy_excludes_bets_at_threshold_and_uses_both_sides_entry_costs(monkeypatch):
    train = pd.DataFrame({"price": [0.4, 0.6], "outcome": [0, 1], "market_id": ["a", "a"]})
    test = pd.DataFrame(
        {"price": [0.25, 0.75, 0.25], "outcome": [1, 1, 0], "market_id": ["b", "c", "d"]}
    )

    def fit_known(price, outcome, groups):
        assert price.equals(train["price"])
        assert outcome.equals(train["outcome"])
        assert groups.equals(train["market_id"])
        return SimpleNamespace(
            intercept=0.0, slope=1.0, predict=lambda _: np.array([0.75, 0.25, 0.5])
        )

    monkeypatch.setattr("pmcal.strategy.fit_recalibration", fit_known)

    result = run_strategy(train, test, threshold=0.125, costs=Costs(0.125, 0.0))

    # Both selected contracts cost 0.375. The third's edge is exactly the threshold.
    assert result["bet_rows"]["market_id"].tolist() == ["b", "c"]
    assert result["n_bets"] == 2
    assert result["pnl"].tolist() == pytest.approx([0.625, -0.375])
    assert result["total_pnl"] == pytest.approx(0.25)
    assert result["roi"] == pytest.approx(1 / 3)
    assert result["hit_rate"] == pytest.approx(0.5)


def test_strategy_uses_clipped_stakes_and_bootstraps_only_selected_bets(monkeypatch):
    test = pd.DataFrame(
        {
            "price": [0.0, 1.0, 1.0, 0.0, 0.5],
            "market_id": ["a", "a", "b", "c", "skipped"],
            "outcome": [1, 1, 1, 0, 0],
        }
    )
    fit = SimpleNamespace(
        intercept=0.1, slope=0.7, predict=lambda _: np.array([0.75, 0.25, 1.0, 0.0, 0.5])
    )
    monkeypatch.setattr("pmcal.strategy.fit_recalibration", lambda *a, **kw: fit)

    def ci(pnl, groups, seed):
        np.testing.assert_allclose(pnl, [0.999, -0.001, 0.001, 0.001])
        np.testing.assert_array_equal(groups, ["a", "a", "b", "c"])
        assert seed == 17
        return -0.001, 0.6

    monkeypatch.setattr("pmcal.strategy.bootstrap_ci", ci)

    result = run_strategy(test.iloc[:0], test, threshold=0.0, costs=Costs(0.0, 0.0), seed=17)

    assert result["bet_rows"].equals(test.iloc[:4])
    assert result["n_bets"] == 4
    assert result["total_pnl"] == pytest.approx(1.0)
    assert result["mean_pnl"] == pytest.approx(0.25)
    assert result["roi"] == pytest.approx(0.5)
    assert (result["ci_lo"], result["ci_hi"]) == (-0.001, 0.6)
    assert result["fit_intercept"] == 0.1


def test_strategy_reports_empty_bets_without_bootstrapping(monkeypatch):
    test = pd.DataFrame({"market_id": ["a", "b"], "price": [0.25, 0.75], "outcome": [1, 0]})
    fit = SimpleNamespace(intercept=0.0, slope=1.0, predict=lambda prices: prices)
    monkeypatch.setattr("pmcal.strategy.fit_recalibration", lambda *a, **kw: fit)
    ci = Mock(side_effect=AssertionError("no bets to resample"))
    monkeypatch.setattr("pmcal.strategy.bootstrap_ci", ci)

    result = run_strategy(test.iloc[:0], test, threshold=0.03, costs=Costs(0.0, 0.0))

    assert result["threshold"] == 0.03
    assert result["n_bets"] == 0 and result["n_test"] == 2
    assert result["total_pnl"] == 0.0
    assert result["bet_rows"].equals(test.iloc[:0])
    assert result["pnl"].size == 0
    assert all(np.isnan(result[key]) for key in ("mean_pnl", "ci_lo", "ci_hi", "roi", "hit_rate"))
    ci.assert_not_called()


def test_no_edge_no_bets_when_model_matches_price():
    rng = np.random.default_rng(1234)  # distinct from the seed that generated prices
    df = _frame(n=8000, slope=1.0, seed=9)
    df["outcome"] = (rng.random(len(df)) < df["price"].to_numpy()).astype(int)
    train, test, _ = time_split(df)
    r = run_strategy(train, test, 0.05, Costs())
    assert r["n_bets"] <= 0.05 * r["n_test"]


def test_miscalibrated_market_frictionless_positive():
    df = _frame(n=6000, seed=1, slope=0.5)
    train, test, _ = time_split(df)
    r = run_strategy(train, test, 0.02, Costs(0.0, 0.0))
    assert r["n_bets"] > 0 and r["mean_pnl"] > 0
