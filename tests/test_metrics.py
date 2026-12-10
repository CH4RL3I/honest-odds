from math import erfc
from statistics import NormalDist

import numpy as np
import pytest

from pmcal.metrics import (
    bootstrap_ci,
    brier,
    calibration_table,
    expit,
    fit_recalibration,
    holm,
    log_loss,
    logit,
    murphy_decomposition,
    wilson_interval,
)


def test_wilson_known_values():
    lo, hi = wilson_interval(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    lo, hi = wilson_interval(0, 20)
    assert lo == 0.0 and 0.1 < hi < 0.2  # upper bound ~0.161
    lo, hi = wilson_interval(20, 20)
    assert hi == 1.0


def test_wilson_coverage_simulation():
    rng = np.random.default_rng(1)
    n, p, reps = 50, 0.2, 4000
    k = rng.binomial(n, p, reps)
    lo, hi = wilson_interval(k, np.full(reps, n))
    cover = np.mean((lo <= p) & (p <= hi))
    assert 0.92 < cover < 0.98


def test_wilson_at_unanimous_outcomes_with_custom_confidence():
    z_sq = NormalDist().inv_cdf(0.9) ** 2
    boundary = z_sq / (4 + z_sq)

    lo, hi = wilson_interval([0, 4], [4, 4], alpha=0.2)

    assert lo == pytest.approx([0.0, 1 - boundary])
    assert hi == pytest.approx([boundary, 1.0])


def test_calibration_table_counts_and_bins():
    price = np.array([0.05, 0.05, 0.15, 0.95, 1.0, 0.0])
    y = np.array([0, 1, 0, 1, 1, 0])
    t = calibration_table(price, y)
    assert t["n"].sum() == len(price)
    first = t.iloc[0]  # [0,0.1): 0.05, 0.05, 0.0
    assert first["n"] == 3 and first["freq"] == pytest.approx(1 / 3)
    last = t.iloc[-1]  # [0.9,1.0]: 0.95 and 1.0 (right edge included)
    assert last["n"] == 2
    assert (t["ci_lo"] <= t["freq"]).all() and (t["freq"] <= t["ci_hi"]).all()


def test_calibration_table_respects_custom_edges_and_exact_boundary_prices():
    price = [0.0, 0.24, 0.25, 0.5, 0.75, 1.0]
    outcome = [0, 1, 1, 0, 1, 1]

    table = calibration_table(price, outcome, edges=[0.0, 0.25, 0.75, 1.0])

    assert table["bin_lo"].tolist() == [0.0, 0.25, 0.75]
    assert table["bin_hi"].tolist() == [0.25, 0.75, 1.0]
    assert table["n"].tolist() == [2, 2, 2]
    assert table["freq"].tolist() == [0.5, 0.5, 1.0]


def test_brier_and_logloss():
    assert brier([1, 0], [1, 0]) == 0
    assert brier([0.5, 0.5], [1, 0]) == 0.25
    assert log_loss([0.5, 0.5], [1, 0]) == pytest.approx(np.log(2))
    assert np.isfinite(log_loss([0.0, 1.0], [1, 0]))  # clipped, so finite


def test_murphy_identity_exact_for_discrete_forecasts():
    rng = np.random.default_rng(0)
    price = rng.choice([0.1, 0.3, 0.5, 0.7, 0.9], size=5000)
    y = (rng.random(5000) < price * 0.9 + 0.03).astype(float)
    m = murphy_decomposition(price, y)  # bins = unique forecast values
    assert m.reliability - m.resolution + m.uncertainty == pytest.approx(m.brier, abs=1e-12)
    assert abs(m.identity_gap) < 1e-12


def test_murphy_identity_with_within_bin_term_for_continuous_prices():
    rng = np.random.default_rng(2)
    price = rng.beta(0.6, 0.6, 20000)
    y = (rng.random(20000) < price).astype(float)
    m = murphy_decomposition(price, y, edges=np.linspace(0, 1, 11))
    assert m.identity_gap == pytest.approx(m.within_bin)
    assert abs(m.identity_gap) < 0.005  # small with 10 bins
    assert m.reliability < 0.002  # simulated as perfectly calibrated
    assert m.uncertainty == pytest.approx(y.mean() * (1 - y.mean()))


def test_murphy_components_for_unequal_bins_and_an_internal_boundary():
    result = murphy_decomposition(
        [0.1, 0.3, 0.5, 0.75, 0.9], [0, 1, 1, 0, 1], edges=[0.0, 0.5, 1.0]
    )

    # The bins contain two and three forecasts, with frequencies 1/2 and 2/3.
    assert result.brier == pytest.approx(0.2645)
    assert result.reliability == pytest.approx(0.0375)
    assert result.resolution == pytest.approx(1 / 150)
    assert result.uncertainty == pytest.approx(0.24)
    assert result.within_bin == pytest.approx(-19 / 3000)


def test_logit_expit_roundtrip():
    p = np.array([0.02, 0.5, 0.97])
    assert expit(logit(p)) == pytest.approx(p)


def test_recalibration_recovers_known_slope():
    rng = np.random.default_rng(3)
    price = rng.uniform(0.03, 0.97, 40000)
    true_p = expit(0.2 + 0.7 * logit(price))
    y = (rng.random(len(price)) < true_p).astype(float)
    fit = fit_recalibration(price, y)
    assert fit.slope == pytest.approx(0.7, abs=4 * fit.se_slope)
    assert fit.intercept == pytest.approx(0.2, abs=4 * fit.se_intercept)
    assert fit.p_slope_eq_1 < 1e-6 and fit.p_joint < 1e-6


def test_recalibration_calibrated_data_not_rejected():
    rng = np.random.default_rng(4)
    price = rng.uniform(0.03, 0.97, 20000)
    y = (rng.random(len(price)) < price).astype(float)
    fit = fit_recalibration(price, y, groups=np.arange(len(price)))
    assert abs(fit.slope - 1) < 4 * fit.se_slope
    assert fit.se_slope > 0


def test_recalibration_matches_closed_form_clustered_wald_tests():
    # Each cluster has two low-price and two high-price forecasts. The success
    # totals by cluster are [0, 0, 1, 1] and [0, 1, 2, 2], respectively.
    low, high = [0, 0, 0, 0, 0, 1, 0, 1], [0, 0, 0, 1, 1, 1, 1, 1]
    groups = np.tile(np.repeat(["a", "b", "c", "d"], 2), 2)
    prices = np.repeat([0.01, 0.99], 8)

    fit = fit_recalibration(prices, low + high, groups=groups)

    # With two price levels, fitted probabilities equal the observed frequencies
    # 1/4 and 5/8. This extreme starting price also makes the full first Newton
    # step overshoot. The sandwich covariance below is in per-level log odds.
    logits = np.log([1 / 3, 5 / 3])
    price_logit = np.log(99)
    intercept = logits.mean()
    slope = (logits[1] - logits[0]) / (2 * price_logit)
    # Sum the clustered residual cross-products and divide by the per-level
    # Hessians, 3/2 and 15/8, for the covariance of the two log odds.
    cov = np.array([[4 / 9, 8 / 15], [8 / 15, 176 / 225]])
    se_intercept = np.sqrt(cov.sum()) / 2
    se_slope = np.sqrt(cov.trace() - 2 * cov[0, 1]) / (2 * price_logit)
    delta = logits - [-price_logit, price_logit]
    joint = float(delta @ np.linalg.solve(cov, delta))

    assert fit.n == 16
    assert (fit.intercept, fit.slope) == pytest.approx((intercept, slope))
    assert (fit.se_intercept, fit.se_slope) == pytest.approx((se_intercept, se_slope))
    p_slope = erfc(abs(slope - 1) / (np.sqrt(2) * se_slope))
    assert fit.p_slope_eq_1 == pytest.approx(p_slope, rel=1e-6, abs=0)
    assert fit.p_joint == pytest.approx(np.exp(-joint / 2), rel=1e-6, abs=0)
    np.testing.assert_allclose(fit.predict([0.01, 0.99]), [0.25, 0.625])


def test_holm_monotone_and_bounded():
    adj = holm([0.01, 0.04, 0.03, 0.5])
    assert adj == pytest.approx([0.04, 0.09, 0.09, 0.5])
    assert (adj >= np.array([0.01, 0.04, 0.03, 0.5])).all() and (adj <= 1).all()


def test_holm_caps_large_adjusted_values_in_input_order():
    assert holm([0.8, 0.01, 0.7, 0.99]) == pytest.approx([1.0, 0.04, 1.0, 1.0])


def test_cluster_bootstrap_widens_with_clustering():
    rng = np.random.default_rng(5)
    g = np.repeat(np.arange(50), 20)
    v = rng.normal(size=50)[g]  # perfectly correlated within cluster
    lo_i, hi_i = bootstrap_ci(v, n_boot=500)
    lo_c, hi_c = bootstrap_ci(v, groups=g, n_boot=500)
    assert (hi_c - lo_c) > 1.5 * (hi_i - lo_i)


def test_bootstrap_resamples_whole_unequal_clusters_for_custom_statistic():
    # The cluster sums are 4 and 10. Two draws can only sum to 8, 14 or 20.
    values = [1, 10, 3]
    groups = ["a", "b", "a"]

    assert bootstrap_ci(values, groups=groups, stat=np.sum, n_boot=200, seed=9) == (8, 20)
    assert bootstrap_ci([2, 8], stat=np.max, n_boot=200, seed=9) == (2, 8)
