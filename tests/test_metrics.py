"""Tests for performance metrics and significance tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pfopt.inference import bootstrap_sharpe_diff, sharpe_diff_test
from pfopt.metrics import annualized_sharpe, compute_metrics, metrics_table


@pytest.fixture
def returns_pair():
    """Two correlated series where the first has a genuinely higher mean."""
    rng = np.random.default_rng(5)
    n = 1500
    idx = pd.bdate_range("2020-01-01", periods=n)
    common = rng.normal(0, 0.008, n)
    r1 = pd.Series(common + rng.normal(0.0007, 0.004, n), index=idx)
    r2 = pd.Series(common + rng.normal(0.0001, 0.004, n), index=idx)
    return r1, r2


class TestComputeMetrics:
    def test_constant_positive_returns_have_no_drawdown(self):
        r = pd.Series([0.001] * 300, index=pd.bdate_range("2021-01-01", periods=300))
        m = compute_metrics(r, name="steady")
        assert m.max_drawdown == pytest.approx(0.0)
        assert m.hit_rate == pytest.approx(1.0)
        assert m.ann_vol == pytest.approx(0.0, abs=1e-12)
        assert np.isnan(m.calmar)                 # undefined without a drawdown

    def test_max_drawdown_matches_a_hand_computed_path(self):
        # 1.00 -> 1.20 -> 0.60 -> 0.90 : trough is -50% from the 1.20 peak.
        r = pd.Series([0.20, -0.50, 0.50],
                      index=pd.bdate_range("2021-01-01", periods=3))
        assert compute_metrics(r, name="x").max_drawdown == pytest.approx(-0.50)

    def test_risk_free_rate_lowers_sharpe(self, returns_pair):
        r1, _ = returns_pair
        assert compute_metrics(r1, rf=0.05).sharpe < compute_metrics(r1, rf=0.0).sharpe

    def test_ann_return_is_the_realized_cagr(self, returns_pair):
        """The headline return must be what an investor actually compounded."""
        r1, _ = returns_pair
        m = compute_metrics(r1, name="x")
        wealth = (1 + r1).cumprod().iloc[-1]
        assert m.ann_return == pytest.approx(wealth ** (252 / len(r1)) - 1)

    def test_arithmetic_return_exceeds_cagr_by_half_variance(self, returns_pair):
        """The convention the first version of this project reported, kept for
        continuity: it overstates the compounded return by about sigma^2 / 2."""
        r1, _ = returns_pair
        m = compute_metrics(r1, name="x")
        assert m.ann_arith_return > m.ann_return
        assert m.ann_arith_return - m.ann_return == pytest.approx(
            m.ann_vol ** 2 / 2, abs=0.02)

    def test_calmar_uses_the_compounded_return(self, returns_pair):
        r1, _ = returns_pair
        m = compute_metrics(r1, name="x")
        assert m.calmar == pytest.approx(m.ann_return / abs(m.max_drawdown))

    def test_daily_rf_series_is_applied_pointwise(self, returns_pair):
        """A rising-rate path must bite harder than its own average would."""
        r1, _ = returns_pair
        flat = pd.Series(0.02 / 252, index=r1.index)
        m_flat = compute_metrics(r1, rf=flat)
        m_scalar = compute_metrics(r1, rf=0.02)
        assert m_flat.sharpe == pytest.approx(m_scalar.sharpe, abs=1e-9)
        assert m_flat.sharpe < compute_metrics(r1, rf=0.0).sharpe

    def test_rf_series_is_aligned_not_positional(self, returns_pair):
        """Reindexing on the return index guards against a silent off-by-one."""
        r1, _ = returns_pair
        rf = pd.Series(0.03 / 252, index=r1.index)
        shuffled = rf.sample(frac=1.0, random_state=0)
        assert compute_metrics(r1, rf=rf).sharpe == pytest.approx(
            compute_metrics(r1, rf=shuffled).sharpe)

    def test_turnover_is_one_way(self):
        """A full switch between two disjoint holdings is 100%, not 200%."""
        w = pd.DataFrame([[1.0, 0.0], [0.0, 1.0]], columns=["A", "B"])
        r = pd.Series([0.001, 0.002], index=pd.bdate_range("2021-01-01", periods=2))
        assert compute_metrics(r, weights_history=w).avg_turnover == pytest.approx(1.0)

    def test_turnover_is_nan_without_weights(self, returns_pair):
        r1, _ = returns_pair
        assert np.isnan(compute_metrics(r1).avg_turnover)

    def test_annualized_sharpe_agrees_with_compute_metrics(self, returns_pair):
        r1, _ = returns_pair
        assert annualized_sharpe(r1) == pytest.approx(compute_metrics(r1).sharpe)


class TestMetricsTable:
    def test_renders_one_row_per_strategy(self, returns_pair):
        r1, r2 = returns_pair
        df = metrics_table([compute_metrics(r1, name="A"), compute_metrics(r2, name="B")])
        assert list(df.index) == ["A", "B"]
        assert "Sharpe" in df.columns
        assert df.loc["A", "Sharpe"] > df.loc["B", "Sharpe"]


class TestSharpeDiffTest:
    def test_detects_a_real_difference(self, returns_pair):
        r1, r2 = returns_pair
        out = sharpe_diff_test(r1, r2)
        assert out["diff"] > 0
        assert out["p_value"] < 0.05
        assert out["correlation"] > 0.5

    def test_identical_series_give_zero_difference(self, returns_pair):
        r1, _ = returns_pair
        out = sharpe_diff_test(r1, r1)
        assert out["diff"] == pytest.approx(0.0, abs=1e-12)
        assert out["correlation"] == pytest.approx(1.0)

    def test_uses_only_overlapping_observations(self, returns_pair):
        r1, r2 = returns_pair
        out = sharpe_diff_test(r1, r2.iloc[:1000])
        assert out["n_obs"] == 1000

    def test_correlation_shrinks_the_standard_error(self):
        """Ignoring correlation would badly overstate the SE for similar portfolios."""
        rng = np.random.default_rng(9)
        n = 1200
        idx = pd.bdate_range("2020-01-01", periods=n)
        base = rng.normal(0.0005, 0.01, n)
        corr = sharpe_diff_test(pd.Series(base, index=idx),
                                pd.Series(base + rng.normal(0, 0.001, n), index=idx))
        indep = sharpe_diff_test(pd.Series(base, index=idx),
                                 pd.Series(rng.normal(0.0005, 0.01, n), index=idx))
        assert corr["std_err"] < indep["std_err"]


class TestBootstrapSharpeDiff:
    def test_is_reproducible_under_a_fixed_seed(self, returns_pair):
        r1, r2 = returns_pair
        a = bootstrap_sharpe_diff(r1, r2, n_boot=200, seed=123)
        b = bootstrap_sharpe_diff(r1, r2, n_boot=200, seed=123)
        assert a == b

    def test_confidence_interval_brackets_the_observed_difference(self, returns_pair):
        r1, r2 = returns_pair
        out = bootstrap_sharpe_diff(r1, r2, n_boot=400, seed=0)
        assert out["ci_lower"] < out["obs_diff"] < out["ci_upper"]

    def test_agrees_with_the_parametric_test_in_direction(self, returns_pair):
        r1, r2 = returns_pair
        boot = bootstrap_sharpe_diff(r1, r2, n_boot=500, seed=0)
        jk = sharpe_diff_test(r1, r2)
        assert np.sign(boot["obs_diff"]) == np.sign(jk["diff"])
        assert boot["p_value"] < 0.10 and jk["p_value"] < 0.10

    def test_identical_series_are_not_significant(self, returns_pair):
        r1, _ = returns_pair
        out = bootstrap_sharpe_diff(r1, r1, n_boot=200, seed=0)
        assert out["obs_diff"] == pytest.approx(0.0, abs=1e-12)
        assert out["p_value"] > 0.5
