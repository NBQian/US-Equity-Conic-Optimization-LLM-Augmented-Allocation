"""Tests for the signal-free benchmark portfolios."""

from __future__ import annotations

import numpy as np
import pytest

from pfopt.benchmarks import (
    equal_weight_weights,
    gmvp_weights,
    market_cap_weights,
    risk_parity_weights,
)


class TestEqualWeight:
    def test_uniform_and_normalized(self):
        w = equal_weight_weights(8)
        assert w.sum() == pytest.approx(1.0)
        assert len(set(w)) == 1


class TestMarketCap:
    def test_weights_are_proportional_to_capitalization(self):
        prices = np.array([100.0, 50.0, 20.0])
        shares = np.array([1e9, 4e9, 5e9])          # caps: 100, 200, 100 (bn)
        w = market_cap_weights(prices, shares)
        np.testing.assert_allclose(w, [0.25, 0.50, 0.25])
        assert w.sum() == pytest.approx(1.0)


class TestGMVP:
    def test_achieves_lower_variance_than_equal_weight(self, cov_matrix):
        """Definitional: nothing beats the GMVP on variance in its feasible set."""
        w = gmvp_weights(cov_matrix, max_weight=1.0)
        eq = equal_weight_weights(cov_matrix.shape[0])
        assert w @ cov_matrix @ w <= eq @ cov_matrix @ eq + 1e-12

    def test_respects_box_constraints(self, cov_matrix):
        w = gmvp_weights(cov_matrix, min_weight=0.0, max_weight=0.10)
        assert w.sum() == pytest.approx(1.0, abs=1e-6)
        assert w.max() <= 0.10 + 1e-6
        assert w.min() >= -1e-6

    def test_concentrates_in_the_low_variance_asset(self):
        V = np.diag([0.01, 0.04, 0.25])              # uncorrelated, rising variance
        w = gmvp_weights(V, max_weight=1.0)
        assert w[0] > w[1] > w[2]

    def test_uses_no_return_signal(self, cov_matrix):
        """Two calls with the same Sigma must agree -- there is no mu argument."""
        np.testing.assert_allclose(gmvp_weights(cov_matrix), gmvp_weights(cov_matrix), atol=1e-9)


class TestRiskParity:
    def test_equalizes_risk_contributions(self, cov_matrix):
        """The defining property: w_i * (Sigma w)_i is constant across assets."""
        w = risk_parity_weights(cov_matrix)
        rc = w * (cov_matrix @ w)
        assert rc.std() / rc.mean() < 1e-4

    def test_is_long_only_and_normalized(self, cov_matrix):
        w = risk_parity_weights(cov_matrix)
        assert w.sum() == pytest.approx(1.0)
        assert np.all(w > 0)

    def test_diagonal_case_has_closed_form(self):
        """For uncorrelated assets, risk parity is inverse-volatility weighting."""
        vols = np.array([0.10, 0.20, 0.40])
        w = risk_parity_weights(np.diag(vols ** 2))
        expected = (1 / vols) / (1 / vols).sum()
        np.testing.assert_allclose(w, expected, rtol=1e-6)

    def test_sits_between_equal_weight_and_gmvp_on_variance(self, cov_matrix):
        n = cov_matrix.shape[0]
        v_rp = risk_parity_weights(cov_matrix) @ cov_matrix @ risk_parity_weights(cov_matrix)
        eq = equal_weight_weights(n)
        gm = gmvp_weights(cov_matrix, max_weight=1.0)
        assert gm @ cov_matrix @ gm <= v_rp <= eq @ cov_matrix @ eq + 1e-9

    def test_converges_from_a_poor_starting_point(self):
        """Newton + backtracking must handle a wide variance spread."""
        rng = np.random.default_rng(3)
        n = 20
        vols = rng.uniform(0.05, 0.80, n)
        C = np.eye(n) * 0.6 + 0.4
        V = np.outer(vols, vols) * C
        w = risk_parity_weights(V)
        rc = w * (V @ w)
        assert rc.std() / rc.mean() < 1e-3
