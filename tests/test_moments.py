"""Tests for moment estimation, projection, and regularization."""

from __future__ import annotations

import numpy as np
import pytest

from pfopt.moments import (
    chol_with_jitter,
    fama_french_covariance,
    lognormal_to_arithmetic,
    shrink_covariance,
)


class TestLognormalToArithmetic:
    def test_zero_variance_is_plain_exponential(self):
        """With no variance the convexity adjustment vanishes: mu = exp(m) - 1."""
        mu_log = np.array([0.10, 0.05, 0.0])
        V_log = np.zeros((3, 3))
        mu_a, V_a = lognormal_to_arithmetic(mu_log, V_log)
        np.testing.assert_allclose(mu_a, np.exp(mu_log) - 1, rtol=1e-12)
        np.testing.assert_allclose(V_a, np.zeros((3, 3)), atol=1e-12)

    def test_arithmetic_mean_exceeds_log_mean(self):
        """The +sigma^2/2 term is exactly the bias that skipping this introduces."""
        mu_log = np.array([0.08, 0.08])
        V_log = np.diag([0.04, 0.16])
        mu_a, _ = lognormal_to_arithmetic(mu_log, V_log)
        assert np.all(mu_a > np.expm1(mu_log))
        # Higher variance -> larger adjustment.
        assert mu_a[1] - np.expm1(mu_log[1]) > mu_a[0] - np.expm1(mu_log[0])

    def test_output_covariance_is_symmetric_psd(self, cov_matrix):
        mu_log = np.full(cov_matrix.shape[0], 0.05)
        _, V_a = lognormal_to_arithmetic(mu_log, cov_matrix)
        np.testing.assert_allclose(V_a, V_a.T, rtol=1e-10)
        assert np.linalg.eigvalsh(V_a).min() > -1e-10

    def test_scales_with_sigma_squared_over_two(self):
        """Closed form for the diagonal case, to catch a wrong factor of 2."""
        mu_log, var = 0.07, 0.09
        mu_a, V_a = lognormal_to_arithmetic(np.array([mu_log]), np.array([[var]]))
        m = np.exp(mu_log + 0.5 * var)
        assert mu_a[0] == pytest.approx(m - 1.0)
        assert V_a[0, 0] == pytest.approx(m * m * np.expm1(var))


class TestFamaFrenchCovariance:
    def test_recovers_known_loadings(self):
        """Fit a clean B with tiny noise; OLS should return it closely."""
        rng = np.random.default_rng(0)
        S, N, K = 2000, 6, 3
        F = rng.normal(0, 0.01, (S, K))
        B_true = rng.uniform(0.5, 1.5, (N, K))
        R = F @ B_true.T + rng.normal(0, 1e-4, (S, N))
        B, V_f, D = fama_french_covariance(R, F)
        np.testing.assert_allclose(B, B_true, atol=0.02)
        assert V_f.shape == (K, K)
        assert np.all(D >= 0)

    def test_shapes_and_psd(self, market_data):
        R = market_data.R_log.values[:250]
        F = market_data.F_log.values[:250]
        N, K = R.shape[1], F.shape[1]
        B, V_f, D = fama_french_covariance(R, F)
        assert B.shape == (N, K)
        assert V_f.shape == (K, K)
        assert D.shape == (N,)
        Sigma = B @ V_f @ B.T + np.diag(D)
        assert np.linalg.eigvalsh(Sigma).min() > -1e-12

    def test_low_rank_plus_diagonal_is_better_conditioned(self, market_data):
        """The structural payoff of a factor model on a short window."""
        R = market_data.R_log.values[:60]      # T < 2N: sample cov is near-singular
        F = market_data.F_log.values[:60]
        B, V_f, D = fama_french_covariance(R, F)
        Sigma_ff = B @ V_f @ B.T + np.diag(D)
        Sigma_sample = np.cov(R, rowvar=False)
        assert np.linalg.cond(Sigma_ff) < np.linalg.cond(Sigma_sample)


class TestCholWithJitter:
    def test_reconstructs_the_matrix(self, cov_matrix):
        L = chol_with_jitter(cov_matrix)
        np.testing.assert_allclose(L @ L.T, cov_matrix, atol=1e-6)

    def test_handles_singular_input(self):
        """A rank-deficient matrix must not raise -- this is why jitter exists."""
        V = np.ones((5, 5))                     # rank 1
        L = chol_with_jitter(V)
        assert np.all(np.isfinite(L))

    def test_jitter_is_scale_invariant(self):
        """Same relative jitter on daily and annualized matrices."""
        V = np.diag([1e-4, 4e-4, 9e-4])
        L_small = chol_with_jitter(V)
        L_big = chol_with_jitter(V * 252)
        np.testing.assert_allclose(L_big, L_small * np.sqrt(252), rtol=1e-6)

    def test_quadratic_form_matches(self, cov_matrix):
        """sum_squares(L.T @ x) == x' V x -- the identity the solvers rely on."""
        rng = np.random.default_rng(1)
        x = rng.normal(size=cov_matrix.shape[0])
        L = chol_with_jitter(cov_matrix)
        assert np.sum((L.T @ x) ** 2) == pytest.approx(x @ cov_matrix @ x, rel=1e-6)


class TestShrinkCovariance:
    def test_lambda_zero_is_identity_operation(self, cov_matrix):
        np.testing.assert_array_equal(shrink_covariance(cov_matrix, 0.0), cov_matrix)

    def test_lambda_one_hits_the_target(self, cov_matrix):
        out = shrink_covariance(cov_matrix, 1.0, target="diag")
        np.testing.assert_allclose(out, np.diag(np.diag(cov_matrix)))
        assert np.count_nonzero(out - np.diag(np.diag(out))) == 0

    def test_diag_target_preserves_variances(self, cov_matrix):
        """The defining property: only correlations are damped."""
        out = shrink_covariance(cov_matrix, 0.4, target="diag")
        np.testing.assert_allclose(np.diag(out), np.diag(cov_matrix), rtol=1e-12)

    def test_off_diagonals_shrink_by_one_minus_lambda(self, cov_matrix):
        lam = 0.3
        out = shrink_covariance(cov_matrix, lam, target="diag")
        mask = ~np.eye(cov_matrix.shape[0], dtype=bool)
        np.testing.assert_allclose(out[mask], (1 - lam) * cov_matrix[mask], rtol=1e-12)

    def test_identity_target_preserves_trace(self, cov_matrix):
        out = shrink_covariance(cov_matrix, 0.6, target="identity")
        assert np.trace(out) == pytest.approx(np.trace(cov_matrix))

    def test_improves_conditioning(self, cov_matrix):
        assert np.linalg.cond(shrink_covariance(cov_matrix, 0.5)) < np.linalg.cond(cov_matrix)

    @pytest.mark.parametrize("bad_lam", [-0.1, 1.5])
    def test_rejects_out_of_range_lambda(self, cov_matrix, bad_lam):
        with pytest.raises(ValueError, match=r"lam must be in \[0, 1\]"):
            shrink_covariance(cov_matrix, bad_lam)

    def test_rejects_unknown_target(self, cov_matrix):
        with pytest.raises(ValueError, match="Unknown target"):
            shrink_covariance(cov_matrix, 0.5, target="banana")
