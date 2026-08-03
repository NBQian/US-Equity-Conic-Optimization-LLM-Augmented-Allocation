"""Tests for the Black-Litterman posterior.

The most valuable test here is :meth:`TestPosteriorMean.test_matches_canonical_form`:
it verifies the Woodbury rearrangement against the textbook formula it replaces.
That equivalence is the entire justification for the optimization, so it gets
checked directly rather than assumed.
"""

from __future__ import annotations

import numpy as np
import pytest

from pfopt.black_litterman import (
    construct_view_matrices,
    equilibrium_prior,
    posterior_cov_of_mean,
    posterior_mean,
)


@pytest.fixture
def bl_setup(universe, cov_matrix):
    rng = np.random.default_rng(7)
    w_mkt = rng.dirichlet(np.ones(universe.n_assets))
    return universe.sector_map, universe.tickers, cov_matrix, w_mkt


class TestConstructViewMatrices:
    def test_pick_rows_are_dollar_neutral(self, bl_setup):
        sector_map, tickers, V, _ = bl_setup
        views = [{"long": "Tech", "short": "Energy", "Q": 0.1, "conf": 0.8}]
        P, Q, Omega = construct_view_matrices(views, sector_map, tickers, V, 0.05)
        assert P.shape == (1, len(tickers))
        assert P[0].sum() == pytest.approx(0.0, abs=1e-12)
        assert Q[0] == 0.1

    def test_legs_are_equally_weighted_within_a_sector(self, bl_setup):
        sector_map, tickers, V, _ = bl_setup
        views = [{"long": "Tech", "short": "Energy", "Q": 0.1, "conf": 0.8}]
        P, _, _ = construct_view_matrices(views, sector_map, tickers, V, 0.05)
        tech = [tickers.index(t) for t in sector_map["Tech"]]
        energy = [tickers.index(t) for t in sector_map["Energy"]]
        np.testing.assert_allclose(P[0, tech], 1.0 / len(tech))
        np.testing.assert_allclose(P[0, energy], -1.0 / len(energy))
        # Everything else is untouched.
        assert np.count_nonzero(P[0]) == len(tech) + len(energy)

    def test_ticker_level_view_is_a_singleton_leg(self, bl_setup):
        sector_map, tickers, V, _ = bl_setup
        views = [{"long": "NVDA", "short": "XOM", "Q": 0.2, "conf": 0.9}]
        P, _, _ = construct_view_matrices(views, sector_map, tickers, V, 0.05)
        assert P[0, tickers.index("NVDA")] == pytest.approx(1.0)
        assert P[0, tickers.index("XOM")] == pytest.approx(-1.0)

    def test_higher_confidence_gives_lower_view_variance(self, bl_setup):
        """Idzorek's rule: Omega ~ (1 - c) / c, monotonically decreasing in c."""
        sector_map, tickers, V, _ = bl_setup
        omegas = []
        for conf in (0.55, 0.75, 0.95):
            _, _, Om = construct_view_matrices(
                [{"long": "Tech", "short": "Energy", "Q": 0.1, "conf": conf}],
                sector_map, tickers, V, 0.05)
            omegas.append(Om[0, 0])
        assert omegas[0] > omegas[1] > omegas[2]

    def test_omega_is_diagonal_and_positive(self, bl_setup):
        sector_map, tickers, V, _ = bl_setup
        views = [
            {"long": "Tech", "short": "Energy", "Q": 0.1, "conf": 0.8},
            {"long": "Finance", "short": "Defense", "Q": -0.05, "conf": 0.6},
        ]
        _, _, Om = construct_view_matrices(views, sector_map, tickers, V, 0.05)
        assert Om.shape == (2, 2)
        assert np.count_nonzero(Om - np.diag(np.diag(Om))) == 0
        assert np.all(np.diag(Om) > 0)

    def test_unknown_sector_leg_is_skipped_not_fatal(self, bl_setup):
        sector_map, tickers, V, _ = bl_setup
        views = [{"long": "Tech", "short": "Cryptocurrency", "Q": 0.1, "conf": 0.8}]
        P, _, _ = construct_view_matrices(views, sector_map, tickers, V, 0.05)
        assert P[0].sum() == pytest.approx(1.0)     # long leg only


class TestPosteriorMean:
    def test_no_views_returns_the_prior_exactly(self, bl_setup):
        """Graceful degradation -- the property that makes silent months safe."""
        sector_map, tickers, V, w_mkt = bl_setup
        mu = posterior_mean(V, w_mkt, [], sector_map, tickers, delta=1.5)
        np.testing.assert_allclose(mu, equilibrium_prior(V, w_mkt, 1.5), rtol=1e-14)

    def test_matches_canonical_form(self, bl_setup):
        """Woodbury form vs the textbook two-N x N-inverse formula.

        mu = [(tS)^-1 + P' O^-1 P]^-1 [(tS)^-1 Pi + P' O^-1 Q]
        """
        sector_map, tickers, V, w_mkt = bl_setup
        tau, delta = 0.05, 1.5
        views = [
            {"long": "Tech", "short": "Energy", "Q": 0.12, "conf": 0.85},
            {"long": "Finance", "short": "Entertainment", "Q": 0.04, "conf": 0.6},
        ]
        P, Q, Omega = construct_view_matrices(views, sector_map, tickers, V, tau)
        Pi = equilibrium_prior(V, w_mkt, delta)

        tau_V_inv = np.linalg.inv(tau * V)
        Om_inv = np.linalg.inv(Omega)
        canonical = np.linalg.solve(
            tau_V_inv + P.T @ Om_inv @ P,
            tau_V_inv @ Pi + P.T @ Om_inv @ Q,
        )
        woodbury = posterior_mean(V, w_mkt, views, sector_map, tickers,
                                  delta=delta, tau=tau)
        np.testing.assert_allclose(woodbury, canonical, rtol=1e-8)

    def test_invariant_to_tau_under_idzorek_omega(self, bl_setup):
        """tau cancels between the gain and the regularizer -- so it is not a
        tuning knob, which is why the report omits a tau sweep."""
        sector_map, tickers, V, w_mkt = bl_setup
        views = [{"long": "Tech", "short": "Energy", "Q": 0.12, "conf": 0.85}]
        mus = [posterior_mean(V, w_mkt, views, sector_map, tickers, tau=t)
               for t in (0.01, 0.05, 0.25)]
        np.testing.assert_allclose(mus[0], mus[1], rtol=1e-9)
        np.testing.assert_allclose(mus[1], mus[2], rtol=1e-9)

    def test_view_tilts_the_posterior_in_its_own_direction(self, bl_setup):
        sector_map, tickers, V, w_mkt = bl_setup
        views = [{"long": "Tech", "short": "Energy", "Q": 0.25, "conf": 0.95}]
        Pi = equilibrium_prior(V, w_mkt, 1.5)
        mu = posterior_mean(V, w_mkt, views, sector_map, tickers)
        tech = [tickers.index(t) for t in sector_map["Tech"]]
        energy = [tickers.index(t) for t in sector_map["Energy"]]
        assert (mu[tech] - Pi[tech]).mean() > 0
        assert (mu[energy] - Pi[energy]).mean() < 0

    def test_confidence_scales_the_tilt(self, bl_setup):
        sector_map, tickers, V, w_mkt = bl_setup
        Pi = equilibrium_prior(V, w_mkt, 1.5)
        tilts = []
        for conf in (0.55, 0.95):
            mu = posterior_mean(
                V, w_mkt, [{"long": "Tech", "short": "Energy", "Q": 0.2, "conf": conf}],
                sector_map, tickers)
            tilts.append(np.linalg.norm(mu - Pi))
        assert tilts[1] > tilts[0]


class TestPosteriorCovOfMean:
    def test_shrinks_the_prior_uncertainty(self, bl_setup):
        """Observing views can only reduce posterior uncertainty."""
        sector_map, tickers, V, _ = bl_setup
        tau = 0.05
        views = [{"long": "Tech", "short": "Energy", "Q": 0.1, "conf": 0.9}]
        P, _, Om = construct_view_matrices(views, sector_map, tickers, V, tau)
        Sigma_post = posterior_cov_of_mean(V, P, Om, tau)
        assert np.trace(Sigma_post) < np.trace(tau * V)

    def test_is_symmetric_psd(self, bl_setup):
        sector_map, tickers, V, _ = bl_setup
        views = [{"long": "Tech", "short": "Energy", "Q": 0.1, "conf": 0.9}]
        P, _, Om = construct_view_matrices(views, sector_map, tickers, V, 0.05)
        S = posterior_cov_of_mean(V, P, Om, 0.05)
        np.testing.assert_allclose(S, S.T, atol=1e-12)
        assert np.linalg.eigvalsh(S).min() > -1e-10

    def test_matches_the_information_form(self, bl_setup):
        """[(tS)^-1 + P' O^-1 P]^-1 -- the identity the Woodbury form replaces."""
        sector_map, tickers, V, _ = bl_setup
        tau = 0.05
        views = [{"long": "Tech", "short": "Energy", "Q": 0.1, "conf": 0.9}]
        P, _, Om = construct_view_matrices(views, sector_map, tickers, V, tau)
        direct = np.linalg.inv(np.linalg.inv(tau * V) + P.T @ np.linalg.inv(Om) @ P)
        np.testing.assert_allclose(posterior_cov_of_mean(V, P, Om, tau), direct, rtol=1e-7)
