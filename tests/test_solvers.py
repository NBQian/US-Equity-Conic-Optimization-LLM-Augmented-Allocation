"""Tests for the parametric CVXPY solvers.

Optimizers are tested against properties that must hold at any optimum
(feasibility, monotone response to a parameter, agreement with a closed form on
a case that has one) rather than against hard-coded weight vectors, which would
break on any solver-version change without indicating a real regression.
"""

from __future__ import annotations

import numpy as np
import pytest

from pfopt.benchmarks import gmvp_weights
from pfopt.solvers import (
    build_portfolio_solver,
    build_robust_solver,
    build_solver_with_tc,
    build_target_return_solver,
    solve_min_cvar,
)

MAX_W = 0.30


@pytest.fixture(scope="module")
def problem(request):
    """A well-posed (mu, Sigma, scenarios) triple."""
    rng = np.random.default_rng(11)
    N, S = 12, 252
    A = rng.normal(size=(N, N))
    V = (A @ A.T) / N * 0.04 + np.eye(N) * 0.02
    mu = rng.uniform(0.02, 0.25, N)
    scen = rng.multivariate_normal(mu / 252, V / 252, size=S)
    return mu, V, scen


def assert_feasible(w, n, max_w=MAX_W, min_w=0.0):
    """Budget and box constraints, with solver tolerance."""
    assert w is not None
    assert w.shape == (n,)
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert w.min() >= min_w - 1e-6
    assert w.max() <= max_w + 1e-6


class TestVarianceUtilitySolver:
    def test_returns_a_feasible_portfolio(self, problem):
        mu, V, _ = problem
        solve = build_portfolio_solver(len(mu), max_weight=MAX_W)
        w, save, borrow = solve(mu, V)
        assert_feasible(w, len(mu))
        assert (save, borrow) == (0.0, 0.0)      # cash disabled by default

    def test_risk_aversion_reduces_realized_variance(self, problem):
        """The defining comparative static of the utility objective."""
        mu, V, _ = problem
        variances = []
        for delta in (0.5, 5.0, 50.0):
            w, _, _ = build_portfolio_solver(
                len(mu), risk_aversion=delta, max_weight=MAX_W)(mu, V)
            variances.append(w @ V @ w)
        assert variances[0] > variances[1] > variances[2]

    def test_converges_to_gmvp_as_risk_aversion_diverges(self, problem):
        """At extreme delta the return term is negligible: pure min-variance."""
        mu, V, _ = problem
        w, _, _ = build_portfolio_solver(
            len(mu), risk_aversion=1e6, max_weight=MAX_W)(mu, V)
        np.testing.assert_allclose(w, gmvp_weights(V, max_weight=MAX_W), atol=1e-3)

    def test_position_cap_binds(self, problem):
        mu, V, _ = problem
        for cap in (0.15, 0.50):
            w, _, _ = build_portfolio_solver(len(mu), max_weight=cap)(mu, V)
            assert w.max() <= cap + 1e-6

    def test_parametric_reuse_matches_a_fresh_build(self, problem):
        """Reusing a compiled problem must not leak state between solves."""
        mu, V, _ = problem
        solve = build_portfolio_solver(len(mu), max_weight=MAX_W)
        w1, _, _ = solve(mu, V)
        solve(mu * 3.0, V)                        # perturb, then restore
        w2, _, _ = solve(mu, V)
        np.testing.assert_allclose(w1, w2, atol=1e-7)
        w_fresh, _, _ = build_portfolio_solver(len(mu), max_weight=MAX_W)(mu, V)
        np.testing.assert_allclose(w1, w_fresh, atol=1e-6)

    def test_allow_cash_relaxes_the_budget(self, problem):
        mu, V, _ = problem
        solve = build_portfolio_solver(len(mu), max_weight=MAX_W, allow_cash=True)
        w, save, borrow = solve(mu, V, rf_save=0.04, rf_borrow=0.06)
        assert w.sum() + save - borrow == pytest.approx(1.0, abs=1e-6)

    def test_rejects_unknown_configuration(self):
        with pytest.raises(ValueError, match="Unknown risk_measure"):
            build_portfolio_solver(5, risk_measure="entropy")
        with pytest.raises(ValueError, match="Unknown objective_type"):
            build_portfolio_solver(5, objective_type="maximize_vibes")


class TestObjectiveVariants:
    def test_target_return_constraint_is_met(self, problem):
        mu, V, _ = problem
        target = float(np.median(mu))
        w, _, _ = build_portfolio_solver(
            len(mu), objective_type="target_return",
            target_return=target, max_weight=MAX_W)(mu, V)
        assert_feasible(w, len(mu))
        assert mu @ w >= target - 1e-6

    def test_volatility_cap_is_respected(self, problem):
        mu, V, _ = problem
        cap = 0.20
        w, _, _ = build_portfolio_solver(
            len(mu), objective_type="volatility_cap",
            volatility_cap=cap, max_weight=MAX_W)(mu, V)
        assert np.sqrt(w @ V @ w) <= cap + 1e-5

    def test_tighter_vol_cap_lowers_expected_return(self, problem):
        mu, V, _ = problem
        rets = []
        for cap in (0.12, 0.25):
            w, _, _ = build_portfolio_solver(
                len(mu), objective_type="volatility_cap",
                volatility_cap=cap, max_weight=MAX_W)(mu, V)
            rets.append(mu @ w)
        assert rets[0] < rets[1]


class TestTargetReturnSolver:
    def test_variance_and_cvar_both_meet_the_floor(self, problem):
        mu, V, scen = problem
        target = float(np.median(mu))
        w_v = build_target_return_solver(len(mu), "variance", max_weight=MAX_W)(mu, V, target)
        w_c = build_target_return_solver(
            len(mu), "cvar", S_scenarios=len(scen), max_weight=MAX_W
        )(mu, V, target, scenarios=scen)
        for w in (w_v, w_c):
            assert_feasible(w, len(mu))
            assert mu @ w >= target - 1e-6

    def test_each_solver_wins_on_its_own_risk_measure(self, problem):
        """The dual structure: neither dominates, each is optimal for its metric."""
        mu, V, scen = problem
        target = float(np.median(mu))
        w_v = build_target_return_solver(len(mu), "variance", max_weight=MAX_W)(mu, V, target)
        w_c = build_target_return_solver(
            len(mu), "cvar", S_scenarios=len(scen), max_weight=MAX_W
        )(mu, V, target, scenarios=scen)

        assert w_v @ V @ w_v <= w_c @ V @ w_c + 1e-9

        def cvar(w, alpha=0.95):
            sims = scen @ w
            k = max(1, int((1 - alpha) * len(sims)))
            return -np.mean(np.sort(sims)[:k])

        assert cvar(w_c) <= cvar(w_v) + 1e-9

    def test_infeasible_target_returns_none(self, problem):
        """Callers count infeasible windows, so this must not raise."""
        mu, V, _ = problem
        w = build_target_return_solver(len(mu), "variance", max_weight=MAX_W)(
            mu, V, float(mu.max()) * 10)
        assert w is None

    def test_rejects_unknown_risk_measure(self):
        with pytest.raises(ValueError, match="Unknown risk_measure"):
            build_target_return_solver(5, "semivariance")


class TestTransactionCostSolver:
    def test_cost_penalty_reduces_turnover(self, problem):
        mu, V, _ = problem
        x_prev = np.ones(len(mu)) / len(mu)
        turnovers = []
        for rate in (0.0, 0.05):
            w, _ = build_solver_with_tc(len(mu), tc_rate=rate, max_weight=MAX_W)(mu, V, x_prev)
            turnovers.append(np.abs(w - x_prev).sum())
        assert turnovers[1] < turnovers[0]

    def test_reported_cost_matches_the_trade(self, problem):
        mu, V, _ = problem
        x_prev = np.ones(len(mu)) / len(mu)
        rate = 0.001
        w, tc = build_solver_with_tc(len(mu), tc_rate=rate, max_weight=MAX_W)(mu, V, x_prev)
        assert tc == pytest.approx(rate * np.abs(w - x_prev).sum())

    def test_turnover_cap_binds(self, problem):
        mu, V, _ = problem
        x_prev = np.ones(len(mu)) / len(mu)
        cap = 0.20
        w, _ = build_solver_with_tc(
            len(mu), tc_rate=0.0, turnover_cap=cap, max_weight=MAX_W)(mu, V, x_prev)
        assert np.abs(w - x_prev).sum() <= cap + 1e-6

    def test_prohibitive_costs_pin_the_portfolio(self, problem):
        mu, V, _ = problem
        x_prev = np.ones(len(mu)) / len(mu)
        w, _ = build_solver_with_tc(len(mu), tc_rate=1e4, max_weight=MAX_W)(mu, V, x_prev)
        np.testing.assert_allclose(w, x_prev, atol=1e-4)


class TestRobustSolver:
    def test_kappa_zero_recovers_standard_mean_variance(self, problem):
        mu, V, _ = problem
        Omega = V * 0.05
        w_rob = build_robust_solver(len(mu), kappa=0.0, max_weight=MAX_W)(mu, V, Omega)
        w_std, _, _ = build_portfolio_solver(len(mu), max_weight=MAX_W)(mu, V)
        np.testing.assert_allclose(w_rob, w_std, atol=1e-5)

    def test_larger_kappa_moves_toward_minimum_variance(self, problem):
        mu, V, _ = problem
        Omega = V * 0.05
        gmvp = gmvp_weights(V, max_weight=MAX_W)
        distances = [
            np.linalg.norm(
                build_robust_solver(len(mu), kappa=k, max_weight=MAX_W)(mu, V, Omega) - gmvp)
            for k in (0.0, 2.0, 50.0)
        ]
        assert distances[0] > distances[1] > distances[2]

    def test_stays_feasible_across_kappa(self, problem):
        mu, V, _ = problem
        Omega = V * 0.05
        for k in (0.0, 0.5, 1.5, 5.0):
            assert_feasible(build_robust_solver(len(mu), kappa=k, max_weight=MAX_W)(mu, V, Omega),
                            len(mu))

    def test_worst_case_objective_beats_nominal_under_adversarial_mu(self, problem):
        """The point of robustness: better worst case inside the ellipsoid."""
        mu, V, _ = problem
        Omega = np.diag(np.diag(V)) * 0.05
        kappa = 1.5
        w_rob = build_robust_solver(len(mu), kappa=kappa, max_weight=MAX_W)(mu, V, Omega)
        w_nom, _, _ = build_portfolio_solver(len(mu), max_weight=MAX_W)(mu, V)

        def worst_case(w):
            # min over the ellipsoid has the closed form mu'w - kappa*||Omega^{1/2} w||
            return mu @ w - kappa * np.sqrt(w @ Omega @ w) - 0.5 * (w @ V @ w)

        assert worst_case(w_rob) >= worst_case(w_nom) - 1e-9


class TestMinCVaR:
    def test_unconstrained_solution_is_feasible(self, problem):
        _, _, scen = problem
        assert_feasible(solve_min_cvar(scen, max_weight=MAX_W), scen.shape[1])

    def test_beats_equal_weight_on_cvar(self, problem):
        _, _, scen = problem
        w = solve_min_cvar(scen, max_weight=MAX_W)
        eq = np.ones(scen.shape[1]) / scen.shape[1]

        def cvar(weights, alpha=0.95):
            sims = scen @ weights
            k = max(1, int((1 - alpha) * len(sims)))
            return -np.mean(np.sort(sims)[:k])

        assert cvar(w) <= cvar(eq) + 1e-9

    def test_target_return_requires_mu(self, problem):
        _, _, scen = problem
        with pytest.raises(ValueError, match="mu required"):
            solve_min_cvar(scen, target_return=0.1)
