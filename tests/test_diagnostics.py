"""Tests for the optimization diagnostics.

The duality tests are the substantive ones: they check the KKT conditions the
shadow-price analysis in the report depends on, rather than trusting the solver
to report duals correctly.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pytest

from pfopt.diagnostics import (
    benchmark_warm_start,
    build_diagnostic_solver,
    constraint_duals,
    profile_problem,
)
from pfopt.moments import chol_with_jitter


@pytest.fixture(scope="module")
def problem_inputs():
    rng = np.random.default_rng(3)
    N = 20
    A = rng.normal(size=(N, N))
    V = (A @ A.T) / N * 0.04 + np.eye(N) * 0.02
    mu = rng.uniform(0.02, 0.30, N)
    return mu, V


class TestProfileProblem:
    def test_variance_objective_stays_a_qp(self, problem_inputs):
        """Clarabel takes a quadratic objective natively -- no cone lifting."""
        mu, V = problem_inputs
        N = len(mu)
        x = cp.Variable(N)
        L = cp.Parameter((N, N), value=chol_with_jitter(V))
        prob = cp.Problem(cp.Maximize(mu @ x - 0.5 * cp.sum_squares(L.T @ x)),
                          [cp.sum(x) == 1, x >= 0, x <= 0.3])
        assert profile_problem(prob).n_soc == 0

    def test_robust_formulation_adds_exactly_one_cone(self, problem_inputs):
        """The whole price of robustness is one SOC of dimension N + 1."""
        mu, V = problem_inputs
        N = len(mu)
        x = cp.Variable(N)
        L = cp.Parameter((N, N), value=chol_with_jitter(V))
        Lu = cp.Parameter((N, N), value=chol_with_jitter(V * 0.05))
        prob = cp.Problem(
            cp.Maximize(mu @ x - 1.5 * cp.norm(Lu.T @ x, 2)
                        - 0.5 * cp.sum_squares(L.T @ x)),
            [cp.sum(x) == 1, x >= 0, x <= 0.3])
        profile = profile_problem(prob)
        assert profile.n_soc == 1
        assert profile.soc_dims[0] == N + 1

    def test_cvar_lift_scales_with_scenario_count(self, problem_inputs):
        """Rockafellar-Uryasev adds S+1 variables and 2S rows."""
        mu, _ = problem_inputs
        N = len(mu)
        sizes = {}
        for S in (50, 200):
            x, z, g = cp.Variable(N), cp.Variable(S), cp.Variable(1)
            R = cp.Parameter((S, N), value=np.zeros((S, N)))
            prob = cp.Problem(
                cp.Minimize(g + (1 / (0.05 * S)) * cp.sum(z)),
                [cp.sum(x) == 1, x >= 0, x <= 0.3, z >= 0, z >= -R @ x - g])
            sizes[S] = profile_problem(prob)
        assert sizes[200].n_variables - sizes[50].n_variables == 150
        assert sizes[200].n_soc == 0                       # stays an LP


class TestConstraintDuals:
    def test_duals_are_nonnegative(self, problem_inputs):
        """Inequality multipliers must be signed correctly."""
        mu, V = problem_inputs
        d = constraint_duals(mu, V, max_weight=0.15)
        assert np.all(d.upper_duals >= -1e-8)
        assert np.all(d.lower_duals >= -1e-8)

    def test_complementary_slackness_on_the_cap(self, problem_inputs):
        """Assets strictly inside the cap must carry a zero multiplier."""
        mu, V = problem_inputs
        cap = 0.15
        d = constraint_duals(mu, V, max_weight=cap)
        slack = d.weights < cap - 1e-5
        assert np.all(d.upper_duals[slack] < 1e-6)

    def test_binding_count_matches_the_dual_support(self, problem_inputs):
        mu, V = problem_inputs
        d = constraint_duals(mu, V, max_weight=0.15)
        assert d.n_at_upper == int((d.upper_duals > 1e-6).sum())

    def test_a_slack_cap_has_zero_shadow_price(self, problem_inputs):
        """At cap = 1 the box cannot bind, so relaxing it is worth nothing."""
        mu, V = problem_inputs
        d = constraint_duals(mu, V, max_weight=1.0)
        assert d.n_at_upper == 0
        assert d.total_cap_shadow_price == pytest.approx(0.0, abs=1e-6)

    def test_tighter_caps_raise_the_shadow_price(self, problem_inputs):
        """Monotonicity is what makes the shadow price interpretable as a price."""
        mu, V = problem_inputs
        prices = [constraint_duals(mu, V, max_weight=c).total_cap_shadow_price
                  for c in (0.10, 0.20, 0.50, 1.00)]
        assert prices[0] > prices[1] > prices[2] >= prices[3]

    def test_shadow_price_predicts_the_objective_gain(self, problem_inputs):
        """First-order check of the dual against a finite-difference re-solve.

        Relaxing the cap by eps should raise the optimum by about
        eps * sum(upper_duals), to first order.
        """
        mu, V = problem_inputs
        cap, eps = 0.15, 1e-4
        solve_base = build_diagnostic_solver(len(mu), max_weight=cap)
        solve_relaxed = build_diagnostic_solver(len(mu), max_weight=cap + eps)
        d0, r0 = solve_base(mu, V)
        _, r1 = solve_relaxed(mu, V)
        predicted = eps * d0.total_cap_shadow_price
        actual = r1.objective - r0.objective
        assert actual == pytest.approx(predicted, rel=0.05, abs=1e-9)

    def test_solve_record_is_populated(self, problem_inputs):
        mu, V = problem_inputs
        _, rec = build_diagnostic_solver(len(mu))(mu, V)
        assert rec.status == "optimal"
        assert rec.solve_time > 0
        assert rec.iterations is None or rec.iterations > 0


class TestWarmStartBenchmark:
    def test_both_modes_reach_the_same_optimum(self, problem_inputs):
        """Otherwise the timing comparison is meaningless."""
        mu, V = problem_inputs
        rng = np.random.default_rng(0)
        mus = [mu * (1 + rng.normal(0, 0.05, len(mu))) for _ in range(5)]
        Vs = [V] * 5
        df = benchmark_warm_start(mus, Vs)
        assert df["max_weight_deviation"].iloc[0] < 1e-3

    def test_reports_both_modes_and_a_speedup(self, problem_inputs):
        mu, V = problem_inputs
        df = benchmark_warm_start([mu] * 4, [V] * 4)
        assert set(df["mode"]) == {"parametric", "rebuild"}
        assert (df["seconds_per_solve"] > 0).all()
        assert df["speedup"].iloc[0] > 0
