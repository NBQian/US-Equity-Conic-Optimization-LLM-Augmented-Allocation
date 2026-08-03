"""Optimization diagnostics: conic structure, solver performance, and duality.

A backtest reports what a strategy earned. This module reports what the
*optimizer* did to earn it — the part a practitioner evaluating the machinery
rather than the signal actually needs.

Three questions are answered here.

**What problem is actually being solved?** :func:`profile_problem` canonicalizes
a CVXPY problem through Clarabel's interface and reports the post-reduction
dimensions and cone structure. The three formulations in this project look
similar in source and are very different programs once reduced:

- The **variance** objective stays a quadratic program. Clarabel accepts a
  quadratic objective natively, so ``sum_squares(L.T @ x)`` is absorbed into the
  objective's ``P`` matrix rather than being lifted into a second-order cone --
  which is precisely why it is the right backend here.
- The **robust** formulation adds exactly one second-order cone of dimension
  ``N + 1`` for the ``kappa * norm(Omega^{1/2} x, 2)`` term. One cone is the
  entire price of robustness.
- The **CVaR** formulation stays in the nonnegative orthant but explodes in
  size: the Rockafellar-Uryasev lift adds ``S + 1`` variables and ``2S``
  inequality rows, taking the constraint count from roughly ``3N`` to ``2S``.

**Does compiling once actually pay?** :func:`benchmark_warm_start` measures the
parametric-reuse pattern against rebuilding the problem each solve. The claim
that this is worth doing should be a number, not an assertion.

**Which constraints bind, and what do they cost?** :func:`constraint_duals`
returns the optimal dual variables. For the box constraint :math:`x \\le u`, the
dual :math:`\\lambda_u \\ge 0` is the marginal utility of relaxing the position
cap: complementary slackness forces :math:`\\lambda_{u,i} = 0` wherever the cap
is slack, so the support of :math:`\\lambda_u` is exactly the set of capped
assets and its magnitude prices the constraint. This connects directly to the
empirical finding that *tightening* the cap improves out-of-sample Sharpe: a
large in-sample shadow price coupled with worse realized performance is the
signature of estimation error being amplified rather than of a genuinely
binding economic constraint.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np
import pandas as pd

from .moments import chol_with_jitter

__all__ = [
    "ProblemProfile",
    "SolveRecord",
    "DualReport",
    "profile_problem",
    "build_diagnostic_solver",
    "constraint_duals",
    "benchmark_warm_start",
]


@dataclass(frozen=True)
class ProblemProfile:
    """Post-canonicalization size and cone structure of a conic program."""

    name: str
    n_variables: int
    n_constraints: int
    n_zero_cone: int
    n_nonneg_cone: int
    soc_dims: tuple[int, ...]

    @property
    def n_soc(self) -> int:
        return len(self.soc_dims)

    def as_row(self) -> dict:
        return {
            "problem": self.name,
            "variables": self.n_variables,
            "constraints": self.n_constraints,
            "zero_cone": self.n_zero_cone,
            "nonneg_cone": self.n_nonneg_cone,
            "n_soc": self.n_soc,
            "soc_dims": ",".join(map(str, self.soc_dims)) or "-",
        }


@dataclass
class SolveRecord:
    """One solve: status, timing, and iteration count."""

    status: str
    solve_time: float
    objective: float
    iterations: int | None = None


@dataclass
class DualReport:
    """Dual variables and binding-set statistics for one solve.

    Attributes
    ----------
    budget_dual : float
        Multiplier on ``1'x = 1``. In a utility-maximization problem this is the
        marginal utility of an extra unit of wealth to allocate.
    upper_duals, lower_duals : numpy.ndarray
        Multipliers on ``x <= u`` and ``x >= l``, both nonnegative.
    n_at_upper, n_at_lower : int
        Count of assets at each bound, by primal tolerance.
    """

    budget_dual: float
    upper_duals: np.ndarray
    lower_duals: np.ndarray
    n_at_upper: int
    n_at_lower: int
    weights: np.ndarray = field(repr=False)

    @property
    def total_cap_shadow_price(self) -> float:
        """Summed shadow price of the position cap.

        First-order estimate of the utility gain from relaxing the cap on every
        capped asset by one unit simultaneously.
        """
        return float(self.upper_duals.sum())

    @property
    def max_cap_shadow_price(self) -> float:
        return float(self.upper_duals.max()) if self.upper_duals.size else 0.0


def profile_problem(prob: cp.Problem, name: str = "problem") -> ProblemProfile:
    """Canonicalize through Clarabel and report the reduced conic structure.

    Parameters
    ----------
    prob : cvxpy.Problem
        Any problem Clarabel can accept. Parameters need not have values.
    name : str
        Label carried into the returned profile.

    Returns
    -------
    ProblemProfile
    """
    data, _, _ = prob.get_problem_data(cp.CLARABEL)
    dims = data.get("dims")
    A = data.get("A")
    n_vars = int(A.shape[1]) if A is not None else int(data["c"].size)
    n_cons = int(A.shape[0]) if A is not None else 0
    soc = tuple(int(d) for d in getattr(dims, "soc", ()) or ())
    return ProblemProfile(
        name=name,
        n_variables=n_vars,
        n_constraints=n_cons,
        n_zero_cone=int(getattr(dims, "zero", 0) or 0),
        n_nonneg_cone=int(getattr(dims, "nonneg", 0) or 0),
        soc_dims=soc,
    )


def build_diagnostic_solver(
    N: int,
    risk_aversion: float = 1.0,
    min_weight: float = 0.0,
    max_weight: float = 0.30,
):
    """Utility-maximizing QP that also returns duals and solve statistics.

    Identical in formulation to
    :func:`pfopt.solvers.build_portfolio_solver` with ``risk_measure='variance'``
    and ``objective_type='utility'``. It is kept separate because the production
    solver deliberately discards duals and timing: reading ``dual_value`` and
    wall-clocking every solve costs time in the hot loop of a sweep that runs
    the backtest dozens of times.

    Returns
    -------
    callable
        ``solve(mu, V) -> (DualReport, SolveRecord)``.
    """
    x = cp.Variable(N)
    mu_p = cp.Parameter(N)
    L_p = cp.Parameter((N, N))

    budget = cp.sum(x) == 1
    upper = x <= max_weight
    lower = x >= min_weight
    risk = cp.sum_squares(L_p.T @ x)
    prob = cp.Problem(cp.Maximize(mu_p @ x - (risk_aversion / 2.0) * risk),
                      [budget, upper, lower])

    def solve(mu, V) -> tuple[DualReport, SolveRecord]:
        mu_p.value = np.asarray(mu)
        L_p.value = chol_with_jitter(V)
        t0 = time.perf_counter()
        prob.solve(solver=cp.CLARABEL, warm_start=True)
        elapsed = time.perf_counter() - t0

        w = x.value
        record = SolveRecord(
            status=prob.status,
            solve_time=elapsed,
            objective=float(prob.value) if prob.value is not None else np.nan,
            iterations=(prob.solver_stats.num_iters
                        if prob.solver_stats is not None else None),
        )
        if w is None:
            n = N
            return (DualReport(np.nan, np.zeros(n), np.zeros(n), 0, 0, np.ones(n) / n),
                    record)

        du = np.abs(np.asarray(upper.dual_value).ravel())
        dl = np.abs(np.asarray(lower.dual_value).ravel())
        return (
            DualReport(
                budget_dual=float(np.asarray(budget.dual_value).ravel()[0]),
                upper_duals=du,
                lower_duals=dl,
                n_at_upper=int((w >= max_weight - 1e-6).sum()),
                n_at_lower=int((w <= min_weight + 1e-6).sum()),
                weights=w,
            ),
            record,
        )

    return solve


def constraint_duals(mu: np.ndarray, V: np.ndarray, **kwargs) -> DualReport:
    """One-shot convenience wrapper around :func:`build_diagnostic_solver`."""
    return build_diagnostic_solver(len(mu), **kwargs)(mu, V)[0]


def benchmark_warm_start(
    mu_sequence: list[np.ndarray],
    V_sequence: list[np.ndarray],
    risk_aversion: float = 1.0,
    min_weight: float = 0.0,
    max_weight: float = 0.30,
) -> pd.DataFrame:
    """Compare parametric reuse against rebuilding the problem per solve.

    Both modes solve the identical sequence of problems with the identical
    solver; only the CVXPY construction pattern differs.

    ``parametric``
        Build once with ``cp.Parameter`` inputs, then update values and re-solve
        with ``warm_start=True``. Canonicalization happens once.
    ``rebuild``
        Construct a fresh ``cp.Problem`` from raw numpy each time, as a direct
        translation of the mathematics would. Canonicalization happens on every
        solve.

    Parameters
    ----------
    mu_sequence, V_sequence : list of ndarray
        Matched inputs, one pair per solve.

    Returns
    -------
    pandas.DataFrame
        One row per mode: ``mode``, ``n_solves``, ``total_seconds``,
        ``seconds_per_solve``, ``max_weight_deviation``. The last column
        verifies both modes reached the same optimum, so the timing comparison
        is between equivalent computations.
    """
    assert len(mu_sequence) == len(V_sequence)
    n = len(mu_sequence)
    N = len(mu_sequence[0])
    rows = []

    # --- Parametric: compile once, reuse. ---
    x = cp.Variable(N)
    mu_p = cp.Parameter(N)
    L_p = cp.Parameter((N, N))
    prob = cp.Problem(
        cp.Maximize(mu_p @ x - (risk_aversion / 2.0) * cp.sum_squares(L_p.T @ x)),
        [cp.sum(x) == 1, x >= min_weight, x <= max_weight],
    )
    param_weights = []
    t0 = time.perf_counter()
    for mu, V in zip(mu_sequence, V_sequence, strict=True):
        mu_p.value = mu
        L_p.value = chol_with_jitter(V)
        prob.solve(solver=cp.CLARABEL, warm_start=True)
        param_weights.append(x.value)
    t_param = time.perf_counter() - t0
    rows.append({"mode": "parametric", "n_solves": n, "total_seconds": t_param,
                 "seconds_per_solve": t_param / n})

    # --- Rebuild: fresh problem graph every solve. ---
    rebuild_weights = []
    t0 = time.perf_counter()
    for mu, V in zip(mu_sequence, V_sequence, strict=True):
        y = cp.Variable(N)
        L = chol_with_jitter(V)
        p = cp.Problem(
            cp.Maximize(mu @ y - (risk_aversion / 2.0) * cp.sum_squares(L.T @ y)),
            [cp.sum(y) == 1, y >= min_weight, y <= max_weight],
        )
        p.solve(solver=cp.CLARABEL)
        rebuild_weights.append(y.value)
    t_rebuild = time.perf_counter() - t0
    rows.append({"mode": "rebuild", "n_solves": n, "total_seconds": t_rebuild,
                 "seconds_per_solve": t_rebuild / n})

    dev = max(float(np.abs(a - b).max())
              for a, b in zip(param_weights, rebuild_weights, strict=True))
    for row in rows:
        row["max_weight_deviation"] = dev
        row["speedup"] = t_rebuild / t_param
    return pd.DataFrame(rows)
