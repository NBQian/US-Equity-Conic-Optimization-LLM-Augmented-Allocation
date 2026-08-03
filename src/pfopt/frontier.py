"""Efficient frontier construction and variance-vs-CVaR comparison."""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd

from .moments import chol_with_jitter
from .solvers import solve_min_cvar

__all__ = ["variance_vs_cvar_frontier", "empirical_cvar"]


def empirical_cvar(portfolio_returns: np.ndarray, alpha: float = 0.95) -> float:
    """Empirical CVaR: the mean of the worst ``(1 - alpha)`` fraction of outcomes.

    Reported as a positive loss magnitude.
    """
    k = max(1, int((1 - alpha) * len(portfolio_returns)))
    return float(-np.mean(np.sort(portfolio_returns)[:k]))


def variance_vs_cvar_frontier(
    mu: np.ndarray,
    V: np.ndarray,
    R_scen: np.ndarray,
    alpha: float = 0.95,
    n_targets: int = 15,
    min_weight: float = 0.0,
    max_weight: float = 0.30,
) -> pd.DataFrame:
    """Trace both efficient frontiers over a shared return-target grid.

    For each target return, solves the minimum-variance and minimum-CVaR
    problems under identical constraints and measures **both** risks on **both**
    solutions. The resulting cross-tabulation shows the expected dual structure:
    each frontier is optimal under its own risk measure and dominated under the
    other.

    The L1 distance between the two weight vectors is the headline diagnostic --
    it answers "where in the return range do these two risk measures actually
    disagree?", which a plot of risk-versus-return alone cannot show. Targets
    infeasible for either solver are dropped.

    Parameters
    ----------
    mu : ndarray, shape (N,)
        Expected returns defining the target grid and the return constraint.
    V : ndarray, shape (N, N)
        Covariance for the variance frontier.
    R_scen : ndarray, shape (S, N)
        Scenarios for the CVaR frontier.
    n_targets : int
        Grid points spanning ``[min(mu), max(mu)]``.

    Returns
    -------
    pandas.DataFrame
        Columns: ``target_return``, ``var_at_var_frontier``,
        ``var_at_cvar_frontier``, ``cvar_at_var_frontier``,
        ``cvar_at_cvar_frontier``, ``l1_distance``.
    """
    N = len(mu)
    R_min, R_max = mu.min() + 1e-4, mu.max() - 1e-4
    targets = np.linspace(R_min, R_max, n_targets)

    L = chol_with_jitter(V)
    rows = []
    for R in targets:
        x_v = cp.Variable(N)
        prob_v = cp.Problem(
            cp.Minimize(cp.sum_squares(L.T @ x_v)),
            [cp.sum(x_v) == 1, x_v >= min_weight, x_v <= max_weight, mu @ x_v >= R],
        )
        prob_v.solve(solver=cp.CLARABEL)
        w_v = x_v.value
        w_c = solve_min_cvar(R_scen, target_return=R, mu=mu, alpha=alpha,
                             min_weight=min_weight, max_weight=max_weight)
        if w_v is None or w_c is None:
            continue
        rows.append(dict(
            target_return=float(R),
            var_at_var_frontier=float(w_v @ V @ w_v),
            var_at_cvar_frontier=float(w_c @ V @ w_c),
            cvar_at_var_frontier=empirical_cvar(R_scen @ w_v, alpha),
            cvar_at_cvar_frontier=empirical_cvar(R_scen @ w_c, alpha),
            l1_distance=float(np.abs(w_v - w_c).sum()),
        ))
    return pd.DataFrame(rows)
