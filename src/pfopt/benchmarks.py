"""Benchmark portfolios that use no return forecast.

These are the hurdle the LLM-augmented strategies have to clear. Each one is
deliberately signal-free -- none consumes ``mu`` -- so any performance gap is
attributable to the return model rather than to the risk model or the
constraint set.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np

from .moments import chol_with_jitter

__all__ = [
    "equal_weight_weights",
    "market_cap_weights",
    "gmvp_weights",
    "risk_parity_weights",
]


def equal_weight_weights(N: int) -> np.ndarray:
    """The 1/N portfolio -- famously hard to beat out of sample (DeMiguel et al., 2009)."""
    return np.ones(N) / N


def market_cap_weights(prices_row: np.ndarray, shares: np.ndarray) -> np.ndarray:
    """Capitalization-weighted portfolio, mimicking passive index investing.

    Also supplies ``w_mkt`` for the CAPM reverse-optimization prior in
    :func:`pfopt.black_litterman.equilibrium_prior`.
    """
    cap = prices_row * shares
    return cap / cap.sum()


def gmvp_weights(
    V: np.ndarray, min_weight: float = 0.0, max_weight: float = 1.0
) -> np.ndarray:
    r"""Global minimum variance portfolio with box constraints.

    .. math:: \min_x\ x^\top \Sigma x \quad\text{s.t.}\quad 1^\top x = 1,\ l \le x \le u

    The purest test of the risk model: it uses no return signal at all, so its
    performance is entirely attributable to ``Sigma``.
    """
    N = V.shape[0]
    x = cp.Variable(N)
    L = chol_with_jitter(V)
    prob = cp.Problem(
        cp.Minimize(cp.sum_squares(L.T @ x)),
        [cp.sum(x) == 1, x >= min_weight, x <= max_weight],
    )
    prob.solve(solver=cp.CLARABEL)
    return x.value if x.value is not None else np.ones(N) / N


def risk_parity_weights(
    V: np.ndarray, max_iter: int = 200, tol: float = 1e-8
) -> np.ndarray:
    r"""Equal risk contribution portfolio via Newton's method.

    Solving the equal-risk-contribution condition directly is awkward; the
    standard trick is the convex log-barrier reformulation

    .. math:: \min_{y > 0}\ \tfrac12 y^\top \Sigma y - \tfrac1N \sum_i \log y_i,

    whose first-order condition :math:`(\Sigma y^*)_i \cdot y^*_i = \text{const}`
    is exactly the equal-risk-contribution property. Renormalizing
    :math:`y^*` to sum to one gives the risk-parity weights.

    Newton's method applies cleanly because the objective is strictly convex on
    the positive orthant with an analytic Hessian
    :math:`\Sigma + \mathrm{diag}(1/(N y_i^2))`. A backtracking line search
    keeps every iterate strictly positive, where the log barrier is defined; a
    singular Hessian falls back to a gradient step.

    Parameters
    ----------
    max_iter : int
        Newton iteration cap.
    tol : float
        Convergence tolerance on the infinity norm of the gradient.

    Returns
    -------
    ndarray, shape (N,)
        Weights summing to one.
    """
    N = V.shape[0]
    x = np.ones(N) / np.sqrt(N)
    for _ in range(max_iter):
        Vx = V @ x
        grad = Vx - 1.0 / (N * x)
        H = V + np.diag(1.0 / (N * x ** 2))
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = grad
        # Backtracking line search to stay in the positive orthant.
        a = 1.0
        while a > 1e-10:
            x_new = x - a * step
            if np.all(x_new > 0):
                break
            a *= 0.5
        x = x_new
        if np.linalg.norm(grad, np.inf) < tol:
            break
    return x / x.sum()
