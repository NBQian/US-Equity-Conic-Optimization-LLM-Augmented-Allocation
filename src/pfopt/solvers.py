"""Parametric CVXPY portfolio solvers.

**The central engineering choice of this project.** A rolling backtest solves the
same optimization problem ~60 times with different data. Rebuilding the CVXPY
expression graph each time means re-running canonicalization -- reduction to
conic standard form -- on every rebalance, which dominates the actual solve.

Every builder here instead constructs the problem **once**, with all data
entering through ``cp.Parameter`` objects, and returns a closure that updates
parameter values and re-solves. Canonicalization happens at build time; each
rebalance pays only for the numerical solve, warm-started from the previous one.

Quadratic risk is always expressed as ``sum_squares(L.T @ x)`` where ``L`` is a
Cholesky factor of ``Sigma``, rather than the mathematically equivalent
``quad_form(x, Sigma)``. This is the recommended construction for second-order
cone solvers: it hands the solver the factorization instead of asking it to
verify positive semi-definiteness and factor internally.

All problems use Clarabel, an interior-point conic solver.

Builders
--------
:func:`build_portfolio_solver`
    Variance or CVaR risk, crossed with utility / target-return / volatility-cap
    objectives. The workhorse.
:func:`build_target_return_solver`
    Minimum risk subject to a **parameterized** return floor, for
    target-matched comparisons where the floor moves each rebalance.
:func:`build_solver_with_tc`
    Adds a proportional L1 transaction-cost penalty on turnover.
:func:`build_robust_solver`
    Worst-case mean-variance over an ellipsoidal uncertainty set (an SOCP).
:func:`solve_min_cvar`
    One-shot Rockafellar-Uryasev CVaR LP, for frontier construction.
"""

from __future__ import annotations

from collections.abc import Callable

import cvxpy as cp
import numpy as np

from .moments import chol_with_jitter

__all__ = [
    "build_portfolio_solver",
    "build_target_return_solver",
    "build_solver_with_tc",
    "build_robust_solver",
    "solve_min_cvar",
]

_SOLVER = cp.CLARABEL


def build_portfolio_solver(
    N: int,
    S_scenarios: int = 252,
    risk_measure: str = "variance",
    objective_type: str = "utility",
    risk_aversion: float = 1.0,
    alpha: float = 0.95,
    min_weight: float = 0.0,
    max_weight: float = 0.30,
    target_return: float = 0.12,
    volatility_cap: float = 0.15,
    allow_cash: bool = False,
    fallback_type: str = "utility_max",
) -> Callable[..., tuple[np.ndarray, float, float]]:
    r"""Compile a parametric portfolio problem once; reuse across rebalances.

    **Risk measures**

    ``'variance'``
        :math:`x^\top \Sigma x`, with ``Sigma`` supplied via its Cholesky factor.
    ``'cvar'``
        Rockafellar-Uryasev linear formulation of :math:`CVaR_\alpha`, which
        introduces one auxiliary variable per scenario.

    **Objectives**

    ``'utility'``
        :math:`\max\ \mu^\top x - \tfrac{\delta}{2}\rho(x)`
    ``'target_return'``
        :math:`\min\ \rho(x)` s.t. :math:`\mu^\top x \ge R`
    ``'volatility_cap'``
        :math:`\max\ \mu^\top x` s.t. :math:`\rho(x) \le \sigma_{cap}^2`

    All are solved over ``{1'x = 1, min_weight <= x <= max_weight}``.

    Parameters
    ----------
    N : int
        Number of assets.
    S_scenarios : int
        Scenario count for the CVaR formulation; must match the number of rows
        passed as ``returns_scenarios`` at solve time.
    allow_cash : bool
        Admit risk-free saving and borrowing legs, relaxing the budget
        constraint to ``sum(x) + save - borrow == 1``.
    fallback_type : {'utility_max', 'max_return', 'cash', 'market_cap'}
        What to fall back to when the primary problem fails to solve. See Notes.

    Returns
    -------
    callable
        ``solve(mu, V, *, rf_save=0.0, rf_borrow=0.0, returns_scenarios=None,
        w_mkt=None, model_name='model', curr_date='?') -> (x, save, borrow)``

    Notes
    -----
    **Fallbacks.** A backtest that raises on a single infeasible window is
    useless -- stress periods are exactly when constraints bind hardest. On
    failure the solver reports the exception and degrades: first to the
    relaxed problem named by ``fallback_type``, then to cash or market-cap
    weights if configured and available, and finally to equal weight. Every
    fallback prints the date and model so the event is visible in the log
    rather than silently absorbed.

    Raises
    ------
    ValueError
        If ``risk_measure`` or ``objective_type`` is unrecognized.
    """
    x = cp.Variable(N)
    mu_p = cp.Parameter(N)
    rf_save_p = cp.Parameter(nonneg=True, value=0.0)
    rf_borrow_p = cp.Parameter(nonneg=True, value=0.0)

    if allow_cash:
        x_save = cp.Variable(1, nonneg=True)
        x_borrow = cp.Variable(1, nonneg=True)
        port_return = mu_p @ x + rf_save_p * x_save - rf_borrow_p * x_borrow
        wt_con = [cp.sum(x) + x_save - x_borrow == 1, x_save <= 1.0]
    else:
        x_save = x_borrow = None
        port_return = mu_p @ x
        wt_con = [cp.sum(x) == 1]

    base_con = wt_con + [x >= min_weight, x <= max_weight]

    L_p = R_scen_p = None
    if risk_measure == "variance":
        L_p = cp.Parameter((N, N))
        risk = cp.sum_squares(L_p.T @ x)
        utility = port_return - (risk_aversion / 2.0) * risk
    elif risk_measure == "cvar":
        gamma = cp.Variable(1)
        z = cp.Variable(S_scenarios)
        R_scen_p = cp.Parameter((S_scenarios, N))
        scen_ret = R_scen_p @ x
        if allow_cash:
            scen_ret = scen_ret + rf_save_p * x_save - rf_borrow_p * x_borrow
        base_con += [z >= 0, z >= -scen_ret - gamma]
        risk = gamma + (1.0 / ((1 - alpha) * S_scenarios)) * cp.sum(z)
        utility = port_return - risk_aversion * risk
    else:
        raise ValueError(f"Unknown risk_measure: {risk_measure!r}")

    if objective_type == "utility":
        prob = cp.Problem(cp.Maximize(utility), base_con)
    elif objective_type == "target_return":
        prob = cp.Problem(cp.Minimize(risk), base_con + [port_return >= target_return])
    elif objective_type == "volatility_cap":
        cap = volatility_cap ** 2 if risk_measure == "variance" else volatility_cap
        prob = cp.Problem(cp.Maximize(port_return), base_con + [risk <= cap])
    else:
        raise ValueError(f"Unknown objective_type: {objective_type!r}")

    fb_prob = None
    if fallback_type == "utility_max":
        fb_prob = cp.Problem(cp.Maximize(utility), base_con)
    elif fallback_type == "max_return":
        fb_prob = cp.Problem(cp.Maximize(port_return), base_con)

    def _extract() -> tuple[np.ndarray, float, float]:
        s = float(x_save.value[0]) if allow_cash else 0.0
        b = float(x_borrow.value[0]) if allow_cash else 0.0
        return x.value, s, b

    def solve(mu, V, *, rf_save=0.0, rf_borrow=0.0,
              returns_scenarios=None, w_mkt=None,
              model_name="model", curr_date="?"):
        mu_p.value = np.asarray(mu)
        rf_save_p.value = float(rf_save)
        rf_borrow_p.value = float(rf_borrow)

        try:
            if risk_measure == "variance":
                L_p.value = chol_with_jitter(V)
            elif risk_measure == "cvar" and returns_scenarios is not None:
                R = (returns_scenarios.values if hasattr(returns_scenarios, "values")
                     else np.asarray(returns_scenarios))
                R_scen_p.value = R

            prob.solve(solver=_SOLVER, warm_start=True)
            if prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and x.value is not None:
                return _extract()
            raise cp.error.SolverError(f"Status: {prob.status}")

        except Exception as e:
            print(f"[{curr_date}] {model_name}: primary failed ({e}); "
                  f"falling back ({fallback_type}).")
            if fb_prob is not None:
                try:
                    fb_prob.solve(solver=_SOLVER, warm_start=True)
                    if x.value is not None:
                        return _extract()
                except Exception:
                    pass
            if fallback_type == "cash" and allow_cash:
                return np.zeros(N), 1.0, 0.0
            if fallback_type == "market_cap" and w_mkt is not None:
                return np.asarray(w_mkt), 0.0, 0.0
            return np.ones(N) / N, 0.0, 0.0

    return solve


def build_target_return_solver(
    N: int,
    risk_measure: str,
    alpha: float = 0.95,
    S_scenarios: int = 252,
    min_weight: float = 0.0,
    max_weight: float = 0.30,
) -> Callable[..., np.ndarray | None]:
    r"""Minimum risk subject to a **parameterized** return floor.

    :func:`build_portfolio_solver` bakes ``target_return`` in at build time. For
    a fair variance-vs-CVaR comparison the floor has to move each rebalance
    (it is set relative to that month's :math:`\mu_{BL}`), so the target itself
    becomes a ``cp.Parameter`` here.

    Fixing the return and letting each solver minimize *its own* risk measure is
    what makes the comparison apples-to-apples: variance lives in squared-return
    units and CVaR in absolute-return units, so penalizing them with a common
    ``delta`` in a utility objective would compare different risk budgets.

    Parameters
    ----------
    risk_measure : {'variance', 'cvar'}
        Which risk measure to minimize.

    Returns
    -------
    callable
        ``solve(mu, V, target, scenarios=None) -> weights or None``. Returns
        ``None`` when the return floor is infeasible, so the caller can count
        and handle infeasible windows explicitly.

    Raises
    ------
    ValueError
        If ``risk_measure`` is unrecognized.
    """
    x = cp.Variable(N)
    mu_p = cp.Parameter(N)
    target_p = cp.Parameter()
    cons = [cp.sum(x) == 1, x >= min_weight, x <= max_weight, mu_p @ x >= target_p]

    if risk_measure == "variance":
        L_p = cp.Parameter((N, N))
        prob = cp.Problem(cp.Minimize(cp.sum_squares(L_p.T @ x)), cons)

        def solve(mu, V, target, scenarios=None):
            mu_p.value = np.asarray(mu)
            target_p.value = float(target)
            L_p.value = chol_with_jitter(V)
            prob.solve(solver=_SOLVER, warm_start=True)
            return x.value

        return solve

    if risk_measure == "cvar":
        gamma = cp.Variable(1)
        z = cp.Variable(S_scenarios)
        R_scen_p = cp.Parameter((S_scenarios, N))
        cons += [z >= 0, z >= -R_scen_p @ x - gamma]
        risk = gamma + (1.0 / ((1 - alpha) * S_scenarios)) * cp.sum(z)
        prob = cp.Problem(cp.Minimize(risk), cons)

        def solve(mu, V, target, scenarios=None):
            mu_p.value = np.asarray(mu)
            target_p.value = float(target)
            R_scen_p.value = np.asarray(scenarios)
            prob.solve(solver=_SOLVER, warm_start=True)
            return x.value

        return solve

    raise ValueError(f"Unknown risk_measure: {risk_measure!r}")


def build_solver_with_tc(
    N: int,
    risk_aversion: float = 1.0,
    min_weight: float = 0.0,
    max_weight: float = 0.30,
    tc_rate: float = 0.0010,
    turnover_cap: float | None = None,
) -> Callable[..., tuple[np.ndarray, float]]:
    r"""Mean-variance utility net of proportional transaction costs.

    .. math::
        \max_x\ \mu^\top x - \tfrac{\delta}{2} x^\top \Sigma x
                - c \lVert x - x_{prev} \rVert_1

    The L1 penalty keeps the problem a QP -- ``norm(·, 1)`` is piecewise linear,
    so CVXPY reduces it to linear constraints with auxiliary variables and no
    integer variables are introduced. An optional hard ``turnover_cap`` adds
    :math:`\lVert x - x_{prev}\rVert_1 \le \kappa`.

    Parameters
    ----------
    tc_rate : float
        Proportional cost per unit traded (``0.0010`` = 10 bps).
    turnover_cap : float, optional
        Hard cap on one-way turnover. ``None`` leaves it uncapped.

    Returns
    -------
    callable
        ``solve(mu, V, x_prev) -> (weights, tc_paid)``. On solver failure the
        previous weights are held and zero cost is charged -- not trading is
        always feasible.
    """
    x = cp.Variable(N)
    mu_p = cp.Parameter(N)
    L_p = cp.Parameter((N, N))
    x_prev_p = cp.Parameter(N, value=np.ones(N) / N)

    trade = x - x_prev_p
    risk = cp.sum_squares(L_p.T @ x)
    obj = mu_p @ x - (risk_aversion / 2.0) * risk - tc_rate * cp.norm(trade, 1)

    cons = [cp.sum(x) == 1, x >= min_weight, x <= max_weight]
    if turnover_cap is not None:
        cons.append(cp.norm(trade, 1) <= turnover_cap)

    prob = cp.Problem(cp.Maximize(obj), cons)

    def solve(mu, V, x_prev):
        mu_p.value = np.asarray(mu)
        L_p.value = chol_with_jitter(V)
        x_prev_p.value = np.asarray(x_prev)
        prob.solve(solver=_SOLVER, warm_start=True)
        if x.value is None:
            return np.asarray(x_prev), 0.0
        tc = tc_rate * float(np.sum(np.abs(x.value - x_prev)))
        return x.value, tc

    return solve


def build_robust_solver(
    N: int,
    risk_aversion: float = 1.0,
    min_weight: float = 0.0,
    max_weight: float = 0.30,
    kappa: float = 1.0,
) -> Callable[..., np.ndarray]:
    r"""Worst-case mean-variance over an ellipsoidal uncertainty set (SOCP).

    When ``mu`` is known only up to an uncertainty set :math:`U`, the robust
    problem is

    .. math::
        \max_x \min_{\mu \in U}\ \mu^\top x - \tfrac{\delta}{2} x^\top\Sigma x,
        \quad U = \{\mu : (\mu - \hat\mu)^\top \Omega^{-1} (\mu - \hat\mu) \le \kappa^2\}.

    The inner minimization has a closed form, collapsing the min-max to a single
    tractable program:

    .. math::
        \max_x\ \hat\mu^\top x - \kappa \lVert \Omega^{1/2} x \rVert_2
                - \tfrac{\delta}{2} x^\top \Sigma x.

    The L2-norm term is a second-order cone constraint after epigraph
    reformulation, which CVXPY recognizes automatically from ``cp.norm(·, 2)``.

    Pass the Black-Litterman posterior covariance of the mean
    (:func:`pfopt.black_litterman.posterior_cov_of_mean`) as ``Omega`` for the
    principled choice: the penalty then bites hardest in the directions the
    Bayesian update left most uncertain. Both matrices go in as Cholesky
    factors, which matters here because the BL posterior can have a wide
    eigenvalue spread.

    Parameters
    ----------
    kappa : float
        Uncertainty radius. ``0`` recovers standard mean-variance; large values
        ignore the return signal and collapse toward minimum variance.

    Returns
    -------
    callable
        ``solve(mu_hat, V, Omega) -> weights``, falling back to equal weight if
        the solve fails.
    """
    x = cp.Variable(N)
    mu_p = cp.Parameter(N)
    L_risk_p = cp.Parameter((N, N))
    L_unc_p = cp.Parameter((N, N))

    obj = (mu_p @ x
           - kappa * cp.norm(L_unc_p.T @ x, 2)
           - (risk_aversion / 2.0) * cp.sum_squares(L_risk_p.T @ x))
    cons = [cp.sum(x) == 1, x >= min_weight, x <= max_weight]
    prob = cp.Problem(cp.Maximize(obj), cons)

    def solve(mu_hat, V, Omega):
        mu_p.value = np.asarray(mu_hat)
        L_risk_p.value = chol_with_jitter(V)
        L_unc_p.value = chol_with_jitter(Omega)
        prob.solve(solver=_SOLVER, warm_start=True)
        return x.value if x.value is not None else np.ones(N) / N

    return solve


def solve_min_cvar(
    R_scen: np.ndarray,
    target_return: float | None = None,
    mu: np.ndarray | None = None,
    alpha: float = 0.95,
    min_weight: float = 0.0,
    max_weight: float = 0.30,
) -> np.ndarray | None:
    r"""One-shot Rockafellar-Uryasev minimum-CVaR portfolio.

    .. math::
        \min_{x,\gamma,z}\ \gamma + \frac{1}{(1-\alpha)S}\sum_{s=1}^{S} z_s
        \quad\text{s.t.}\quad z_s \ge -r_s^\top x - \gamma,\ z_s \ge 0

    The auxiliary :math:`\gamma` converges to the Value-at-Risk at the optimum,
    which is what makes the tail expectation expressible as a linear program.

    Unlike the builders above this compiles per call -- it is used for frontier
    construction, where each point has a different return target anyway.

    Parameters
    ----------
    R_scen : ndarray, shape (S, N)
        Historical return scenarios.
    target_return : float, optional
        Return floor. Requires ``mu``.

    Returns
    -------
    ndarray or None
        Optimal weights, or ``None`` if infeasible.

    Raises
    ------
    ValueError
        If ``target_return`` is given without ``mu``.
    """
    S, N = R_scen.shape
    x = cp.Variable(N)
    gamma = cp.Variable()
    z = cp.Variable(S)

    cvar = gamma + (1.0 / ((1 - alpha) * S)) * cp.sum(z)
    cons = [cp.sum(x) == 1, x >= min_weight, x <= max_weight,
            z >= 0, z >= -R_scen @ x - gamma]
    if target_return is not None:
        if mu is None:
            raise ValueError("mu required when target_return is given")
        cons.append(mu @ x >= target_return)

    cp.Problem(cp.Minimize(cvar), cons).solve(solver=_SOLVER)
    return x.value
