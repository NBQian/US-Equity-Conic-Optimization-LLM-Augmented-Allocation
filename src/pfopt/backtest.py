"""Walk-forward backtest engine.

Every strategy runs in **lockstep on the same rolling window**: one pass over
the calendar, one set of estimated moments per rebalance, shared by all
strategies. This is what makes the comparison clean -- ``BL_Sample`` and
``CAPM_Sample`` see byte-identical covariance matrices, so the only difference
between them is the expected-return model, and the performance gap isolates the
LLM signal.

At each rebalance date ``t``:

1. Estimate ``mu`` and ``Sigma`` from the trailing ``lookback`` days.
2. Map the month's LLM views into ``(P, Q, Omega)``.
3. Solve each strategy's optimization problem for ``w*``.
4. Hold ``w*`` constant for the next ``rebalance_freq`` days and record realized
   returns.

No information from day ``t`` onward enters step 1 or 2, so the recorded returns
are genuinely out of sample -- with the exception of the LLM views themselves,
which were generated retrospectively (see :mod:`pfopt.views`).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import benchmarks, solvers
from . import black_litterman as bl
from .config import BacktestConfig, Universe
from .data import MarketData
from .moments import fama_french_covariance, lognormal_to_arithmetic, shrink_covariance
from .tuning import walk_forward_cv_lambda
from .views import ViewsDB, filter_by_confidence, perturb_views

__all__ = ["ALL_STRATEGIES", "BacktestResult", "run_backtest",
           "run_target_matched_backtest", "run_shrinkage_backtest"]

TRADING_DAYS = 252

#: Canonical strategy order. Iteration follows this list rather than set order,
#: so results, legends, and plot colors are stable across runs.
ALL_STRATEGIES: tuple[str, ...] = (
    # Five mu x Sigma baselines.
    "Sample_Sample", "CAPM_FF", "BL_FF", "CAPM_Sample", "BL_Sample",
    # Signal-free benchmarks.
    "EqualWeight", "MarketCap", "GMVP", "RiskParity",
    # Extensions of the headline strategy.
    "BL_Sample_TC", "BL_Sample_Robust",
)

_BL_STRATEGIES = {"BL_Sample", "BL_Sample_TC", "BL_Sample_Robust"}
_VARIANCE_SOLVER_STRATEGIES = {
    "Sample_Sample", "CAPM_FF", "BL_FF", "CAPM_Sample", "BL_Sample",
}
_FF_STRATEGIES = {"CAPM_FF", "BL_FF"}


@dataclass(frozen=True)
class BacktestResult:
    """Daily returns and rebalance weights for each strategy.

    Attributes
    ----------
    returns : dict of str to pandas.Series
        Daily out-of-sample simple returns.
    weights : dict of str to pandas.DataFrame
        Weights chosen at each rebalance date, columns in universe order.
    """

    returns: dict[str, pd.Series]
    weights: dict[str, pd.DataFrame]

    @property
    def strategies(self) -> list[str]:
        return list(self.returns)

    def __getitem__(self, name: str) -> pd.Series:
        return self.returns[name]


def _ordered(strategies: Iterable[str] | None) -> list[str]:
    """Normalize a strategy selection to canonical order.

    Raises
    ------
    ValueError
        If an unknown strategy name is requested.
    """
    if strategies is None:
        return list(ALL_STRATEGIES)
    requested = set(strategies)
    unknown = requested - set(ALL_STRATEGIES)
    if unknown:
        raise ValueError(f"Unknown strategies: {sorted(unknown)}. "
                         f"Valid: {list(ALL_STRATEGIES)}")
    return [s for s in ALL_STRATEGIES if s in requested]


def run_backtest(
    data: MarketData,
    universe: Universe,
    config: BacktestConfig,
    views_db: ViewsDB,
    strategies: Sequence[str] | None = None,
    perturbation: dict | None = None,
    verbose: bool = True,
) -> BacktestResult:
    """Run the walk-forward backtest for the selected strategies.

    Parameters
    ----------
    data : MarketData
        Aligned prices, returns, factors.
    universe : Universe
        Ticker set and sector map (for view construction).
    config : BacktestConfig
        Window lengths, risk aversions, constraints.
    views_db : ViewsDB
        Month key to views.
    strategies : sequence of str, optional
        Subset of :data:`ALL_STRATEGIES`. Defaults to all. Restricting this
        skips building the solvers you do not need, which matters for sweeps
        that re-run the backtest dozens of times.
    perturbation : dict, optional
        Passed to :func:`pfopt.views.perturb_views` as keyword arguments
        (``flip_prob``, ``Q_noise_sd``, ``conf_noise_sd``, ``rng``). Drives the
        view-quality stress test.
    verbose : bool
        Print progress roughly once a year.

    Returns
    -------
    BacktestResult
    """
    R_log, R_simple = data.R_log, data.R_simple
    F_log, prices, shares = data.F_log, data.prices, data.shares
    tickers, sector_map = data.tickers, universe.sector_map
    N = len(tickers)

    selected = _ordered(strategies)
    active_set = set(selected)
    need_var = bool(active_set & _VARIANCE_SOLVER_STRATEGIES)
    need_tc = "BL_Sample_TC" in active_set
    need_rob = "BL_Sample_Robust" in active_set
    need_ff = bool(active_set & _FF_STRATEGIES)
    need_bl_samp = bool(active_set & _BL_STRATEGIES)

    # Compile each parametric problem once, outside the rebalance loop.
    solver_var = solvers.build_portfolio_solver(
        N, risk_measure="variance", objective_type="utility",
        risk_aversion=config.delta_utility,
        min_weight=config.min_weight, max_weight=config.max_weight,
    ) if need_var else None
    solver_tc = solvers.build_solver_with_tc(
        N, risk_aversion=config.delta_utility, min_weight=config.min_weight,
        max_weight=config.max_weight, tc_rate=config.tc_rate,
    ) if need_tc else None
    solver_rob = solvers.build_robust_solver(
        N, risk_aversion=config.delta_utility, min_weight=config.min_weight,
        max_weight=config.max_weight, kappa=config.kappa_robust,
    ) if need_rob else None

    rets: dict[str, list[float]] = {n: [] for n in selected}
    wlog: dict[str, list[np.ndarray]] = {n: [] for n in selected}
    rebal_dates: list[pd.Timestamp] = []
    daily_dates: list[pd.Timestamp] = []
    x_prev_tc = np.ones(N) / N
    w_eq = benchmarks.equal_weight_weights(N)

    for i in range(config.lookback, len(R_log), config.rebalance_freq):
        ym = R_log.index[i].strftime("%Y-%m")
        R_win = R_log.iloc[i - config.lookback:i]
        F_win = F_log.iloc[i - config.lookback:i]

        # --- Moments: estimate in log space, project to arithmetic. ---
        mu_log = R_win.mean().values * TRADING_DAYS
        V_log_samp = R_win.cov().values * TRADING_DAYS
        mu_arith, V_samp = lognormal_to_arithmetic(mu_log, V_log_samp)

        V_ff = None
        if need_ff:
            B, V_factors, D_diag = fama_french_covariance(R_win.values, F_win.values)
            V_log_ff = (B @ V_factors @ B.T + np.diag(D_diag)) * TRADING_DAYS
            _, V_ff = lognormal_to_arithmetic(mu_log, V_log_ff)

        # NOTE: positional indexing into `prices`, whose calendar is longer than
        # R_log's (R_log drops the first day, then both are intersected with the
        # factor calendar). Preserved as-is because the published results depend
        # on it; `prices.loc[R_log.index[i - 1]]` is the date-exact form.
        w_mkt = benchmarks.market_cap_weights(prices.iloc[i - 1].values, shares)

        # --- Views for this month. ---
        active = filter_by_confidence(views_db.get(ym, []), config.min_view_confidence)
        if perturbation is not None:
            active = perturb_views(active, **perturbation)

        # --- Expected returns (only what the selected strategies need). ---
        mu_bl_samp = bl.posterior_mean(
            V_samp, w_mkt, active, sector_map, tickers,
            delta=config.delta_capm, tau=config.tau) if need_bl_samp else None
        mu_bl_ff = bl.posterior_mean(
            V_ff, w_mkt, active, sector_map, tickers,
            delta=config.delta_capm, tau=config.tau) if "BL_FF" in active_set else None
        mu_capm_samp = (bl.equilibrium_prior(V_samp, w_mkt, config.delta_capm)
                        if "CAPM_Sample" in active_set else None)
        mu_capm_ff = (bl.equilibrium_prior(V_ff, w_mkt, config.delta_capm)
                      if "CAPM_FF" in active_set else None)

        # BL posterior covariance of the mean -> robust uncertainty ellipsoid.
        if need_rob:
            if active:
                P, _, Om = bl.construct_view_matrices(
                    active, sector_map, tickers, V_samp, config.tau)
                Sigma_post = bl.posterior_cov_of_mean(V_samp, P, Om, config.tau)
            else:
                Sigma_post = config.tau * V_samp

        # --- Solve. ---
        w: dict[str, np.ndarray] = {}
        if "Sample_Sample" in active_set:
            w["Sample_Sample"], _, _ = solver_var(mu_arith, V_samp, model_name="SS", curr_date=ym)
        if "CAPM_FF" in active_set:
            w["CAPM_FF"], _, _ = solver_var(mu_capm_ff, V_ff, model_name="CFF", curr_date=ym)
        if "BL_FF" in active_set:
            w["BL_FF"], _, _ = solver_var(mu_bl_ff, V_ff, model_name="BFF", curr_date=ym)
        if "CAPM_Sample" in active_set:
            w["CAPM_Sample"], _, _ = solver_var(mu_capm_samp, V_samp, model_name="CS", curr_date=ym)
        if "BL_Sample" in active_set:
            w["BL_Sample"], _, _ = solver_var(mu_bl_samp, V_samp, model_name="BS", curr_date=ym)
        if "EqualWeight" in active_set:
            w["EqualWeight"] = w_eq
        if "MarketCap" in active_set:
            w["MarketCap"] = w_mkt
        if "GMVP" in active_set:
            w["GMVP"] = benchmarks.gmvp_weights(V_samp, max_weight=config.max_weight)
        if "RiskParity" in active_set:
            w["RiskParity"] = benchmarks.risk_parity_weights(V_samp)

        tc_paid = 0.0
        if "BL_Sample_TC" in active_set:
            w["BL_Sample_TC"], tc_paid = solver_tc(mu_bl_samp, V_samp, x_prev_tc)
            x_prev_tc = w["BL_Sample_TC"]
        if "BL_Sample_Robust" in active_set:
            w["BL_Sample_Robust"] = solver_rob(mu_bl_samp, V_samp, Sigma_post)

        # --- Hold the weights and record realized out-of-sample returns. ---
        end = min(i + config.rebalance_freq, len(R_log))
        out_dates = R_log.index[i:end]
        R_out = R_simple.loc[out_dates]
        daily_dates.extend(out_dates)
        rebal_dates.append(R_log.index[i])

        for name in selected:
            r = R_out.dot(w[name]).values.copy()
            if name == "BL_Sample_TC":
                r[0] -= tc_paid          # charge the round-trip cost on day one
            rets[name].extend(r)
            wlog[name].append(w[name])

        if verbose and (i // config.rebalance_freq) % 12 == 0:
            print(f"  ... processed {ym}")

    return BacktestResult(
        returns={n: pd.Series(rets[n], index=daily_dates) for n in selected},
        weights={n: pd.DataFrame(np.array(wlog[n]), index=rebal_dates, columns=tickers)
                 for n in selected},
    )


def run_target_matched_backtest(
    data: MarketData,
    universe: Universe,
    config: BacktestConfig,
    views_db: ViewsDB,
    target_factor: float = 0.5,
    verbose: bool = True,
) -> dict:
    """Variance vs CVaR under a matched return floor.

    Comparing risk measures inside a utility objective is misleading: variance
    is in squared-return units and CVaR in absolute-return units, so a shared
    ``delta`` implies wildly different risk budgets. Instead both solvers face
    the identical constraint ``mu_BL' x >= target_factor * max(mu_BL)`` each
    month and minimize their own risk measure. Any difference in tail behavior
    is then attributable to the risk measure rather than to aggressiveness.

    Parameters
    ----------
    target_factor : float
        Return floor as a fraction of that month's ``max(mu_BL)``. At 0.5 the
        floor is near the median asset's expected return -- feasible in almost
        every window.

    Returns
    -------
    dict
        ``returns_var``, ``returns_cvar`` (Series); ``weights_var``,
        ``weights_cvar`` (DataFrames); ``n_infeasible_var``,
        ``n_infeasible_cvar``, ``n_rebalances`` (ints). Infeasible windows fall
        back to market-cap weights for **both** solvers, keeping the comparison
        symmetric.
    """
    R_log, R_simple = data.R_log, data.R_simple
    prices, shares, tickers = data.prices, data.shares, data.tickers
    N = len(tickers)

    solver_var = solvers.build_target_return_solver(
        N, "variance", min_weight=config.min_weight, max_weight=config.max_weight)
    solver_cvar = solvers.build_target_return_solver(
        N, "cvar", alpha=config.alpha_cvar, S_scenarios=config.lookback,
        min_weight=config.min_weight, max_weight=config.max_weight)

    var_rets, cvar_rets, daily_idx = [], [], []
    var_w, cvar_w, rebal_idx = [], [], []
    n_inf_var = n_inf_cvar = 0

    for i in range(config.lookback, len(R_log), config.rebalance_freq):
        ym = R_log.index[i].strftime("%Y-%m")
        R_win = R_log.iloc[i - config.lookback:i]
        mu_log = R_win.mean().values * TRADING_DAYS
        V_log = R_win.cov().values * TRADING_DAYS
        _, V_samp = lognormal_to_arithmetic(mu_log, V_log)
        w_mkt = benchmarks.market_cap_weights(prices.iloc[i - 1].values, shares)
        active = filter_by_confidence(views_db.get(ym, []), config.min_view_confidence)
        mu_bl = bl.posterior_mean(V_samp, w_mkt, active, universe.sector_map, tickers,
                                  delta=config.delta_capm, tau=config.tau)
        target = target_factor * float(mu_bl.max())

        w_v = solver_var(mu_bl, V_samp, target)
        w_c = solver_cvar(mu_bl, V_samp, target, scenarios=R_win.values)
        if w_v is None:
            w_v, n_inf_var = w_mkt, n_inf_var + 1
        if w_c is None:
            w_c, n_inf_cvar = w_mkt, n_inf_cvar + 1

        end = min(i + config.rebalance_freq, len(R_log))
        out_dates = R_log.index[i:end]
        R_out = R_simple.loc[out_dates]
        daily_idx.extend(out_dates)
        rebal_idx.append(R_log.index[i])
        var_rets.extend(R_out.dot(w_v).values)
        cvar_rets.extend(R_out.dot(w_c).values)
        var_w.append(w_v)
        cvar_w.append(w_c)

    if verbose:
        print(f"Target-matched comparison: target = {target_factor} * max(mu_BL) per rebalance")
        print(f"Infeasible windows -- variance: {n_inf_var}, CVaR: {n_inf_cvar} "
              f"(out of {len(rebal_idx)})")

    return dict(
        returns_var=pd.Series(var_rets, index=daily_idx),
        returns_cvar=pd.Series(cvar_rets, index=daily_idx),
        weights_var=pd.DataFrame(np.array(var_w), index=rebal_idx, columns=tickers),
        weights_cvar=pd.DataFrame(np.array(cvar_w), index=rebal_idx, columns=tickers),
        n_infeasible_var=n_inf_var,
        n_infeasible_cvar=n_inf_cvar,
        n_rebalances=len(rebal_idx),
    )


def run_shrinkage_backtest(
    data: MarketData,
    universe: Universe,
    config: BacktestConfig,
    views_db: ViewsDB,
    lam_fixed: float | None = None,
    lam_cv_grid: Sequence[float] | None = None,
    target: str = "diag",
    n_cv_splits: int = 3,
    verbose: bool = False,
) -> tuple[pd.Series, pd.DataFrame, list[float]]:
    """BL+Sample with covariance shrinkage, at fixed or CV-selected intensity.

    Shrinkage is applied to ``Sigma`` **before** the Black-Litterman update, so
    the shrunk matrix serves as both the BL prior covariance and the optimizer's
    risk model -- consistent, and it lets ``lambda`` influence the posterior mean
    as well as the risk term.

    Parameters
    ----------
    lam_fixed : float, optional
        A single intensity applied at every rebalance.
    lam_cv_grid : sequence of float, optional
        Candidates; walk-forward CV picks one per rebalance from data strictly
        preceding it. Exactly one of ``lam_fixed`` / ``lam_cv_grid`` is required.
    target : {'diag', 'identity'}
        Shrinkage target.

    Returns
    -------
    (returns, weights, lambdas_used) : tuple
        Daily returns, rebalance weights, and the intensity used at each
        rebalance (constant when ``lam_fixed`` is given).

    Raises
    ------
    ValueError
        If both or neither of ``lam_fixed`` and ``lam_cv_grid`` are supplied.
    """
    if (lam_fixed is None) == (lam_cv_grid is None):
        raise ValueError("Pass exactly one of lam_fixed or lam_cv_grid")

    R_log, R_simple = data.R_log, data.R_simple
    prices, shares, tickers = data.prices, data.shares, data.tickers
    N = len(tickers)

    solver_var = solvers.build_portfolio_solver(
        N, risk_measure="variance", objective_type="utility",
        risk_aversion=config.delta_utility,
        min_weight=config.min_weight, max_weight=config.max_weight,
    )

    rets, wlog, daily_dates, rebal_dates, lambdas = [], [], [], [], []

    for i in range(config.lookback, len(R_log), config.rebalance_freq):
        ym = R_log.index[i].strftime("%Y-%m")
        R_win = R_log.iloc[i - config.lookback:i]
        R_simple_win = R_simple.iloc[i - config.lookback:i]

        mu_log = R_win.mean().values * TRADING_DAYS
        V_log = R_win.cov().values * TRADING_DAYS
        _, V_samp = lognormal_to_arithmetic(mu_log, V_log)
        w_mkt = benchmarks.market_cap_weights(prices.iloc[i - 1].values, shares)
        active = filter_by_confidence(views_db.get(ym, []), config.min_view_confidence)

        if lam_fixed is not None:
            lam = float(lam_fixed)
        else:
            # Bind this rebalance's w_mkt/active as defaults: the closure must
            # not read whatever the loop variables happen to hold when the CV
            # routine calls it.
            def mu_est(_R_train, V_for_bl, *, w_mkt=w_mkt, active=active):
                """BL posterior against the candidate shrunk prior covariance."""
                return bl.posterior_mean(V_for_bl, w_mkt, active,
                                         universe.sector_map, tickers,
                                         delta=config.delta_capm, tau=config.tau)

            lam = walk_forward_cv_lambda(
                R_win, R_simple_win, mu_estimator=mu_est,
                lambda_grid=lam_cv_grid, n_splits=n_cv_splits,
                initial_train_frac=0.5, risk_aversion=config.delta_utility,
                min_weight=config.min_weight, max_weight=config.max_weight,
                target=target,
            )["best_lambda"]

        V_shrunk = shrink_covariance(V_samp, lam, target=target)
        mu_bl = bl.posterior_mean(V_shrunk, w_mkt, active, universe.sector_map,
                                  tickers, delta=config.delta_capm, tau=config.tau)
        w, _, _ = solver_var(mu_bl, V_shrunk, model_name="BL_shrunk", curr_date=ym)

        end = min(i + config.rebalance_freq, len(R_log))
        out_dates = R_log.index[i:end]
        daily_dates.extend(out_dates)
        rebal_dates.append(R_log.index[i])
        rets.extend(R_simple.loc[out_dates].dot(w).values)
        wlog.append(w)
        lambdas.append(lam)

        if verbose and (i // config.rebalance_freq) % 12 == 0:
            print(f"  ... {ym} (lambda={lam:.3f})")

    return (
        pd.Series(rets, index=daily_dates),
        pd.DataFrame(np.array(wlog), index=rebal_dates, columns=tickers),
        lambdas,
    )
