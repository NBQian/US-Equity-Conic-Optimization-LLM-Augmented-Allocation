#!/usr/bin/env python
"""Optimization diagnostics: conic structure, solver performance, and duality.

Produces the three exhibits that describe the *optimizer* rather than the
strategy:

1. ``problem_profiles.csv`` -- post-canonicalization size and cone structure of
   each formulation.
2. ``warm_start_benchmark.csv`` -- parametric reuse vs rebuilding per solve.
3. ``shadow_prices.csv`` -- per-rebalance duals on the budget and box
   constraints, plus binding-set counts.

Usage
-----
    python scripts/run_diagnostics.py
    python scripts/run_diagnostics.py --caps 0.15 0.30 0.50 1.00
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pfopt import DEFAULT_CONFIG, DEFAULT_UNIVERSE, load_market_data  # noqa: E402
from pfopt.benchmarks import market_cap_weights  # noqa: E402
from pfopt.black_litterman import posterior_mean  # noqa: E402
from pfopt.diagnostics import (  # noqa: E402
    benchmark_warm_start,
    build_diagnostic_solver,
    profile_problem,
)
from pfopt.moments import lognormal_to_arithmetic  # noqa: E402
from pfopt.views import filter_by_confidence, load_views  # noqa: E402

TRADING_DAYS = 252
DEFAULT_CAPS = (0.15, 0.30, 0.50, 1.00)


def collect_rebalance_inputs(data, universe, config, views):
    """Rebuild the (mu_BL, Sigma) pair the optimizer faces at each rebalance."""
    R_log, prices, shares = data.R_log, data.prices, data.shares
    tickers = data.tickers
    mus, Vs, dates = [], [], []
    for i in range(config.lookback, len(R_log), config.rebalance_freq):
        ym = R_log.index[i].strftime("%Y-%m")
        R_win = R_log.iloc[i - config.lookback:i]
        _, V = lognormal_to_arithmetic(R_win.mean().values * TRADING_DAYS,
                                       R_win.cov().values * TRADING_DAYS)
        w_mkt = market_cap_weights(prices.iloc[i - 1].values, shares)
        active = filter_by_confidence(views.get(ym, []), config.min_view_confidence)
        mus.append(posterior_mean(V, w_mkt, active, universe.sector_map, tickers,
                                  delta=config.delta_capm, tau=config.tau))
        Vs.append(V)
        dates.append(R_log.index[i])
    return mus, Vs, dates


def exhibit_problem_profiles(N: int, S: int, config, out: Path) -> None:
    """Canonicalized size and cone structure of each formulation."""
    print("\n=== Problem profiles ===")
    x = cp.Variable(N)
    mu_p = cp.Parameter(N, value=np.zeros(N))
    L_p = cp.Parameter((N, N), value=np.eye(N))
    box = [cp.sum(x) == 1, x >= config.min_weight, x <= config.max_weight]

    quad = cp.sum_squares(L_p.T @ x)
    profiles = [
        profile_problem(
            cp.Problem(cp.Maximize(mu_p @ x - (config.delta_utility / 2) * quad), box),
            "Mean-variance utility (QP)"),
        profile_problem(
            cp.Problem(cp.Minimize(quad), [*box, mu_p @ x >= 0.10]),
            "Min-variance @ target (QP)"),
    ]

    L_unc = cp.Parameter((N, N), value=np.eye(N))
    profiles.append(profile_problem(
        cp.Problem(cp.Maximize(mu_p @ x
                               - config.kappa_robust * cp.norm(L_unc.T @ x, 2)
                               - (config.delta_utility / 2) * quad), box),
        "Robust mean-variance (SOCP)"))

    z, gamma = cp.Variable(S), cp.Variable(1)
    R_p = cp.Parameter((S, N), value=np.zeros((S, N)))
    cvar = gamma + (1.0 / ((1 - config.alpha_cvar) * S)) * cp.sum(z)
    profiles.append(profile_problem(
        cp.Problem(cp.Minimize(cvar), [*box, z >= 0, z >= -R_p @ x - gamma]),
        "Min-CVaR (LP)"))

    trade = x - cp.Parameter(N, value=np.ones(N) / N)
    profiles.append(profile_problem(
        cp.Problem(cp.Maximize(mu_p @ x - (config.delta_utility / 2) * quad
                               - config.tc_rate * cp.norm(trade, 1)), box),
        "Mean-variance + L1 costs (QP)"))

    df = pd.DataFrame([p.as_row() for p in profiles])
    df.to_csv(out / "problem_profiles.csv", index=False)
    print(df.to_string(index=False))


def exhibit_warm_start(mus, Vs, config, out: Path) -> None:
    """Does compiling once actually pay?"""
    print("\n=== Warm-start / parametric-reuse benchmark ===")
    df = benchmark_warm_start(mus, Vs, risk_aversion=config.delta_utility,
                              min_weight=config.min_weight,
                              max_weight=config.max_weight)
    df.to_csv(out / "warm_start_benchmark.csv", index=False)
    print(df.to_string(index=False))
    print(f"\nBoth modes agree to {df['max_weight_deviation'].iloc[0]:.2e} in max weight,"
          " so the comparison is between equivalent computations.")


def exhibit_shadow_prices(mus, Vs, dates, config, caps, out: Path) -> None:
    """Which constraints bind, and what does the position cap cost?"""
    print("\n=== Constraint duals / shadow prices ===")
    rows = []
    for cap in caps:
        solve = build_diagnostic_solver(len(mus[0]), risk_aversion=config.delta_utility,
                                        min_weight=config.min_weight, max_weight=cap)
        for date, mu, V in zip(dates, mus, Vs, strict=True):
            duals, rec = solve(mu, V)
            rows.append({
                "date": date, "max_weight": cap,
                "budget_dual": duals.budget_dual,
                "n_at_cap": duals.n_at_upper,
                "n_at_floor": duals.n_at_lower,
                "cap_shadow_total": duals.total_cap_shadow_price,
                "cap_shadow_max": duals.max_cap_shadow_price,
                "objective": rec.objective,
                "iterations": rec.iterations,
                "solve_ms": rec.solve_time * 1000,
            })
    df = pd.DataFrame(rows)
    df.to_csv(out / "shadow_prices.csv", index=False)

    summary = df.groupby("max_weight").agg(
        mean_budget_dual=("budget_dual", "mean"),
        mean_n_at_cap=("n_at_cap", "mean"),
        mean_n_at_floor=("n_at_floor", "mean"),
        mean_cap_shadow=("cap_shadow_total", "mean"),
        max_cap_shadow=("cap_shadow_max", "max"),
        mean_objective=("objective", "mean"),
        mean_iters=("iterations", "mean"),
        mean_solve_ms=("solve_ms", "mean"),
    ).round(4)
    summary.to_csv(out / "shadow_prices_summary.csv")
    print(summary.to_string())
    print(f"\n{len(df)} solves across {len(caps)} cap levels x {len(dates)} rebalances.")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--caps", nargs="+", type=float, default=list(DEFAULT_CAPS))
    p.add_argument("--out", type=Path, default=REPO_ROOT / "reports" / "results")
    p.add_argument("--cache", type=Path, default=REPO_ROOT / "data" / "cache")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    data = load_market_data(DEFAULT_UNIVERSE, DEFAULT_CONFIG,
                            cache_dir=args.cache, verbose=True)
    views = load_views()
    mus, Vs, dates = collect_rebalance_inputs(data, DEFAULT_UNIVERSE,
                                              DEFAULT_CONFIG, views)
    print(f"Collected optimizer inputs for {len(mus)} rebalances.")

    exhibit_problem_profiles(DEFAULT_UNIVERSE.n_assets, DEFAULT_CONFIG.lookback,
                             DEFAULT_CONFIG, args.out)
    exhibit_warm_start(mus, Vs, DEFAULT_CONFIG, args.out)
    exhibit_shadow_prices(mus, Vs, dates, DEFAULT_CONFIG, args.caps, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
