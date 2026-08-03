#!/usr/bin/env python
"""Reproduce the headline backtest and write results to CSV.

Usage
-----
    python scripts/run_backtest.py                       # headline, all strategies
    python scripts/run_backtest.py --strategies BL_Sample EqualWeight
    python scripts/run_backtest.py --sweep kappa         # robust uncertainty sweep
    python scripts/run_backtest.py --sweep stress        # view-quality stress test
    python scripts/run_backtest.py --all                 # everything the report reports

Results land in ``results/`` (git-ignored) by default. Market data is cached to
``data/cache/`` on first run, so subsequent runs need no network.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pfopt import DEFAULT_CONFIG, DEFAULT_UNIVERSE, load_market_data  # noqa: E402
from pfopt.backtest import ALL_STRATEGIES, run_backtest  # noqa: E402
from pfopt.inference import bootstrap_sharpe_diff, sharpe_diff_test  # noqa: E402
from pfopt.metrics import annualized_sharpe, compute_metrics, metrics_table  # noqa: E402
from pfopt.views import load_views  # noqa: E402

SIGNIFICANCE_PAIRS = [
    ("BL_Sample", "CAPM_Sample"), ("BL_Sample", "BL_FF"),
    ("BL_Sample", "EqualWeight"), ("BL_Sample", "GMVP"),
    ("BL_Sample", "RiskParity"), ("BL_Sample", "MarketCap"),
    ("BL_Sample", "BL_Sample_TC"), ("BL_Sample", "BL_Sample_Robust"),
    ("BL_FF", "CAPM_FF"),
]
KAPPA_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
FLIP_GRID = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
STRESS_TRIALS = 5


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--strategies", nargs="+", default=None,
                   choices=list(ALL_STRATEGIES),
                   help="Subset to run (default: all).")
    p.add_argument("--sweep", choices=["kappa", "stress"], default=None,
                   help="Run a parameter sweep instead of the headline backtest.")
    p.add_argument("--all", action="store_true",
                   help="Headline backtest plus every sweep.")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "results",
                   help="Output directory for CSVs.")
    p.add_argument("--cache", type=Path, default=REPO_ROOT / "data" / "cache",
                   help="Market-data cache directory.")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    verbose = not args.quiet

    data = load_market_data(DEFAULT_UNIVERSE, DEFAULT_CONFIG,
                            cache_dir=args.cache, verbose=verbose)
    views = load_views()

    if args.sweep == "kappa" and not args.all:
        _sweep_kappa(data, views, args.out, verbose)
        return 0
    if args.sweep == "stress" and not args.all:
        _sweep_stress(data, views, args.out, verbose)
        return 0

    _headline(data, views, args.strategies, args.out, verbose)
    if args.all:
        _sweep_kappa(data, views, args.out, verbose)
        _sweep_stress(data, views, args.out, verbose)
    return 0


def _headline(data, views, strategies, out: Path, verbose: bool) -> None:
    print("\n=== Headline backtest ===")
    result = run_backtest(data, DEFAULT_UNIVERSE, DEFAULT_CONFIG, views,
                          strategies=strategies, verbose=verbose)

    table = metrics_table([
        compute_metrics(result[s], weights_history=result.weights[s], name=s)
        for s in result.strategies
    ]).sort_values("Sharpe", ascending=False)
    table.to_csv(out / "headline_metrics.csv")
    print(table.to_string())

    pd.DataFrame(result.returns).to_csv(out / "daily_returns.csv")

    available = set(result.strategies)
    rows = []
    for a, b in SIGNIFICANCE_PAIRS:
        if {a, b} - available:
            continue
        jk = sharpe_diff_test(result[a], result[b])
        bt = bootstrap_sharpe_diff(result[a], result[b], n_boot=2000, block_len=21)
        rows.append({
            "strategy_a": a, "strategy_b": b,
            "sharpe_a": round(jk["sharpe_1"], 3), "sharpe_b": round(jk["sharpe_2"], 3),
            "diff": round(jk["diff"], 3), "jk_z": round(jk["z_stat"], 3),
            "jk_p": round(jk["p_value"], 4),
            "boot_ci_lower": round(bt["ci_lower"], 3),
            "boot_ci_upper": round(bt["ci_upper"], 3),
            "boot_p": round(bt["p_value"], 4),
        })
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(out / "significance_tests.csv", index=False)
        print("\n=== Sharpe difference tests ===")
        print(df.to_string(index=False))


def _sweep_kappa(data, views, out: Path, verbose: bool) -> None:
    print("\n=== Robust SOCP: kappa sweep ===")
    rows = []
    for k in KAPPA_GRID:
        res = run_backtest(data, DEFAULT_UNIVERSE, DEFAULT_CONFIG.with_(kappa_robust=k),
                           views, strategies=["BL_Sample_Robust"], verbose=False)
        s = res["BL_Sample_Robust"]
        cum = (1 + s).cumprod()
        rows.append({"kappa": k, "sharpe": annualized_sharpe(s),
                     "max_dd": float((cum / cum.cummax() - 1).min())})
        if verbose:
            print(f"  kappa={k:.1f}  sharpe={rows[-1]['sharpe']:.3f}  "
                  f"maxDD={rows[-1]['max_dd']:.2%}")
    pd.DataFrame(rows).to_csv(out / "kappa_sweep.csv", index=False)


def _sweep_stress(data, views, out: Path, verbose: bool) -> None:
    print("\n=== View-quality stress test ===")
    rows = []
    for flip in FLIP_GRID:
        for trial in range(STRESS_TRIALS):
            seed = trial * 13 + int(flip * 100)
            res = run_backtest(
                data, DEFAULT_UNIVERSE, DEFAULT_CONFIG, views,
                strategies=["BL_Sample"], verbose=False,
                perturbation=dict(flip_prob=flip, Q_noise_sd=0.0, conf_noise_sd=0.0,
                                  rng=np.random.default_rng(seed)),
            )
            rows.append({"flip_prob": flip, "trial": trial,
                         "sharpe": annualized_sharpe(res["BL_Sample"])})
        if verbose:
            mean = np.mean([r["sharpe"] for r in rows if r["flip_prob"] == flip])
            print(f"  flip_prob={flip:.1f}  mean sharpe={mean:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "stress_test_raw.csv", index=False)
    df.groupby("flip_prob")["sharpe"].agg(["mean", "std", "min", "max"]).to_csv(
        out / "stress_test.csv")


if __name__ == "__main__":
    raise SystemExit(main())
