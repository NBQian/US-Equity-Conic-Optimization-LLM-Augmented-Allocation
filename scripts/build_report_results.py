#!/usr/bin/env python
"""Regenerate every table in the report from one reproducible run.

All performance figures use the corrected conventions:

* **Sharpe and Sortino are excess of the realized daily risk-free rate** (the
  Fama-French ``RF`` series), not gross.
* **Annualized return is the realized CAGR**, not the compounded arithmetic mean.

Writes CSVs to ``reports/results/`` plus ``headline_scalars.json``, which the
LaTeX source reads so that no number is transcribed by hand.

Usage
-----
    python scripts/build_report_results.py
    python scripts/build_report_results.py --skip stress shrinkage
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pfopt import DEFAULT_CONFIG, DEFAULT_UNIVERSE, load_market_data  # noqa: E402
from pfopt.backtest import (  # noqa: E402
    run_backtest,
    run_shrinkage_backtest,
    run_target_matched_backtest,
)
from pfopt.benchmarks import market_cap_weights  # noqa: E402
from pfopt.black_litterman import posterior_mean  # noqa: E402
from pfopt.frontier import variance_vs_cvar_frontier  # noqa: E402
from pfopt.inference import bootstrap_sharpe_diff, sharpe_diff_test  # noqa: E402
from pfopt.metrics import annualized_sharpe, compute_metrics, metrics_table  # noqa: E402
from pfopt.moments import lognormal_to_arithmetic  # noqa: E402
from pfopt.views import filter_by_confidence, load_views  # noqa: E402

SIGNIFICANCE_PAIRS = [
    ("BL_Sample", "CAPM_Sample"), ("BL_FF", "CAPM_FF"),
    ("BL_Sample", "BL_FF"), ("BL_Sample", "EqualWeight"),
    ("BL_Sample", "GMVP"), ("BL_Sample", "RiskParity"),
    ("BL_Sample", "MarketCap"), ("BL_Sample", "BL_Sample_TC"),
    ("BL_Sample", "BL_Sample_Robust"),
]
# 0.4 and 0.6 added: the original grid jumped 0.3 -> 0.5, so it could not
# resolve where the curve crosses the equal-weight benchmark.
FLIP_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0]
STRESS_TRIALS = 5
KAPPA_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
LAMBDA_FIXED = [0.0, 0.05, 0.1, 0.2, 0.4, 0.7]
LAMBDA_CV = [0.0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.7]
SENSITIVITY_GRID = {
    "delta_utility": [0.5, 1.0, 2.0, 5.0],
    "max_weight": [0.15, 0.30, 0.50, 1.00],
    "lookback": [126, 189, 252, 378, 504],
    "kappa_robust": [0.0, 0.5, 1.0, 1.5, 2.0, 3.0],
}
N_BOOT = 2000
BLOCK_LEN = 21


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=REPO_ROOT / "reports" / "results")
    p.add_argument("--cache", type=Path, default=REPO_ROOT / "data" / "cache")
    p.add_argument("--skip", nargs="*", default=[],
                   choices=["significance", "stress", "kappa", "sensitivity",
                            "shrinkage", "cvar"])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    data = load_market_data(DEFAULT_UNIVERSE, DEFAULT_CONFIG,
                            cache_dir=args.cache, verbose=True)
    views = load_views()
    rf = data.rf_daily                      # excess returns use the realized path
    uni, cfg = DEFAULT_UNIVERSE, DEFAULT_CONFIG
    scalars: dict = {
        "n_assets": uni.n_assets,
        "n_sectors": len(uni.sectors),
        "n_trading_days": len(data),
        "start": str(data.R_log.index[0].date()),
        "end": str(data.R_log.index[-1].date()),
        "n_views": sum(len(v) for v in views.values()),
        "n_view_months": len(views),
        "lookback": cfg.lookback,
        "rebalance_freq": cfg.rebalance_freq,
        "max_weight": cfg.max_weight,
        "mean_rf_annualized": float(rf.mean() * 252),
    }

    # ---------------- 1. Headline ----------------
    print("\n=== Headline backtest ===")
    result = run_backtest(data, uni, cfg, views, verbose=True)
    table = metrics_table(
        [compute_metrics(result[s], result.weights[s], name=s, rf=rf)
         for s in result.strategies],
        arithmetic=True,
    ).sort_values("Sharpe", ascending=False)
    table.to_csv(args.out / "headline_metrics.csv")
    pd.DataFrame(result.returns).to_csv(args.out / "daily_returns.csv")
    print(table.to_string())

    scalars["n_oos_days"] = int(table["N"].iloc[0])
    scalars["n_rebalances"] = int(len(result.weights["BL_Sample"]))
    for s in ("BL_Sample", "BL_Sample_Robust", "EqualWeight", "GMVP",
              "CAPM_Sample", "BL_FF", "CAPM_FF", "RiskParity", "MarketCap",
              "BL_Sample_TC", "Sample_Sample"):
        scalars[f"sharpe_{s}"] = float(table.loc[s, "Sharpe"])
        scalars[f"cagr_{s}"] = float(table.loc[s, "CAGR %"])
        scalars[f"maxdd_{s}"] = float(table.loc[s, "MaxDD %"])
        scalars[f"turnover_{s}"] = float(table.loc[s, "AvgTurnover %"])
    scalars["gross_sharpe_BL_Sample"] = float(
        annualized_sharpe(result["BL_Sample"], rf=0.0))

    # ---------------- 2. Significance ----------------
    if "significance" not in args.skip:
        print("\n=== Sharpe difference tests ===")
        rows = []
        for a, b in SIGNIFICANCE_PAIRS:
            jk = sharpe_diff_test(result[a], result[b], rf=rf)
            bt = bootstrap_sharpe_diff(result[a], result[b], n_boot=N_BOOT,
                                       block_len=BLOCK_LEN, rf=rf)
            rows.append({
                "strategy_a": a, "strategy_b": b,
                "sharpe_a": round(jk["sharpe_1"], 3),
                "sharpe_b": round(jk["sharpe_2"], 3),
                "diff": round(jk["diff"], 3),
                "correlation": round(jk["correlation"], 3),
                "jk_z": round(jk["z_stat"], 3), "jk_p": round(jk["p_value"], 4),
                "boot_ci_lower": round(bt["ci_lower"], 3),
                "boot_ci_upper": round(bt["ci_upper"], 3),
                "boot_p": round(bt["p_value"], 4),
            })
        df = pd.DataFrame(rows)
        df.to_csv(args.out / "significance_tests.csv", index=False)
        print(df.to_string(index=False))
        for r in rows:
            key = f"{r['strategy_a']}_vs_{r['strategy_b']}"
            scalars[f"jk_p_{key}"] = r["jk_p"]
            scalars[f"boot_p_{key}"] = r["boot_p"]
            scalars[f"diff_{key}"] = r["diff"]

    # ---------------- 3. View-quality stress test ----------------
    if "stress" not in args.skip:
        print("\n=== View-quality stress test ===")
        rows = []
        for flip in FLIP_GRID:
            for trial in range(STRESS_TRIALS):
                res = run_backtest(
                    data, uni, cfg, views, strategies=["BL_Sample"], verbose=False,
                    perturbation=dict(flip_prob=flip, Q_noise_sd=0.0,
                                      conf_noise_sd=0.0,
                                      rng=np.random.default_rng(trial * 13 + int(flip * 100))),
                )
                rows.append({"flip_prob": flip, "trial": trial,
                             "sharpe": annualized_sharpe(res["BL_Sample"], rf=rf)})
            m = np.mean([r["sharpe"] for r in rows if r["flip_prob"] == flip])
            print(f"  flip={flip:.1f}  mean Sharpe={m:.3f}")
        raw = pd.DataFrame(rows)
        raw.to_csv(args.out / "stress_test_raw.csv", index=False)
        agg = raw.groupby("flip_prob")["sharpe"].agg(["mean", "std", "min", "max"])
        agg.to_csv(args.out / "stress_test.csv")

        # Where does the curve cross the equal-weight hurdle?
        eq = scalars["sharpe_EqualWeight"]
        below = agg[agg["mean"] < eq]
        scalars["stress_crossing_flip"] = (float(below.index[0])
                                           if len(below) else None)
        above = agg[agg["mean"] >= eq]
        scalars["stress_last_above"] = float(above.index[-1]) if len(above) else None

    # ---------------- 4. Robust kappa sweep ----------------
    if "kappa" not in args.skip:
        print("\n=== Robust SOCP kappa sweep ===")
        rows = []
        for k in KAPPA_GRID:
            res = run_backtest(data, uni, cfg.with_(kappa_robust=k), views,
                               strategies=["BL_Sample_Robust"], verbose=False)
            s = res["BL_Sample_Robust"]
            cum = (1 + s).cumprod()
            rows.append({"kappa": k, "sharpe": annualized_sharpe(s, rf=rf),
                         "max_dd": float((cum / cum.cummax() - 1).min())})
            print(f"  kappa={k:.1f}  Sharpe={rows[-1]['sharpe']:.3f}  "
                  f"maxDD={rows[-1]['max_dd']:.2%}")
        df = pd.DataFrame(rows)
        df.to_csv(args.out / "kappa_sweep.csv", index=False)
        peak = df.loc[df["sharpe"].idxmax()]
        scalars["kappa_peak"] = float(peak["kappa"])
        scalars["kappa_peak_sharpe"] = float(peak["sharpe"])
        scalars["kappa_maxdd_at_0"] = float(df.loc[df.kappa == 0, "max_dd"].iloc[0] * 100)
        scalars["kappa_maxdd_at_5"] = float(df.loc[df.kappa == 5, "max_dd"].iloc[0] * 100)

    # ---------------- 5. Sensitivity ----------------
    if "sensitivity" not in args.skip:
        print("\n=== Sensitivity analysis ===")
        max_lb = max(SENSITIVITY_GRID["lookback"])
        common_start = data.R_log.index[max_lb]
        scalars["sensitivity_start"] = str(common_start.date())
        rows = []
        for param, vals in SENSITIVITY_GRID.items():
            for v in vals:
                strat = "BL_Sample_Robust" if param == "kappa_robust" else "BL_Sample"
                res = run_backtest(data, uni, cfg.with_(**{param: v}), views,
                                   strategies=[strat], verbose=False)
                ret = res[strat]
                ret = ret.loc[ret.index >= common_start]
                sr = annualized_sharpe(ret, rf=rf)
                rows.append({"parameter": param, "value": v, "sharpe": sr,
                             "strategy": strat, "n_obs": len(ret)})
                print(f"  {param}={v}: Sharpe={sr:.3f}")
        df = pd.DataFrame(rows)
        df.to_csv(args.out / "sensitivity.csv", index=False)
        scalars["sensitivity_default_sharpe"] = float(
            df.query("parameter == 'max_weight' and value == 0.30")["sharpe"].iloc[0])
        scalars["sensitivity_robust_default_sharpe"] = float(
            df.query("parameter == 'kappa_robust' and value == 1.5")["sharpe"].iloc[0])

    # ---------------- 6. Variance vs CVaR ----------------
    if "cvar" not in args.skip:
        print("\n=== Target-return-matched variance vs CVaR ===")
        tm = run_target_matched_backtest(data, uni, cfg, views,
                                         target_factor=0.5, verbose=True)
        tbl = metrics_table([
            compute_metrics(tm["returns_var"], tm["weights_var"],
                            name="Min-Variance @ target", rf=rf),
            compute_metrics(tm["returns_cvar"], tm["weights_cvar"],
                            name="Min-CVaR @ target", rf=rf),
            compute_metrics(result["BL_Sample"], result.weights["BL_Sample"],
                            name="BL+Sample (utility ref)", rf=rf),
        ])
        tbl.to_csv(args.out / "target_matched_cvar.csv")
        pd.DataFrame({"variance": tm["returns_var"],
                      "cvar": tm["returns_cvar"]}).to_csv(
            args.out / "target_matched_returns.csv")
        print(tbl.to_string())

        # Frontier disagreement on the most recent rolling window.
        i = len(data.R_log) - 1
        R_win = data.R_log.iloc[i - cfg.lookback:i]
        _, V_last = lognormal_to_arithmetic(R_win.mean().values * 252,
                                            R_win.cov().values * 252)
        w_mkt = market_cap_weights(data.prices.iloc[i - 1].values, data.shares)
        active = filter_by_confidence(
            views.get(data.R_log.index[i].strftime("%Y-%m"), []),
            cfg.min_view_confidence)
        mu_last = posterior_mean(V_last, w_mkt, active, uni.sector_map, data.tickers,
                                 delta=cfg.delta_capm, tau=cfg.tau)
        variance_vs_cvar_frontier(
            mu_last, V_last, R_win.values, alpha=cfg.alpha_cvar,
            n_targets=15, max_weight=cfg.max_weight
        ).to_csv(args.out / "cvar_frontier.csv", index=False)
        jk = sharpe_diff_test(tm["returns_var"], tm["returns_cvar"], rf=rf)
        bt = bootstrap_sharpe_diff(tm["returns_var"], tm["returns_cvar"],
                                   n_boot=N_BOOT, block_len=BLOCK_LEN, rf=rf)
        l1 = (tm["weights_var"] - tm["weights_cvar"]).abs().sum(axis=1)
        scalars.update({
            "cvar_sharpe_variance": round(jk["sharpe_1"], 3),
            "cvar_sharpe_cvar": round(jk["sharpe_2"], 3),
            "cvar_jk_p": round(jk["p_value"], 3),
            "cvar_boot_p": round(bt["p_value"], 3),
            "cvar_boot_ci": [round(bt["ci_lower"], 3), round(bt["ci_upper"], 3)],
            "cvar_maxdd_variance": float(tbl.loc["Min-Variance @ target", "MaxDD %"]),
            "cvar_maxdd_cvar": float(tbl.loc["Min-CVaR @ target", "MaxDD %"]),
            "cvar_mean_l1": round(float(l1.mean()), 3),
            "cvar_frac_l1_below_0p1": round(float((l1 < 0.1).mean()), 4),
            "cvar_n_infeasible": int(tm["n_infeasible_var"]),
            "cvar_n_rebalances": int(tm["n_rebalances"]),
        })

    # ---------------- 7. Shrinkage ----------------
    if "shrinkage" not in args.skip:
        print("\n=== Covariance shrinkage ===")
        rows = []
        fixed = {}
        for lam in LAMBDA_FIXED:
            s, w, _ = run_shrinkage_backtest(data, uni, cfg, views, lam_fixed=lam)
            fixed[lam] = (s, w)
            m = compute_metrics(s, w, name=f"lambda={lam}", rf=rf)
            rows.append({"lambda": lam, "CAGR %": round(m.ann_return * 100, 2),
                         "Ann.Vol %": round(m.ann_vol * 100, 2),
                         "Sharpe": round(m.sharpe, 3),
                         "MaxDD %": round(m.max_drawdown * 100, 2),
                         "Turnover %": round(m.avg_turnover * 100, 1)})
            print(f"  lambda={lam:.2f}  Sharpe={m.sharpe:.3f}")
        pd.DataFrame(rows).set_index("lambda").to_csv(
            args.out / "shrinkage_fixed_lambda.csv")

        print("  running walk-forward CV...")
        ret_cv, w_cv, lams = run_shrinkage_backtest(
            data, uni, cfg, views, lam_cv_grid=LAMBDA_CV, n_cv_splits=3)
        m_cv = compute_metrics(ret_cv, w_cv, name="CV", rf=rf)
        pd.DataFrame({"rebalance": w_cv.index, "lambda": lams}).to_csv(
            args.out / "shrinkage_cv_path.csv", index=False)
        pd.DataFrame({"lambda_0": fixed[0.0][0], "lambda_0p4": fixed[0.4][0],
                      "cv_tuned": ret_cv}).to_csv(
            args.out / "shrinkage_returns.csv")
        jk = sharpe_diff_test(ret_cv, fixed[0.0][0], rf=rf)
        bt = bootstrap_sharpe_diff(ret_cv, fixed[0.0][0], n_boot=N_BOOT,
                                   block_len=BLOCK_LEN, rf=rf)
        scalars.update({
            "shrink_best_fixed_lambda": float(
                min(rows, key=lambda r: -r["Sharpe"])["lambda"]),
            "shrink_cv_sharpe": round(m_cv.sharpe, 3),
            "shrink_cv_maxdd": round(m_cv.max_drawdown * 100, 2),
            "shrink_cv_vs_zero_diff": round(jk["diff"], 3),
            "shrink_cv_vs_zero_jk_p": round(jk["p_value"], 3),
            "shrink_cv_vs_zero_boot_p": round(bt["p_value"], 3),
            "shrink_cv_frac_zero": round(float(np.mean(np.array(lams) == 0.0)), 4),
            "shrink_cv_frac_max": round(float(np.mean(np.array(lams) == 0.7)), 4),
        })
        print(f"  CV Sharpe={m_cv.sharpe:.3f} vs lambda=0 "
              f"({jk['diff']:+.3f}, p={jk['p_value']:.3f})")

    scalars["runtime_seconds"] = round(time.perf_counter() - t_start, 1)
    with open(args.out / "headline_scalars.json", "w", encoding="utf-8") as fh:
        json.dump(scalars, fh, indent=2, sort_keys=True)
    print(f"\nWrote {args.out / 'headline_scalars.json'} "
          f"({len(scalars)} values) in {scalars['runtime_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
