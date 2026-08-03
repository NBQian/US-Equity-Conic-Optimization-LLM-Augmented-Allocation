#!/usr/bin/env python
"""Render the report's figures from committed results.

Reads ``reports/results/*.csv`` and writes the exhibits referenced by
``reports/report/main.tex``. Print-oriented: a single light surface, no dark
variant, and sized for a 1-inch-margin article page.

Usage
-----
    python scripts/make_report_figures.py
    python scripts/make_report_figures.py --out reports/report
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

# Pre-validated categorical slots; ink and chrome recede so the marks carry.
BLUE, ORANGE, AQUA, RED = "#2a78d6", "#eb6834", "#1baf7a", "#e34948"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SURFACE = "#ffffff"

HIGHLIGHT = {
    "BL_Sample": BLUE,
    "BL_Sample_Robust": AQUA,
    "EqualWeight": RED,
    "GMVP": ORANGE,
}
STRATEGY_ORDER = [
    "Sample_Sample", "CAPM_FF", "BL_FF", "CAPM_Sample", "BL_Sample",
    "EqualWeight", "MarketCap", "GMVP", "RiskParity",
    "BL_Sample_TC", "BL_Sample_Robust",
]


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
        "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "grid.color": GRID, "axes.grid": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 200, "savefig.bbox": "tight",
        "axes.titlesize": 11, "axes.titleweight": "600",
        "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8, "legend.frameon": False,
    })


def _tidy(*axes) -> None:
    for ax in axes:
        ax.grid(lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)


def _save(fig, out: Path, name: str) -> None:
    path = out / name
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path.relative_to(REPO_ROOT)}")


def _wealth_drawdown(series: dict, out: Path, name: str, title: str,
                     colors: dict | None = None, thin: bool = False) -> None:
    """Shared two-panel wealth-and-drawdown exhibit."""
    fig, (ax_w, ax_d) = plt.subplots(
        2, 1, figsize=(7.4, 5.6), sharex=True,
        gridspec_kw={"height_ratios": [3, 2]})
    for label, s in series.items():
        cum = (1 + s).cumprod()
        color = (colors or {}).get(label)
        emphasised = (not thin) or color is not None
        lw = 1.8 if emphasised else 0.9
        alpha = 1.0 if emphasised else 0.4
        ls = "--" if label == "EqualWeight" else "-"
        ax_w.plot(cum, label=label, color=color, lw=lw, alpha=alpha, ls=ls)
        ax_d.plot(cum / cum.cummax() - 1, color=color, lw=lw * 0.85,
                  alpha=alpha, ls=ls)
    ax_w.set_ylabel("Wealth multiplier")
    ax_w.set_title(title, loc="left", pad=8)
    ax_w.legend(loc="upper left", ncol=2, fontsize=7.5)
    ax_d.set_ylabel("Drawdown")
    ax_d.set_xlabel("Date")
    ax_d.set_title("Drawdown from running peak", loc="left", pad=6)
    _tidy(ax_w, ax_d)
    fig.tight_layout()
    _save(fig, out, name)


def fig_wealth_drawdown(res: Path, out: Path) -> None:
    df = pd.read_csv(res / "daily_returns.csv", index_col=0, parse_dates=True)
    ordered = {s: df[s] for s in STRATEGY_ORDER if s in df.columns}
    _wealth_drawdown(ordered, out, "fig_wealth_drawdown.png",
                     "Cumulative wealth, $1 invested at 2021-01",
                     colors=HIGHLIGHT, thin=True)


def fig_stress_test(res: Path, out: Path) -> None:
    df = pd.read_csv(res / "stress_test.csv")
    bench = pd.read_csv(res / "headline_metrics.csv").set_index("Strategy")["Sharpe"]
    style()
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    x, y, sd = df["flip_prob"], df["mean"], df["std"]
    ax.fill_between(x, y - sd, y + sd, color=BLUE, alpha=0.15, lw=0)
    ax.plot(x, y, color=BLUE, lw=2, marker="o", ms=6,
            markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3,
            label="BL + Sample, perturbed views")
    for label in ("EqualWeight", "GMVP"):
        ax.axhline(bench[label], color=MUTED, ls="--", lw=1, dashes=(4, 3))
        ax.text(1.005, bench[label], f"  {label} ({bench[label]:.2f})",
                transform=ax.get_yaxis_transform(), va="center", ha="left",
                fontsize=7.5, color=MUTED)
    ax.axvspan(0.4, 0.5, color=MUTED, alpha=0.10, lw=0)
    ax.annotate("crosses equal weight\nbetween 40% and 50%",
                xy=(0.45, bench["EqualWeight"]), xytext=(0.53, 1.42),
                fontsize=7.5, color=INK2,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xlabel("Fraction of view directions flipped")
    ax.set_ylabel("Sharpe ratio (excess)")
    ax.set_xticks(list(x))
    ax.set_xlim(-0.03, 1.03)
    ax.legend(loc="upper right")
    _tidy(ax)
    fig.tight_layout()
    _save(fig, out, "fig_stress_test.png")


def fig_robust_kappa(res: Path, out: Path) -> None:
    df = pd.read_csv(res / "kappa_sweep.csv")
    bench = pd.read_csv(res / "headline_metrics.csv").set_index("Strategy")["Sharpe"]
    style()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    peak = df.loc[df["sharpe"].idxmax()]

    ax = axes[0]
    ax.plot(df["kappa"], df["sharpe"], color=BLUE, lw=2, marker="o", ms=6,
            markeredgecolor=SURFACE, markeredgewidth=1.2)
    ax.axhline(bench["GMVP"], color=MUTED, ls="--", lw=1, dashes=(4, 3))
    ax.text(0.02, bench["GMVP"], " GMVP", transform=ax.get_yaxis_transform(),
            va="bottom", ha="left", fontsize=7.5, color=MUTED)
    ax.margins(y=0.22)
    ax.annotate(f"peak {peak['sharpe']:.2f} at $\\kappa$={peak['kappa']:.1f}",
                xy=(peak["kappa"], peak["sharpe"]), textcoords="offset points",
                xytext=(10, 8), fontsize=7.5, color=INK2)
    ax.set_xlabel("$\\kappa$ (uncertainty radius)")
    ax.set_ylabel("Sharpe ratio")
    ax.set_title("Sharpe against $\\kappa$", loc="left", pad=6)

    ax = axes[1]
    ax.plot(df["kappa"], df["max_dd"] * 100, color=ORANGE, lw=2, marker="o",
            ms=6, markeredgecolor=SURFACE, markeredgewidth=1.2)
    ax.set_xlabel("$\\kappa$ (uncertainty radius)")
    ax.set_ylabel("Maximum drawdown (%)")
    ax.set_title("Drawdown against $\\kappa$", loc="left", pad=6)

    _tidy(*axes)
    fig.tight_layout()
    _save(fig, out, "fig_robust_kappa.png")


def fig_duality(res: Path, out: Path) -> None:
    duals = pd.read_csv(res / "shadow_prices_summary.csv")
    sens = pd.read_csv(res / "sensitivity.csv")
    sens = (sens[sens["parameter"] == "max_weight"]
            .rename(columns={"value": "max_weight"})[["max_weight", "sharpe"]])
    df = duals.merge(sens, on="max_weight").sort_values("max_weight")
    style()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))

    ax = axes[0]
    ax.plot(df["max_weight"], df["mean_cap_shadow"], color=BLUE, lw=2,
            marker="o", ms=6, markeredgecolor=SURFACE, markeredgewidth=1.2)
    ax.set_xlabel("Position cap $u$")
    ax.set_ylabel("Mean $\\sum_i \\lambda_{u,i}$")
    ax.set_title("Shadow price of the cap", loc="left", pad=6)

    ax = axes[1]
    base = df[df["max_weight"] == 1.00].iloc[0]
    for col, color, label in [("mean_objective", ORANGE, "In-sample objective"),
                              ("sharpe", BLUE, "Out-of-sample Sharpe")]:
        ax.plot(df["max_weight"], df[col] / base[col] * 100, color=color, lw=2,
                marker="o", ms=6, markeredgecolor=SURFACE, markeredgewidth=1.2,
                label=label)
    ax.axhline(100, color=MUTED, lw=1, ls="--", dashes=(4, 3))
    ax.set_xlabel("Position cap $u$")
    ax.set_ylabel("Indexed to uncapped $=100$")
    ax.set_title("They move in opposite directions", loc="left", pad=6)
    ax.legend(loc="lower right")

    _tidy(*axes)
    fig.tight_layout()
    _save(fig, out, "fig_duality.png")


def fig_cvar_vs_variance(res: Path, out: Path) -> None:
    df = pd.read_csv(res / "target_matched_returns.csv", index_col=0,
                     parse_dates=True)
    _wealth_drawdown({"Min-variance at target": df["variance"],
                      "Min-CVaR at target": df["cvar"]},
                     out, "fig_cvar_vs_variance.png",
                     "Variance against CVaR at a matched return floor",
                     colors={"Min-variance at target": BLUE,
                             "Min-CVaR at target": ORANGE})


def fig_sensitivity(res: Path, out: Path) -> None:
    df = pd.read_csv(res / "sensitivity.csv")
    style()
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.4))
    ref_default = df.query("parameter == 'max_weight' and value == 0.30")["sharpe"].iloc[0]
    ref_robust = df.query("parameter == 'kappa_robust' and value == 1.5")["sharpe"].iloc[0]
    panels = [("delta_utility", axes[0, 0], "$\\delta_{utility}$", ref_default),
              ("max_weight", axes[0, 1], "Position cap $u$", ref_default),
              ("lookback", axes[1, 0], "Lookback (days)", ref_default),
              ("kappa_robust", axes[1, 1], "$\\kappa_{robust}$", ref_robust)]
    for param, ax, xlabel, ref in panels:
        sub = df[df["parameter"] == param].sort_values("value")
        ax.plot(sub["value"], sub["sharpe"], color=BLUE, lw=2, marker="o", ms=6,
                markeredgecolor=SURFACE, markeredgewidth=1.2)
        # Reference measured on the SAME aligned window as the plotted points.
        ax.axhline(ref, color=MUTED, ls=":", lw=1.2,
                   label=f"Default configuration = {ref:.2f}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Sharpe ratio")
        ax.legend(loc="lower left")
    _tidy(*axes.ravel())
    fig.tight_layout()
    _save(fig, out, "fig_sensitivity.png")


def fig_lambda_cv(res: Path, out: Path) -> None:
    path = pd.read_csv(res / "shrinkage_cv_path.csv", parse_dates=["rebalance"])
    style()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    axes[0].plot(path["rebalance"], path["lambda"], color=BLUE, lw=1.4,
                 marker="o", ms=4, markeredgecolor=SURFACE, markeredgewidth=0.8)
    axes[0].set_xlabel("Rebalance date")
    axes[0].set_ylabel("Selected $\\lambda$")
    axes[0].set_title("Selection path", loc="left", pad=6)
    axes[0].tick_params(axis="x", rotation=30)

    counts = path["lambda"].value_counts().sort_index()
    axes[1].bar(range(len(counts)), counts.values, color=BLUE, width=0.62)
    axes[1].set_xticks(range(len(counts)))
    axes[1].set_xticklabels([f"{v:g}" for v in counts.index])
    axes[1].set_xlabel("$\\lambda$")
    axes[1].set_ylabel("Rebalances")
    axes[1].set_title("Selection is bimodal", loc="left", pad=6)
    _tidy(*axes)
    fig.tight_layout()
    _save(fig, out, "fig_lambda_cv.png")


def fig_shrinkage_compare(res: Path, out: Path) -> None:
    df = pd.read_csv(res / "shrinkage_returns.csv", index_col=0, parse_dates=True)
    _wealth_drawdown({"$\\lambda = 0$ (none)": df["lambda_0"],
                      "$\\lambda = 0.4$ (fixed)": df["lambda_0p4"],
                      "CV-tuned $\\lambda$": df["cv_tuned"]},
                     out, "fig_shrinkage_compare.png",
                     "Effect of covariance shrinkage on BL + Sample",
                     colors={"$\\lambda = 0$ (none)": BLUE,
                             "$\\lambda = 0.4$ (fixed)": ORANGE,
                             "CV-tuned $\\lambda$": AQUA})


def fig_cvar_frontier(res: Path, out: Path) -> None:
    df = pd.read_csv(res / "cvar_frontier.csv")
    style()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    axes[0].plot(df["target_return"], df["l1_distance"], color=BLUE, lw=2,
                 marker="o", ms=5, markeredgecolor=SURFACE, markeredgewidth=1.0)
    axes[0].set_xlabel("Target return")
    axes[0].set_ylabel("$L_1$ weight distance")
    axes[0].set_title("Where the measures disagree", loc="left", pad=6)

    ax = axes[1]
    ax.plot(df["target_return"], np.sqrt(df["var_at_var_frontier"]),
            color=BLUE, lw=2, label="Vol, variance frontier")
    ax.plot(df["target_return"], np.sqrt(df["var_at_cvar_frontier"]),
            color=BLUE, lw=1.6, ls="--", label="Vol, CVaR frontier")
    ax.plot(df["target_return"], df["cvar_at_var_frontier"],
            color=ORANGE, lw=2, label="CVaR, variance frontier")
    ax.plot(df["target_return"], df["cvar_at_cvar_frontier"],
            color=ORANGE, lw=1.6, ls="--", label="CVaR, CVaR frontier")
    ax.set_xlabel("Target return")
    ax.set_ylabel("Realized risk")
    ax.set_title("Each frontier wins on its own measure", loc="left", pad=6)
    ax.legend(loc="upper left", fontsize=7)
    _tidy(*axes)
    fig.tight_layout()
    _save(fig, out, "fig_cvar_frontier.png")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=REPO_ROOT / "reports" / "results")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "reports" / "report")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    style()
    for build in (fig_wealth_drawdown, fig_stress_test, fig_robust_kappa,
                  fig_duality, fig_cvar_vs_variance, fig_sensitivity,
                  fig_lambda_cv, fig_shrinkage_compare, fig_cvar_frontier):
        build(args.results, args.out)
    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
