#!/usr/bin/env python
"""Render the README figures from committed results.

Reads ``reports/results/*.csv`` -- the published backtest output -- and writes
light and dark variants to ``docs/figures/``. The README pairs them with
``<picture>`` so each renders against the reader's GitHub theme.

Usage
-----
    python scripts/make_figures.py
    python scripts/make_figures.py --results results --out docs/figures

Design notes
------------
Colors come from a pre-validated categorical palette; the light and dark columns
are the same hues re-stepped for their own surface, not an automatic inversion.
Marks stay thin, gridlines recede, and every figure is direct-labeled so that
identity never rests on color alone.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

# Strategies whose expected returns come from the LLM-augmented BL posterior.
LLM_STRATEGIES = {"BL_Sample", "BL_Sample_Robust", "BL_Sample_TC", "BL_FF"}


@dataclass(frozen=True)
class Theme:
    """One rendering surface and the ink/series colors stepped for it."""

    name: str
    surface: str
    ink: str
    ink_secondary: str
    muted: str
    grid: str
    axis: str
    blue: str
    orange: str
    neutral: str


LIGHT = Theme("light", "#fcfcfb", "#0b0b0b", "#52514e", "#898781",
              "#e1e0d9", "#c3c2b7", "#2a78d6", "#eb6834", "#a9a79f")
DARK = Theme("dark", "#1a1a19", "#ffffff", "#c3c2b7", "#898781",
             "#2c2c2a", "#383835", "#3987e5", "#d95926", "#6e6c66")

FONT_STACK = ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"]


def style(theme: Theme) -> None:
    """Apply recessive chrome: no top/right spines, hairline grid, muted ticks."""
    plt.rcParams.update({
        "figure.facecolor": theme.surface,
        "axes.facecolor": theme.surface,
        "savefig.facecolor": theme.surface,
        "font.family": "sans-serif",
        "font.sans-serif": FONT_STACK,
        "text.color": theme.ink,
        "axes.labelcolor": theme.ink_secondary,
        "axes.edgecolor": theme.axis,
        "axes.titlecolor": theme.ink,
        "xtick.color": theme.ink_secondary,
        "ytick.color": theme.ink_secondary,
        "grid.color": theme.grid,
        "axes.grid": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
        "savefig.bbox": "tight",
        "axes.titlesize": 13,
        "axes.titleweight": "600",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.frameon": False,
    })


def _save(fig, out: Path, stem: str, theme: Theme) -> None:
    path = out / f"{stem}-{theme.name}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path.relative_to(REPO_ROOT)}")


# ----------------------------------------------------------------------------
# Figure 1 -- Sharpe ranking. Magnitude across categories -> horizontal bars.
# ----------------------------------------------------------------------------
def fig_sharpe_ranking(results: Path, out: Path, theme: Theme) -> None:
    df = (pd.read_csv(results / "headline_metrics.csv")
          .sort_values("Sharpe"))                      # ascending -> best on top
    style(theme)

    colors = [theme.blue if s in LLM_STRATEGIES else theme.neutral
              for s in df["Strategy"]]
    positions = range(len(df))
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.barh(positions, df["Sharpe"], height=0.62, color=colors, linewidth=0)
    ax.set_yticks(list(positions))
    ax.set_yticklabels(df["Strategy"])

    for pos, value in zip(positions, df["Sharpe"], strict=True):
        ax.text(value + 0.03, pos, f"{value:.2f}", va="center", ha="left",
                fontsize=9, color=theme.ink_secondary)

    ax.set_xlabel("Sharpe ratio")
    ax.set_title("Out-of-sample Sharpe by strategy\n2021-01 to 2026-02, 1290 daily observations",
                 loc="left", pad=34)
    ax.set_xlim(0, max(df["Sharpe"]) * 1.14)
    ax.grid(axis="x", lw=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)

    # Legend above the plot area so it can never sit on top of a bar.
    handles = [plt.Rectangle((0, 0), 1, 1, color=theme.blue),
               plt.Rectangle((0, 0), 1, 1, color=theme.neutral)]
    ax.legend(handles, ["LLM-augmented (Black-Litterman)", "Baseline / benchmark"],
              loc="lower left", bbox_to_anchor=(0, 1.005), ncol=2)
    _save(fig, out, "sharpe-ranking", theme)


# ----------------------------------------------------------------------------
# Figure 2 -- Stress test. Change in a measure along a continuum -> line.
# ----------------------------------------------------------------------------
def fig_stress_test(results: Path, out: Path, theme: Theme) -> None:
    df = pd.read_csv(results / "stress_test.csv")
    bench = pd.read_csv(results / "headline_metrics.csv").set_index("Strategy")["Sharpe"]
    style(theme)

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    x, y, sd = df["flip_prob"], df["mean"], df["std"]

    ax.fill_between(x, y - sd, y + sd, color=theme.blue, alpha=0.15, linewidth=0)
    ax.plot(x, y, color=theme.blue, lw=2, marker="o", ms=7,
            markeredgecolor=theme.surface, markeredgewidth=1.5, zorder=3)

    # Benchmark hurdles are chrome, not series: muted, dashed, directly labeled.
    for label in ("EqualWeight", "GMVP"):
        level = bench[label]
        ax.axhline(level, color=theme.muted, ls="--", lw=1, dashes=(4, 3))
        ax.text(1.005, level, f"  {label} ({level:.2f})", transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=8.5, color=theme.muted)

    ax.set_xlabel("Fraction of view directions flipped")
    ax.set_ylabel("Sharpe ratio")
    ax.set_title("View-quality stress test\nHow much LLM accuracy does the framework need?",
                 loc="left", pad=12)
    ax.set_xticks(list(x))
    ax.set_xlim(-0.03, 1.03)
    ax.grid(lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)

    # The crossing band is the deliverable of this experiment. Kept neutral so it
    # does not read as a third data series where it overlaps the blue band.
    ax.axvspan(0.3, 0.5, color=theme.muted, alpha=0.09, linewidth=0)
    ax.annotate("crosses EqualWeight\nbetween 30% and 50% flips",
                xy=(0.4, bench["EqualWeight"]), xytext=(0.52, 1.60),
                fontsize=8.5, color=theme.ink_secondary,
                arrowprops=dict(arrowstyle="-", color=theme.muted, lw=0.8))
    _save(fig, out, "stress-test", theme)


# ----------------------------------------------------------------------------
# Figure 3 -- Two measures on different scales -> two panels, never two y-axes.
# ----------------------------------------------------------------------------
def fig_kappa_sweep(results: Path, out: Path, theme: Theme) -> None:
    df = pd.read_csv(results / "kappa_sweep.csv")
    style(theme)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    peak = df.loc[df["sharpe"].idxmax()]

    ax = axes[0]
    ax.plot(df["kappa"], df["sharpe"], color=theme.blue, lw=2, marker="o", ms=7,
            markeredgecolor=theme.surface, markeredgewidth=1.5)
    ax.scatter([peak["kappa"]], [peak["sharpe"]], s=150, facecolor="none",
               edgecolor=theme.blue, lw=1.6, zorder=4)
    ax.margins(y=0.20)                       # headroom so the callout clears the curve
    ax.annotate(f"peak {peak['sharpe']:.2f} at $\\kappa$={peak['kappa']:.1f}",
                xy=(peak["kappa"], peak["sharpe"]),
                textcoords="offset points", xytext=(14, 10), ha="left",
                fontsize=8.5, color=theme.ink_secondary)
    ax.set_xlabel("$\\kappa$  (uncertainty radius)")
    ax.set_ylabel("Sharpe ratio")
    ax.set_title("Sharpe peaks at one standard deviation\nof view uncertainty",
                 loc="left", pad=10)

    ax = axes[1]
    ax.plot(df["kappa"], df["max_dd"] * 100, color=theme.orange, lw=2, marker="o", ms=7,
            markeredgecolor=theme.surface, markeredgewidth=1.5)
    ax.set_xlabel("$\\kappa$  (uncertainty radius)")
    ax.set_ylabel("Maximum drawdown (%)")
    ax.set_title("Drawdown shrinks monotonically\nas robustness increases",
                 loc="left", pad=10)

    for ax in axes:
        ax.grid(lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)

    fig.suptitle("Robust SOCP: trading return for robustness", x=0.005, y=0.99,
                 ha="left", fontsize=13, fontweight="600", color=theme.ink)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, out, "kappa-sweep", theme)


# ----------------------------------------------------------------------------
# Figure 4 -- Two measures per entity -> scatter (risk vs return).
# ----------------------------------------------------------------------------
def fig_risk_return(results: Path, out: Path, theme: Theme) -> None:
    df = pd.read_csv(results / "headline_metrics.csv")
    style(theme)

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for is_llm in (True, False):
        group = df[df["Strategy"].isin(LLM_STRATEGIES) == is_llm]
        ax.scatter(group["Ann.Vol %"], group["CAGR %"], s=90,
                   color=theme.blue if is_llm else theme.neutral,
                   edgecolor=theme.surface, linewidth=1.5, zorder=3,
                   label="LLM-augmented (Black-Litterman)" if is_llm
                         else "Baseline / benchmark")

    # BL_Sample / BL_Sample_TC / BL_FF sit within ~1pp of each other, so their
    # labels are placed by hand; everything else takes the default offset.
    label_offsets = {
        "BL_Sample":     (10, 5),
        "BL_Sample_TC":  (-80, -4),      # left of its marker, clear of BL_FF
        "BL_FF":         (12, -2),
        "CAPM_FF":       (9, 3),
        "CAPM_Sample":   (9, -9),
        "Sample_Sample": (-14, 9),
    }
    for _, row in df.iterrows():
        ax.annotate(row["Strategy"], (row["Ann.Vol %"], row["CAGR %"]),
                    textcoords="offset points",
                    xytext=label_offsets.get(row["Strategy"], (9, -3)),
                    fontsize=8, color=theme.ink_secondary)

    ax.set_xlabel("Annualized volatility (%)")
    ax.set_ylabel("Realized CAGR (%)")
    ax.set_title("Risk versus return\nThe BL cluster sits above the benchmark frontier",
                 loc="left", pad=12)
    ax.set_xlim(10, 32)
    ax.grid(lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(loc="upper left")
    _save(fig, out, "risk-return", theme)


# ----------------------------------------------------------------------------
# Figure 5 -- Duality. Two measures of different scale, indexed to a common base
# so the divergence is visible in one frame without a second y-axis.
# ----------------------------------------------------------------------------
def fig_shadow_price(results: Path, out: Path, theme: Theme) -> None:
    duals = pd.read_csv(results / "shadow_prices_summary.csv")
    sens = pd.read_csv(results / "sensitivity.csv")
    sens = (sens[sens["parameter"] == "max_weight"]
            .rename(columns={"value": "max_weight"})[["max_weight", "sharpe"]])
    df = duals.merge(sens, on="max_weight").sort_values("max_weight")
    style(theme)

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))

    ax = axes[0]
    ax.plot(df["max_weight"], df["mean_cap_shadow"], color=theme.blue, lw=2,
            marker="o", ms=7, markeredgecolor=theme.surface, markeredgewidth=1.5)
    ax.set_xlabel("Position cap $u$")
    ax.set_ylabel("Mean shadow price of the cap")
    ax.set_title("The cap is expensive in sample\nSummed multipliers at the optimum",
                 loc="left", pad=10)

    # Index both to the uncapped case: the objective can only fall as the
    # constraint tightens, so any rise in realized Sharpe is the whole point.
    ax = axes[1]
    base = df[df["max_weight"] == 1.00].iloc[0]
    for col, color, label in [("mean_objective", theme.orange, "In-sample objective"),
                              ("sharpe", theme.blue, "Out-of-sample Sharpe")]:
        ax.plot(df["max_weight"], df[col] / base[col] * 100, color=color, lw=2,
                marker="o", ms=7, markeredgecolor=theme.surface, markeredgewidth=1.5,
                label=label)
    ax.axhline(100, color=theme.muted, lw=1, ls="--", dashes=(4, 3))
    ax.set_xlabel("Position cap $u$")
    ax.set_ylabel("Indexed to uncapped = 100")
    ax.set_title("...and it pays out of sample\nTightening costs utility, buys Sharpe",
                 loc="left", pad=10)
    ax.legend(loc="lower right")

    for ax in axes:
        ax.grid(lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)

    fig.suptitle("Duality: what the concentration limit actually costs",
                 x=0.005, y=0.99, ha="left", fontsize=13, fontweight="600",
                 color=theme.ink)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, out, "shadow-price", theme)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=REPO_ROOT / "reports" / "results")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "figures")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    builders = (fig_sharpe_ranking, fig_stress_test, fig_kappa_sweep,
                fig_risk_return, fig_shadow_price)
    for theme in (LIGHT, DARK):
        print(f"Rendering {theme.name} theme...")
        for build in builders:
            build(args.results, args.out, theme)
    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
