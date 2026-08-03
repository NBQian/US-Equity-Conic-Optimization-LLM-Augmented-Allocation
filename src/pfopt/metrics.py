"""Performance metrics for backtested return series.

Reporting a Sharpe ratio alone hides how it was earned. Every strategy here is
summarized on nine axes so that a high Sharpe bought with deep drawdowns or
punishing turnover is visible as such.

Two conventions are fixed deliberately, because both are places where published
backtests routinely flatter themselves:

**Sharpe and Sortino are excess-of-cash.** ``rf`` accepts the realized daily
risk-free series, not just a scalar. Over 2020-2026 the US front end moved from
0% to above 5%, so a gross Sharpe computed against zero overstates risk-adjusted
performance by roughly ``mean(rf) / sigma`` -- on the order of 0.1 to 0.15 for a
20%-volatility strategy. Passing the actual series is the only defensible choice
for this sample period.

**Annualized return is the realized CAGR.** ``(1 + mean_daily) ** 252 - 1``
compounds the *arithmetic* mean and exceeds the geometric return by roughly
``sigma^2 / 2`` -- about 3 percentage points at 24% volatility. Both are
reported: :attr:`Metrics.ann_return` is the CAGR an investor actually earned,
and :attr:`Metrics.ann_arith_return` is the arithmetic figure, kept because it
is what the first version of this project reported.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = ["Metrics", "compute_metrics", "metrics_table", "annualized_sharpe",
           "excess_returns", "TRADING_DAYS"]

TRADING_DAYS = 252


def excess_returns(returns: pd.Series, rf: float | pd.Series = 0.0) -> pd.Series:
    """Subtract the risk-free rate from a daily return series.

    Parameters
    ----------
    returns : pandas.Series
        Daily simple returns.
    rf : float or pandas.Series
        Either an annualized scalar (divided by 252 and applied uniformly) or a
        **daily** risk-free series, which is aligned on the return index. The
        Fama-French ``RF`` column is already daily and should be passed as-is.

    Returns
    -------
    pandas.Series
        Daily excess returns over the same index as ``returns``.
    """
    if isinstance(rf, pd.Series):
        return returns - rf.reindex(returns.index).fillna(0.0)
    return returns - rf / TRADING_DAYS


@dataclass(frozen=True)
class Metrics:
    """Summary statistics for one strategy's daily return series.

    Attributes
    ----------
    ann_return : float
        Realized CAGR: ``wealth ** (252 / n) - 1``.
    ann_arith_return : float
        ``(1 + mean_daily) ** 252 - 1``. Exceeds the CAGR by about
        ``sigma^2 / 2``; reported for continuity with the original writeup.
    sharpe, sortino : float
        Excess of the risk-free rate supplied to :func:`compute_metrics`.
    calmar : float
        CAGR divided by the absolute maximum drawdown.
    avg_turnover : float
        One-way per rebalance: half the summed absolute weight change.
    """

    name: str
    ann_return: float
    ann_arith_return: float
    ann_vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    hit_rate: float
    avg_turnover: float
    n_obs: int


def annualized_sharpe(returns: pd.Series, rf: float | pd.Series = 0.0) -> float:
    """Annualized excess Sharpe ratio of a daily return series.

    Broken out because sweeps (kappa, lambda, sensitivity grids) need just this
    number and constructing a full :class:`Metrics` for each grid point is waste.
    """
    r = returns.dropna()
    sd = r.std(ddof=1)
    if sd <= 0:
        return float("nan")
    return float((excess_returns(r, rf).mean() * TRADING_DAYS) / (sd * np.sqrt(TRADING_DAYS)))


def compute_metrics(
    returns: pd.Series,
    weights_history: pd.DataFrame | None = None,
    name: str = "strategy",
    rf: float | pd.Series = 0.0,
) -> Metrics:
    """Compute the full metric set for one strategy.

    Parameters
    ----------
    returns : pandas.Series
        Daily simple returns, indexed by date.
    weights_history : pandas.DataFrame, optional
        Rebalance-date weights. Required for turnover; omit for buy-and-hold.
    rf : float or pandas.Series
        Annualized scalar or daily risk-free series. See :func:`excess_returns`.
        Defaults to 0, which yields *gross* ratios -- pass the realized series
        for excess ratios.

    Returns
    -------
    Metrics

    Notes
    -----
    ``sortino`` divides by the downside deviation of *negative* returns about
    zero, not about a minimum acceptable return.
    """
    r = returns.dropna()
    excess = excess_returns(r, rf)

    cum = (1 + r).cumprod()
    ann_return = float(cum.iloc[-1] ** (TRADING_DAYS / len(r)) - 1.0) if len(r) else np.nan
    ann_arith_return = (1.0 + r.mean()) ** TRADING_DAYS - 1.0
    ann_vol = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
    sharpe = (excess.mean() * TRADING_DAYS) / ann_vol if ann_vol > 0 else np.nan

    downside = r[r < 0]
    dd_dev = downside.std(ddof=1) * np.sqrt(TRADING_DAYS) if len(downside) > 1 else np.nan
    sortino = (excess.mean() * TRADING_DAYS) / dd_dev if dd_dev and dd_dev > 0 else np.nan

    max_dd = (cum / cum.cummax() - 1).min()
    calmar = ann_return / abs(max_dd) if max_dd < 0 else np.nan

    if weights_history is not None and len(weights_history) >= 2:
        avg_to = (weights_history.diff().abs().sum(axis=1).iloc[1:].mean()) / 2.0
    else:
        avg_to = np.nan

    return Metrics(
        name=name, ann_return=ann_return, ann_arith_return=ann_arith_return,
        ann_vol=ann_vol, sharpe=sharpe, sortino=sortino, max_drawdown=max_dd,
        calmar=calmar, hit_rate=float((r > 0).mean()),
        avg_turnover=avg_to, n_obs=len(r),
    )


def metrics_table(metrics_list: Sequence[Metrics], arithmetic: bool = False) -> pd.DataFrame:
    """Render a sequence of :class:`Metrics` as a display-ready DataFrame.

    Parameters
    ----------
    arithmetic : bool
        Add the arithmetic annualized return beside the CAGR. Off by default:
        showing both invites the reader to quote whichever is larger.
    """
    def _pct(value: float, digits: int = 2) -> float:
        """Scale to percent, preserving NaN rather than rounding it to a number."""
        return np.nan if value is None or np.isnan(value) else round(value * 100, digits)

    rows = []
    for m in metrics_list:
        row = {
            "Strategy":      m.name,
            "CAGR %":        _pct(m.ann_return),
            "Ann.Vol %":     _pct(m.ann_vol),
            "Sharpe":        round(m.sharpe, 2),
            "Sortino":       round(m.sortino, 2),
            "MaxDD %":       _pct(m.max_drawdown),
            "Calmar":        np.nan if m.calmar is None or np.isnan(m.calmar)
                             else round(m.calmar, 2),
            "HitRate %":     _pct(m.hit_rate, 1),
            "AvgTurnover %": _pct(m.avg_turnover, 1),
            "N":             m.n_obs,
        }
        if arithmetic:
            row = {**{k: row[k] for k in ("Strategy", "CAGR %")},
                   "Arith.Ret %": _pct(m.ann_arith_return),
                   **{k: v for k, v in row.items() if k not in ("Strategy", "CAGR %")}}
        rows.append(row)
    return pd.DataFrame(rows).set_index("Strategy")
