"""Significance testing for Sharpe ratio differences.

Sharpe ratios are estimates, and noisy ones. With ``T`` daily observations and a
true Sharpe ``SR``, the asymptotic standard error is approximately
:math:`\\sqrt{(1 + SR^2/2)/T}` -- about 0.13 at ``T = 1290`` and ``SR = 1.5``.
Differences smaller than that are indistinguishable from sampling noise, so a
strategy comparison that reports point estimates alone says very little.

Two complementary tests are provided:

:func:`sharpe_diff_test`
    Jobson-Korkie with Memmel's correction. Closed-form and fast, but assumes
    jointly normal i.i.d. returns -- both violated by daily equity data.
:func:`bootstrap_sharpe_diff`
    Stationary bootstrap (Politis-Romano). Non-parametric and preserves serial
    correlation through geometrically distributed resampled blocks.

Agreement between them is the reassuring case; divergence usually means the
normality assumption is doing real work.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["sharpe_diff_test", "bootstrap_sharpe_diff"]

TRADING_DAYS = 252


def _align_rf(index: pd.Index, rf: float | pd.Series) -> np.ndarray:
    """Return a daily risk-free array aligned to ``index``.

    Accepts either an annualized scalar or an already-daily series; the series
    is reindexed rather than assumed positionally aligned, which matters because
    a strategy's out-of-sample index is a strict subset of the factor calendar.
    """
    if isinstance(rf, pd.Series):
        return rf.reindex(index).fillna(0.0).to_numpy()
    return np.full(len(index), rf / TRADING_DAYS)


def sharpe_diff_test(
    r1: pd.Series, r2: pd.Series, rf: float | pd.Series = 0.0
) -> dict:
    r"""Jobson-Korkie test with Memmel's correction for a Sharpe difference.

    Tests :math:`H_0: SR_1 = SR_2` on overlapping observations. The variance of
    the difference accounts for the correlation ``rho`` between the two series,
    which matters a great deal here -- two portfolios drawn from the same
    universe are typically correlated above 0.9, and ignoring that would
    massively overstate the standard error.

    Memmel's correction fixes an error in the original Jobson-Korkie variance:

    .. math::
        \mathrm{Var}(\widehat{SR_1 - SR_2}) = \frac{1}{n}\left[
        2 - 2\rho + \tfrac12\left(SR_1^2 + SR_2^2 - 2\rho^2 SR_1 SR_2\right)\right]

    Parameters
    ----------
    r1, r2 : pandas.Series
        Daily returns. Restricted to their common index.
    rf : float
        Annualized risk-free rate for excess returns.

    Returns
    -------
    dict
        ``sharpe_1``, ``sharpe_2``, ``diff``, ``std_err``, ``z_stat``,
        ``p_value`` (two-sided), ``n_obs``, ``correlation``. Sharpes and the
        standard error are annualized.
    """
    from scipy import stats

    common = r1.dropna().index.intersection(r2.dropna().index)
    r1, r2 = r1.loc[common], r2.loc[common]
    n = len(r1)
    rf_daily = pd.Series(_align_rf(common, rf), index=common)
    er1, er2 = r1 - rf_daily, r2 - rf_daily
    s1, s2 = er1.std(ddof=1), er2.std(ddof=1)
    sr1d, sr2d = er1.mean() / s1, er2.mean() / s2          # daily
    sr1, sr2 = sr1d * np.sqrt(TRADING_DAYS), sr2d * np.sqrt(TRADING_DAYS)
    rho = float(np.corrcoef(er1.values, er2.values)[0, 1])

    var = (1.0 / n) * (
        2 - 2 * rho
        + 0.5 * (sr1d ** 2 + sr2d ** 2 - 2 * rho ** 2 * sr1d * sr2d)
    )
    se_ann = np.sqrt(max(var, 0.0)) * np.sqrt(TRADING_DAYS)
    diff = sr1 - sr2
    z = diff / se_ann if se_ann > 0 else np.nan
    p = 2 * (1 - stats.norm.cdf(abs(z))) if not np.isnan(z) else np.nan
    return dict(sharpe_1=sr1, sharpe_2=sr2, diff=diff, std_err=se_ann,
                z_stat=z, p_value=p, n_obs=n, correlation=rho)


def bootstrap_sharpe_diff(
    r1: pd.Series,
    r2: pd.Series,
    n_boot: int = 2000,
    block_len: int = 21,
    rf: float | pd.Series = 0.0,
    seed: int = 0,
) -> dict:
    """Stationary bootstrap (Politis-Romano, 1994) for a Sharpe difference.

    Resamples overlapping blocks of geometrically distributed length rather than
    individual observations, preserving the serial-correlation structure that an
    i.i.d. bootstrap would destroy. Block length 21 (one trading month) matches
    the rebalancing frequency, so a resampled path keeps whole holding periods
    intact. Wrapping at the series end makes the resampled series stationary,
    which is what distinguishes this from a fixed block bootstrap.

    The p-value is computed against the **centered** bootstrap distribution:
    recentering imposes the null of no difference, so the fraction of
    replicates at least as extreme as the observed statistic is a valid
    two-sided p-value.

    Parameters
    ----------
    n_boot : int
        Bootstrap replicates.
    block_len : int
        Expected block length; the geometric parameter is ``1 / block_len``.
    seed : int
        Seed for reproducibility.

    Returns
    -------
    dict
        ``obs_diff``, ``ci_lower``, ``ci_upper`` (percentile 95% CI),
        ``p_value``, ``n_boot``, ``block_len``.
    """
    rng = np.random.default_rng(seed)
    common = r1.dropna().index.intersection(r2.dropna().index)
    r1, r2 = r1.loc[common].values, r2.loc[common].values
    # Resample the risk-free path with the returns: a bootstrap replicate is a
    # reordering of history, and the cash rate earned on each day travels with it.
    rf_arr = _align_rf(common, rf)
    n = len(r1)
    p_geom = 1.0 / block_len
    diffs = np.empty(n_boot)

    for b in range(n_boot):
        idx = np.empty(n, dtype=int)
        i, t = rng.integers(0, n), 0
        while t < n:
            idx[t] = i
            t += 1
            # Either jump to a fresh random start or continue the current block.
            i = rng.integers(0, n) if rng.random() < p_geom else (i + 1) % n
        rf_b = rf_arr[idx]
        e1, e2 = r1[idx] - rf_b, r2[idx] - rf_b
        sr1 = (e1.mean() / e1.std(ddof=1)) * np.sqrt(TRADING_DAYS)
        sr2 = (e2.mean() / e2.std(ddof=1)) * np.sqrt(TRADING_DAYS)
        diffs[b] = sr1 - sr2

    e1o, e2o = r1 - rf_arr, r2 - rf_arr
    obs = ((e1o.mean() / e1o.std(ddof=1))
           - (e2o.mean() / e2o.std(ddof=1))) * np.sqrt(TRADING_DAYS)
    centered = diffs - diffs.mean()
    return dict(
        obs_diff=obs,
        ci_lower=float(np.percentile(diffs, 2.5)),
        ci_upper=float(np.percentile(diffs, 97.5)),
        p_value=float((np.abs(centered) >= abs(obs)).mean()),
        n_boot=n_boot, block_len=block_len,
    )
