"""Market data loading and alignment.

Pulls daily prices from Yahoo Finance and the Fama-French daily factors from the
Kenneth French Data Library, then aligns everything to a single trading-date
index. Downloads are optionally cached to Parquet so a re-run costs nothing and
the backtest stays reproducible even if a vendor restates history.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BacktestConfig, Universe

__all__ = ["MarketData", "load_market_data"]

FACTOR_COLUMNS = ["Mkt-RF", "SMB", "HML"]


@dataclass(frozen=True)
class MarketData:
    """Aligned market data for a backtest.

    All five members share one trading-date index (the intersection of the price
    and factor calendars), so any positional slice ``[i - lookback:i]`` refers
    to the same dates across all of them.

    Attributes
    ----------
    prices : pandas.DataFrame
        Close prices, columns in universe order.
    R_log : pandas.DataFrame
        Log returns -- the estimation space (additive across time).
    R_simple : pandas.DataFrame
        Simple returns -- the evaluation space (additive across assets).
    F_log : pandas.DataFrame
        Log factor returns (``Mkt-RF``, ``SMB``, ``HML``).
    rf_daily : pandas.Series
        Daily risk-free rate.
    shares : numpy.ndarray
        Shares outstanding, cached once and held constant.
    tickers : list of str
        Column order shared by every array in the project.
    """

    prices: pd.DataFrame
    R_log: pd.DataFrame
    R_simple: pd.DataFrame
    F_log: pd.DataFrame
    rf_daily: pd.Series
    shares: np.ndarray
    tickers: list[str]

    def __len__(self) -> int:
        return len(self.R_log)

    def summary(self) -> str:
        return (f"{len(self.tickers)} tickers, {len(self.R_log)} aligned trading days "
                f"from {self.R_log.index[0].date()} to {self.R_log.index[-1].date()}")


def load_market_data(
    universe: Universe | None = None,
    config: BacktestConfig | None = None,
    cache_dir: Path | str | None = None,
    verbose: bool = True,
) -> MarketData:
    """Download (or load from cache) and align all market data.

    Parameters
    ----------
    universe : Universe, optional
        Defaults to :data:`pfopt.config.DEFAULT_UNIVERSE`.
    config : BacktestConfig, optional
        Supplies the date range. Defaults to :data:`pfopt.config.DEFAULT_CONFIG`.
    cache_dir : Path or str, optional
        If given, Parquet caches are read from and written to this directory.
        Strongly recommended for reproducibility.
    verbose : bool
        Print progress.

    Returns
    -------
    MarketData

    Notes
    -----
    Requires network access unless a populated ``cache_dir`` is supplied.
    ``sharesOutstanding`` is fetched once per ticker and falls back to 1 if
    Yahoo does not return it -- that ticker then contributes negligible market
    weight rather than breaking the run.
    """
    import pandas_datareader.data as web

    from .config import DEFAULT_CONFIG, DEFAULT_UNIVERSE
    universe = universe or DEFAULT_UNIVERSE
    config = config or DEFAULT_CONFIG
    tickers = universe.tickers

    cache_dir = Path(cache_dir) if cache_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)

    prices = _load_prices(tickers, config, cache_dir, verbose)
    shares = _load_shares(tickers, cache_dir, verbose)

    R_log = np.log(prices / prices.shift(1)).dropna()
    R_simple = prices.pct_change().dropna()

    if verbose:
        print("Loading Fama-French factors...")
    ff = web.DataReader("F-F_Research_Data_Factors_daily", "famafrench",
                        config.start_date, config.end_date)[0] / 100
    F_log = np.log1p(ff[FACTOR_COLUMNS]).dropna()
    rf_daily = ff["RF"].dropna()

    # Align everything to the common trading calendar.
    common = R_log.index.intersection(F_log.index).intersection(rf_daily.index)
    data = MarketData(
        prices=prices,
        R_log=R_log.loc[common],
        R_simple=R_simple.loc[common],
        F_log=F_log.loc[common],
        rf_daily=rf_daily.loc[common],
        shares=shares,
        tickers=tickers,
    )
    if verbose:
        print(data.summary())
    return data


def _load_prices(
    tickers: Sequence[str],
    config: BacktestConfig,
    cache_dir: Path | None,
    verbose: bool,
) -> pd.DataFrame:
    cache = cache_dir / "prices.parquet" if cache_dir else None
    if cache and cache.exists():
        if verbose:
            print(f"Loading prices from cache: {cache}")
        return pd.read_parquet(cache)[list(tickers)]

    if verbose:
        print("Downloading prices...")
    import yfinance as yf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prices = yf.download(list(tickers), start=config.start_date,
                             end=config.end_date, progress=False)["Close"]
    prices = prices[list(tickers)]   # enforce universe column order
    if prices.isna().all().any():
        missing = prices.columns[prices.isna().all()].tolist()
        raise ValueError(f"No price data returned for: {missing}")
    if cache:
        prices.to_parquet(cache)
    return prices


def _load_shares(
    tickers: Sequence[str], cache_dir: Path | None, verbose: bool
) -> np.ndarray:
    cache = cache_dir / "shares.parquet" if cache_dir else None
    if cache and cache.exists():
        return pd.read_parquet(cache)["shares"].reindex(list(tickers)).values

    if verbose:
        print("Fetching shares outstanding...")
    import yfinance as yf
    values = []
    for t in tickers:
        try:
            values.append(yf.Ticker(t).info.get("sharesOutstanding", 1))
        except Exception:
            values.append(1)
    shares = np.array(values, dtype=float)
    if cache:
        pd.DataFrame({"shares": shares}, index=list(tickers)).to_parquet(cache)
    return shares
