"""Shared fixtures: synthetic market data with a known factor structure.

Every test runs offline against simulated data. Tests that depend on live
vendor responses are not tests -- they fail for reasons unrelated to the code.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pfopt.config import BacktestConfig, Universe
from pfopt.data import MarketData

SEED = 42


@pytest.fixture(scope="session")
def universe() -> Universe:
    return Universe()


@pytest.fixture(scope="session")
def config() -> BacktestConfig:
    """Short windows so a full backtest runs in seconds."""
    return BacktestConfig(lookback=120, rebalance_freq=21)


@pytest.fixture(scope="session")
def market_data(universe: Universe) -> MarketData:
    """Synthetic prices generated from a genuine 3-factor model.

    Returns are built as ``r = B f + eps`` so the Fama-French estimator has real
    structure to recover, rather than fitting noise.
    """
    rng = np.random.default_rng(SEED)
    tickers = universe.tickers
    N = len(tickers)

    dates = pd.bdate_range("2020-01-02", "2023-12-29")
    T = len(dates)

    F = pd.DataFrame(rng.normal(0.0004, 0.010, (T, 3)), index=dates,
                     columns=["Mkt-RF", "SMB", "HML"])
    B = rng.uniform(0.6, 1.4, (N, 3))
    eps = rng.normal(0.0, 0.011, (T, N))
    r = F.values @ B.T + eps

    prices = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=dates, columns=tickers)
    R_log = np.log(prices / prices.shift(1)).dropna()

    return MarketData(
        prices=prices,
        R_log=R_log,
        R_simple=prices.pct_change().dropna(),
        F_log=np.log1p(F).loc[R_log.index],
        rf_daily=pd.Series(0.00008, index=R_log.index),
        shares=rng.uniform(1e9, 5e9, N),
        tickers=tickers,
    )


@pytest.fixture(scope="session")
def cov_matrix(market_data: MarketData) -> np.ndarray:
    """A realistic annualized covariance matrix from the synthetic sample."""
    return market_data.R_log.cov().values * 252


@pytest.fixture(scope="session")
def views_db() -> dict:
    """A small hand-built view database with known structure."""
    return {
        "2021-03": [
            {"desc": "test long tech", "long": "Tech", "short": "Energy",
             "Q": 0.10, "conf": 0.9},
        ],
        "2021-06": [
            {"desc": "low confidence, should be filtered",
             "long": "Finance", "short": "Defense", "Q": 0.05, "conf": 0.2},
            {"desc": "kept", "long": "Healthcare", "short": "Entertainment",
             "Q": 0.08, "conf": 0.75},
        ],
    }
