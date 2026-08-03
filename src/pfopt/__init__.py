"""pfopt -- LLM-augmented Black-Litterman portfolio optimization.

A research framework pairing five expected-return / covariance estimators with
three risk measures (variance, CVaR, robust ellipsoidal) inside a single
parametric CVXPY architecture, evaluated by walk-forward backtest.

Typical use::

    from pfopt import DEFAULT_CONFIG, DEFAULT_UNIVERSE, load_market_data, run_backtest
    from pfopt.views import load_views
    from pfopt.metrics import compute_metrics, metrics_table

    data = load_market_data(cache_dir="data/cache")
    result = run_backtest(data, DEFAULT_UNIVERSE, DEFAULT_CONFIG, load_views())
    print(metrics_table([compute_metrics(result[s], result.weights[s], name=s)
                         for s in result.strategies]))

Module map
----------
:mod:`~pfopt.config`
    Universe definition and backtest parameters (frozen dataclasses).
:mod:`~pfopt.data`
    Price/factor loading, alignment, caching.
:mod:`~pfopt.moments`
    Lognormal projection, factor covariance, shrinkage, Cholesky jitter.
:mod:`~pfopt.black_litterman`
    Views to ``(P, Q, Omega)``; posterior mean and posterior covariance of the mean.
:mod:`~pfopt.solvers`
    Parametric CVXPY problem builders.
:mod:`~pfopt.benchmarks`
    Signal-free comparison portfolios.
:mod:`~pfopt.backtest`
    Walk-forward engine.
:mod:`~pfopt.metrics`
    Performance summary statistics.
:mod:`~pfopt.inference`
    Jobson-Korkie and stationary-bootstrap Sharpe-difference tests.
:mod:`~pfopt.frontier`
    Variance-vs-CVaR efficient frontier comparison.
:mod:`~pfopt.tuning`
    Walk-forward CV for the shrinkage intensity.
:mod:`~pfopt.views`
    View schema, loading, and perturbation.
"""

from __future__ import annotations

__version__ = "1.0.0"

from .backtest import ALL_STRATEGIES, BacktestResult, run_backtest
from .config import DEFAULT_CONFIG, DEFAULT_UNIVERSE, BacktestConfig, Universe
from .data import MarketData, load_market_data
from .metrics import Metrics, compute_metrics, metrics_table
from .views import load_views

__all__ = [
    "__version__",
    "ALL_STRATEGIES",
    "BacktestConfig",
    "BacktestResult",
    "DEFAULT_CONFIG",
    "DEFAULT_UNIVERSE",
    "MarketData",
    "Metrics",
    "Universe",
    "compute_metrics",
    "load_market_data",
    "load_views",
    "metrics_table",
    "run_backtest",
]
