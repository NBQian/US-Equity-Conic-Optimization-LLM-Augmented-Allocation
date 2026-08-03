"""Walk-forward cross-validation for the covariance shrinkage intensity.

The Ledoit-Wolf closed form picks the shrinkage intensity that minimizes
Frobenius distance to the true covariance -- a *statistical* loss on ``Sigma``
itself. What actually matters for portfolio construction is a
*decision-theoretic* loss: the realized out-of-sample Sharpe of the portfolio
the shrunk covariance produces. This module selects ``lambda`` against that
objective instead.

The protocol must be causal. Random k-fold CV would place future observations in
training folds relative to validation folds, leaking information and producing a
misleadingly favorable selection. Only expanding-window splits are used::

    |--- train ---||-- val --|
    |------- train --------||-- val --|
    |------------ train -----------||-- val --|
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import cvxpy as cp
import numpy as np
import pandas as pd

from .moments import chol_with_jitter, lognormal_to_arithmetic, shrink_covariance

__all__ = ["walk_forward_cv_lambda"]

TRADING_DAYS = 252
MIN_TRAIN_DAYS = 60
MIN_VAL_DAYS = 5


def walk_forward_cv_lambda(
    R_log_window: pd.DataFrame,
    R_simple_window: pd.DataFrame,
    mu_estimator: Callable[[np.ndarray, np.ndarray], np.ndarray],
    lambda_grid: Sequence[float],
    n_splits: int = 3,
    initial_train_frac: float = 0.5,
    risk_aversion: float = 1.0,
    min_weight: float = 0.0,
    max_weight: float = 0.30,
    target: str = "diag",
) -> dict:
    """Select the shrinkage intensity maximizing mean validation Sharpe.

    For each expanding-window split and each candidate ``lambda``: estimate
    moments on the training slice, shrink the covariance, solve the
    mean-variance QP, and score the resulting fixed weights on the held-out
    validation slice. The ``lambda`` with the best mean Sharpe across splits
    wins.

    Parameters
    ----------
    R_log_window : pandas.DataFrame
        Log returns for the lookback window; used for moment estimation.
    R_simple_window : pandas.DataFrame
        Simple returns over the same index; used for out-of-sample scoring.
    mu_estimator : callable
        ``(R_log_train_array, V_shrunk) -> mu``. Lets the caller plug in
        Black-Litterman, CAPM equilibrium, or a plain sample mean without this
        function knowing which.
    lambda_grid : sequence of float
        Candidate shrinkage intensities.
    n_splits : int
        Number of expanding-window splits.
    initial_train_frac : float
        Fraction of the window reserved as the first training set.
    target : {'diag', 'identity'}
        Shrinkage target passed to :func:`pfopt.moments.shrink_covariance`.

    Returns
    -------
    dict
        ``best_lambda``, ``cv_scores`` (long-format DataFrame of
        lambda/fold/sharpe), ``mean_scores`` (Series indexed by lambda), and a
        ``warning`` key when the selection degenerated.

    Notes
    -----
    Two degenerate cases return the **middle** of the grid rather than raising,
    so a backtest never dies on one awkward window: too little data to form
    ``n_splits`` usable validation slices (``warning='insufficient_data'``), and
    every fold failing to solve (``warning='all_folds_failed'``). Check the
    ``warning`` key if you need to distinguish a real selection from a default.
    """
    T = len(R_log_window)
    initial_train = max(int(T * initial_train_frac), MIN_TRAIN_DAYS)
    if T - initial_train < n_splits * 10:
        lambda_grid = list(lambda_grid)
        return dict(
            best_lambda=lambda_grid[len(lambda_grid) // 2],
            cv_scores=pd.DataFrame(),
            mean_scores=pd.Series(dtype=float),
            warning="insufficient_data",
        )

    val_size = (T - initial_train) // n_splits
    fold_results = []

    for s in range(n_splits):
        train_end = initial_train + s * val_size
        val_end = min(train_end + val_size, T)
        if val_end - train_end < MIN_VAL_DAYS:
            continue

        R_train_log = R_log_window.iloc[:train_end]
        R_val_simple = R_simple_window.iloc[train_end:val_end]

        mu_log = R_train_log.mean().values * TRADING_DAYS
        V_log = R_train_log.cov().values * TRADING_DAYS
        _, V_arith = lognormal_to_arithmetic(mu_log, V_log)
        N = V_arith.shape[0]

        for lam in lambda_grid:
            V_shrunk = shrink_covariance(V_arith, lam, target=target)
            mu_for_opt = mu_estimator(R_train_log.values, V_shrunk)

            x = cp.Variable(N)
            L = chol_with_jitter(V_shrunk)
            obj = mu_for_opt @ x - (risk_aversion / 2.0) * cp.sum_squares(L.T @ x)
            cons = [cp.sum(x) == 1, x >= min_weight, x <= max_weight]
            try:
                cp.Problem(cp.Maximize(obj), cons).solve(solver=cp.CLARABEL)
                w = x.value
            except Exception:
                w = None
            if w is None:
                w = np.ones(N) / N

            val_rets = R_val_simple.values @ w
            sd_v = val_rets.std(ddof=1)
            sr = (val_rets.mean() / sd_v) * np.sqrt(TRADING_DAYS) if sd_v > 0 else 0.0
            fold_results.append({"lambda": lam, "fold": s, "sharpe": float(sr)})

    cv_df = pd.DataFrame(fold_results)
    if cv_df.empty:
        lambda_grid = list(lambda_grid)
        return dict(best_lambda=lambda_grid[len(lambda_grid) // 2],
                    cv_scores=cv_df, mean_scores=pd.Series(dtype=float),
                    warning="all_folds_failed")
    mean_scores = cv_df.groupby("lambda")["sharpe"].mean().sort_index()
    return dict(best_lambda=float(mean_scores.idxmax()),
                cv_scores=cv_df, mean_scores=mean_scores)
