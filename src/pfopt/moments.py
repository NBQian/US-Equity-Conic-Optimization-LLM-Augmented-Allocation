"""Moment estimation: return/covariance projection, factor models, regularization.

Everything in this module maps a return sample onto the ``(mu, Sigma)`` pair the
optimizers in :mod:`pfopt.solvers` consume. Three concerns live here:

1. **Horizon consistency** -- returns are sampled in log space (additive across
   time) but Markowitz needs arithmetic moments (additive across assets).
   :func:`lognormal_to_arithmetic` is the bridge.
2. **Structure** -- :func:`fama_french_covariance` replaces the sample covariance
   with a low-rank factor decomposition.
3. **Conditioning** -- :func:`chol_with_jitter` and :func:`shrink_covariance`
   keep the quadratic form numerically and statistically well behaved.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "lognormal_to_arithmetic",
    "fama_french_covariance",
    "chol_with_jitter",
    "shrink_covariance",
]


def lognormal_to_arithmetic(
    mu_log: np.ndarray, V_log: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    r"""Convert annualized log-return moments to arithmetic moments.

    Log returns are additive across *time*, which makes them the natural
    estimation space; portfolio returns are weighted sums across *assets*, which
    only holds for arithmetic returns. Under the lognormal assumption (i.i.d.
    normal log returns):

    .. math::
        \mu_{arith} &= \exp(\mu_{log} + \tfrac12 \mathrm{diag}(V_{log})) - 1 \\
        \Sigma_{arith} &= m m^\top \odot (\exp(V_{log}) - 1),
        \quad m = \exp(\mu_{log} + \tfrac12 \mathrm{diag}(V_{log}))

    Skipping this conversion biases the expected-return vector by roughly
    :math:`\tfrac12 \sigma^2`, which then compounds inside the optimizer.

    ``np.expm1`` is used rather than ``np.exp(x) - 1`` to avoid catastrophic
    cancellation when ``V_log`` is small.

    Parameters
    ----------
    mu_log : ndarray, shape (N,)
        Annualized mean log returns.
    V_log : ndarray, shape (N, N)
        Annualized log-return covariance.

    Returns
    -------
    (mu_arith, V_arith) : tuple of ndarray
        Arithmetic mean vector ``(N,)`` and covariance ``(N, N)``.
    """
    diag_V = np.diag(V_log)
    m = np.exp(mu_log + 0.5 * diag_V)
    mu_arith = m - 1.0
    V_arith = np.outer(m, m) * np.expm1(V_log)
    return mu_arith, V_arith


def fama_french_covariance(
    R_win: np.ndarray, F_win: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Estimate factor loadings and idiosyncratic variance via SVD-based OLS.

    Fits :math:`r_{i,t} = \alpha_i + \beta_i^\top f_t + \varepsilon_{i,t}` for
    every asset simultaneously, yielding the structured covariance

    .. math:: \Sigma_{FF} = B \Sigma_{factors} B^\top + \mathrm{diag}(D).

    ``np.linalg.lstsq`` (SVD) is used rather than the normal equations
    :math:`(F^\top F)^{-1} F^\top R`, which would square the condition number of
    the design matrix.

    Parameters
    ----------
    R_win : ndarray, shape (S, N)
        Asset log returns over the estimation window.
    F_win : ndarray, shape (S, K)
        Factor returns over the same window.

    Returns
    -------
    (B, V_factors, D_diag) : tuple of ndarray
        Loadings ``(N, K)`` excluding the intercept, factor covariance
        ``(K, K)``, and idiosyncratic variances ``(N,)``.
    """
    F_const = np.column_stack([np.ones(F_win.shape[0]), F_win])    # (S, K+1)
    B_full, _, _, _ = np.linalg.lstsq(F_const, R_win, rcond=None)  # (K+1, N)
    B = B_full[1:, :].T                                            # (N, K)
    resids = R_win - F_const @ B_full
    D_diag = np.var(resids, axis=0, ddof=1)
    V_factors = np.cov(F_win, rowvar=False, ddof=1)
    return B, V_factors, D_diag


def chol_with_jitter(V: np.ndarray, scale: float = 1e-8) -> np.ndarray:
    """Cholesky factor of ``V`` with trace-scaled jitter for stability.

    Sample covariance matrices are positive semi-definite in theory but can land
    marginally indefinite in floating point. Adding ``scale * tr(V) / N`` to the
    diagonal is scale-invariant, so the same ``scale`` behaves identically on
    daily and annualized matrices.

    The factor ``L`` lets the optimizers express :math:`x^\\top \\Sigma x` as
    ``sum_squares(L.T @ x)``, the recommended form for second-order cone solvers.
    """
    N = V.shape[0]
    jit = scale * (np.trace(V) / N + 1e-12)
    return np.linalg.cholesky(V + np.eye(N) * jit)


def shrink_covariance(V: np.ndarray, lam: float, target: str = "diag") -> np.ndarray:
    r"""Linear shrinkage of a sample covariance toward a structured target.

    .. math:: \tilde\Sigma = (1 - \lambda)\hat\Sigma + \lambda F

    Two targets are supported:

    ``'diag'``
        :math:`F = \mathrm{diag}(\hat\Sigma)` -- preserves variances exactly and
        damps only off-diagonal correlation noise, which is where Markowitz
        "error maximization" bites hardest.
    ``'identity'``
        :math:`F = (\mathrm{tr}(\hat\Sigma)/N) I` -- the Ledoit-Wolf identity
        target; also pulls variances toward their average, useful when ``N`` is
        large and individual variances are themselves noisy.

    Parameters
    ----------
    V : ndarray, shape (N, N)
        Sample covariance matrix.
    lam : float
        Shrinkage intensity in ``[0, 1]``; ``0`` is no shrinkage, ``1`` is full.
    target : {'diag', 'identity'}
        Structured target ``F``.

    Raises
    ------
    ValueError
        If ``lam`` falls outside ``[0, 1]`` or ``target`` is unrecognized.
    """
    if not (0.0 <= lam <= 1.0):
        raise ValueError(f"lam must be in [0, 1], got {lam}")
    if lam == 0.0:
        return V
    N = V.shape[0]
    if target == "diag":
        F = np.diag(np.diag(V))
    elif target == "identity":
        nu = np.trace(V) / N
        F = nu * np.eye(N)
    else:
        raise ValueError(f"Unknown target: {target!r} (expected 'diag' or 'identity')")
    return (1.0 - lam) * V + lam * F
