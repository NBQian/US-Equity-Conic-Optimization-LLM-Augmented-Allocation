"""Black-Litterman posterior estimation in Woodbury form.

The canonical posterior

.. math::
    \\mu_{BL} = \\left[(\\tau\\Sigma)^{-1} + P^\\top \\Omega^{-1} P\\right]^{-1}
                \\left[(\\tau\\Sigma)^{-1}\\Pi + P^\\top \\Omega^{-1} Q\\right]

requires inverting two ``N x N`` matrices, which is numerically fragile when
``Sigma`` is ill-conditioned. Applying the Woodbury identity gives the
algebraically equivalent form used here, which inverts only the ``k x k``
view-confidence matrix (``k`` is typically 1-3):

.. math::
    \\mu_{BL} = \\Pi + \\tau\\Sigma P^\\top
                (P \\tau\\Sigma P^\\top + \\Omega)^{-1} (Q - P\\Pi).

All solves go through ``np.linalg.solve`` rather than forming an explicit
inverse.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from .views import View

__all__ = [
    "construct_view_matrices",
    "posterior_mean",
    "posterior_cov_of_mean",
    "equilibrium_prior",
]


def equilibrium_prior(
    V: np.ndarray, w_mkt: np.ndarray, delta: float = 1.5
) -> np.ndarray:
    r"""CAPM equilibrium returns by reverse optimization: :math:`\Pi = \delta \Sigma w_{mkt}`.

    This is the Black-Litterman prior. It is intentionally noise-free -- it
    contains no sample means -- which is why the posterior degrades gracefully
    toward it when views are weak or absent.
    """
    return delta * (V @ w_mkt)


def construct_view_matrices(
    active_views: Sequence[View],
    sector_map: Mapping[str, Sequence[str]],
    tickers: Sequence[str],
    V: np.ndarray,
    tau: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Build the ``(P, Q, Omega)`` triple from a list of structured views.

    Each view is a relative, dollar-neutral statement: the pick matrix row
    assigns ``+1/n_long`` to every ticker on the long leg and ``-1/n_short`` to
    every ticker on the short leg, so the row sums to zero.

    View uncertainty follows Idzorek's specification,

    .. math:: \Omega_{kk} = \frac{1 - c_k}{c_k} P_k (\tau\Sigma) P_k^\top,

    where :math:`c_k` is the stated confidence. A useful property of this choice
    is that ``tau`` cancels between the Kalman gain and the regularizer, making
    the posterior mean invariant to ``tau``.

    A leg naming a sector expands through ``sector_map``; a leg naming a ticker
    directly is used as a singleton. Legs that resolve to no in-universe ticker
    are skipped, leaving that side of the view empty rather than raising.

    Parameters
    ----------
    active_views : sequence of View
        Views in force for the current rebalance.
    sector_map : mapping of str to sequence of str
        Sector name to constituent tickers.
    tickers : sequence of str
        Universe in optimizer column order.
    V : ndarray, shape (N, N)
        Prior covariance.
    tau : float
        Prior scaling constant.

    Returns
    -------
    (P, Q, Omega) : tuple of ndarray
        Pick matrix ``(k, N)``, view returns ``(k,)``, diagonal view
        uncertainty ``(k, k)``.
    """
    tickers = list(tickers)
    k = len(active_views)
    N = len(tickers)
    P = np.zeros((k, N))
    Q = np.zeros(k)
    omega_diag = np.empty(k)

    for vi, v in enumerate(active_views):
        if "long" in v:
            longs = sector_map.get(v["long"], [v["long"]])
            idx = [tickers.index(t) for t in longs if t in tickers]
            if idx:
                P[vi, idx] = 1.0 / len(idx)
        if "short" in v:
            shorts = sector_map.get(v["short"], [v["short"]])
            idx = [tickers.index(t) for t in shorts if t in tickers]
            if idx:
                P[vi, idx] = -1.0 / len(idx)

        Q[vi] = v["Q"]
        scale = (1.0 - v["conf"]) / max(v["conf"], 1e-2)
        omega_diag[vi] = max(scale * (P[vi] @ (tau * V) @ P[vi]), 1e-6)

    return P, Q, np.diag(omega_diag)


def posterior_mean(
    V: np.ndarray,
    w_mkt: np.ndarray,
    active_views: Sequence[View],
    sector_map: Mapping[str, Sequence[str]],
    tickers: Sequence[str],
    delta: float = 1.5,
    tau: float = 0.05,
) -> np.ndarray:
    r"""Black-Litterman posterior mean via the Woodbury identity.

    Inverts only a ``k x k`` matrix, where ``k`` is the number of active views.

    With no active views this returns :math:`\Pi` exactly -- the graceful
    degradation property that makes the model safe to run in months where the
    view source is silent.

    Returns
    -------
    ndarray, shape (N,)
        Posterior expected (arithmetic, annualized) returns.
    """
    Pi = equilibrium_prior(V, w_mkt, delta)
    if not active_views:
        return Pi
    P, Q, Omega = construct_view_matrices(active_views, sector_map, tickers, V, tau)
    tau_V_Pt = tau * V @ P.T
    S = P @ tau_V_Pt + Omega
    return Pi + tau_V_Pt @ np.linalg.solve(S, Q - P @ Pi)


def posterior_cov_of_mean(
    V: np.ndarray,
    P: np.ndarray,
    Omega: np.ndarray,
    tau: float = 0.05,
) -> np.ndarray:
    r"""Posterior covariance of the **mean** -- not of returns.

    .. math::
        \Sigma_{post,\mu} = \left[(\tau\Sigma)^{-1} + P^\top\Omega^{-1}P\right]^{-1}
        = \tau\Sigma - \tau\Sigma P^\top (P\tau\Sigma P^\top + \Omega)^{-1} P \tau\Sigma

    This falls out of the posterior computation for free and is the principled
    uncertainty ellipsoid for the robust solver in
    :func:`pfopt.solvers.build_robust_solver`: it tells the optimizer to be
    skeptical of ``mu_hat`` in exactly the directions where the Bayesian update
    left the most uncertainty.
    """
    tau_V = tau * V
    tau_V_Pt = tau_V @ P.T
    S = P @ tau_V_Pt + Omega
    return tau_V - tau_V_Pt @ np.linalg.solve(S, P @ tau_V)
