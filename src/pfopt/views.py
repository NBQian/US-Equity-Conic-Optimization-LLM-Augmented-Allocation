"""Loading, validating, and perturbing LLM-generated Black-Litterman views.

.. warning::
   **Look-ahead bias.** The bundled view set (``data/llm_views.json``) was
   generated retrospectively by an LLM that knew what happened in each
   historical month. Results obtained with it are an **upper bound** on
   achievable performance, not a forecast. :func:`perturb_views` exists to
   quantify how much of that upper bound survives realistic view error -- see
   the view-quality stress test in the report.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np

__all__ = ["View", "ViewsDB", "load_views", "filter_by_confidence", "perturb_views",
           "DEFAULT_VIEWS_PATH"]

DEFAULT_VIEWS_PATH = Path(__file__).resolve().parents[2] / "data" / "llm_views.json"


class View(TypedDict, total=False):
    """One relative long/short view.

    Attributes
    ----------
    desc : str
        Human-readable rationale (the narrative the LLM was reasoning over).
    long : str
        Sector name or ticker on the long leg.
    short : str
        Sector name or ticker on the short leg.
    Q : float
        Expected excess return of the long-vs-short portfolio over the month.
    conf : float
        Stated confidence in ``(0, 1]``, mapped to view variance by Idzorek's rule.
    """

    desc: str
    long: str
    short: str
    Q: float
    conf: float


#: Month key (``"YYYY-MM"``) to the views in force for that month.
ViewsDB = dict[str, list[View]]

_REQUIRED_KEYS = {"long", "short", "Q", "conf"}


def load_views(path: Path | str | None = None, *, validate: bool = True) -> ViewsDB:
    """Load the view database from JSON, keyed by ``"YYYY-MM"``.

    Parameters
    ----------
    path : Path or str, optional
        JSON file to read. Defaults to the bundled ``data/llm_views.json``.
    validate : bool
        Check the schema of every view and raise on the first violation.
        Disable only if you are deliberately loading a partial fixture.

    Returns
    -------
    ViewsDB
        Month key to list of views.

    Raises
    ------
    ValueError
        If ``validate`` is set and a view is missing a required key, carries a
        confidence outside ``(0, 1]``, or sits under a malformed month key.
    """
    path = Path(path) if path is not None else DEFAULT_VIEWS_PATH
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)

    db: ViewsDB = {k: v for k, v in payload.items() if not k.startswith("_")}
    if validate:
        _validate(db)
    return db


def _validate(db: ViewsDB) -> None:
    for month, views in db.items():
        if len(month) != 7 or month[4] != "-":
            raise ValueError(f"Malformed month key {month!r}; expected 'YYYY-MM'")
        for i, v in enumerate(views):
            missing = _REQUIRED_KEYS - v.keys()
            if missing:
                raise ValueError(f"{month} view {i}: missing keys {sorted(missing)}")
            if not 0.0 < v["conf"] <= 1.0:
                raise ValueError(
                    f"{month} view {i}: conf={v['conf']} outside (0, 1]"
                )


def filter_by_confidence(views: Sequence[View], min_conf: float = 0.5) -> list[View]:
    """Drop views the source was not confident about.

    Low-confidence views are near-noise: Idzorek's rule already inflates their
    ``Omega``, so they barely move the posterior while still costing a row in
    the ``k x k`` solve. Filtering at 0.5 is the cheaper equivalent.
    """
    return [v for v in views if v["conf"] >= min_conf]


def perturb_views(
    views: Sequence[View],
    flip_prob: float = 0.0,
    Q_noise_sd: float = 0.0,
    conf_noise_sd: float = 0.0,
    rng: np.random.Generator | None = None,
) -> list[View]:
    """Return a copy of ``views`` degraded by sign flips and additive noise.

    This is the machinery behind the view-quality stress test. The three knobs
    model distinct failure modes of a real forecaster:

    ``flip_prob``
        Probability the directional call is inverted -- the LLM was simply
        wrong about which way the trade goes.
    ``Q_noise_sd``
        Gaussian noise on the magnitude -- the direction is right but the
        expected return is miscalibrated.
    ``conf_noise_sd``
        Gaussian noise on the confidence, clipped to ``[0.05, 0.99]`` -- the
        LLM is over- or under-confident.

    Sweeping ``flip_prob`` from 0 to 1 traces Sharpe as a function of
    directional accuracy, and the crossing point against a naive benchmark is
    the minimum accuracy at which the framework earns its keep.

    Parameters
    ----------
    views : sequence of View
        Views to degrade. Not mutated.
    rng : numpy.random.Generator, optional
        Seeded generator. Defaults to ``default_rng(0)`` for reproducibility.

    Returns
    -------
    list of View
        Perturbed copies.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    out: list[View] = []
    for v in views:
        v2 = dict(v)
        if rng.random() < flip_prob:
            v2["Q"] = -v2["Q"]
        v2["Q"] = float(v2["Q"] + rng.normal(0.0, Q_noise_sd))
        v2["conf"] = float(np.clip(v2["conf"] + rng.normal(0.0, conf_noise_sd), 0.05, 0.99))
        out.append(v2)  # type: ignore[arg-type]
    return out
