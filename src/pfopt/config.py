"""Universe definition and backtest configuration.

Every tunable lives here as a frozen dataclass field rather than as a module
constant, so a sweep is an immutable ``replace(cfg, delta_utility=2.0)`` rather
than a mutation of global state that silently leaks into the next run.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType

__all__ = ["Universe", "BacktestConfig", "DEFAULT_UNIVERSE", "DEFAULT_CONFIG"]

# Seven sectors x five US large caps. Chosen so that the LLM's sector-level
# views map onto tradable baskets, and so T/N ~ 7 with a 252-day lookback --
# comfortable enough that the sample covariance is well conditioned.
_SECTORS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "Tech":             ("NVDA", "MSFT", "AAPL", "AVGO", "ORCL"),
    "Healthcare":       ("JNJ", "UNH", "LLY", "ABBV", "MRK"),
    "Finance":          ("JPM", "GS", "V", "MS", "BAC"),
    "Consumer_Staples": ("PG", "KO", "WMT", "PEP", "COST"),
    "Entertainment":    ("DIS", "NFLX", "WBD", "CMCSA", "SONY"),
    "Defense":          ("LMT", "RTX", "NOC", "GD", "BA"),
    "Energy":           ("XOM", "CVX", "COP", "SLB", "EOG"),
})


@dataclass(frozen=True)
class Universe:
    """The investable set and its sector structure."""

    sector_map: Mapping[str, Sequence[str]] = field(default=_SECTORS)

    @property
    def tickers(self) -> list[str]:
        """All tickers in sector order. **This is the canonical column order**
        for every ``mu``, ``Sigma``, and weight vector in the project."""
        return [t for sec in self.sector_map.values() for t in sec]

    @property
    def n_assets(self) -> int:
        return len(self.tickers)

    @property
    def sectors(self) -> list[str]:
        return list(self.sector_map)

    def sector_of(self, ticker: str) -> str:
        """Reverse lookup from ticker to sector name.

        Raises
        ------
        KeyError
            If the ticker is not in the universe.
        """
        for sector, members in self.sector_map.items():
            if ticker in members:
                return sector
        raise KeyError(f"{ticker!r} is not in the universe")


@dataclass(frozen=True)
class BacktestConfig:
    """Walk-forward backtest parameters.

    Attributes
    ----------
    start_date, end_date : str
        Price history bounds (``YYYY-MM-DD``).
    lookback : int
        Trading days used to estimate ``mu`` and ``Sigma`` at each rebalance.
    rebalance_freq : int
        Trading days between rebalances; weights are held constant in between.
    tau : float
        Black-Litterman prior scaling. Under Idzorek's ``Omega`` the posterior
        mean is invariant to this, so it is not a meaningful tuning knob.
    delta_capm : float
        Risk aversion in the reverse-optimization prior ``Pi = delta * Sigma * w_mkt``.
    delta_utility : float
        Risk aversion in the utility-maximization objective.
    min_weight, max_weight : float
        Box constraints. The defaults are long-only with a 30% position cap.
    tc_rate : float
        Proportional transaction cost (10 bps).
    alpha_cvar : float
        CVaR tail level; 0.95 means the worst 5% of scenarios.
    kappa_robust : float
        Uncertainty radius for the robust SOCP variant.
    min_view_confidence : float
        Views below this stated confidence are discarded before the BL update.
    """

    start_date: str = "2020-01-01"
    end_date: str = "2026-02-24"
    lookback: int = 252
    rebalance_freq: int = 21
    tau: float = 0.05
    delta_capm: float = 1.5
    delta_utility: float = 1.0
    min_weight: float = 0.0
    max_weight: float = 0.30
    tc_rate: float = 0.0010
    alpha_cvar: float = 0.95
    kappa_robust: float = 1.5
    min_view_confidence: float = 0.5

    def with_(self, **overrides) -> BacktestConfig:
        """Return a copy with fields overridden -- the idiom for sweeps.

        >>> cfg = BacktestConfig()
        >>> cfg.with_(delta_utility=2.0).delta_utility
        2.0
        >>> cfg.delta_utility          # original is untouched
        1.0
        """
        return replace(self, **overrides)


DEFAULT_UNIVERSE = Universe()
DEFAULT_CONFIG = BacktestConfig()
