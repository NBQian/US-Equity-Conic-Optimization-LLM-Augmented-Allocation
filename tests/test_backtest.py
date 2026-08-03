"""Integration tests for the walk-forward backtest engine.

These run the full loop on synthetic data. They are marked ``slow`` -- use
``pytest -m "not slow"`` for the fast unit-test pass.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pfopt.backtest import (
    ALL_STRATEGIES,
    run_backtest,
    run_shrinkage_backtest,
    run_target_matched_backtest,
)


class TestStrategySelection:
    def test_rejects_unknown_strategy_names(self, market_data, universe, config, views_db):
        with pytest.raises(ValueError, match="Unknown strategies"):
            run_backtest(market_data, universe, config, views_db,
                         strategies=["NotAStrategy"], verbose=False)

    def test_subset_runs_only_what_was_asked_for(self, market_data, universe, config, views_db):
        result = run_backtest(market_data, universe, config, views_db,
                              strategies=["BL_Sample", "EqualWeight"], verbose=False)
        assert set(result.strategies) == {"BL_Sample", "EqualWeight"}

    def test_output_order_is_canonical_not_insertion_order(
        self, market_data, universe, config, views_db
    ):
        """Guards reproducible figure legends and colors: iteration order must
        follow ALL_STRATEGIES regardless of how the request was ordered."""
        requested = ["RiskParity", "BL_Sample", "EqualWeight"]
        result = run_backtest(market_data, universe, config, views_db,
                              strategies=requested, verbose=False)
        expected = [s for s in ALL_STRATEGIES if s in set(requested)]
        assert result.strategies == expected


@pytest.mark.slow
class TestRunBacktest:
    @pytest.fixture(scope="class")
    def result(self, market_data, universe, config, views_db):
        return run_backtest(market_data, universe, config, views_db, verbose=False)

    def test_produces_every_strategy(self, result):
        assert set(result.strategies) == set(ALL_STRATEGIES)

    def test_all_series_share_one_index(self, result):
        indices = [s.index for s in result.returns.values()]
        for idx in indices[1:]:
            pd.testing.assert_index_equal(idx, indices[0])

    def test_weights_are_feasible_at_every_rebalance(self, result, config):
        for name, w in result.weights.items():
            sums = w.sum(axis=1)
            assert np.allclose(sums, 1.0, atol=1e-5), name
            assert w.values.min() >= -1e-6, name
            # Benchmarks are not bound by the optimizer's position cap.
            if name not in {"MarketCap", "RiskParity", "EqualWeight"}:
                assert w.values.max() <= config.max_weight + 1e-5, name

    def test_returns_are_finite_and_plausible(self, result):
        for name, s in result.returns.items():
            assert np.isfinite(s.values).all(), name
            assert s.abs().max() < 0.5, name

    def test_equal_weight_holds_constant_weights(self, result):
        w = result.weights["EqualWeight"]
        assert w.std(axis=0).max() == pytest.approx(0.0, abs=1e-12)

    def test_transaction_costs_reduce_cumulative_return(self, result):
        gross = (1 + result["BL_Sample"]).prod()
        net = (1 + result["BL_Sample_TC"]).prod()
        assert net < gross

    def test_no_lookahead_first_rebalance_needs_a_full_window(self, result, config, market_data):
        """The first out-of-sample date must sit at exactly `lookback`."""
        first = result["BL_Sample"].index[0]
        assert first == market_data.R_log.index[config.lookback]

    def test_is_deterministic(self, market_data, universe, config, views_db, result):
        again = run_backtest(market_data, universe, config, views_db, verbose=False)
        for name in ALL_STRATEGIES:
            np.testing.assert_allclose(again[name].values, result[name].values, atol=1e-9)


@pytest.mark.slow
class TestViewPerturbation:
    def test_zero_perturbation_reproduces_the_baseline(
        self, market_data, universe, config, views_db
    ):
        kw = dict(strategies=["BL_Sample"], verbose=False)
        base = run_backtest(market_data, universe, config, views_db, **kw)
        same = run_backtest(market_data, universe, config, views_db,
                            perturbation=dict(flip_prob=0.0, Q_noise_sd=0.0,
                                              conf_noise_sd=0.0,
                                              rng=np.random.default_rng(0)), **kw)
        np.testing.assert_allclose(base["BL_Sample"].values,
                                   same["BL_Sample"].values, atol=1e-10)

    def test_flipping_views_changes_the_allocation(
        self, market_data, universe, config, views_db
    ):
        kw = dict(strategies=["BL_Sample"], verbose=False)
        base = run_backtest(market_data, universe, config, views_db, **kw)
        flipped = run_backtest(market_data, universe, config, views_db,
                               perturbation=dict(flip_prob=1.0,
                                                 rng=np.random.default_rng(0)), **kw)
        assert not np.allclose(base.weights["BL_Sample"].values,
                               flipped.weights["BL_Sample"].values)


@pytest.mark.slow
class TestTargetMatchedBacktest:
    def test_both_solvers_produce_aligned_series(
        self, market_data, universe, config, views_db
    ):
        out = run_target_matched_backtest(market_data, universe, config, views_db,
                                          verbose=False)
        pd.testing.assert_index_equal(out["returns_var"].index, out["returns_cvar"].index)
        assert out["n_rebalances"] > 0
        assert 0 <= out["n_infeasible_var"] <= out["n_rebalances"]

    def test_the_two_risk_measures_pick_different_portfolios(
        self, market_data, universe, config, views_db
    ):
        out = run_target_matched_backtest(market_data, universe, config, views_db,
                                          verbose=False)
        l1 = (out["weights_var"] - out["weights_cvar"]).abs().sum(axis=1)
        assert l1.mean() > 0.01


@pytest.mark.slow
class TestShrinkageBacktest:
    def test_requires_exactly_one_lambda_specification(
        self, market_data, universe, config, views_db
    ):
        for kwargs in ({}, dict(lam_fixed=0.1, lam_cv_grid=[0.0, 0.5])):
            with pytest.raises(ValueError, match="exactly one"):
                run_shrinkage_backtest(market_data, universe, config, views_db, **kwargs)

    def test_fixed_lambda_is_recorded_at_every_rebalance(
        self, market_data, universe, config, views_db
    ):
        _, w, lams = run_shrinkage_backtest(market_data, universe, config, views_db,
                                            lam_fixed=0.25)
        assert len(lams) == len(w)
        assert set(lams) == {0.25}

    def test_lambda_zero_matches_the_unshrunk_backtest(
        self, market_data, universe, config, views_db
    ):
        r_shrunk, _, _ = run_shrinkage_backtest(market_data, universe, config,
                                                views_db, lam_fixed=0.0)
        base = run_backtest(market_data, universe, config, views_db,
                            strategies=["BL_Sample"], verbose=False)
        np.testing.assert_allclose(r_shrunk.values, base["BL_Sample"].values, atol=1e-8)

    def test_cv_selects_from_the_supplied_grid(
        self, market_data, universe, config, views_db
    ):
        grid = [0.0, 0.2, 0.6]
        _, _, lams = run_shrinkage_backtest(market_data, universe, config, views_db,
                                            lam_cv_grid=grid)
        assert set(lams) <= set(grid)
