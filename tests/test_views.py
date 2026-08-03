"""Tests for view loading, validation, filtering, and perturbation."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pfopt.views import DEFAULT_VIEWS_PATH, filter_by_confidence, load_views, perturb_views


class TestLoadViews:
    def test_bundled_database_loads_and_validates(self):
        db = load_views()
        assert len(db) > 0
        assert all(len(k) == 7 and k[4] == "-" for k in db)
        assert not any(k.startswith("_") for k in db)     # metadata is stripped

    def test_every_bundled_view_has_a_usable_schema(self):
        for month, views in load_views().items():
            for v in views:
                assert {"long", "short", "Q", "conf"} <= v.keys(), month
                assert 0.0 < v["conf"] <= 1.0
                assert isinstance(v["Q"], (int, float))

    def test_rejects_bad_confidence(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps(
            {"2021-01": [{"long": "Tech", "short": "Energy", "Q": 0.1, "conf": 1.5}]}))
        with pytest.raises(ValueError, match="outside"):
            load_views(bad)

    def test_rejects_missing_keys(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"2021-01": [{"long": "Tech", "Q": 0.1}]}))
        with pytest.raises(ValueError, match="missing keys"):
            load_views(bad)

    def test_rejects_malformed_month_key(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps(
            {"Jan2021": [{"long": "Tech", "short": "Energy", "Q": 0.1, "conf": 0.8}]}))
        with pytest.raises(ValueError, match="Malformed month key"):
            load_views(bad)

    def test_validation_can_be_disabled(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({"2021-01": [{"long": "Tech"}]}))
        assert load_views(bad, validate=False)["2021-01"] == [{"long": "Tech"}]

    def test_default_path_exists(self):
        assert DEFAULT_VIEWS_PATH.exists()


class TestFilterByConfidence:
    def test_drops_below_threshold(self, views_db):
        assert len(filter_by_confidence(views_db["2021-06"], 0.5)) == 1

    def test_threshold_is_inclusive(self):
        views = [{"long": "A", "short": "B", "Q": 0.1, "conf": 0.5}]
        assert len(filter_by_confidence(views, 0.5)) == 1

    def test_empty_input_is_safe(self):
        assert filter_by_confidence([], 0.5) == []


class TestPerturbViews:
    @pytest.fixture
    def views(self):
        return [{"long": "Tech", "short": "Energy", "Q": 0.10, "conf": 0.9},
                {"long": "Finance", "short": "Defense", "Q": -0.05, "conf": 0.7}]

    def test_no_perturbation_is_a_faithful_copy(self, views):
        out = perturb_views(views, rng=np.random.default_rng(0))
        assert out == views
        assert out is not views                       # input not mutated

    def test_does_not_mutate_the_input(self, views):
        original = [dict(v) for v in views]
        perturb_views(views, flip_prob=1.0, Q_noise_sd=0.5,
                      rng=np.random.default_rng(0))
        assert views == original

    def test_flip_probability_one_inverts_every_sign(self, views):
        out = perturb_views(views, flip_prob=1.0, rng=np.random.default_rng(0))
        for before, after in zip(views, out, strict=True):
            assert after["Q"] == pytest.approx(-before["Q"])

    def test_flip_probability_zero_preserves_sign(self, views):
        out = perturb_views(views, flip_prob=0.0, rng=np.random.default_rng(0))
        for before, after in zip(views, out, strict=True):
            assert np.sign(after["Q"]) == np.sign(before["Q"])

    def test_intermediate_flip_rate_is_approximately_correct(self):
        many = [{"long": "A", "short": "B", "Q": 0.1, "conf": 0.8} for _ in range(4000)]
        out = perturb_views(many, flip_prob=0.3, rng=np.random.default_rng(0))
        flipped = sum(v["Q"] < 0 for v in out)
        assert 0.27 < flipped / len(many) < 0.33

    def test_confidence_noise_is_clipped_to_valid_range(self, views):
        out = perturb_views(views, conf_noise_sd=10.0, rng=np.random.default_rng(0))
        assert all(0.05 <= v["conf"] <= 0.99 for v in out)

    def test_is_reproducible_under_a_fixed_seed(self, views):
        a = perturb_views(views, 0.5, 0.05, 0.1, rng=np.random.default_rng(42))
        b = perturb_views(views, 0.5, 0.05, 0.1, rng=np.random.default_rng(42))
        assert a == b
