import json

import numpy as np
import pytest

from src.monitoring import drift


def make_profile(seed=0, n=2000):
    rng = np.random.default_rng(seed)
    texts = ["word " * int(length) for length in rng.integers(20, 200, size=n)]
    products = rng.choice(["Mortgage", "Debt collection", "Student loan"], size=n, p=[0.5, 0.3, 0.2])
    return drift.build_profile(texts, products, "v-test"), texts, products


def feed(monitor, texts, products, count):
    last = None
    for text, product in list(zip(texts, products))[:count]:
        stripped = text.strip()
        result = monitor.record(len(stripped), len(stripped.split()), str(product))
        last = result or last
    return last


def test_psi_is_zero_for_identical_distributions():
    assert drift.psi([0.5, 0.3, 0.2], [0.5, 0.3, 0.2]) == pytest.approx(0.0, abs=1e-9)


def test_psi_grows_with_the_shift():
    small = drift.psi([0.5, 0.3, 0.2], [0.45, 0.33, 0.22])
    large = drift.psi([0.5, 0.3, 0.2], [0.1, 0.2, 0.7])
    assert small < 0.05 < drift.DRIFT_THRESHOLD < large


def test_profile_has_the_three_features_and_sums_to_one():
    profile, _, _ = make_profile()
    assert set(profile["features"]) == {"text_length", "word_count", "product_share"}
    for feature in profile["features"].values():
        assert sum(feature["proportions"]) == pytest.approx(1.0, abs=1e-3)
    assert profile["features"]["product_share"]["categories"] == [
        "Debt collection", "Mortgage", "Student loan"
    ]


def test_same_traffic_shows_low_drift():
    profile, texts, products = make_profile()
    monitor = drift.DriftMonitor()
    monitor.set_reference(profile)
    result = feed(monitor, texts, products, 500)
    assert result is not None
    assert all(value < drift.DRIFT_THRESHOLD for value in result.values())


def test_shifted_traffic_shows_high_drift():
    profile, _, _ = make_profile()
    monitor = drift.DriftMonitor()
    monitor.set_reference(profile)
    short_texts = ["word " * 3] * 500
    only_credit = ["Mortgage"] * 500
    result = feed(monitor, short_texts, only_credit, 500)
    assert result["text_length"] >= drift.DRIFT_THRESHOLD
    assert result["word_count"] >= drift.DRIFT_THRESHOLD
    assert result["product_share"] >= drift.DRIFT_THRESHOLD


def test_drift_is_recalculated_every_100_predictions():
    profile, texts, products = make_profile()
    monitor = drift.DriftMonitor()
    monitor.set_reference(profile)
    calculations = 0
    for text, product in list(zip(texts, products))[:250]:
        stripped = text.strip()
        if monitor.record(len(stripped), len(stripped.split()), str(product)):
            calculations += 1
    assert calculations == 2  # after 100 and after 200


def test_unknown_product_goes_to_the_other_bucket():
    profile, texts, _ = make_profile()
    monitor = drift.DriftMonitor()
    monitor.set_reference(profile)
    result = feed(monitor, texts, ["Not a real product"] * 500, 500)
    assert result["product_share"] >= drift.DRIFT_THRESHOLD


def test_without_a_profile_nothing_is_computed():
    monitor = drift.DriftMonitor()
    assert monitor.record(100, 20, "Mortgage") is None


def test_set_reference_restarts_the_window():
    profile, texts, products = make_profile()
    monitor = drift.DriftMonitor()
    monitor.set_reference(profile)
    feed(monitor, texts, products, 99)
    monitor.set_reference(profile)
    assert monitor.record(100, 20, "Mortgage") is None  # count is 1, not 100


def test_load_profile_round_trip_and_unsafe_names(tmp_path):
    profile, _, _ = make_profile()
    (tmp_path / "drift_profile_v9.json").write_text(json.dumps(profile), encoding="utf-8")
    assert drift.load_profile("v9", tmp_path)["dataset_version"] == "v-test"
    assert drift.load_profile("v8", tmp_path) is None            # missing file
    assert drift.load_profile("../secrets", tmp_path) is None   # path trick
    assert drift.load_profile(None, tmp_path) is None
