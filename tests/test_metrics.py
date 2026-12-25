"""Tests for FeaturewiseGini, ScalarMean, ScalarStddev, ScalarCV, Dot, and SummarizeMetricValues."""

from __future__ import annotations

import math

import pytest

from sim_evaluator import (
    ComparableFeature,
    MetricValue,
    MultiSetFeature,
    dot,
    featurewise_gini,
    scalar_cv,
    scalar_mean,
    scalar_stddev,
    summarize_metric_values,
)


def _brute_force_featurewise_gini(features: list[MultiSetFeature[str | int]]) -> float:
    n = len(features)
    union = set().union(*(f.features for f in features))
    if not union:
        return 0.0
    per_feature = []
    for elem in union:
        counts = [f.elem2counts.get(elem, 0) for f in features]
        pair_sum = sum(
            abs(counts[i] - counts[j]) for i in range(n) for j in range(i + 1, n)
        )
        per_feature.append(pair_sum / ((n - 1) * sum(counts)))
    return sum(per_feature) / len(union)


class TestMetricValue:
    def test_valid_tags_and_directions(self) -> None:
        d = MetricValue.distance(0.25)
        s = MetricValue.similarity(0.75)
        b = MetricValue.bigger_is_better(12.5, unit="ops/s")
        sm = MetricValue.smaller_is_better(0.0, unit="ms")
        assert d.prefers_smaller is True
        assert s.prefers_smaller is False
        assert b.prefers_smaller is False
        assert sm.prefers_smaller is True
        assert s.tag == "similarity"

    def test_rejects_legacy_misspelled_simularity_tag(self) -> None:
        with pytest.raises(ValueError, match="Unsupported MetricValue tag"):
            MetricValue(tag="simularity", value=0.5)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf"), float("-inf")])
    def test_distance_and_similarity_bounds(self, bad: float) -> None:
        with pytest.raises(ValueError):
            MetricValue.distance(bad)
        with pytest.raises(ValueError):
            MetricValue.similarity(bad)

    @pytest.mark.parametrize("bad", [-1e-9, float("nan"), float("inf"), float("-inf")])
    def test_unbounded_nonnegative_tags(self, bad: float) -> None:
        with pytest.raises(ValueError):
            MetricValue.bigger_is_better(bad)
        with pytest.raises(ValueError):
            MetricValue.smaller_is_better(bad)

    def test_rejects_bool_value(self) -> None:
        with pytest.raises(TypeError):
            MetricValue(tag="distance", value=True)  # type: ignore[arg-type]


class TestFeaturewiseGini:
    def test_empty_sets_return_zero_distance(self) -> None:
        res2 = featurewise_gini([MultiSetFeature.empty(), MultiSetFeature.empty()])
        assert res2 == MetricValue.distance(0.0)

        res3 = featurewise_gini(
            [MultiSetFeature.empty(), MultiSetFeature.empty(), MultiSetFeature.empty()]
        )
        assert res3 == MetricValue.distance(0.0)

    def test_identical_multisets_return_zero(self) -> None:
        a = MultiSetFeature.from_counts({"f1": 3, "f2": 7})
        b = MultiSetFeature.from_counts({"f1": 3, "f2": 7})
        c = MultiSetFeature.from_counts({"f1": 3, "f2": 7})
        assert featurewise_gini([a, b]) == MetricValue.distance(0.0)
        assert featurewise_gini([a, b, c]) == MetricValue.distance(0.0)

    def test_disjoint_sets_return_one_for_n2_and_n3(self) -> None:
        a = MultiSetFeature.from_counts({"a": 10})
        b = MultiSetFeature.from_counts({"b": 1})
        c = MultiSetFeature.from_counts({"c": 5})
        assert featurewise_gini([a, b]) == MetricValue.distance(1.0)
        assert featurewise_gini([a, b, c]) == MetricValue.distance(1.0)

    def test_n2_missing_feature_and_repeated_counts_equal_weight(self) -> None:
        # Union = {"shared_same", "shared_diff", "only_a"}
        # shared_same: |100 - 100| / 200 = 0
        # shared_diff: |3 - 1| / 4 = 0.5
        # only_a: |1 - 0| / 1 = 1.0
        # Equal-weighted mean = (0 + 0.5 + 1.0) / 3 = 0.5 (not count-weighted!)
        a = MultiSetFeature.from_counts({"shared_same": 100, "shared_diff": 3, "only_a": 1})
        b = MultiSetFeature.from_counts({"shared_same": 100, "shared_diff": 1})
        res = featurewise_gini([a, b])
        assert res.tag == "distance"
        assert math.isclose(res.value, 0.5, rel_tol=0.0, abs_tol=1e-12)

    def test_n3_matches_exact_pairwise_definition(self) -> None:
        feats: list[MultiSetFeature[str | int]] = [
            MultiSetFeature.from_counts({"x": 4, "y": 2, "only0": 5}),
            MultiSetFeature.from_counts({"x": 2, "y": 2}),
            MultiSetFeature.from_counts({"x": 0 + 1, "z": 3}),
        ]
        expected = _brute_force_featurewise_gini(feats)
        actual = featurewise_gini(feats)
        assert actual.tag == "distance"
        assert math.isclose(actual.value, expected, rel_tol=0.0, abs_tol=1e-12)

    def test_one_empty_one_nonempty_is_one(self) -> None:
        res = featurewise_gini([MultiSetFeature.from_counts({1: 4}), MultiSetFeature.empty()])
        assert res == MetricValue.distance(1.0)

    def test_requires_at_least_two_samples(self) -> None:
        with pytest.raises(ValueError, match="at least 2"):
            featurewise_gini([MultiSetFeature.from_counts({"a": 1})])

    def test_multiset_validation_rejects_bad_counts_and_keys(self) -> None:
        ms = MultiSetFeature(elem2counts={"a": 2, "b": 1})
        assert ms.features == frozenset({"a", "b"})
        with pytest.raises(ValueError):
            MultiSetFeature(elem2counts={"a": 0})
        with pytest.raises(ValueError):
            MultiSetFeature(elem2counts={"a": -3})
        with pytest.raises(ValueError):
            MultiSetFeature(elem2counts={"a": True})
        with pytest.raises(TypeError):
            MultiSetFeature(elem2counts={True: 1})


class TestScalarMetrics:
    def test_n2_stddev_and_cv_identities(self) -> None:
        feats = [
            ComparableFeature.float_feature(10.0, unit="ms"),
            ComparableFeature.float_feature(30.0, unit="ms"),
        ]
        mean = scalar_mean(feats)
        std = scalar_stddev(feats)
        cv = scalar_cv(feats)

        assert mean == MetricValue.smaller_is_better(20.0, unit="ms")
        # For N=2: stddev == |a - b| / 2 == 10.0
        assert std == MetricValue.smaller_is_better(10.0, unit="ms")
        # For N=2: cv == |a - b| / (a + b) == 20 / 40 == 0.5, unitless
        assert cv == MetricValue.smaller_is_better(0.5, unit=None)

    def test_zero_mean_cv_returns_zero(self) -> None:
        int_zeros = [ComparableFeature.int_feature(0), ComparableFeature.int_feature(0)]
        float_zeros = [
            ComparableFeature.float_feature(0.0, unit="s"),
            ComparableFeature.float_feature(0.0, unit="s"),
            ComparableFeature.float_feature(0.0, unit="s"),
        ]
        assert scalar_cv(int_zeros) == MetricValue.smaller_is_better(0.0, unit=None)
        assert scalar_cv(float_zeros) == MetricValue.smaller_is_better(0.0, unit=None)
        assert scalar_stddev(float_zeros) == MetricValue.smaller_is_better(0.0, unit="s")

    def test_cv_can_exceed_one(self) -> None:
        feats = [
            ComparableFeature.int_feature(0),
            ComparableFeature.int_feature(0),
            ComparableFeature.int_feature(0),
            ComparableFeature.int_feature(10),
        ]
        # mean = 2.5, pop_std = sqrt(18.75), cv = sqrt(3) > 1
        cv = scalar_cv(feats)
        assert cv.tag == "smaller_is_better"
        assert cv.unit is None
        assert math.isclose(cv.value, math.sqrt(3.0), rel_tol=0.0, abs_tol=1e-12)
        assert cv.value > 1.0

    def test_rejects_mixed_scalar_branches_and_units(self) -> None:
        mixed = [ComparableFeature.int_feature(1), ComparableFeature.float_feature(1.0)]
        with pytest.raises(ValueError, match="homogeneous scalar feature branch"):
            scalar_stddev(mixed)

        diff_units = [
            ComparableFeature.float_feature(1.0, unit="ms"),
            ComparableFeature.float_feature(2.0, unit="s"),
        ]
        with pytest.raises(ValueError, match="consistent scalar unit"):
            scalar_cv(diff_units)

    def test_rejects_non_finite_and_negative_scalar_features(self) -> None:
        for bad in [-1.0, float("nan"), float("inf"), float("-inf")]:
            with pytest.raises(ValueError):
                ComparableFeature.float_feature(bad)
        with pytest.raises(ValueError):
            ComparableFeature.int_feature(-1)
        with pytest.raises(TypeError):
            ComparableFeature.int_feature(True)


class TestDotAndSummarize:
    def test_dot_normalizes_weights_without_scaling_values(self) -> None:
        # Unnormalized weights [2, 6] -> [0.25, 0.75]; bigger_is_better values > 1.0 stay unscaled
        res = dot(
            [MetricValue.bigger_is_better(10.0), MetricValue.bigger_is_better(2.0)],
            [2.0, 6.0],
        )
        assert math.isclose(res, 10.0 * 0.25 + 2.0 * 0.75, rel_tol=0.0, abs_tol=1e-12)

    def test_dot_supports_all_four_homogeneous_tags(self) -> None:
        assert math.isclose(
            dot([MetricValue.distance(0.2), MetricValue.distance(0.8)], [0.5, 0.5]),
            0.5,
            abs_tol=1e-12,
        )
        assert math.isclose(
            dot([MetricValue.similarity(0.9), MetricValue.similarity(0.5)], [0.25, 0.75]),
            0.6,
            abs_tol=1e-12,
        )
        assert math.isclose(
            dot(
                [MetricValue.smaller_is_better(4.0), MetricValue.smaller_is_better(12.0)],
                [1.0, 3.0],
            ),
            10.0,
            abs_tol=1e-12,
        )

    def test_dot_allows_individual_zero_weight(self) -> None:
        res = dot(
            [MetricValue.smaller_is_better(99.0), MetricValue.smaller_is_better(4.5)],
            [0.0, 3.0],
        )
        assert math.isclose(res, 4.5, rel_tol=0.0, abs_tol=1e-12)

    def test_dot_rejects_mixed_tags_and_bare_floats(self) -> None:
        with pytest.raises(ValueError, match="same tag"):
            dot([MetricValue.distance(0.2), MetricValue.similarity(0.8)], [0.5, 0.5])
        with pytest.raises(ValueError, match="same tag"):
            dot([MetricValue.distance(0.2), MetricValue.smaller_is_better(0.2)], [0.5, 0.5])
        with pytest.raises(TypeError, match="MetricValue"):
            dot([0.2, 0.8], [0.5, 0.5])  # type: ignore[list-item]

    def test_dot_rejects_all_zero_negative_and_non_finite(self) -> None:
        vals = [MetricValue.smaller_is_better(1.0), MetricValue.smaller_is_better(2.0)]
        with pytest.raises(ValueError, match="strictly positive"):
            dot(vals, [0.0, 0.0])
        with pytest.raises(ValueError, match="non-negative"):
            dot(vals, [-0.1, 1.1])
        with pytest.raises(ValueError, match="finite"):
            dot(vals, [float("inf"), 0.5])
        with pytest.raises(ValueError, match="equal length"):
            dot([MetricValue.distance(0.5)], [0.5, 0.5])
        with pytest.raises(ValueError, match="non-empty"):
            dot([], [])

    def test_summarize_metric_values(self) -> None:
        stats = summarize_metric_values(
            [
                MetricValue.bigger_is_better(2.0, unit="GB/s"),
                MetricValue.bigger_is_better(4.0, unit="GB/s"),
                MetricValue.bigger_is_better(6.0, unit="GB/s"),
            ]
        )
        assert stats.mean == MetricValue.bigger_is_better(4.0, unit="GB/s")
        assert math.isclose(stats.stddev, math.sqrt(8.0 / 3.0), rel_tol=0.0, abs_tol=1e-12)
        assert stats.count == 3

    def test_summarize_rejects_empty_and_mixed_tags(self) -> None:
        with pytest.raises(ValueError):
            summarize_metric_values([])
        with pytest.raises(ValueError, match="homogeneous tags"):
            summarize_metric_values([MetricValue.distance(0.1), MetricValue.similarity(0.9)])
