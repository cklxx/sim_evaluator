"""Built-in metric algorithms and aggregation helpers from `docs/general-metrics-evaluator.md`."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from .rp_expr_adapter import LixinqiRpExprAdapter, RpExprAdapter
from .types import (
    VALID_METRIC_VALUE_TAGS,
    ComparableFeature,
    DotOutcome,
    DotResult,
    ElementT,
    MetricStatistics,
    MetricValue,
    MultiSetFeature,
    SeqFeature,
    is_strict_int,
    is_strict_number,
)


def featurewise_gini(features: Sequence[MultiSetFeature[ElementT]]) -> MetricValue:
    """Compute equal-weighted per-feature normalized Gini distance across N >= 2 multisets.

    Formula:
        P = (1 / |U|) * sum_{x in U} [ sum_{1 <= i < j <= N} |c_i(x) - c_j(x)|
                                       / ((N - 1) * sum_{i=1}^N c_i(x)) ]
    Missing features have count 0. When all feature sets are empty (|U| == 0), returns distance 0.0.
    """
    n = len(features)
    if n < 2:
        raise ValueError(f"FeaturewiseGini requires at least 2 samples, got {n}")

    validated: list[MultiSetFeature[ElementT]] = []
    for idx, feat in enumerate(features):
        if not isinstance(feat, MultiSetFeature):
            raise TypeError(
                f"FeaturewiseGini sample {idx} must be MultiSetFeature, got {type(feat).__name__}"
            )
        validated.append(feat)

    union: set[ElementT] = set()
    for feat in validated:
        union.update(feat.elem2counts.keys())

    if not union:
        return MetricValue.distance(0.0)

    contributions: list[float] = []
    for elem in union:
        counts = sorted(feat.elem2counts.get(elem, 0) for feat in validated)
        total = sum(counts)
        if total <= 0:
            raise ValueError(f"Feature {elem!r} in union has non-positive total count {total}")
        # Exact O(N log N) identity for sum_{0 <= i < j < N} |c_i - c_j|
        pairwise_abs_diff = sum((2 * idx - n + 1) * c for idx, c in enumerate(counts))
        contributions.append(pairwise_abs_diff / ((n - 1) * total))

    distance = math.fsum(contributions) / len(union)
    # Guard only against floating-point boundary epsilon (mathematical range is [0, 1])
    if distance < 0.0 and distance > -1e-12:
        distance = 0.0
    elif distance > 1.0 and distance < 1.0 + 1e-12:
        distance = 1.0
    return MetricValue.distance(distance)


def structural_diff(
    features: Sequence[SeqFeature],
    *,
    gini: Callable[[Sequence[MultiSetFeature[ElementT]]], MetricValue] = featurewise_gini,
    adapter: RpExprAdapter | None = None,
) -> MetricValue:
    """Compute structural difference across N >= 2 ordered sequences via joint rp_expr folding."""
    n = len(features)
    if n < 2:
        raise ValueError(f"StructuralDiff requires at least 2 sequences, got {n}")

    normalized_seqs: list[SeqFeature] = []
    for idx, seq in enumerate(features):
        if not isinstance(seq, (list, tuple)):
            raise TypeError(
                f"StructuralDiff sample {idx} must be a sequence (list or tuple), "
                f"got {type(seq).__name__}"
            )
        normalized_seqs.append(tuple(seq))

    resolved_adapter = adapter if adapter is not None else LixinqiRpExprAdapter()
    multisets = resolved_adapter.sequences_to_multisets(normalized_seqs)
    if len(multisets) != n:
        raise RuntimeError(
            f"RpExprAdapter returned {len(multisets)} multisets for {n} input sequences"
        )
    return gini(multisets)


def _extract_scalar_values(
    features: Sequence[ComparableFeature],
    *,
    metric_name: str,
) -> tuple[list[float], str | None]:
    n = len(features)
    if n < 2:
        raise ValueError(f"{metric_name} requires at least 2 scalar samples, got {n}")

    expected_tag: str | None = None
    expected_unit: str | None = None
    values: list[float] = []

    for idx, feat in enumerate(features):
        if not isinstance(feat, ComparableFeature):
            raise TypeError(
                f"{metric_name} sample {idx} must be ComparableFeature, got {type(feat).__name__}"
            )
        if feat.tag not in ("int_feature", "float_feature"):
            raise ValueError(
                f"{metric_name} requires int_feature or float_feature, "
                f"got {feat.tag!r} at index {idx}"
            )
        if expected_tag is None:
            expected_tag = feat.tag
            expected_unit = feat.unit
        else:
            if feat.tag != expected_tag:
                raise ValueError(
                    f"{metric_name} requires homogeneous scalar feature branch: "
                    f"expected {expected_tag!r}, got {feat.tag!r} at index {idx}"
                )
            if feat.unit != expected_unit:
                raise ValueError(
                    f"{metric_name} requires consistent scalar unit: "
                    f"expected {expected_unit!r}, got {feat.unit!r} at index {idx}"
                )
        raw = feat.value
        if feat.tag == "int_feature":
            if not is_strict_int(raw):
                raise TypeError(f"{metric_name} int_feature must be int at index {idx}")
            val = float(raw)
        else:
            if not is_strict_number(raw):
                raise TypeError(f"{metric_name} float_feature must be number at index {idx}")
            val = float(raw)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(
                f"{metric_name} requires non-negative finite scalar, got {raw!r} at index {idx}"
            )
        values.append(val)

    return values, expected_unit


def scalar_mean(features: Sequence[ComparableFeature]) -> MetricValue:
    """Internal helper: arithmetic mean of N >= 2 non-negative finite scalar features.

    Not a member of ``CalcMetric`` / ``MetricValueCalcMap``; used only to populate
    auxiliary ``ground_truth_scalar_mean`` and ``simulated_scalar_mean`` fields.
    """
    values, unit = _extract_scalar_values(features, metric_name="ScalarMean")
    mean = math.fsum(values) / len(values)
    return MetricValue.smaller_is_better(mean, unit=unit)


def scalar_stddev(features: Sequence[ComparableFeature]) -> MetricValue:
    """Population standard deviation of N >= 2 non-negative finite scalar features."""
    values, unit = _extract_scalar_values(features, metric_name="ScalarStddev")
    mean = math.fsum(values) / len(values)
    variance = math.fsum((v - mean) ** 2 for v in values) / len(values)
    stddev = math.sqrt(max(0.0, variance))
    return MetricValue.smaller_is_better(stddev, unit=unit)


def scalar_cv(features: Sequence[ComparableFeature]) -> MetricValue:
    """Coefficient of variation (population stddev / mean) of N >= 2 non-negative finite scalars.

    Unitless and not upper-bounded by 1. When mean == 0 (all samples are 0), returns 0.0.
    """
    values, _unit = _extract_scalar_values(features, metric_name="ScalarCV")
    mean = math.fsum(values) / len(values)
    if mean == 0.0:
        return MetricValue.smaller_is_better(0.0, unit=None)
    variance = math.fsum((v - mean) ** 2 for v in values) / len(values)
    stddev = math.sqrt(max(0.0, variance))
    return MetricValue.smaller_is_better(stddev / mean, unit=None)


def summarize_metric_values(values: Sequence[MetricValue]) -> MetricStatistics:
    """Compute arithmetic mean (preserving tag & unit) and population stddev over MetricValues."""
    n = len(values)
    if n == 0:
        raise ValueError("SummarizeMetricValues requires a non-empty list of MetricValue")

    first = values[0]
    if not isinstance(first, MetricValue):
        raise TypeError(
            f"SummarizeMetricValues item 0 must be MetricValue, got {type(first).__name__}"
        )

    tag = first.tag
    unit = first.unit
    nums: list[float] = []
    for idx, item in enumerate(values):
        if not isinstance(item, MetricValue):
            raise TypeError(
                f"SummarizeMetricValues item {idx} must be MetricValue, got {type(item).__name__}"
            )
        if item.tag != tag:
            raise ValueError(
                f"SummarizeMetricValues requires homogeneous tags: "
                f"expected {tag!r}, got {item.tag!r} at index {idx}"
            )
        if item.unit != unit:
            raise ValueError(
                f"SummarizeMetricValues requires homogeneous units: "
                f"expected {unit!r}, got {item.unit!r} at index {idx}"
            )
        nums.append(item.value)

    mean_raw = math.fsum(nums) / n
    if tag in ("distance", "similarity"):
        if mean_raw < 0.0 and mean_raw > -1e-12:
            mean_raw = 0.0
        elif mean_raw > 1.0 and mean_raw < 1.0 + 1e-12:
            mean_raw = 1.0
    variance = math.fsum((x - mean_raw) ** 2 for x in nums) / n
    stddev = math.sqrt(max(0.0, variance))
    if not math.isfinite(stddev):
        raise ValueError(f"SummarizeMetricValues produced non-finite stddev: {stddev!r}")

    return MetricStatistics(
        mean=MetricValue(tag=tag, value=mean_raw, unit=unit),
        stddev=stddev,
        count=n,
    )


def dot(values: Sequence[MetricValue], weights: Sequence[float]) -> DotResult:
    """Validate homogeneous `MetricValue` tags/ranges, normalize weights, and compute dot product.

    All items in `values` must be `MetricValue` instances sharing the exact same sum-type tag
    (`distance`, `similarity`, `bigger_is_better`, or `smaller_is_better`). Mixed tags or bare
    scalars are rejected; metric scale, unit, and direction are never implicitly converted.
    """
    if len(values) == 0:
        raise ValueError("Dot requires a non-empty MetricValue sequence")
    if len(values) != len(weights):
        raise ValueError(
            f"Dot requires values and weights of equal length, "
            f"got {len(values)} and {len(weights)}"
        )

    expected_tag: str | None = None
    clean_values: list[float] = []
    for idx, item in enumerate(values):
        if not isinstance(item, MetricValue):
            raise TypeError(
                f"Dot values[{idx}] must be MetricValue (wrap bare scalars explicitly), "
                f"got {type(item).__name__}"
            )
        if item.tag not in VALID_METRIC_VALUE_TAGS:
            raise ValueError(f"Dot values[{idx}] has unsupported tag {item.tag!r}")
        if expected_tag is None:
            expected_tag = item.tag
        elif item.tag != expected_tag:
            raise ValueError(
                f"Dot requires all MetricValue items to share the same tag: "
                f"expected {expected_tag!r}, got {item.tag!r} at index {idx}"
            )
        fval = float(item.value)
        if not math.isfinite(fval):
            raise ValueError(f"Dot values[{idx}] must be finite, got {item.value!r}")
        if expected_tag in ("distance", "similarity"):
            if fval < 0.0 or fval > 1.0:
                raise ValueError(
                    f"Dot values[{idx}] ({expected_tag!r}) must be within [0, 1], got {fval!r}"
                )
        elif fval < 0.0:
            raise ValueError(
                f"Dot values[{idx}] ({expected_tag!r}) must be >= 0, got {fval!r}"
            )
        clean_values.append(fval)

    assert expected_tag is not None

    clean_weights: list[float] = []
    for idx, weight in enumerate(weights):
        if not is_strict_number(weight):
            raise TypeError(
                f"Dot weights[{idx}] must be a finite number, got {type(weight).__name__}"
            )
        fweight = float(weight)
        if not math.isfinite(fweight) or fweight < 0.0:
            raise ValueError(
                f"Dot weights[{idx}] must be finite and non-negative, got {weight!r}"
            )
        clean_weights.append(fweight)

    total_weight = math.fsum(clean_weights)
    if not math.isfinite(total_weight) or total_weight <= 0.0:
        raise ValueError(
            f"Dot weight sum must be finite and strictly positive, got {total_weight!r}"
        )

    result = math.fsum(
        v * (w / total_weight) for v, w in zip(clean_values, clean_weights, strict=True)
    )
    if not math.isfinite(result):
        raise ValueError(f"Dot produced non-finite result: {result!r}")
    if expected_tag in ("distance", "similarity"):
        if result < 0.0 and result > -1e-12:
            result = 0.0
        elif result > 1.0 and result < 1.0 + 1e-12:
            result = 1.0
        if result < 0.0 or result > 1.0:
            raise ValueError(
                f"Dot ({expected_tag!r}) produced out-of-range result: {result!r}"
            )
    elif result < 0.0:
        if result > -1e-12:
            result = 0.0
        else:
            raise ValueError(f"Dot ({expected_tag!r}) produced negative result: {result!r}")
    return result


def dot_outcome(values: Sequence[MetricValue], weights: Sequence[float]) -> DotOutcome:
    """`WeightedMetricSum` implementation returning explicit `DotOutcome` (`rev 3331`)."""
    try:
        return DotOutcome.ok(dot(values, weights))
    except Exception as exc:
        return DotOutcome.err(f"{type(exc).__name__}: {exc}")


weighted_metric_sum = dot_outcome


METRIC_VALUE_CALC_MAP: dict[str, Callable[..., MetricValue]] = {
    "FeaturewiseGini": featurewise_gini,
    "StructuralDiff": structural_diff,
    "ScalarStddev": scalar_stddev,
    "ScalarCV": scalar_cv,
}
