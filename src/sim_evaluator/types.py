"""Core domain types matching `docs/general-metrics-evaluator.md`."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, TypeGuard, TypeVar

T = TypeVar("T")
U = TypeVar("U")
T_co = TypeVar("T_co", covariant=True)
ElementT = str | int
ElemT = TypeVar("ElemT", bound=ElementT)
MetricId = str
DotResult = float

MetricValueTag = Literal[
    "distance",
    "similarity",
    "bigger_is_better",
    "smaller_is_better",
]
VALID_METRIC_VALUE_TAGS: frozenset[str] = frozenset(
    {"distance", "similarity", "bigger_is_better", "smaller_is_better"}
)

ComparableFeatureTag = Literal[
    "set_feature",
    "seq_feature",
    "int_feature",
    "float_feature",
]
BuiltinCalcMetricName = Literal[
    "FeaturewiseGini",
    "StructuralDiff",
    "ScalarStddev",
    "ScalarCV",
]
BUILTIN_CALC_METRIC_NAMES: frozenset[str] = frozenset(
    {"FeaturewiseGini", "StructuralDiff", "ScalarStddev", "ScalarCV"}
)

CompareCaseTag = Literal["gt_and_sim", "ground_truths", "simulated"]


def is_strict_int(value: Any) -> TypeGuard[int]:
    """Return True if value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_strict_number(value: Any) -> TypeGuard[int | float]:
    """Return True if value is an int or float (excluding bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_valid_element(value: Any) -> bool:
    """Return True if value is a valid set/sequence element (`str | int`, excluding bool)."""
    return isinstance(value, str) or is_strict_int(value)


@dataclass(frozen=True)
class MetricValue:
    """Tagged metric value carrying range and optimization direction semantics."""

    tag: MetricValueTag
    value: float
    unit: str | None = None

    def __post_init__(self) -> None:
        if self.tag not in VALID_METRIC_VALUE_TAGS:
            raise ValueError(f"Unsupported MetricValue tag: {self.tag!r}")
        if not is_strict_number(self.value):
            raise TypeError(
                f"MetricValue.value must be a finite number, got {type(self.value).__name__}"
            )
        numeric = float(self.value)
        if not math.isfinite(numeric):
            raise ValueError(f"MetricValue.value must be finite, got {self.value!r}")
        if self.tag in ("distance", "similarity"):
            if numeric < 0.0 or numeric > 1.0:
                raise ValueError(
                    f"MetricValue({self.tag!r}) must be within [0, 1], got {numeric!r}"
                )
        elif numeric < 0.0:
            raise ValueError(
                f"MetricValue({self.tag!r}) must be >= 0, got {numeric!r}"
            )
        if self.unit is not None and not isinstance(self.unit, str):
            raise TypeError(f"MetricValue.unit must be str or None, got {type(self.unit).__name__}")
        object.__setattr__(self, "value", numeric)

    @property
    def prefers_smaller(self) -> bool:
        """Return True when smaller values are preferred."""
        return self.tag in ("distance", "smaller_is_better")

    @classmethod
    def distance(cls, value: float) -> MetricValue:
        return cls(tag="distance", value=float(value))

    @classmethod
    def similarity(cls, value: float) -> MetricValue:
        return cls(tag="similarity", value=float(value))

    @classmethod
    def bigger_is_better(cls, value: float, *, unit: str | None = None) -> MetricValue:
        return cls(tag="bigger_is_better", value=float(value), unit=unit)

    @classmethod
    def smaller_is_better(cls, value: float, *, unit: str | None = None) -> MetricValue:
        return cls(tag="smaller_is_better", value=float(value), unit=unit)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"tag": self.tag, "value": self.value}
        if self.unit is not None:
            payload["unit"] = self.unit
        return payload


@dataclass(frozen=True)
class MultiSetFeature(Generic[T_co]):
    """Feature occurrence counts for a single run; the feature set is `elem2counts.keys()`."""

    elem2counts: Mapping[T_co, int]

    def __post_init__(self) -> None:
        if not isinstance(self.elem2counts, Mapping):
            raise TypeError("MultiSetFeature.elem2counts must be a mapping")
        copied_counts: dict[T_co, int] = {}
        for key, count in self.elem2counts.items():
            if not is_valid_element(key):
                raise TypeError(
                    f"MultiSetFeature key must be str or int (not bool), got {type(key).__name__}"
                )
            if not is_strict_int(count) or count < 1:
                raise ValueError(
                    f"MultiSetFeature count for {key!r} must be a positive int, got {count!r}"
                )
            copied_counts[key] = count
        object.__setattr__(self, "elem2counts", copied_counts)

    @property
    def features(self) -> frozenset[T_co]:
        """Derived read-only view of the feature set (`elem2counts.keys()`)."""
        return frozenset(self.elem2counts.keys())

    @staticmethod
    def from_counts(counts: Mapping[T, int]) -> MultiSetFeature[T]:
        return MultiSetFeature(elem2counts=dict(counts))

    @classmethod
    def empty(cls) -> MultiSetFeature[Any]:
        return cls(elem2counts={})


SetFeature = MultiSetFeature
SeqFeature = tuple[ElementT, ...]


@dataclass(frozen=True)
class ComparableFeature:
    """Single-run intermediate comparable feature (`Oneof`)."""

    tag: ComparableFeatureTag
    value: MultiSetFeature[ElementT] | tuple[ElementT, ...] | int | float
    unit: str | None = None

    def __post_init__(self) -> None:
        if self.unit is not None and not isinstance(self.unit, str):
            raise TypeError("ComparableFeature.unit must be str or None")

        if self.tag == "set_feature":
            if not isinstance(self.value, MultiSetFeature):
                raise TypeError(
                    f"set_feature requires MultiSetFeature, got {type(self.value).__name__}"
                )
        elif self.tag == "seq_feature":
            if not isinstance(self.value, (list, tuple)):
                raise TypeError(
                    f"seq_feature requires list or tuple, got {type(self.value).__name__}"
                )
            seq_tuple = tuple(self.value)
            for idx, item in enumerate(seq_tuple):
                if not is_valid_element(item):
                    raise TypeError(
                        f"seq_feature element at index {idx} must be str or int (not bool), "
                        f"got {type(item).__name__}"
                    )
            object.__setattr__(self, "value", seq_tuple)
        elif self.tag == "int_feature":
            if not is_strict_int(self.value):
                raise TypeError(
                    f"int_feature requires int (not bool), got {type(self.value).__name__}"
                )
            assert isinstance(self.value, int)
            if self.value < 0:
                raise ValueError(f"int_feature must be non-negative, got {self.value!r}")
        elif self.tag == "float_feature":
            if not is_strict_number(self.value):
                raise TypeError(
                    f"float_feature requires finite number, got {type(self.value).__name__}"
                )
            numeric = float(self.value)
            if not math.isfinite(numeric) or numeric < 0.0:
                raise ValueError(
                    f"float_feature must be finite and non-negative, got {self.value!r}"
                )
            object.__setattr__(self, "value", numeric)
        else:
            raise ValueError(f"Unsupported ComparableFeature tag: {self.tag!r}")

    @classmethod
    def set_feature(cls, feature: MultiSetFeature[ElemT]) -> ComparableFeature:
        return cls(tag="set_feature", value=feature)

    @classmethod
    def seq_feature(cls, sequence: Sequence[ElementT]) -> ComparableFeature:
        return cls(tag="seq_feature", value=tuple(sequence))

    @classmethod
    def int_feature(cls, value: int, *, unit: str | None = None) -> ComparableFeature:
        return cls(tag="int_feature", value=value, unit=unit)

    @classmethod
    def float_feature(cls, value: float, *, unit: str | None = None) -> ComparableFeature:
        return cls(tag="float_feature", value=value, unit=unit)


@dataclass(frozen=True)
class CallwatchData:
    """Single-run callwatch data file path relative to `extra_data_root_dir`."""

    relative_file_path: str

    def to_dict(self) -> dict[str, Any]:
        return {"relative_file_path": self.relative_file_path}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CallwatchData:
        if not isinstance(data, Mapping) or "relative_file_path" not in data:
            raise ValueError("CallwatchData requires 'relative_file_path'")
        path = data["relative_file_path"]
        if not isinstance(path, str):
            raise TypeError("CallwatchData.relative_file_path must be str")
        return cls(relative_file_path=path)


@dataclass(frozen=True)
class NsysData:
    """Single-run nsys data file path relative to `extra_data_root_dir`."""

    relative_file_path: str

    def to_dict(self) -> dict[str, Any]:
        return {"relative_file_path": self.relative_file_path}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NsysData:
        if not isinstance(data, Mapping) or "relative_file_path" not in data:
            raise ValueError("NsysData requires 'relative_file_path'")
        path = data["relative_file_path"]
        if not isinstance(path, str):
            raise TypeError("NsysData.relative_file_path must be str")
        return cls(relative_file_path=path)


@dataclass(frozen=True)
class ExecutedCodeDiffData:
    """Source code diff text paired with its matching repomix source line count."""

    code_diff: str
    repomix_line_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.code_diff, str):
            raise TypeError(
                f"ExecutedCodeDiffData.code_diff must be str, got {type(self.code_diff).__name__}"
            )
        if not is_strict_int(self.repomix_line_count):
            raise TypeError(
                "ExecutedCodeDiffData.repomix_line_count must be int (not bool), "
                f"got {type(self.repomix_line_count).__name__}"
            )
        if self.repomix_line_count < 0:
            raise ValueError(
                "ExecutedCodeDiffData.repomix_line_count must be non-negative, "
                f"got {self.repomix_line_count!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "code_diff": self.code_diff,
            "repomix_line_count": self.repomix_line_count,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutedCodeDiffData:
        if not isinstance(data, Mapping):
            raise TypeError("ExecutedCodeDiffData must be an object mapping")
        if "code_diff" not in data or "repomix_line_count" not in data:
            raise ValueError(
                "ExecutedCodeDiffData requires both 'code_diff' and 'repomix_line_count'"
            )
        return cls(
            code_diff=data["code_diff"],
            repomix_line_count=data["repomix_line_count"],
        )


OptExecutedCodeDiffMixin = ExecutedCodeDiffData | None


@dataclass(frozen=True)
class AIInfraExecResult:
    """Product of execution-data mixins for a single run (`OptExecutedCodeDiffMixin`)."""

    callwatch: CallwatchData
    nsys: NsysData
    code_diff: OptExecutedCodeDiffMixin = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.code_diff is not None and not isinstance(self.code_diff, ExecutedCodeDiffData):
            raise TypeError(
                "AIInfraExecResult.code_diff must be ExecutedCodeDiffData or None, "
                f"got {type(self.code_diff).__name__}"
            )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "callwatch": self.callwatch.to_dict(),
            "nsys": self.nsys.to_dict(),
        }
        if self.code_diff is not None:
            payload["code_diff"] = self.code_diff.to_dict()
        else:
            payload["no_code_diff"] = None
        if self.extra:
            payload["extra"] = dict(self.extra)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AIInfraExecResult:
        if not isinstance(data, Mapping):
            raise TypeError("AIInfraExecResult must be a mapping")
        for key in ("callwatch", "nsys"):
            if key not in data:
                raise ValueError(f"AIInfraExecResult missing required field {key!r}")

        has_code_diff = "code_diff" in data and data["code_diff"] is not None
        has_no_code_diff = "no_code_diff" in data
        if has_code_diff and has_no_code_diff:
            raise ValueError(
                "AIInfraExecResult OptExecutedCodeDiffMixin cannot specify both "
                "'code_diff' and 'no_code_diff'"
            )
        if has_no_code_diff and data["no_code_diff"] is not None:
            raise ValueError("AIInfraExecResult.no_code_diff must be null (None)")

        parsed_code_diff: OptExecutedCodeDiffMixin
        if has_code_diff:
            raw_cd = data["code_diff"]
            if not isinstance(raw_cd, Mapping):
                raise TypeError(
                    "AIInfraExecResult.code_diff must be an ExecutedCodeDiffData object "
                    "({'code_diff': str, 'repomix_line_count': int}) or null, "
                    f"got {type(raw_cd).__name__}"
                )
            parsed_code_diff = ExecutedCodeDiffData.from_dict(raw_cd)
        else:
            parsed_code_diff = None

        extra_raw = data.get("extra", {})
        if not isinstance(extra_raw, Mapping):
            raise TypeError("AIInfraExecResult.extra must be a mapping")
        return cls(
            callwatch=CallwatchData.from_dict(data["callwatch"]),
            nsys=NsysData.from_dict(data["nsys"]),
            code_diff=parsed_code_diff,
            extra=dict(extra_raw),
        )


@dataclass(frozen=True)
class AIInfraSimResult:
    """Paired ground-truth and simulated run sequences for a single workload."""

    ground_truth: tuple[AIInfraExecResult, ...]
    simulated: tuple[AIInfraExecResult, ...]

    def __init__(
        self,
        ground_truth: Sequence[AIInfraExecResult],
        simulated: Sequence[AIInfraExecResult],
    ) -> None:
        object.__setattr__(self, "ground_truth", tuple(ground_truth))
        object.__setattr__(self, "simulated", tuple(simulated))

    def to_dict(self) -> dict[str, Any]:
        return {
            "ground_truth": [item.to_dict() for item in self.ground_truth],
            "simulated": [item.to_dict() for item in self.simulated],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AIInfraSimResult:
        if not isinstance(data, Mapping):
            raise TypeError("AIInfraSimResult must be a mapping")
        gt_raw = data.get("ground_truth")
        sim_raw = data.get("simulated")
        if not isinstance(gt_raw, list) or not isinstance(sim_raw, list):
            raise TypeError("AIInfraSimResult requires list fields 'ground_truth' and 'simulated'")
        return cls(
            ground_truth=[AIInfraExecResult.from_dict(item) for item in gt_raw],
            simulated=[AIInfraExecResult.from_dict(item) for item in sim_raw],
        )


@dataclass(frozen=True)
class GTAndSim(Generic[T]):
    """One simulated run paired with the full ordered ground-truth reference pool."""

    ground_truth: tuple[T, ...]
    compared: T

    def __init__(self, ground_truth: Sequence[T], compared: T) -> None:
        object.__setattr__(self, "ground_truth", tuple(ground_truth))
        object.__setattr__(self, "compared", compared)


@dataclass(frozen=True)
class CompareCase(Generic[T]):
    """Comparison branch (`Oneof`: `gt_and_sim`, `ground_truths`, `simulated`)."""

    tag: CompareCaseTag
    payload: GTAndSim[T] | tuple[T, ...]

    @classmethod
    def ground_truths(cls, runs: Sequence[T]) -> CompareCase[T]:
        return cls(tag="ground_truths", payload=tuple(runs))

    @classmethod
    def simulated(cls, runs: Sequence[T]) -> CompareCase[T]:
        return cls(tag="simulated", payload=tuple(runs))

    @classmethod
    def gt_and_sim(cls, pair: GTAndSim[T]) -> CompareCase[T]:
        return cls(tag="gt_and_sim", payload=pair)

    def as_group(self) -> tuple[T, ...]:
        if self.tag not in ("ground_truths", "simulated") or not isinstance(self.payload, tuple):
            raise TypeError(f"CompareCase({self.tag!r}) is not a group branch")
        return self.payload

    def as_gt_and_sim(self) -> GTAndSim[T]:
        if self.tag != "gt_and_sim" or not isinstance(self.payload, GTAndSim):
            raise TypeError(f"CompareCase({self.tag!r}) is not a gt_and_sim branch")
        return self.payload


def flatten_compare_case(case: CompareCase[T]) -> tuple[list[T], CompareCase[int]]:
    """Flatten a `CompareCase[T]` into `(flat_list, index_case)` (`FlattenCompareCase`).

    Each index in the returned `CompareCase[int]` is the position of the corresponding
    element in `flat_list`, establishing a bijection between flattened outputs and the
    original `CompareCase` structure without losing branch or reference boundaries.
    """
    if case.tag == "ground_truths":
        items = list(case.as_group())
        return items, CompareCase.ground_truths(list(range(len(items))))
    if case.tag == "simulated":
        items = list(case.as_group())
        return items, CompareCase.simulated(list(range(len(items))))
    pair = case.as_gt_and_sim()
    gt_items = list(pair.ground_truth)
    flat = [*gt_items, pair.compared]
    index_case = CompareCase.gt_and_sim(
        GTAndSim(
            ground_truth=list(range(len(gt_items))),
            compared=len(gt_items),
        )
    )
    return flat, index_case


def unflatten_compare_case(
    items: Sequence[U],
    index_case: CompareCase[int],
) -> CompareCase[U]:
    """Reconstruct a `CompareCase[U]` from a flattened sequence and `FlattenCompareCase` indices."""
    if index_case.tag == "ground_truths":
        return CompareCase.ground_truths([items[idx] for idx in index_case.as_group()])
    if index_case.tag == "simulated":
        return CompareCase.simulated([items[idx] for idx in index_case.as_group()])
    pair = index_case.as_gt_and_sim()
    return CompareCase.gt_and_sim(
        GTAndSim(
            ground_truth=[items[idx] for idx in pair.ground_truth],
            compared=items[pair.compared],
        )
    )


CustomMetric = Callable[[Sequence[ComparableFeature]], MetricValue]
ExtractFeature = Callable[[CompareCase[AIInfraExecResult], str], CompareCase[ComparableFeature]]
CalcMetric = BuiltinCalcMetricName | CustomMetric


@dataclass(frozen=True)
class MetricFunction:
    """Extractor and metric computation rule for a single general metric."""

    extractor: ExtractFeature
    calc_metric: CalcMetric


@dataclass(frozen=True)
class EvaluatorSpec:
    """Immutable pre-evaluation metric order and weights."""

    metric_ids: tuple[MetricId, ...]
    weights: tuple[float, ...]

    def __init__(self, metric_ids: Sequence[MetricId], weights: Sequence[float]) -> None:
        object.__setattr__(self, "metric_ids", tuple(metric_ids))
        object.__setattr__(self, "weights", tuple(weights))

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_ids": list(self.metric_ids),
            "weights": list(self.weights),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvaluatorSpec:
        if not isinstance(data, Mapping):
            raise TypeError("EvaluatorSpec must be a mapping")
        metric_ids = data.get("metric_ids")
        weights = data.get("weights")
        if not isinstance(metric_ids, list) or not isinstance(weights, list):
            raise TypeError("EvaluatorSpec requires list fields 'metric_ids' and 'weights'")
        return cls(metric_ids=metric_ids, weights=weights)


@dataclass(frozen=True)
class MetricRunSample:
    """All reference candidates and selected best value for one simulated run."""

    simulated_index: int
    ground_truth_index: int
    candidates: tuple[MetricValue, ...]
    best_value: MetricValue

    def to_dict(self) -> dict[str, Any]:
        return {
            "simulated_index": self.simulated_index,
            "ground_truth_index": self.ground_truth_index,
            "candidates": [c.to_dict() for c in self.candidates],
            "best_value": self.best_value.to_dict(),
        }


@dataclass(frozen=True)
class MetricStatistics:
    """Arithmetic mean and population standard deviation on the metric's original scale."""

    mean: MetricValue
    stddev: float
    count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.to_dict(),
            "stddev": self.stddev,
            "count": self.count,
        }


@dataclass(frozen=True)
class TotalScoreSamples:
    """Cross-metric dot-product scores across N simulated runs plus summary stats."""

    values: tuple[DotResult, ...]
    mean: float
    stddev: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "values": list(self.values),
            "mean": self.mean,
            "stddev": self.stddev,
        }


@dataclass(frozen=True)
class MetricEvaluation:
    """All intra-group and comparison outputs for one metric, plus all-metric total scores."""

    metric_id: MetricId
    ground_truth_value: MetricValue
    simulated_value: MetricValue
    comparison_runs: tuple[MetricRunSample, ...]
    comparison_statistics: MetricStatistics
    ground_truth_total_score: DotResult
    simulated_total_score: DotResult
    comparison_total_scores: TotalScoreSamples
    ground_truth_scalar_mean: float | None = None
    simulated_scalar_mean: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "ground_truth_value": self.ground_truth_value.to_dict(),
            "simulated_value": self.simulated_value.to_dict(),
            "comparison_runs": [r.to_dict() for r in self.comparison_runs],
            "comparison_statistics": self.comparison_statistics.to_dict(),
            "ground_truth_total_score": self.ground_truth_total_score,
            "simulated_total_score": self.simulated_total_score,
            "comparison_total_scores": self.comparison_total_scores.to_dict(),
            "ground_truth_scalar_mean": self.ground_truth_scalar_mean,
            "simulated_scalar_mean": self.simulated_scalar_mean,
        }


@dataclass(frozen=True)
class EvaluationReport:
    """Complete evaluation report keyed by `spec.metric_ids`."""

    spec: EvaluatorSpec
    metrics: Mapping[MetricId, MetricEvaluation]

    def to_dict(self) -> dict[str, Any]:
        return {
            "spec": self.spec.to_dict(),
            "metrics": {
                metric_id: self.metrics[metric_id].to_dict()
                for metric_id in self.spec.metric_ids
            },
        }


@dataclass(frozen=True)
class EvaluationOutcome:
    """Result `Oneof`: either `ok` with an `EvaluationReport`, or `error` with reason."""

    tag: Literal["ok", "error"]
    report: EvaluationReport | None = None
    error: str | None = None

    @classmethod
    def ok(cls, report: EvaluationReport) -> EvaluationOutcome:
        return cls(tag="ok", report=report, error=None)

    @classmethod
    def err(cls, message: str) -> EvaluationOutcome:
        return cls(tag="error", report=None, error=message)

    @property
    def is_ok(self) -> bool:
        return self.tag == "ok" and self.report is not None

    def to_dict(self) -> dict[str, Any]:
        if self.is_ok and self.report is not None:
            return {"ok": self.report.to_dict()}
        return {"error": self.error or "unknown error"}


@dataclass(frozen=True)
class ValidationResult:
    """Input validation `Oneof`: either `ok` or `error` with the first failure reason."""

    tag: Literal["ok", "error"]
    error: str | None = None

    @classmethod
    def ok(cls) -> ValidationResult:
        return cls(tag="ok", error=None)

    @classmethod
    def err(cls, message: str) -> ValidationResult:
        return cls(tag="error", error=message)

    @property
    def is_ok(self) -> bool:
        return self.tag == "ok"
