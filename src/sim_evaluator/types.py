"""Core domain types matching `docs/general-metrics-evaluator.md` (thread-aligned spec)."""

from __future__ import annotations

import math
from collections import Counter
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
RunIndex = int
ThreadId = tuple[int, int]
NsysTimelineData = tuple[str, ...]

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

BuiltinThreadMatcherName = Literal[
    "MatchThreadByStackSet",
    "MatchThreadByStackSeq",
    "MatchThreadByNsysTimeline",
]
BUILTIN_THREAD_MATCHER_NAMES: frozenset[str] = frozenset(
    {
        "MatchThreadByStackSet",
        "MatchThreadByStackSeq",
        "MatchThreadByNsysTimeline",
    }
)
DEFAULT_THREAD_MATCHER_NAME: BuiltinThreadMatcherName = "MatchThreadByStackSet"

BuiltinThreadFeatureSelectorName = Literal[
    "CallwatchStackCounts",
    "CallwatchStackSeq",
    "NsysTimeline",
]
BuiltinFeatureSelectorName = BuiltinThreadFeatureSelectorName
BUILTIN_THREAD_FEATURE_SELECTOR_NAMES: frozenset[str] = frozenset(
    {"CallwatchStackCounts", "CallwatchStackSeq", "NsysTimeline"}
)
BUILTIN_FEATURE_SELECTORS: frozenset[str] = BUILTIN_THREAD_FEATURE_SELECTOR_NAMES

ThreadwiseComparableCaseTag = Literal[
    "gt_and_sim",
    "ground_truths",
    "simulated",
    "to_be_matched_gt",
    "to_be_matched_sim",
    "to_be_matched_gt_and_sim",
]
TO_BE_MATCHED_TAGS: frozenset[str] = frozenset(
    {"to_be_matched_gt", "to_be_matched_sim", "to_be_matched_gt_and_sim"}
)
ComparableCaseTag = Literal["thread_matched", "thread_unmatched"]


def is_strict_int(value: Any) -> TypeGuard[int]:
    """Return True if value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_strict_number(value: Any) -> TypeGuard[int | float]:
    """Return True if value is an int or float (excluding bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_valid_element(value: Any) -> bool:
    """Return True if value is a valid set/sequence element (`str | int`, excluding bool)."""
    return isinstance(value, str) or is_strict_int(value)


def is_valid_thread_id(value: Any) -> TypeGuard[ThreadId]:
    """Return True if value is a `(pid, tid)` pair of strict ints."""
    return (
        isinstance(value, tuple)
        and len(value) == 2
        and is_strict_int(value[0])
        and is_strict_int(value[1])
    )


def format_thread_id(thread_id: ThreadId) -> str:
    """Format a `(pid, tid)` tuple as canonical JSON key `'pid:tid'`."""
    if not is_valid_thread_id(thread_id):
        raise TypeError(f"Expected ThreadId (int, int), got {thread_id!r}")
    return f"{thread_id[0]}:{thread_id[1]}"


def parse_thread_id(raw: Any) -> ThreadId:
    """Parse a `ThreadId` from `(pid, tid)`, `[pid, tid]`, `{'pid', 'tid'}`, or `'pid:tid'`."""
    if isinstance(raw, (tuple, list)):
        if len(raw) != 2 or not is_strict_int(raw[0]) or not is_strict_int(raw[1]):
            raise ValueError(f"ThreadId sequence must be [int, int], got {raw!r}")
        return (raw[0], raw[1])
    if isinstance(raw, Mapping):
        pid = raw.get("pid")
        tid = raw.get("tid")
        if not is_strict_int(pid) or not is_strict_int(tid):
            raise ValueError(f"ThreadId mapping must have int 'pid' and 'tid', got {raw!r}")
        return (pid, tid)
    if isinstance(raw, str):
        parts = raw.strip().split(":")
        if len(parts) == 2:
            try:
                return (int(parts[0]), int(parts[1]))
            except ValueError as exc:
                raise ValueError(f"Invalid ThreadId string {raw!r}") from exc
    raise ValueError(f"Invalid ThreadId representation: {raw!r}")


@dataclass(frozen=True)
class Pair(Generic[T]):
    """Ordered pair of homogeneous elements (`first`, `second`)."""

    first: T
    second: T

    def to_dict(
        self,
        serializer: Callable[[T], Any] | None = None,
    ) -> dict[str, Any]:
        fn = serializer if serializer is not None else lambda x: x
        return {"first": fn(self.first), "second": fn(self.second)}


@dataclass(frozen=True)
class MultiRun(Generic[T]):
    """Paired ground-truth and simulated run sequences (`len(gt) == len(sim) >= 2`)."""

    ground_truth: tuple[T, ...]
    simulated: tuple[T, ...]

    def __init__(
        self,
        ground_truth: Sequence[T],
        simulated: Sequence[T],
    ) -> None:
        object.__setattr__(self, "ground_truth", tuple(ground_truth))
        object.__setattr__(self, "simulated", tuple(simulated))

    def to_dict(
        self,
        serializer: Callable[[T], Any] | None = None,
    ) -> dict[str, Any]:
        fn = serializer if serializer is not None else lambda x: x
        return {
            "ground_truth": [fn(item) for item in self.ground_truth],
            "simulated": [fn(item) for item in self.simulated],
        }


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
            raise ValueError(f"MetricValue({self.tag!r}) must be >= 0, got {numeric!r}")
        if self.unit is not None and not isinstance(self.unit, str):
            raise TypeError(
                f"MetricValue.unit must be str or None, got {type(self.unit).__name__}"
            )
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
    """Feature occurrence counts for a single thread; the feature set is `elem2counts.keys()`."""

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
    """Single-thread intermediate comparable feature (`Oneof`)."""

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
class CallwatchThreadData:
    """Prepared per-thread callwatch features (`stack_counts` consistent with `stack_seq`)."""

    stack_counts: Mapping[str, int]
    stack_seq: tuple[str, ...]

    def __init__(
        self,
        stack_counts: Mapping[str, int],
        stack_seq: Sequence[str],
    ) -> None:
        if not isinstance(stack_counts, Mapping):
            raise TypeError("CallwatchThreadData.stack_counts must be a mapping")
        if not isinstance(stack_seq, (list, tuple)):
            raise TypeError("CallwatchThreadData.stack_seq must be a list or tuple")

        clean_counts: dict[str, int] = {}
        for stack_key, count in stack_counts.items():
            if not isinstance(stack_key, str) or not stack_key:
                raise ValueError(
                    f"CallwatchThreadData stack key must be non-empty str, got {stack_key!r}"
                )
            if not is_strict_int(count) or count < 1:
                raise ValueError(
                    f"CallwatchThreadData count for {stack_key!r} must be positive int, "
                    f"got {count!r}"
                )
            clean_counts[stack_key] = count

        clean_seq = tuple(stack_seq)
        for idx, item in enumerate(clean_seq):
            if not isinstance(item, str) or not item:
                raise ValueError(
                    f"CallwatchThreadData.stack_seq[{idx}] must be non-empty str, got {item!r}"
                )

        seq_counter = dict(Counter(clean_seq))
        if seq_counter != clean_counts:
            raise ValueError(
                "CallwatchThreadData invariant violated: stack_seq counts must equal "
                f"stack_counts (seq={seq_counter!r}, counts={clean_counts!r})"
            )

        object.__setattr__(self, "stack_counts", clean_counts)
        object.__setattr__(self, "stack_seq", clean_seq)

    @classmethod
    def from_stack_seq(cls, stack_seq: Sequence[str]) -> CallwatchThreadData:
        """Build `CallwatchThreadData` directly from a full ordered stack sequence."""
        seq_tuple = tuple(stack_seq)
        return cls(stack_counts=dict(Counter(seq_tuple)), stack_seq=seq_tuple)

    @classmethod
    def empty(cls) -> CallwatchThreadData:
        """Represent a genuine empty thread with zero recorded calls."""
        return cls(stack_counts={}, stack_seq=())

    def to_dict(self) -> dict[str, Any]:
        return {
            "stack_counts": dict(self.stack_counts),
            "stack_seq": list(self.stack_seq),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CallwatchThreadData:
        if not isinstance(data, Mapping):
            raise TypeError("CallwatchThreadData must be a mapping")
        if "stack_counts" not in data or "stack_seq" not in data:
            raise ValueError("CallwatchThreadData requires 'stack_counts' and 'stack_seq'")
        return cls(stack_counts=data["stack_counts"], stack_seq=data["stack_seq"])


@dataclass(frozen=True)
class CallwatchData:
    """Prepared per-thread callwatch features for a single execution run."""

    thread_id2stack_sets: Mapping[ThreadId, CallwatchThreadData]

    def __init__(
        self,
        thread_id2stack_sets: Mapping[ThreadId, CallwatchThreadData],
    ) -> None:
        if not isinstance(thread_id2stack_sets, Mapping):
            raise TypeError("CallwatchData.thread_id2stack_sets must be a mapping")
        clean: dict[ThreadId, CallwatchThreadData] = {}
        for tid, tdata in thread_id2stack_sets.items():
            if not is_valid_thread_id(tid):
                raise TypeError(f"CallwatchData key must be ThreadId (int, int), got {tid!r}")
            if not isinstance(tdata, CallwatchThreadData):
                raise TypeError(
                    f"CallwatchData value for {tid!r} must be CallwatchThreadData, "
                    f"got {type(tdata).__name__}"
                )
            clean[tid] = tdata
        object.__setattr__(self, "thread_id2stack_sets", clean)

    def to_dict(self) -> dict[str, Any]:
        return {
            "thread_id2stack_sets": {
                format_thread_id(tid): self.thread_id2stack_sets[tid].to_dict()
                for tid in sorted(self.thread_id2stack_sets)
            }
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CallwatchData:
        if not isinstance(data, Mapping) or "thread_id2stack_sets" not in data:
            raise ValueError("CallwatchData requires 'thread_id2stack_sets'")
        raw_map = data["thread_id2stack_sets"]
        parsed: dict[ThreadId, CallwatchThreadData] = {}
        if isinstance(raw_map, Mapping):
            for raw_tid, raw_tdata in raw_map.items():
                tid = parse_thread_id(raw_tid)
                if tid in parsed:
                    raise ValueError(f"Duplicate ThreadId {tid!r} in CallwatchData")
                parsed[tid] = CallwatchThreadData.from_dict(raw_tdata)
        elif isinstance(raw_map, list):
            for idx, entry in enumerate(raw_map):
                if not isinstance(entry, Mapping) or "thread_id" not in entry:
                    raise ValueError(f"CallwatchData entry[{idx}] missing 'thread_id'")
                tid = parse_thread_id(entry["thread_id"])
                if tid in parsed:
                    raise ValueError(f"Duplicate ThreadId {tid!r} in CallwatchData")
                parsed[tid] = CallwatchThreadData.from_dict(entry)
        else:
            raise TypeError("CallwatchData.thread_id2stack_sets must be a mapping or list")
        return cls(thread_id2stack_sets=parsed)


@dataclass(frozen=True)
class NsysRowId:
    """Single-run nsys row identifier (`Oneof`: `$thread_id ThreadId | $raw_row_uid int`)."""

    tag: Literal["thread_id", "raw_row_uid"]
    value: ThreadId | int

    def __post_init__(self) -> None:
        if self.tag == "thread_id":
            if not is_valid_thread_id(self.value):
                raise TypeError(
                    f"NsysRowId('thread_id') requires ThreadId (int, int), got {self.value!r}"
                )
        elif self.tag == "raw_row_uid":
            if not is_strict_int(self.value):
                raise TypeError(
                    f"NsysRowId('raw_row_uid') requires strict int, got {self.value!r}"
                )
        else:
            raise ValueError(f"Unsupported NsysRowId tag: {self.tag!r}")

    @classmethod
    def thread_id(cls, pid: int, tid: int) -> NsysRowId:
        return cls(tag="thread_id", value=(pid, tid))

    @classmethod
    def from_thread_id(cls, tid: ThreadId) -> NsysRowId:
        return cls(tag="thread_id", value=tid)

    @classmethod
    def raw_row_uid(cls, uid: int) -> NsysRowId:
        return cls(tag="raw_row_uid", value=uid)

    def as_thread_id(self) -> ThreadId | None:
        if self.tag == "thread_id" and isinstance(self.value, tuple):
            return self.value
        return None

    def to_key(self) -> str:
        if self.tag == "thread_id":
            assert isinstance(self.value, tuple)
            return f"thread:{self.value[0]}:{self.value[1]}"
        assert isinstance(self.value, int)
        return f"raw:{self.value}"

    def sort_key(self) -> tuple[int, int, int]:
        if self.tag == "thread_id":
            assert isinstance(self.value, tuple)
            return (0, self.value[0], self.value[1])
        assert isinstance(self.value, int)
        return (1, self.value, 0)

    @classmethod
    def from_key(cls, raw: Any) -> NsysRowId:
        if isinstance(raw, NsysRowId):
            return raw
        if isinstance(raw, Mapping):
            has_tid = "thread_id" in raw
            has_raw = "raw_row_uid" in raw
            if has_tid == has_raw:
                raise ValueError(
                    f"NsysRowId object must specify exactly one of 'thread_id' or 'raw_row_uid': "
                    f"{raw!r}"
                )
            if has_tid:
                return cls.from_thread_id(parse_thread_id(raw["thread_id"]))
            uid = raw["raw_row_uid"]
            if not is_strict_int(uid):
                raise ValueError(f"NsysRowId.raw_row_uid must be int, got {uid!r}")
            return cls.raw_row_uid(uid)
        if isinstance(raw, str):
            s = raw.strip()
            if s.startswith("thread:"):
                return cls.from_thread_id(parse_thread_id(s[len("thread:") :]))
            if s.startswith("raw:"):
                try:
                    return cls.raw_row_uid(int(s[len("raw:") :]))
                except ValueError as exc:
                    raise ValueError(f"Invalid NsysRowId raw key: {raw!r}") from exc
            return cls.from_thread_id(parse_thread_id(s))
        raise ValueError(f"Invalid NsysRowId representation: {raw!r}")


@dataclass(frozen=True)
class NsysData:
    """Prepared per-row nsys timeline data for a single execution run."""

    row2timeline_data: Mapping[NsysRowId, NsysTimelineData]

    def __init__(
        self,
        row2timeline_data: Mapping[NsysRowId, Sequence[str]],
    ) -> None:
        if not isinstance(row2timeline_data, Mapping):
            raise TypeError("NsysData.row2timeline_data must be a mapping")
        clean: dict[NsysRowId, NsysTimelineData] = {}
        for row_id, seq in row2timeline_data.items():
            if not isinstance(row_id, NsysRowId):
                raise TypeError(
                    f"NsysData key must be NsysRowId, got {type(row_id).__name__}"
                )
            if not isinstance(seq, (list, tuple)):
                raise TypeError(
                    f"NsysData timeline for {row_id!r} must be a list or tuple, "
                    f"got {type(seq).__name__}"
                )
            seq_tuple = tuple(seq)
            for idx, item in enumerate(seq_tuple):
                if not isinstance(item, str) or not item:
                    raise ValueError(
                        f"NsysData timeline[{idx}] for {row_id!r} must be non-empty str, "
                        f"got {item!r}"
                    )
            clean[row_id] = seq_tuple
        object.__setattr__(self, "row2timeline_data", clean)

    def thread_timelines(self) -> dict[ThreadId, NsysTimelineData]:
        """Return only physical `$thread_id` rows (excluding `$raw_row_uid` reference rows)."""
        result: dict[ThreadId, NsysTimelineData] = {}
        for row_id, seq in self.row2timeline_data.items():
            tid = row_id.as_thread_id()
            if tid is not None:
                result[tid] = seq
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "row2timeline_data": {
                row_id.to_key(): list(self.row2timeline_data[row_id])
                for row_id in sorted(self.row2timeline_data, key=lambda r: r.sort_key())
            }
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NsysData:
        if not isinstance(data, Mapping) or "row2timeline_data" not in data:
            raise ValueError("NsysData requires 'row2timeline_data'")
        raw_map = data["row2timeline_data"]
        parsed: dict[NsysRowId, Sequence[str]] = {}
        if isinstance(raw_map, Mapping):
            for raw_key, raw_seq in raw_map.items():
                row_id = NsysRowId.from_key(raw_key)
                if row_id in parsed:
                    raise ValueError(f"Duplicate NsysRowId {row_id!r} in NsysData")
                parsed[row_id] = raw_seq
        elif isinstance(raw_map, list):
            for idx, entry in enumerate(raw_map):
                if (
                    not isinstance(entry, Mapping)
                    or "row_id" not in entry
                    or "timeline" not in entry
                ):
                    raise ValueError(
                        f"NsysData entry[{idx}] requires 'row_id' and 'timeline'"
                    )
                row_id = NsysRowId.from_key(entry["row_id"])
                if row_id in parsed:
                    raise ValueError(f"Duplicate NsysRowId {row_id!r} in NsysData")
                parsed[row_id] = entry["timeline"]
        else:
            raise TypeError("NsysData.row2timeline_data must be a mapping or list")
        return cls(row2timeline_data=parsed)


@dataclass(frozen=True)
class AIInfraExecResult:
    """Product of execution-data mixins for a single run (`CallwatchExecMixin * NsysExecMixin`)."""

    callwatch: CallwatchData
    nsys: NsysData
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.callwatch, CallwatchData):
            raise TypeError(
                f"AIInfraExecResult.callwatch must be CallwatchData, "
                f"got {type(self.callwatch).__name__}"
            )
        if not isinstance(self.nsys, NsysData):
            raise TypeError(
                f"AIInfraExecResult.nsys must be NsysData, got {type(self.nsys).__name__}"
            )
        if not isinstance(self.extra, Mapping):
            raise TypeError("AIInfraExecResult.extra must be a mapping")

    def candidate_thread_ids(self) -> tuple[ThreadId, ...]:
        """Return sorted union of callwatch thread keys and nsys `$thread_id` row keys."""
        tids: set[ThreadId] = set(self.callwatch.thread_id2stack_sets.keys())
        tids.update(self.nsys.thread_timelines().keys())
        return tuple(sorted(tids))

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "callwatch": self.callwatch.to_dict(),
            "nsys": self.nsys.to_dict(),
        }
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
        extra_raw = data.get("extra", {})
        if not isinstance(extra_raw, Mapping):
            raise TypeError("AIInfraExecResult.extra must be a mapping")
        return cls(
            callwatch=CallwatchData.from_dict(data["callwatch"]),
            nsys=NsysData.from_dict(data["nsys"]),
            extra=dict(extra_raw),
        )


AIInfraSimResult = MultiRun[AIInfraExecResult]


def multi_run_exec_result_from_dict(data: Mapping[str, Any]) -> MultiRun[AIInfraExecResult]:
    """Deserialize `MultiRun[AIInfraExecResult]` from a JSON object."""
    if not isinstance(data, Mapping):
        raise TypeError("MultiRun must be a mapping")
    gt_raw = data.get("ground_truth")
    sim_raw = data.get("simulated")
    if not isinstance(gt_raw, list) or not isinstance(sim_raw, list):
        raise TypeError("MultiRun requires list fields 'ground_truth' and 'simulated'")
    return MultiRun(
        ground_truth=[AIInfraExecResult.from_dict(item) for item in gt_raw],
        simulated=[AIInfraExecResult.from_dict(item) for item in sim_raw],
    )


@dataclass(frozen=True)
class RunPairThreadMatch:
    """One-to-one thread matching and overall distance between two runs."""

    distance: float
    thread_pairs: tuple[Pair[ThreadId], ...]
    unmatched_first: tuple[ThreadId, ...]
    unmatched_second: tuple[ThreadId, ...]

    def __init__(
        self,
        distance: float,
        thread_pairs: Sequence[Pair[ThreadId]],
        unmatched_first: Sequence[ThreadId],
        unmatched_second: Sequence[ThreadId],
    ) -> None:
        if not is_strict_number(distance):
            raise TypeError(
                f"RunPairThreadMatch.distance must be numeric, got {type(distance).__name__}"
            )
        fdist = float(distance)
        if not math.isfinite(fdist) or fdist < 0.0 or fdist > 1.0:
            raise ValueError(
                f"RunPairThreadMatch.distance must be within [0, 1], got {distance!r}"
            )
        pairs_tuple = tuple(thread_pairs)
        seen_first: set[ThreadId] = set()
        seen_second: set[ThreadId] = set()
        for p in pairs_tuple:
            if not isinstance(p, Pair) or not is_valid_thread_id(p.first) or not is_valid_thread_id(
                p.second
            ):
                raise TypeError(f"RunPairThreadMatch pair must be Pair[ThreadId], got {p!r}")
            if p.first in seen_first:
                raise ValueError(f"Duplicate first ThreadId {p.first!r} in thread_pairs")
            if p.second in seen_second:
                raise ValueError(f"Duplicate second ThreadId {p.second!r} in thread_pairs")
            seen_first.add(p.first)
            seen_second.add(p.second)

        u1_tuple = tuple(unmatched_first)
        for tid in u1_tuple:
            if not is_valid_thread_id(tid):
                raise TypeError(f"unmatched_first element must be ThreadId, got {tid!r}")
            if tid in seen_first:
                raise ValueError(
                    f"ThreadId {tid!r} duplicated between thread_pairs.first and unmatched_first"
                )
            seen_first.add(tid)

        u2_tuple = tuple(unmatched_second)
        for tid in u2_tuple:
            if not is_valid_thread_id(tid):
                raise TypeError(f"unmatched_second element must be ThreadId, got {tid!r}")
            if tid in seen_second:
                raise ValueError(
                    f"ThreadId {tid!r} duplicated between thread_pairs.second and unmatched_second"
                )
            seen_second.add(tid)

        object.__setattr__(self, "distance", fdist)
        object.__setattr__(self, "thread_pairs", pairs_tuple)
        object.__setattr__(self, "unmatched_first", u1_tuple)
        object.__setattr__(self, "unmatched_second", u2_tuple)

    def reversed(self) -> RunPairThreadMatch:
        """Return exact reversed match without re-solving."""
        return RunPairThreadMatch(
            distance=self.distance,
            thread_pairs=tuple(
                sorted(
                    (Pair(first=p.second, second=p.first) for p in self.thread_pairs),
                    key=lambda p: (p.first, p.second),
                )
            ),
            unmatched_first=self.unmatched_second,
            unmatched_second=self.unmatched_first,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "distance": self.distance,
            "thread_pairs": [p.to_dict(list) for p in self.thread_pairs],
            "unmatched_first": [list(t) for t in self.unmatched_first],
            "unmatched_second": [list(t) for t in self.unmatched_second],
        }


@dataclass(frozen=True, order=True)
class RunPairIndices:
    """Canonical run-pair edge key `(first_run, second_run)` with `first_run < second_run`."""

    first_run: RunIndex
    second_run: RunIndex

    def __post_init__(self) -> None:
        if not is_strict_int(self.first_run) or self.first_run < 0:
            raise ValueError(
                f"RunPairIndices.first_run must be non-negative int, got {self.first_run!r}"
            )
        if not is_strict_int(self.second_run) or self.second_run < 0:
            raise ValueError(
                f"RunPairIndices.second_run must be non-negative int, got {self.second_run!r}"
            )
        if self.first_run >= self.second_run:
            raise ValueError(
                f"RunPairIndices requires first_run < second_run, "
                f"got ({self.first_run}, {self.second_run})"
            )

    def to_key(self) -> str:
        return f"{self.first_run}:{self.second_run}"

    def to_dict(self) -> dict[str, int]:
        return {"first_run": self.first_run, "second_run": self.second_run}


@dataclass(frozen=True)
class GroupRunPairMatches:
    """Complete intra-group pairwise thread-matching table for `run_count >= 2` runs."""

    run_count: int
    matches: Mapping[RunPairIndices, RunPairThreadMatch]

    def __init__(
        self,
        run_count: int,
        matches: Mapping[RunPairIndices, RunPairThreadMatch],
    ) -> None:
        if not is_strict_int(run_count) or run_count < 2:
            raise ValueError(
                f"GroupRunPairMatches.run_count must be int >= 2, got {run_count!r}"
            )
        if not isinstance(matches, Mapping):
            raise TypeError("GroupRunPairMatches.matches must be a mapping")
        expected_keys = {
            RunPairIndices(i, j) for i in range(run_count) for j in range(i + 1, run_count)
        }
        clean: dict[RunPairIndices, RunPairThreadMatch] = {}
        for key, val in matches.items():
            if not isinstance(key, RunPairIndices):
                raise TypeError(
                    f"GroupRunPairMatches key must be RunPairIndices, got {type(key).__name__}"
                )
            if key.second_run >= run_count:
                raise ValueError(
                    f"RunPairIndices {key!r} out of range for run_count={run_count}"
                )
            if not isinstance(val, RunPairThreadMatch):
                raise TypeError(
                    f"GroupRunPairMatches[{key!r}] must be RunPairThreadMatch, "
                    f"got {type(val).__name__}"
                )
            clean[key] = val
        actual_keys = set(clean.keys())
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            raise ValueError(
                f"GroupRunPairMatches keys mismatch for run_count={run_count} "
                f"(missing={missing}, extra={extra})"
            )
        object.__setattr__(self, "run_count", run_count)
        object.__setattr__(self, "matches", clean)

    def get_oriented(self, first_run: RunIndex, second_run: RunIndex) -> RunPairThreadMatch:
        """Return match oriented from `first_run` to `second_run`, reversing cache if needed."""
        if first_run == second_run:
            raise ValueError("Cannot orient pair match for identical run index")
        if first_run < second_run:
            return self.matches[RunPairIndices(first_run, second_run)]
        return self.matches[RunPairIndices(second_run, first_run)].reversed()

    def to_pairwise_distances(self) -> tuple[tuple[float, ...], ...]:
        """Derive the `N x N` symmetric distance matrix with 0 diagonal."""
        n = self.run_count
        mat: list[list[float]] = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                d = self.matches[RunPairIndices(i, j)].distance
                mat[i][j] = d
                mat[j][i] = d
        return tuple(tuple(row) for row in mat)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_count": self.run_count,
            "matches": {
                key.to_key(): self.matches[key].to_dict() for key in sorted(self.matches)
            },
        }


@dataclass(frozen=True)
class TwoGroupRunPairMatches:
    """Intra-group pairwise matching results for ground_truth and simulated groups."""

    ground_truth: GroupRunPairMatches
    simulated: GroupRunPairMatches

    def __post_init__(self) -> None:
        if not isinstance(self.ground_truth, GroupRunPairMatches):
            raise TypeError("TwoGroupRunPairMatches.ground_truth must be GroupRunPairMatches")
        if not isinstance(self.simulated, GroupRunPairMatches):
            raise TypeError("TwoGroupRunPairMatches.simulated must be GroupRunPairMatches")
        if self.ground_truth.run_count != self.simulated.run_count:
            raise ValueError(
                "TwoGroupRunPairMatches requires equal run_count, got "
                f"ground_truth={self.ground_truth.run_count} vs "
                f"simulated={self.simulated.run_count}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ground_truth": self.ground_truth.to_dict(),
            "simulated": self.simulated.to_dict(),
        }


@dataclass(frozen=True)
class StarThreadMatrix:
    """Intra-group pairwise matches and star-aligned thread matrix for N runs."""

    group_matches: GroupRunPairMatches
    center_run_index: RunIndex
    pairwise_distances: tuple[tuple[float, ...], ...]
    run_thread_ids: tuple[tuple[ThreadId | None, ...], ...]

    def __init__(
        self,
        group_matches: GroupRunPairMatches,
        center_run_index: RunIndex,
        pairwise_distances: Sequence[Sequence[float]],
        run_thread_ids: Sequence[Sequence[ThreadId | None]],
    ) -> None:
        if not isinstance(group_matches, GroupRunPairMatches):
            raise TypeError(
                f"StarThreadMatrix.group_matches must be GroupRunPairMatches, "
                f"got {type(group_matches).__name__}"
            )
        if not is_strict_int(center_run_index) or center_run_index < 0:
            raise ValueError(
                f"StarThreadMatrix.center_run_index must be non-negative int, "
                f"got {center_run_index!r}"
            )
        object.__setattr__(self, "group_matches", group_matches)
        object.__setattr__(self, "center_run_index", center_run_index)
        object.__setattr__(
            self,
            "pairwise_distances",
            tuple(tuple(float(v) for v in row) for row in pairwise_distances),
        )
        object.__setattr__(
            self,
            "run_thread_ids",
            tuple(tuple(row) for row in run_thread_ids),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_matches": self.group_matches.to_dict(),
            "center_run_index": self.center_run_index,
            "pairwise_distances": [list(row) for row in self.pairwise_distances],
            "run_thread_ids": [
                [list(tid) if tid is not None else None for tid in row]
                for row in self.run_thread_ids
            ],
        }


@dataclass(frozen=True)
class MatchedThreadMatrix:
    """Merged two-star thread matrix across ground-truth and simulated run groups."""

    ground_truth_star: StarThreadMatrix
    simulated_star: StarThreadMatrix
    center_thread_pairs: tuple[Pair[ThreadId], ...]
    thread_id_matrix: MultiRun[tuple[ThreadId | None, ...]]

    def __init__(
        self,
        ground_truth_star: StarThreadMatrix,
        simulated_star: StarThreadMatrix,
        center_thread_pairs: Sequence[Pair[ThreadId]],
        thread_id_matrix: MultiRun[Sequence[ThreadId | None]],
    ) -> None:
        object.__setattr__(self, "ground_truth_star", ground_truth_star)
        object.__setattr__(self, "simulated_star", simulated_star)
        object.__setattr__(self, "center_thread_pairs", tuple(center_thread_pairs))
        object.__setattr__(
            self,
            "thread_id_matrix",
            MultiRun(
                ground_truth=[tuple(r) for r in thread_id_matrix.ground_truth],
                simulated=[tuple(r) for r in thread_id_matrix.simulated],
            ),
        )

    @property
    def num_columns(self) -> int:
        if not self.thread_id_matrix.ground_truth:
            return 0
        return len(self.thread_id_matrix.ground_truth[0])

    def to_dict(self) -> dict[str, Any]:
        return {
            "ground_truth_star": self.ground_truth_star.to_dict(),
            "simulated_star": self.simulated_star.to_dict(),
            "center_thread_pairs": [p.to_dict(list) for p in self.center_thread_pairs],
            "thread_id_matrix": {
                "ground_truth": [
                    [list(tid) if tid is not None else None for tid in row]
                    for row in self.thread_id_matrix.ground_truth
                ],
                "simulated": [
                    [list(tid) if tid is not None else None for tid in row]
                    for row in self.thread_id_matrix.simulated
                ],
            },
        }


@dataclass(frozen=True)
class GTAndSim(Generic[T]):
    """One simulated thread feature paired with all N ground-truth reference thread features."""

    ground_truth: tuple[T, ...]
    compared: T

    def __init__(self, ground_truth: Sequence[T], compared: T) -> None:
        object.__setattr__(self, "ground_truth", tuple(ground_truth))
        object.__setattr__(self, "compared", compared)


@dataclass(frozen=True)
class ThreadwiseComparableCase(Generic[T]):
    """Per-column or pre-match thread comparison branch (`Oneof`)."""

    tag: ThreadwiseComparableCaseTag
    payload: GTAndSim[T | None] | tuple[T | None, ...] | Pair[T]

    @classmethod
    def ground_truths(cls, items: Sequence[T | None]) -> ThreadwiseComparableCase[T]:
        return cls(tag="ground_truths", payload=tuple(items))

    @classmethod
    def simulated(cls, items: Sequence[T | None]) -> ThreadwiseComparableCase[T]:
        return cls(tag="simulated", payload=tuple(items))

    @classmethod
    def gt_and_sim(cls, pair: GTAndSim[T | None]) -> ThreadwiseComparableCase[T]:
        return cls(tag="gt_and_sim", payload=pair)

    @classmethod
    def to_be_matched_gt(cls, pair: Pair[T]) -> ThreadwiseComparableCase[T]:
        return cls(tag="to_be_matched_gt", payload=pair)

    @classmethod
    def to_be_matched_sim(cls, pair: Pair[T]) -> ThreadwiseComparableCase[T]:
        return cls(tag="to_be_matched_sim", payload=pair)

    @classmethod
    def to_be_matched_gt_and_sim(cls, pair: Pair[T]) -> ThreadwiseComparableCase[T]:
        return cls(tag="to_be_matched_gt_and_sim", payload=pair)

    def as_group(self) -> tuple[T | None, ...]:
        if self.tag not in ("ground_truths", "simulated") or not isinstance(self.payload, tuple):
            raise TypeError(f"ThreadwiseComparableCase({self.tag!r}) is not a group branch")
        return self.payload

    def as_gt_and_sim(self) -> GTAndSim[T | None]:
        if self.tag != "gt_and_sim" or not isinstance(self.payload, GTAndSim):
            raise TypeError(f"ThreadwiseComparableCase({self.tag!r}) is not a gt_and_sim branch")
        return self.payload

    def as_pair(self) -> Pair[T]:
        if self.tag not in TO_BE_MATCHED_TAGS or not isinstance(self.payload, Pair):
            raise TypeError(
                f"ThreadwiseComparableCase({self.tag!r}) is not a to_be_matched pair branch"
            )
        return self.payload


@dataclass(frozen=True)
class ComparableCase(Generic[T]):
    """Top-level comparable case (`$thread_matched` columns or `$thread_unmatched` pair)."""

    tag: ComparableCaseTag
    payload: Mapping[int, ThreadwiseComparableCase[T]] | ThreadwiseComparableCase[T]

    @classmethod
    def thread_matched(
        cls,
        columns: Mapping[int, ThreadwiseComparableCase[T]],
    ) -> ComparableCase[T]:
        for col_idx, case in columns.items():
            if not is_strict_int(col_idx) or col_idx < 0:
                raise ValueError(f"Matched column index must be non-negative int, got {col_idx!r}")
            if not isinstance(case, ThreadwiseComparableCase):
                raise TypeError("thread_matched values must be ThreadwiseComparableCase")
            if case.tag in TO_BE_MATCHED_TAGS:
                raise ValueError(
                    f"thread_matched column {col_idx} cannot use pre-match branch {case.tag!r}"
                )
        return cls(tag="thread_matched", payload=dict(columns))

    @classmethod
    def thread_unmatched(cls, case: ThreadwiseComparableCase[T]) -> ComparableCase[T]:
        if not isinstance(case, ThreadwiseComparableCase):
            raise TypeError("thread_unmatched requires ThreadwiseComparableCase")
        if case.tag not in TO_BE_MATCHED_TAGS:
            raise ValueError(
                f"thread_unmatched requires a to_be_matched_* branch, got {case.tag!r}"
            )
        return cls(tag="thread_unmatched", payload=case)

    def as_thread_matched(self) -> Mapping[int, ThreadwiseComparableCase[T]]:
        if self.tag != "thread_matched" or not isinstance(self.payload, Mapping):
            raise TypeError(f"ComparableCase({self.tag!r}) is not thread_matched")
        return self.payload

    def as_thread_unmatched(self) -> ThreadwiseComparableCase[T]:
        if self.tag != "thread_unmatched" or not isinstance(
            self.payload, ThreadwiseComparableCase
        ):
            raise TypeError(f"ComparableCase({self.tag!r}) is not thread_unmatched")
        return self.payload


@dataclass(frozen=True)
class FlattenedComparableCase(Generic[T]):
    """Flattened non-None items plus structural `ComparableCase[int]` index map."""

    data: tuple[T, ...]
    indexes: ComparableCase[int]


def _flatten_threadwise(
    case: ThreadwiseComparableCase[T],
    data: list[T],
) -> ThreadwiseComparableCase[int]:
    if case.tag in ("ground_truths", "simulated"):
        idx_list: list[int | None] = []
        for item in case.as_group():
            if item is None:
                idx_list.append(None)
            else:
                idx_list.append(len(data))
                data.append(item)
        return (
            ThreadwiseComparableCase.ground_truths(idx_list)
            if case.tag == "ground_truths"
            else ThreadwiseComparableCase.simulated(idx_list)
        )
    if case.tag == "gt_and_sim":
        gt_sim = case.as_gt_and_sim()
        gt_idxs: list[int | None] = []
        for item in gt_sim.ground_truth:
            if item is None:
                gt_idxs.append(None)
            else:
                gt_idxs.append(len(data))
                data.append(item)
        if gt_sim.compared is None:
            comp_idx: int | None = None
        else:
            comp_idx = len(data)
            data.append(gt_sim.compared)
        return ThreadwiseComparableCase.gt_and_sim(GTAndSim(gt_idxs, comp_idx))

    pair = case.as_pair()
    first_idx = len(data)
    data.append(pair.first)
    second_idx = len(data)
    data.append(pair.second)
    return ThreadwiseComparableCase(tag=case.tag, payload=Pair(first=first_idx, second=second_idx))


def _unflatten_threadwise(
    data: Sequence[U],
    index_case: ThreadwiseComparableCase[int],
) -> ThreadwiseComparableCase[U]:
    if index_case.tag in ("ground_truths", "simulated"):
        restored: list[U | None] = [
            None if idx is None else data[idx] for idx in index_case.as_group()
        ]
        return (
            ThreadwiseComparableCase.ground_truths(restored)
            if index_case.tag == "ground_truths"
            else ThreadwiseComparableCase.simulated(restored)
        )
    if index_case.tag == "gt_and_sim":
        gt_sim = index_case.as_gt_and_sim()
        restored_gt: list[U | None] = [
            None if idx is None else data[idx] for idx in gt_sim.ground_truth
        ]
        restored_comp: U | None = None if gt_sim.compared is None else data[gt_sim.compared]
        return ThreadwiseComparableCase.gt_and_sim(GTAndSim(restored_gt, restored_comp))

    pair = index_case.as_pair()
    return ThreadwiseComparableCase(
        tag=index_case.tag,
        payload=Pair(first=data[pair.first], second=data[pair.second]),
    )


def flatten_comparable_case(case: ComparableCase[T]) -> FlattenedComparableCase[T]:
    """Flatten non-None items from `ComparableCase[T]`, preserving `None` positions in `indexes`."""
    data: list[T] = []
    if case.tag == "thread_matched":
        cols = case.as_thread_matched()
        idx_cols: dict[int, ThreadwiseComparableCase[int]] = {}
        for col_idx in sorted(cols):
            idx_cols[col_idx] = _flatten_threadwise(cols[col_idx], data)
        return FlattenedComparableCase(
            data=tuple(data),
            indexes=ComparableCase.thread_matched(idx_cols),
        )
    unmatched = case.as_thread_unmatched()
    idx_unmatched = _flatten_threadwise(unmatched, data)
    return FlattenedComparableCase(
        data=tuple(data),
        indexes=ComparableCase.thread_unmatched(idx_unmatched),
    )


def unflatten_comparable_case(
    data: Sequence[U],
    indexes: ComparableCase[int],
) -> ComparableCase[U]:
    """Restore a `ComparableCase[U]` from flattened `data` and `indexes`."""
    if indexes.tag == "thread_matched":
        idx_cols = indexes.as_thread_matched()
        restored_cols = {
            col_idx: _unflatten_threadwise(data, idx_cols[col_idx])
            for col_idx in sorted(idx_cols)
        }
        return ComparableCase.thread_matched(restored_cols)
    return ComparableCase.thread_unmatched(
        _unflatten_threadwise(data, indexes.as_thread_unmatched())
    )


MatchRunPair = Callable[[Pair[AIInfraExecResult]], RunPairThreadMatch]
BuildRunGroupMatches = Callable[
    [Sequence[AIInfraExecResult], MatchRunPair],
    GroupRunPairMatches,
]
CustomMatcher = Callable[[MultiRun[AIInfraExecResult]], MatchedThreadMatrix]
ThreadMatcher = BuiltinThreadMatcherName | CustomMatcher | None
CustomMetric = Callable[[Sequence[ComparableFeature]], MetricValue]
CalcMetric = BuiltinCalcMetricName | CustomMetric
SelectThreadFeature = Callable[[AIInfraExecResult, ThreadId], ComparableFeature]
ThreadFeatureSelector = BuiltinFeatureSelectorName | SelectThreadFeature
ThreadFeatureGetter = Callable[[AIInfraExecResult, ThreadId], ComparableFeature | None]


@dataclass(frozen=True)
class MetricBoundary:
    """Pre-fixed output tag, empty-thread fallback, and unmatched-thread penalty (`rev 3331`)."""

    empty_value: MetricValue
    unmatched_value: MetricValue | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.empty_value, MetricValue):
            raise TypeError(
                f"MetricBoundary.empty_value must be MetricValue, "
                f"got {type(self.empty_value).__name__}"
            )
        if self.unmatched_value is not None:
            if not isinstance(self.unmatched_value, MetricValue):
                raise TypeError(
                    f"MetricBoundary.unmatched_value must be MetricValue or None, "
                    f"got {type(self.unmatched_value).__name__}"
                )
            if self.unmatched_value.tag != self.empty_value.tag:
                raise ValueError(
                    f"MetricBoundary unmatched_value tag {self.unmatched_value.tag!r} "
                    f"must match empty_value tag {self.empty_value.tag!r}"
                )
            if self.unmatched_value.unit != self.empty_value.unit:
                raise ValueError(
                    f"MetricBoundary unmatched_value unit {self.unmatched_value.unit!r} "
                    f"must match empty_value unit {self.empty_value.unit!r}"
                )

    @classmethod
    def distance(cls, *, unit: str | None = None) -> MetricBoundary:
        return cls(
            empty_value=MetricValue(tag="distance", value=0.0, unit=unit),
            unmatched_value=MetricValue(tag="distance", value=1.0, unit=unit),
        )

    @classmethod
    def similarity(cls, *, unit: str | None = None) -> MetricBoundary:
        return cls(
            empty_value=MetricValue(tag="similarity", value=1.0, unit=unit),
            unmatched_value=MetricValue(tag="similarity", value=0.0, unit=unit),
        )

    @classmethod
    def unbounded(
        cls,
        empty_value: MetricValue,
        unmatched_value: MetricValue | None = None,
    ) -> MetricBoundary:
        return cls(empty_value=empty_value, unmatched_value=unmatched_value)


@dataclass(frozen=True)
class MetricFunction:
    """Complete per-metric evaluation contract (`rev 3331`): selector, matcher, calc, boundary."""

    thread_matcher: ThreadMatcher = None
    calc_metric: CalcMetric = "FeaturewiseGini"
    feature_selector: ThreadFeatureSelector | None = None
    boundary: MetricBoundary | None = None
    feature_getter: ThreadFeatureGetter | None = None
    missing_thread_value: MetricValue | None = None

    def resolved_feature_selector(self) -> ThreadFeatureSelector | None:
        """Return explicit `feature_selector`, or wrap legacy `feature_getter` strictly."""
        if self.feature_selector is not None:
            return self.feature_selector
        getter = self.feature_getter
        if getter is None:
            return None

        def _strict_selector(run: AIInfraExecResult, tid: ThreadId) -> ComparableFeature:
            feat = getter(run, tid)
            if feat is None:
                raise ValueError(
                    f"feature_getter returned None for thread {tid!r} "
                    "(source absence is a contract error, not an unmatched nil thread)"
                )
            return feat

        return _strict_selector

    def resolved_boundary(self) -> MetricBoundary | None:
        """Return explicit `boundary`, or infer built-in distance/legacy boundary.

        Unbounded scalar (`ScalarStddev`, `ScalarCV`) and custom `calc_metric`
        must provide an explicit `MetricBoundary` (or legacy `missing_thread_value`)
        so output `tag` and `unit` are fixed prior to evaluation.
        """
        if self.boundary is not None:
            return self.boundary
        if self.missing_thread_value is not None:
            mv = self.missing_thread_value
            if mv.tag == "distance":
                return MetricBoundary(
                    empty_value=MetricValue(tag="distance", value=0.0, unit=mv.unit),
                    unmatched_value=mv,
                )
            if mv.tag == "similarity":
                return MetricBoundary(
                    empty_value=MetricValue(tag="similarity", value=1.0, unit=mv.unit),
                    unmatched_value=mv,
                )
            return MetricBoundary(
                empty_value=MetricValue(tag=mv.tag, value=0.0, unit=mv.unit),
                unmatched_value=mv,
            )
        if isinstance(self.calc_metric, str) and self.calc_metric in (
            "FeaturewiseGini",
            "StructuralDiff",
        ):
            return MetricBoundary.distance()
        return None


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
    """All reference candidates, per-thread candidate values, and selected best value."""

    simulated_index: int
    ground_truth_index: int
    candidates: tuple[MetricValue, ...]
    best_value: MetricValue
    candidate_thread_values: tuple[tuple[MetricValue | None, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "simulated_index": self.simulated_index,
            "ground_truth_index": self.ground_truth_index,
            "candidates": [c.to_dict() for c in self.candidates],
            "best_value": self.best_value.to_dict(),
            "candidate_thread_values": [
                [val.to_dict() if val is not None else None for val in row]
                for row in self.candidate_thread_values
            ],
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
class DotOutcome:
    """Weighted-sum outcome `Oneof`: `ok DotResult` or `error str` (`rev 3331`)."""

    tag: Literal["ok", "error"]
    value: DotResult | None = None
    error: str | None = None

    @classmethod
    def ok(cls, value: DotResult) -> DotOutcome:
        return cls(tag="ok", value=float(value), error=None)

    @classmethod
    def err(cls, message: str) -> DotOutcome:
        return cls(tag="error", value=None, error=message)

    @property
    def is_ok(self) -> bool:
        return self.tag == "ok" and self.value is not None


WeightedMetricSum = Callable[[Sequence[MetricValue], Sequence[float]], DotOutcome]


@dataclass(frozen=True)
class MetricComputation:
    """Completed single-metric computation before cross-metric `Dot` aggregation (`rev 3331`)."""

    metric_id: MetricId
    ground_truth_value: MetricValue
    simulated_value: MetricValue
    comparison_runs: tuple[MetricRunSample, ...]
    comparison_statistics: MetricStatistics
    matched_threads: MatchedThreadMatrix
    ground_truth_thread_values: tuple[MetricValue | None, ...]
    simulated_thread_values: tuple[MetricValue | None, ...]
    ground_truth_scalar_mean: float | None = None
    simulated_scalar_mean: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_id": self.metric_id,
            "ground_truth_value": self.ground_truth_value.to_dict(),
            "simulated_value": self.simulated_value.to_dict(),
            "comparison_runs": [r.to_dict() for r in self.comparison_runs],
            "comparison_statistics": self.comparison_statistics.to_dict(),
            "ground_truth_scalar_mean": self.ground_truth_scalar_mean,
            "simulated_scalar_mean": self.simulated_scalar_mean,
            "matched_threads": self.matched_threads.to_dict(),
            "ground_truth_thread_values": [
                v.to_dict() if v is not None else None for v in self.ground_truth_thread_values
            ],
            "simulated_thread_values": [
                v.to_dict() if v is not None else None for v in self.simulated_thread_values
            ],
        }


@dataclass(frozen=True)
class MetricComputationOutcome:
    """Per-metric outcome `Oneof`: `ok MetricComputation` or `error str` (`rev 3331`)."""

    tag: Literal["ok", "error"]
    computation: MetricComputation | None = None
    error: str | None = None

    @classmethod
    def ok(cls, computation: MetricComputation) -> MetricComputationOutcome:
        return cls(tag="ok", computation=computation, error=None)

    @classmethod
    def err(cls, message: str) -> MetricComputationOutcome:
        return cls(tag="error", computation=None, error=message)

    @property
    def is_ok(self) -> bool:
        return self.tag == "ok" and self.computation is not None


@dataclass(frozen=True)
class MetricEvaluation:
    """All intra-group, per-thread, matched-thread, and comparison outputs for one metric."""

    metric_id: MetricId
    ground_truth_value: MetricValue
    simulated_value: MetricValue
    comparison_runs: tuple[MetricRunSample, ...]
    comparison_statistics: MetricStatistics
    ground_truth_total_score: DotResult
    simulated_total_score: DotResult
    comparison_total_scores: TotalScoreSamples
    matched_threads: MatchedThreadMatrix
    ground_truth_thread_values: tuple[MetricValue | None, ...]
    simulated_thread_values: tuple[MetricValue | None, ...]
    ground_truth_scalar_mean: float | None = None
    simulated_scalar_mean: float | None = None

    @classmethod
    def from_computation(
        cls,
        comp: MetricComputation,
        *,
        ground_truth_total_score: DotResult,
        simulated_total_score: DotResult,
        comparison_total_scores: TotalScoreSamples,
    ) -> MetricEvaluation:
        return cls(
            metric_id=comp.metric_id,
            ground_truth_value=comp.ground_truth_value,
            simulated_value=comp.simulated_value,
            comparison_runs=comp.comparison_runs,
            comparison_statistics=comp.comparison_statistics,
            ground_truth_total_score=ground_truth_total_score,
            simulated_total_score=simulated_total_score,
            comparison_total_scores=comparison_total_scores,
            matched_threads=comp.matched_threads,
            ground_truth_thread_values=comp.ground_truth_thread_values,
            simulated_thread_values=comp.simulated_thread_values,
            ground_truth_scalar_mean=comp.ground_truth_scalar_mean,
            simulated_scalar_mean=comp.simulated_scalar_mean,
        )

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
            "matched_threads": self.matched_threads.to_dict(),
            "ground_truth_thread_values": [
                v.to_dict() if v is not None else None for v in self.ground_truth_thread_values
            ],
            "simulated_thread_values": [
                v.to_dict() if v is not None else None for v in self.simulated_thread_values
            ],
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
