"""Extensible metric registry (`EvaluatorMethods`) and built-in thread feature selectors."""

from __future__ import annotations

from collections.abc import Iterator, Mapping

from .types import (
    BUILTIN_CALC_METRIC_NAMES,
    BUILTIN_THREAD_FEATURE_SELECTOR_NAMES,
    BUILTIN_THREAD_MATCHER_NAMES,
    AIInfraExecResult,
    ComparableFeature,
    MetricBoundary,
    MetricFunction,
    MetricId,
    MultiSetFeature,
    SelectThreadFeature,
    ThreadId,
    ThreadMatcher,
)
from .validation import validate_metric_id


def select_callwatch_stack_counts(
    run: AIInfraExecResult,
    thread_id: ThreadId,
) -> ComparableFeature:
    """Built-in selector `CallwatchStackCounts`: strict lookup returning `set_feature`."""
    tdata = run.callwatch.thread_id2stack_sets.get(thread_id)
    if tdata is None:
        raise ValueError(
            f"Missing required CallwatchStackCounts feature for thread {thread_id!r}"
        )
    return ComparableFeature.set_feature(MultiSetFeature.from_counts(tdata.stack_counts))


def select_callwatch_stack_seq(
    run: AIInfraExecResult,
    thread_id: ThreadId,
) -> ComparableFeature:
    """Built-in selector `CallwatchStackSeq`: strict lookup returning `seq_feature`."""
    tdata = run.callwatch.thread_id2stack_sets.get(thread_id)
    if tdata is None:
        raise ValueError(
            f"Missing required CallwatchStackSeq feature for thread {thread_id!r}"
        )
    return ComparableFeature.seq_feature(tdata.stack_seq)


def select_nsys_timeline(
    run: AIInfraExecResult,
    thread_id: ThreadId,
) -> ComparableFeature:
    """Built-in selector `NsysTimeline`: strict lookup of `$thread_id` returning `seq_feature`."""
    timelines = run.nsys.thread_timelines()
    seq = timelines.get(thread_id)
    if seq is None:
        raise ValueError(
            f"Missing required NsysTimeline feature for thread {thread_id!r}"
        )
    return ComparableFeature.seq_feature(seq)


# Backward-compatible aliases (all enforce rev-3318 strict source presence)
get_callwatch_stack_thread_feature = select_callwatch_stack_counts
get_callwatch_order_thread_feature = select_callwatch_stack_seq
get_nsys_timeline_thread_feature = select_nsys_timeline

THREAD_FEATURE_SELECTOR_MAP: dict[str, SelectThreadFeature] = {
    "CallwatchStackCounts": select_callwatch_stack_counts,
    "CallwatchStackSeq": select_callwatch_stack_seq,
    "NsysTimeline": select_nsys_timeline,
}

BUILTIN_THREAD_FEATURE_GETTERS: dict[MetricId, SelectThreadFeature] = {
    "callwatch_stack_distance": select_callwatch_stack_counts,
    "callwatch_call_order_distance": select_callwatch_stack_seq,
    "nsys_structure_distance": select_nsys_timeline,
}

DEFAULT_METRIC_FEATURE_SELECTOR_NAMES: dict[MetricId, str] = {
    "callwatch_stack_distance": "CallwatchStackCounts",
    "callwatch_call_order_distance": "CallwatchStackSeq",
    "nsys_structure_distance": "NsysTimeline",
}


def resolve_thread_feature_selector(
    metric_id: MetricId,
    metric_fn: MetricFunction,
) -> SelectThreadFeature:
    """Resolve `MetricFunction.feature_selector` to a strict `SelectThreadFeature` callable."""
    selector = metric_fn.resolved_feature_selector()
    if selector is not None:
        if isinstance(selector, str):
            if selector not in THREAD_FEATURE_SELECTOR_MAP:
                raise ValueError(
                    f"metric {metric_id!r}: unknown built-in feature_selector {selector!r}; "
                    f"expected one of {sorted(BUILTIN_THREAD_FEATURE_SELECTOR_NAMES)}"
                )
            return THREAD_FEATURE_SELECTOR_MAP[selector]
        if callable(selector):
            return selector
        raise TypeError(
            f"metric {metric_id!r}: feature_selector must be a built-in selector name or callable"
        )
    if metric_id in BUILTIN_THREAD_FEATURE_GETTERS:
        return BUILTIN_THREAD_FEATURE_GETTERS[metric_id]
    raise ValueError(
        f"metric {metric_id!r} requires an explicit feature_selector on MetricFunction"
    )


resolve_thread_feature_getter = resolve_thread_feature_selector


class EvaluatorMethods(Mapping[MetricId, MetricFunction]):
    """Extensible registry mapping `MetricId` names to `MetricFunction` definitions."""

    def __init__(self, initial: Mapping[MetricId, MetricFunction] | None = None) -> None:
        self._methods: dict[MetricId, MetricFunction] = {}
        if initial is not None:
            for metric_id, metric_fn in initial.items():
                self.register(metric_id, metric_fn)

    def register(
        self,
        metric_id: MetricId,
        metric_fn: MetricFunction,
        *,
        overwrite: bool = False,
    ) -> EvaluatorMethods:
        err = validate_metric_id(metric_id, position="metric_id")
        if err is not None:
            raise ValueError(err)
        if not isinstance(metric_fn, MetricFunction):
            raise TypeError(
                f"metric_fn must be MetricFunction, got {type(metric_fn).__name__}"
            )
        selector = metric_fn.resolved_feature_selector()
        if selector is not None:
            if isinstance(selector, str):
                if selector not in BUILTIN_THREAD_FEATURE_SELECTOR_NAMES:
                    raise ValueError(
                        f"Unknown built-in feature_selector {selector!r}; expected one of "
                        f"{sorted(BUILTIN_THREAD_FEATURE_SELECTOR_NAMES)}"
                    )
            elif not callable(selector):
                raise TypeError(
                    "metric_fn.feature_selector must be a built-in selector name or callable"
                )
        matcher = metric_fn.thread_matcher
        if matcher is not None:
            if isinstance(matcher, str):
                if matcher not in BUILTIN_THREAD_MATCHER_NAMES:
                    raise ValueError(
                        f"Unknown built-in thread_matcher {matcher!r}; expected one of "
                        f"{sorted(BUILTIN_THREAD_MATCHER_NAMES)}"
                    )
            elif not callable(matcher):
                raise TypeError(
                    "metric_fn.thread_matcher must be built-in name, callable, or None"
                )
        calc = metric_fn.calc_metric
        if isinstance(calc, str):
            if calc not in BUILTIN_CALC_METRIC_NAMES:
                raise ValueError(
                    f"Unknown built-in calc_metric {calc!r}; expected one of "
                    f"{sorted(BUILTIN_CALC_METRIC_NAMES)}"
                )
        elif not callable(calc):
            raise TypeError("metric_fn.calc_metric must be a built-in name or callable")
        if metric_fn.boundary is not None and not isinstance(metric_fn.boundary, MetricBoundary):
            raise TypeError("metric_fn.boundary must be MetricBoundary or None")
        if not overwrite and metric_id in self._methods:
            raise ValueError(f"Metric {metric_id!r} is already registered")
        self._methods[metric_id] = metric_fn
        return self

    def __getitem__(self, metric_id: MetricId) -> MetricFunction:
        return self._methods[metric_id]

    def __iter__(self) -> Iterator[MetricId]:
        return iter(self._methods)

    def __len__(self) -> int:
        return len(self._methods)

    def copy(self) -> EvaluatorMethods:
        return EvaluatorMethods(self._methods)


def default_evaluator_methods(
    *,
    thread_matcher: ThreadMatcher = None,
    callwatch_stack_matcher: ThreadMatcher = None,
    callwatch_order_matcher: ThreadMatcher = None,
    nsys_matcher: ThreadMatcher = None,
) -> EvaluatorMethods:
    """Return an `EvaluatorMethods` registry matching rev-3318 `EvaluatorMethods` defaults.

    When no override is passed:
      - `callwatch_stack_distance`:
        `CallwatchStackCounts` + `MatchThreadByStackSet` + `FeaturewiseGini`
      - `callwatch_call_order_distance`:
        `CallwatchStackSeq` + `MatchThreadByStackSeq` + `StructuralDiff`
      - `nsys_structure_distance`:
        `NsysTimeline` + `MatchThreadByNsysTimeline` + `StructuralDiff`
    All three use `MetricBoundary.distance()` (`empty_value=0.0`, `unmatched_value=1.0`).
    """
    return EvaluatorMethods(
        {
            "callwatch_stack_distance": MetricFunction(
                feature_selector="CallwatchStackCounts",
                thread_matcher=(
                    callwatch_stack_matcher
                    if callwatch_stack_matcher is not None
                    else (
                        thread_matcher
                        if thread_matcher is not None
                        else "MatchThreadByStackSet"
                    )
                ),
                calc_metric="FeaturewiseGini",
                boundary=MetricBoundary.distance(),
            ),
            "callwatch_call_order_distance": MetricFunction(
                feature_selector="CallwatchStackSeq",
                thread_matcher=(
                    callwatch_order_matcher
                    if callwatch_order_matcher is not None
                    else (
                        thread_matcher
                        if thread_matcher is not None
                        else "MatchThreadByStackSeq"
                    )
                ),
                calc_metric="StructuralDiff",
                boundary=MetricBoundary.distance(),
            ),
            "nsys_structure_distance": MetricFunction(
                feature_selector="NsysTimeline",
                thread_matcher=(
                    nsys_matcher
                    if nsys_matcher is not None
                    else (
                        thread_matcher
                        if thread_matcher is not None
                        else "MatchThreadByNsysTimeline"
                    )
                ),
                calc_metric="StructuralDiff",
                boundary=MetricBoundary.distance(),
            ),
        }
    )
