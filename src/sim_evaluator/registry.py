"""Extensible metric registry (`EvaluatorMethods`) and built-in per-thread feature getters."""

from __future__ import annotations

from collections.abc import Iterator, Mapping

from .types import (
    BUILTIN_CALC_METRIC_NAMES,
    BUILTIN_THREAD_MATCHER_NAMES,
    AIInfraExecResult,
    ComparableFeature,
    MetricFunction,
    MetricId,
    MultiSetFeature,
    ThreadFeatureGetter,
    ThreadId,
    ThreadMatcher,
)
from .validation import validate_metric_id


def get_callwatch_stack_thread_feature(
    run: AIInfraExecResult,
    thread_id: ThreadId,
) -> ComparableFeature | None:
    """Return `set_feature` for `thread_id` from `run.callwatch`, or `None` if absent."""
    tdata = run.callwatch.thread_id2stack_sets.get(thread_id)
    if tdata is None:
        return None
    return ComparableFeature.set_feature(MultiSetFeature.from_counts(tdata.stack_counts))


def get_callwatch_order_thread_feature(
    run: AIInfraExecResult,
    thread_id: ThreadId,
) -> ComparableFeature | None:
    """Return `seq_feature` for `thread_id` from `run.callwatch`, or `None` if absent."""
    tdata = run.callwatch.thread_id2stack_sets.get(thread_id)
    if tdata is None:
        return None
    return ComparableFeature.seq_feature(tdata.stack_seq)


def get_nsys_timeline_thread_feature(
    run: AIInfraExecResult,
    thread_id: ThreadId,
) -> ComparableFeature | None:
    """Return `seq_feature` for `$thread_id` from `run.nsys`, or `None` if absent."""
    timelines = run.nsys.thread_timelines()
    seq = timelines.get(thread_id)
    if seq is None:
        return None
    return ComparableFeature.seq_feature(seq)


BUILTIN_THREAD_FEATURE_GETTERS: dict[MetricId, ThreadFeatureGetter] = {
    "callwatch_stack_distance": get_callwatch_stack_thread_feature,
    "callwatch_call_order_distance": get_callwatch_order_thread_feature,
    "nsys_structure_distance": get_nsys_timeline_thread_feature,
}


def resolve_thread_feature_getter(
    metric_id: MetricId,
    metric_fn: MetricFunction,
) -> ThreadFeatureGetter:
    """Return the per-thread feature getter for `metric_id` / `metric_fn`."""
    if metric_fn.feature_getter is not None:
        return metric_fn.feature_getter
    if metric_id in BUILTIN_THREAD_FEATURE_GETTERS:
        return BUILTIN_THREAD_FEATURE_GETTERS[metric_id]
    raise ValueError(
        f"metric {metric_id!r} requires an explicit feature_getter on MetricFunction"
    )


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
        matcher = metric_fn.thread_matcher
        if matcher is not None:
            if isinstance(matcher, str):
                if matcher not in BUILTIN_THREAD_MATCHER_NAMES:
                    raise ValueError(
                        f"Unknown built-in thread_matcher {matcher!r}; expected one of "
                        f"{sorted(BUILTIN_THREAD_MATCHER_NAMES)}"
                    )
            elif not callable(matcher):
                raise TypeError("metric_fn.thread_matcher must be built-in name, callable, or None")
        calc = metric_fn.calc_metric
        if isinstance(calc, str):
            if calc not in BUILTIN_CALC_METRIC_NAMES:
                raise ValueError(
                    f"Unknown built-in calc_metric {calc!r}; expected one of "
                    f"{sorted(BUILTIN_CALC_METRIC_NAMES)}"
                )
        elif not callable(calc):
            raise TypeError("metric_fn.calc_metric must be a built-in name or callable")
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
    """Return an `EvaluatorMethods` registry with the 3 standard formal-spec metrics."""
    return EvaluatorMethods(
        {
            "callwatch_stack_distance": MetricFunction(
                thread_matcher=(
                    callwatch_stack_matcher
                    if callwatch_stack_matcher is not None
                    else thread_matcher
                ),
                calc_metric="FeaturewiseGini",
                feature_getter=get_callwatch_stack_thread_feature,
            ),
            "callwatch_call_order_distance": MetricFunction(
                thread_matcher=(
                    callwatch_order_matcher
                    if callwatch_order_matcher is not None
                    else thread_matcher
                ),
                calc_metric="StructuralDiff",
                feature_getter=get_callwatch_order_thread_feature,
            ),
            "nsys_structure_distance": MetricFunction(
                thread_matcher=nsys_matcher if nsys_matcher is not None else thread_matcher,
                calc_metric="StructuralDiff",
                feature_getter=get_nsys_timeline_thread_feature,
            ),
        }
    )
