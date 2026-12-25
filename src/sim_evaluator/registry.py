"""Extensible metric registry (`EvaluatorMethods`)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping

from .adapters import (
    NsysParseMode,
    PairDiffResolver,
    extract_callwatch_call_order_feature,
    extract_callwatch_stack_feature,
    make_executed_code_diff_metric,
    make_nsys_structure_extractor,
)
from .types import BUILTIN_CALC_METRIC_NAMES, MetricFunction, MetricId
from .validation import validate_metric_id


class EvaluatorMethods(Mapping[MetricId, MetricFunction]):
    """Extensible registry mapping `MetricId` names to `MetricFunction` definitions.

    Starts with arbitrary registered metrics (or the 4 formal-spec defaults via
    ``default_evaluator_methods()``) and supports registering additional general
    metrics without modifying evaluator core code.
    """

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
        if not callable(metric_fn.extractor):
            raise TypeError("metric_fn.extractor must be callable")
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
    nsys_thread_name: str | None = None,
    nsys_mode: NsysParseMode = "raw_threads",
    code_diff_pair_resolver: PairDiffResolver | None = None,
) -> EvaluatorMethods:
    """Return an `EvaluatorMethods` registry with the 4 standard formal-spec metrics."""
    return EvaluatorMethods(
        {
            "callwatch_stack_distance": MetricFunction(
                extractor=extract_callwatch_stack_feature,
                calc_metric="FeaturewiseGini",
            ),
            "callwatch_call_order_distance": MetricFunction(
                extractor=extract_callwatch_call_order_feature,
                calc_metric="StructuralDiff",
            ),
            "nsys_structure_distance": MetricFunction(
                extractor=make_nsys_structure_extractor(
                    thread_name=nsys_thread_name,
                    mode=nsys_mode,
                ),
                calc_metric="StructuralDiff",
            ),
            "executed_code_line_difference": make_executed_code_diff_metric(
                pair_diff_resolver=code_diff_pair_resolver,
            ),
        }
    )
