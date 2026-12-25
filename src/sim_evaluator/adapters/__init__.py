"""Data adapters and default feature extractors for callwatch, nsys, and code_diff."""

from .callwatch import (
    DEFAULT_STACK_SEPARATOR,
    ParsedCallwatchReport,
    extract_callwatch_call_order_feature,
    extract_callwatch_stack_feature,
    parse_callwatch_report,
    resolve_extra_data_path,
)
from .code_diff import (
    extract_executed_code_diff_feature,
    extract_executed_code_diff_line_count_feature,
    parse_code_diff_changed_lines,
)
from .nsys import (
    CANONICAL_CUDA_RUNTIME_APIS,
    VALID_NSYS_PARSE_MODES,
    NsysParseMode,
    NsysThreadTimelines,
    canonicalize_cuda_api_name,
    export_nsys_rep_to_sqlite,
    extract_nsys_structure_feature,
    load_nsys_timelines,
    make_nsys_structure_extractor,
    parse_metaops_jsonl_trace,
    parse_nsys_sqlite_canonical_cuda,
    parse_nsys_sqlite_threads,
    parse_nsys_timeline_json,
)

__all__ = [
    "CANONICAL_CUDA_RUNTIME_APIS",
    "DEFAULT_STACK_SEPARATOR",
    "NsysParseMode",
    "NsysThreadTimelines",
    "ParsedCallwatchReport",
    "VALID_NSYS_PARSE_MODES",
    "canonicalize_cuda_api_name",
    "export_nsys_rep_to_sqlite",
    "extract_callwatch_call_order_feature",
    "extract_callwatch_stack_feature",
    "extract_executed_code_diff_feature",
    "extract_executed_code_diff_line_count_feature",
    "extract_nsys_structure_feature",
    "load_nsys_timelines",
    "make_nsys_structure_extractor",
    "parse_callwatch_report",
    "parse_code_diff_changed_lines",
    "parse_metaops_jsonl_trace",
    "parse_nsys_sqlite_canonical_cuda",
    "parse_nsys_sqlite_threads",
    "parse_nsys_timeline_json",
    "resolve_extra_data_path",
]
