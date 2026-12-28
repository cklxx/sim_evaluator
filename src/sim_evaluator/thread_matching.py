"""Two-star thread matching (Hungarian/KM minimum-cost maximum-cardinality bipartite solver)."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from .metrics import featurewise_gini, structural_diff
from .rp_expr_adapter import RpExprAdapter
from .types import (
    AIInfraExecResult,
    BuildRunGroupMatches,
    ComparableCase,
    ComparableFeature,
    CustomMatcher,
    GroupRunPairMatches,
    MatchedThreadMatrix,
    MatchRunPair,
    MultiRun,
    MultiSetFeature,
    Pair,
    RunPairIndices,
    RunPairThreadMatch,
    StarThreadMatrix,
    ThreadId,
    ThreadwiseComparableCase,
    TwoGroupRunPairMatches,
    ValidationResult,
    is_valid_thread_id,
)

_COST_SCALE = 10**12
_DIST_TOL = 1e-12

ThreadPairCostFn = Callable[[AIInfraExecResult, ThreadId, AIInfraExecResult, ThreadId], float]


def _hungarian_rectangular(cost_matrix: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    """Exact minimum-cost maximum-cardinality bipartite matching (pure Python, O(min(R,C)^2 * max)).

    Input `cost_matrix` has shape `m x n` (`m > 0`, `n > 0`) with finite costs in `[0, 1]`.
    Returns sorted `(row_idx, col_idx)` pairs of cardinality `min(m, n)`.
    Uses exact scaled integer arithmetic to avoid floating-point dual drift and guarantees
    deterministic tie-breaking in index order.
    """
    m = len(cost_matrix)
    n = len(cost_matrix[0])
    transposed = False
    if m > n:
        transposed = True
        scaled = [
            [int(round(cost_matrix[r][c] * _COST_SCALE)) for r in range(m)]
            for c in range(n)
        ]
        rows, cols = n, m
    else:
        scaled = [
            [int(round(cost_matrix[r][c] * _COST_SCALE)) for c in range(n)]
            for r in range(m)
        ]
        rows, cols = m, n

    inf = _COST_SCALE * (rows + 1) * 10
    u = [0] * (rows + 1)
    v = [0] * (cols + 1)
    p = [0] * (cols + 1)
    way = [0] * (cols + 1)

    for i in range(1, rows + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (cols + 1)
        used = [False] * (cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            row_costs = scaled[i0 - 1]
            for j in range(1, cols + 1):
                if not used[j]:
                    cur = row_costs[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment: list[tuple[int, int]] = []
    for j in range(1, cols + 1):
        if p[j] > 0:
            r_idx = p[j] - 1
            c_idx = j - 1
            if transposed:
                assignment.append((c_idx, r_idx))
            else:
                assignment.append((r_idx, c_idx))
    assignment.sort()
    return assignment


def make_run_pair_matcher(
    thread_cost_fn: ThreadPairCostFn,
    *,
    pair_branch_tag: str = "to_be_matched_gt",
) -> MatchRunPair:
    """Bind a per-thread-pair distance function into a `MatchRunPair` solver."""
    del pair_branch_tag

    def _match_run_pair(runs: Pair[AIInfraExecResult]) -> RunPairThreadMatch:
        first_run = runs.first
        second_run = runs.second
        first_tids = list(first_run.candidate_thread_ids())
        second_tids = list(second_run.candidate_thread_ids())

        m = len(first_tids)
        n = len(second_tids)
        if m == 0 and n == 0:
            return RunPairThreadMatch(
                distance=0.0,
                thread_pairs=(),
                unmatched_first=(),
                unmatched_second=(),
            )
        if m == 0:
            return RunPairThreadMatch(
                distance=1.0,
                thread_pairs=(),
                unmatched_first=(),
                unmatched_second=tuple(second_tids),
            )
        if n == 0:
            return RunPairThreadMatch(
                distance=1.0,
                thread_pairs=(),
                unmatched_first=tuple(first_tids),
                unmatched_second=(),
            )

        cost_matrix: list[list[float]] = []
        for tid_a in first_tids:
            row: list[float] = []
            for tid_b in second_tids:
                c = float(thread_cost_fn(first_run, tid_a, second_run, tid_b))
                if not math.isfinite(c) or c < 0.0 or c > 1.0:
                    raise ValueError(
                        f"Thread pair cost for ({tid_a!r}, {tid_b!r}) must be in [0, 1], got {c!r}"
                    )
                row.append(c)
            cost_matrix.append(row)

        matched_indices = _hungarian_rectangular(cost_matrix)
        matched_first_set = {r for r, _ in matched_indices}
        matched_second_set = {c for _, c in matched_indices}

        pairs = tuple(
            sorted(
                (Pair(first=first_tids[r], second=second_tids[c]) for r, c in matched_indices),
                key=lambda p: (p.first, p.second),
            )
        )
        unmatched_first = tuple(
            first_tids[r] for r in range(m) if r not in matched_first_set
        )
        unmatched_second = tuple(
            second_tids[c] for c in range(n) if c not in matched_second_set
        )

        matched_cost_sum = math.fsum(cost_matrix[r][c] for r, c in matched_indices)
        unmatched_count = len(unmatched_first) + len(unmatched_second)
        denom = len(matched_indices) + unmatched_count
        overall_dist = (matched_cost_sum + unmatched_count) / denom if denom > 0 else 0.0
        if overall_dist < 0.0 and overall_dist > -_DIST_TOL:
            overall_dist = 0.0
        elif overall_dist > 1.0 and overall_dist < 1.0 + _DIST_TOL:
            overall_dist = 1.0

        return RunPairThreadMatch(
            distance=overall_dist,
            thread_pairs=pairs,
            unmatched_first=unmatched_first,
            unmatched_second=unmatched_second,
        )

    return _match_run_pair


def _validate_run_pair_match_coverage(
    match: RunPairThreadMatch,
    first_run: AIInfraExecResult,
    second_run: AIInfraExecResult,
    *,
    context: str,
) -> None:
    if not isinstance(match, RunPairThreadMatch):
        raise TypeError(f"{context}: expected RunPairThreadMatch, got {type(match).__name__}")
    expected_first = set(first_run.candidate_thread_ids())
    expected_second = set(second_run.candidate_thread_ids())

    actual_first = {p.first for p in match.thread_pairs} | set(match.unmatched_first)
    actual_second = {p.second for p in match.thread_pairs} | set(match.unmatched_second)
    if actual_first != expected_first:
        raise ValueError(
            f"{context}: first-run threads {sorted(actual_first)} do not exactly cover "
            f"candidate threads {sorted(expected_first)}"
        )
    if actual_second != expected_second:
        raise ValueError(
            f"{context}: second-run threads {sorted(actual_second)} do not exactly cover "
            f"candidate threads {sorted(expected_second)}"
        )


def build_run_group_matches(
    runs: Sequence[AIInfraExecResult],
    match_run_pair: MatchRunPair,
) -> GroupRunPairMatches:
    """Compute and cache all `i < j` intra-group pairwise matches (`BuildRunGroupMatches`)."""
    n = len(runs)
    if n < 2:
        raise ValueError(f"BuildRunGroupMatches requires at least 2 runs, got {n}")
    matches: dict[RunPairIndices, RunPairThreadMatch] = {}
    for i in range(n):
        for j in range(i + 1, n):
            key = RunPairIndices(i, j)
            match = match_run_pair(Pair(first=runs[i], second=runs[j]))
            _validate_run_pair_match_coverage(
                match,
                runs[i],
                runs[j],
                context=f"pair ({i}, {j})",
            )
            matches[key] = match
    return GroupRunPairMatches(run_count=n, matches=matches)


def _build_star_matrix_for_group(
    runs: Sequence[AIInfraExecResult],
    group_matches: GroupRunPairMatches,
    *,
    group_name: str,
) -> tuple[
    StarThreadMatrix,
    dict[ThreadId, tuple[ThreadId | None, ...]],
    list[tuple[int, ThreadId, tuple[ThreadId | None, ...]]],
]:
    n = len(runs)
    if n < 2:
        raise ValueError(f"{group_name}: requires at least 2 runs, got {n}")
    if group_matches.run_count != n:
        raise ValueError(
            f"{group_name}: group_matches.run_count={group_matches.run_count} != {n}"
        )

    for i in range(n):
        for j in range(i + 1, n):
            match = group_matches.matches[RunPairIndices(i, j)]
            _validate_run_pair_match_coverage(
                match,
                runs[i],
                runs[j],
                context=f"{group_name} pair ({i}, {j})",
            )

    dist_matrix = group_matches.to_pairwise_distances()

    # Select star center minimizing symmetric distance row sum; tie-break by smallest run index
    row_sums = [math.fsum(sorted(dist_matrix[i])) for i in range(n)]
    center_idx = 0
    best_sum = row_sums[0]
    for i in range(1, n):
        if row_sums[i] < best_sum - _DIST_TOL:
            best_sum = row_sums[i]
            center_idx = i

    center_tids = list(runs[center_idx].candidate_thread_ids())

    # Map center -> each other run using ONLY stored group_matches (reversing when r < center)
    center_to_other: dict[int, dict[ThreadId, ThreadId]] = {}
    unmatched_other: dict[int, tuple[ThreadId, ...]] = {}
    for r in range(n):
        if r == center_idx:
            continue
        m = group_matches.get_oriented(center_idx, r)
        center_to_other[r] = {p.first: p.second for p in m.thread_pairs}
        unmatched_other[r] = tuple(sorted(m.unmatched_second))

    center_col_vectors: dict[ThreadId, tuple[ThreadId | None, ...]] = {}
    all_columns: list[tuple[ThreadId | None, ...]] = []
    for c_tid in center_tids:
        col_vec = tuple(
            c_tid if r == center_idx else center_to_other[r].get(c_tid)
            for r in range(n)
        )
        center_col_vectors[c_tid] = col_vec
        all_columns.append(col_vec)

    independent_cols: list[tuple[int, ThreadId, tuple[ThreadId | None, ...]]] = []
    for r in range(n):
        if r == center_idx:
            continue
        for u_tid in unmatched_other[r]:
            col_vec = tuple(u_tid if row_i == r else None for row_i in range(n))
            independent_cols.append((r, u_tid, col_vec))
            all_columns.append(col_vec)

    # Transpose column vectors into N rows of equal width K_group
    width = len(all_columns)
    run_rows = tuple(
        tuple(all_columns[col_idx][row_idx] for col_idx in range(width))
        for row_idx in range(n)
    )
    star = StarThreadMatrix(
        group_matches=group_matches,
        center_run_index=center_idx,
        pairwise_distances=dist_matrix,
        run_thread_ids=run_rows,
    )
    return star, center_col_vectors, independent_cols


def build_two_star_thread_matrix(
    input_runs: MultiRun[AIInfraExecResult],
    *,
    match_run_pair: MatchRunPair,
    build_group_matches: BuildRunGroupMatches | None = None,
) -> MatchedThreadMatrix:
    """Common two-star matrix constructor (`BuildTwoStarThreadMatrix`, rev3186).

    Takes `input_runs` as its sole business input; internally computes
    `TwoGroupRunPairMatches` via `build_group_matches` (default `build_run_group_matches`)
    and shares the same `match_run_pair` binding for center-to-center alignment:

    1. Builds independent `StarThreadMatrix` (including `group_matches`) for ground_truth
       and simulated, selecting each star center by minimum distance row sum.
    2. Matches the two chosen star centers via `match_run_pair`.
    3. Merges ONLY matched center columns; retains unmatched center columns and all
       non-center independent columns in canonical deterministic order:
         a. Ground-truth center columns sorted by `ThreadId`
         b. Unmatched simulated center columns sorted by `ThreadId`
         c. Ground-truth independent columns sorted by `(run_index, ThreadId)`
         d. Simulated independent columns sorted by `(run_index, ThreadId)`
    """
    n_gt = len(input_runs.ground_truth)
    n_sim = len(input_runs.simulated)
    if n_gt != n_sim or n_gt < 2:
        raise ValueError(
            f"BuildTwoStarThreadMatrix requires equal group sizes N >= 2, got {n_gt} and {n_sim}"
        )

    group_builder = build_group_matches or build_run_group_matches
    two_group = TwoGroupRunPairMatches(
        ground_truth=group_builder(input_runs.ground_truth, match_run_pair),
        simulated=group_builder(input_runs.simulated, match_run_pair),
    )

    gt_star, gt_center_cols, gt_indep = _build_star_matrix_for_group(
        input_runs.ground_truth,
        two_group.ground_truth,
        group_name="ground_truth",
    )
    sim_star, sim_center_cols, sim_indep = _build_star_matrix_for_group(
        input_runs.simulated,
        two_group.simulated,
        group_name="simulated",
    )

    gt_center_run = input_runs.ground_truth[gt_star.center_run_index]
    sim_center_run = input_runs.simulated[sim_star.center_run_index]
    center_match = match_run_pair(Pair(first=gt_center_run, second=sim_center_run))
    _validate_run_pair_match_coverage(
        center_match,
        gt_center_run,
        sim_center_run,
        context="center_match",
    )

    center_pairs = tuple(
        sorted(center_match.thread_pairs, key=lambda p: (p.first, p.second))
    )
    gt_to_sim_center = {p.first: p.second for p in center_pairs}
    matched_sim_centers = {p.second for p in center_pairs}

    none_col: tuple[ThreadId | None, ...] = (None,) * n_gt
    merged_gt_cols: list[tuple[ThreadId | None, ...]] = []
    merged_sim_cols: list[tuple[ThreadId | None, ...]] = []

    # 1. Ground-truth center columns sorted by gt center ThreadId
    for gt_tid in sorted(gt_center_cols):
        merged_gt_cols.append(gt_center_cols[gt_tid])
        sim_tid = gt_to_sim_center.get(gt_tid)
        if sim_tid is not None:
            merged_sim_cols.append(sim_center_cols[sim_tid])
        else:
            merged_sim_cols.append(none_col)

    # 2. Unmatched simulated center columns sorted by sim center ThreadId
    for sim_tid in sorted(sim_center_cols):
        if sim_tid not in matched_sim_centers:
            merged_gt_cols.append(none_col)
            merged_sim_cols.append(sim_center_cols[sim_tid])

    # 3. Ground-truth independent columns sorted by (run_idx, ThreadId)
    for _run_idx, _tid, col_vec in sorted(gt_indep, key=lambda x: (x[0], x[1])):
        merged_gt_cols.append(col_vec)
        merged_sim_cols.append(none_col)

    # 4. Simulated independent columns sorted by (run_idx, ThreadId)
    for _run_idx, _tid, col_vec in sorted(sim_indep, key=lambda x: (x[0], x[1])):
        merged_gt_cols.append(none_col)
        merged_sim_cols.append(col_vec)

    k = len(merged_gt_cols)
    gt_rows = tuple(
        tuple(merged_gt_cols[c][r] for c in range(k)) for r in range(n_gt)
    )
    sim_rows = tuple(
        tuple(merged_sim_cols[c][r] for c in range(k)) for r in range(n_sim)
    )
    return MatchedThreadMatrix(
        ground_truth_star=gt_star,
        simulated_star=sim_star,
        center_thread_pairs=center_pairs,
        thread_id_matrix=MultiRun(ground_truth=gt_rows, simulated=sim_rows),
    )


def _require_callwatch_thread(
    run: AIInfraExecResult,
    tid: ThreadId,
) -> tuple[dict[str, int], tuple[str, ...]]:
    tdata = run.callwatch.thread_id2stack_sets.get(tid)
    if tdata is None:
        raise ValueError(
            f"Missing required callwatch matching feature for candidate thread {tid!r}"
        )
    return dict(tdata.stack_counts), tdata.stack_seq


def _require_nsys_thread(run: AIInfraExecResult, tid: ThreadId) -> tuple[str, ...]:
    timelines = run.nsys.thread_timelines()
    if tid not in timelines:
        raise ValueError(
            f"Missing required nsys timeline matching feature for candidate thread {tid!r}"
        )
    return timelines[tid]


def match_thread_by_stack_set(
    input_runs: MultiRun[AIInfraExecResult],
) -> MatchedThreadMatrix:
    """Built-in matcher `MatchThreadByStackSet`: FeaturewiseGini over per-thread stack counts."""

    def _cost(
        run_a: AIInfraExecResult,
        tid_a: ThreadId,
        run_b: AIInfraExecResult,
        tid_b: ThreadId,
    ) -> float:
        counts_a, _ = _require_callwatch_thread(run_a, tid_a)
        counts_b, _ = _require_callwatch_thread(run_b, tid_b)
        pair_case = ComparableCase.thread_unmatched(
            ThreadwiseComparableCase.to_be_matched_gt(
                Pair(
                    first=ComparableFeature.set_feature(MultiSetFeature.from_counts(counts_a)),
                    second=ComparableFeature.set_feature(MultiSetFeature.from_counts(counts_b)),
                )
            )
        )
        pair = pair_case.as_thread_unmatched().as_pair()
        assert isinstance(pair.first.value, MultiSetFeature)
        assert isinstance(pair.second.value, MultiSetFeature)
        return featurewise_gini((pair.first.value, pair.second.value)).value

    pair_matcher = make_run_pair_matcher(_cost)
    return build_two_star_thread_matrix(input_runs, match_run_pair=pair_matcher)


def match_thread_by_stack_seq(
    input_runs: MultiRun[AIInfraExecResult],
    *,
    rp_expr_adapter: RpExprAdapter | None = None,
) -> MatchedThreadMatrix:
    """Built-in matcher `MatchThreadByStackSeq`: StructuralDiff over full per-thread stack seqs."""

    def _cost(
        run_a: AIInfraExecResult,
        tid_a: ThreadId,
        run_b: AIInfraExecResult,
        tid_b: ThreadId,
    ) -> float:
        _, seq_a = _require_callwatch_thread(run_a, tid_a)
        _, seq_b = _require_callwatch_thread(run_b, tid_b)
        return structural_diff((seq_a, seq_b), adapter=rp_expr_adapter).value

    pair_matcher = make_run_pair_matcher(_cost)
    return build_two_star_thread_matrix(input_runs, match_run_pair=pair_matcher)


def match_thread_by_nsys_timeline(
    input_runs: MultiRun[AIInfraExecResult],
    *,
    rp_expr_adapter: RpExprAdapter | None = None,
) -> MatchedThreadMatrix:
    """Built-in matcher `MatchThreadByNsysTimeline`: StructuralDiff over nsys thread timelines."""

    def _cost(
        run_a: AIInfraExecResult,
        tid_a: ThreadId,
        run_b: AIInfraExecResult,
        tid_b: ThreadId,
    ) -> float:
        seq_a = _require_nsys_thread(run_a, tid_a)
        seq_b = _require_nsys_thread(run_b, tid_b)
        return structural_diff((seq_a, seq_b), adapter=rp_expr_adapter).value

    pair_matcher = make_run_pair_matcher(_cost)
    return build_two_star_thread_matrix(input_runs, match_run_pair=pair_matcher)


def validate_star_thread_matrix(
    star: StarThreadMatrix,
    runs: Sequence[AIInfraExecResult],
    *,
    group_name: str,
) -> None:
    """Validate symmetry, center-selection optimality, thread uniqueness, and column coverage."""
    n = len(runs)
    if not isinstance(star, StarThreadMatrix):
        raise TypeError(f"{group_name}: expected StarThreadMatrix, got {type(star).__name__}")
    if not isinstance(star.group_matches, GroupRunPairMatches):
        raise TypeError(
            f"{group_name}: star.group_matches must be GroupRunPairMatches, "
            f"got {type(star.group_matches).__name__}"
        )
    if star.group_matches.run_count != n:
        raise ValueError(
            f"{group_name}: group_matches.run_count={star.group_matches.run_count} != {n}"
        )
    if star.center_run_index < 0 or star.center_run_index >= n:
        raise ValueError(
            f"{group_name}: center_run_index {star.center_run_index} out of range [0, {n})"
        )
    if len(star.pairwise_distances) != n:
        raise ValueError(
            f"{group_name}: pairwise_distances must have {n} rows, "
            f"got {len(star.pairwise_distances)}"
        )
    for i in range(n):
        row = star.pairwise_distances[i]
        if len(row) != n:
            raise ValueError(
                f"{group_name}: pairwise_distances[{i}] must have length {n}, got {len(row)}"
            )
        for j in range(n):
            val = row[j]
            if not math.isfinite(val) or val < 0.0 or val > 1.0:
                raise ValueError(
                    f"{group_name}: pairwise_distances[{i}][{j}]={val!r} out of [0, 1]"
                )
        if abs(row[i]) > _DIST_TOL:
            raise ValueError(
                f"{group_name}: pairwise_distances[{i}][{i}] must be 0, got {row[i]!r}"
            )
    for i in range(n):
        for j in range(i + 1, n):
            pair_match = star.group_matches.matches[RunPairIndices(i, j)]
            _validate_run_pair_match_coverage(
                pair_match,
                runs[i],
                runs[j],
                context=f"{group_name}.group_matches ({i}, {j})",
            )
            if abs(star.pairwise_distances[i][j] - star.pairwise_distances[j][i]) > _DIST_TOL:
                raise ValueError(
                    f"{group_name}: pairwise_distances not symmetric at ({i}, {j})"
                )
            if abs(star.pairwise_distances[i][j] - pair_match.distance) > _DIST_TOL:
                raise ValueError(
                    f"{group_name}: pairwise_distances[{i}][{j}]={star.pairwise_distances[i][j]} "
                    f"!= group_matches distance {pair_match.distance}"
                )

    row_sums = [math.fsum(sorted(star.pairwise_distances[i])) for i in range(n)]
    expected_center = 0
    best_sum = row_sums[0]
    for i in range(1, n):
        if row_sums[i] < best_sum - _DIST_TOL:
            best_sum = row_sums[i]
            expected_center = i
    if star.center_run_index != expected_center:
        raise ValueError(
            f"{group_name}: center_run_index={star.center_run_index} does not minimize "
            f"row sums (expected {expected_center}, row_sums={row_sums})"
        )

    if len(star.run_thread_ids) != n:
        raise ValueError(
            f"{group_name}: run_thread_ids must have {n} rows, got {len(star.run_thread_ids)}"
        )
    width = len(star.run_thread_ids[0]) if n > 0 else 0
    for r in range(n):
        if len(star.run_thread_ids[r]) != width:
            raise ValueError(
                f"{group_name}: run_thread_ids[{r}] width {len(star.run_thread_ids[r])} != {width}"
            )
        seen: set[ThreadId] = set()
        for tid in star.run_thread_ids[r]:
            if tid is None:
                continue
            if not is_valid_thread_id(tid):
                raise TypeError(f"{group_name}: invalid ThreadId {tid!r} at row {r}")
            if tid in seen:
                raise ValueError(f"{group_name}: duplicate ThreadId {tid!r} in row {r}")
            seen.add(tid)
        expected_tids = set(runs[r].candidate_thread_ids())
        if seen != expected_tids:
            raise ValueError(
                f"{group_name}: row {r} threads {sorted(seen)} != candidate threads "
                f"{sorted(expected_tids)}"
            )
    for c in range(width):
        if all(star.run_thread_ids[r][c] is None for r in range(n)):
            raise ValueError(f"{group_name}: StarThreadMatrix column {c} is all-None")


def validate_matched_thread_matrix(
    matrix: MatchedThreadMatrix,
    input_runs: MultiRun[AIInfraExecResult],
) -> None:
    """Validate all invariants of `MatchedThreadMatrix` per `ValidateEvaluationInputs`."""
    if not isinstance(matrix, MatchedThreadMatrix):
        raise TypeError(f"Expected MatchedThreadMatrix, got {type(matrix).__name__}")
    n = len(input_runs.ground_truth)
    validate_star_thread_matrix(
        matrix.ground_truth_star,
        input_runs.ground_truth,
        group_name="ground_truth_star",
    )
    validate_star_thread_matrix(
        matrix.simulated_star,
        input_runs.simulated,
        group_name="simulated_star",
    )

    gt_c = matrix.ground_truth_star.center_run_index
    sim_c = matrix.simulated_star.center_run_index
    gt_center_set = set(input_runs.ground_truth[gt_c].candidate_thread_ids())
    sim_center_set = set(input_runs.simulated[sim_c].candidate_thread_ids())

    seen_gt_c: set[ThreadId] = set()
    seen_sim_c: set[ThreadId] = set()
    center_pair_set: set[tuple[ThreadId, ThreadId]] = set()
    for p in matrix.center_thread_pairs:
        if not isinstance(p, Pair) or not is_valid_thread_id(p.first) or not is_valid_thread_id(
            p.second
        ):
            raise TypeError(f"center_thread_pairs entry must be Pair[ThreadId], got {p!r}")
        if p.first not in gt_center_set:
            raise ValueError(f"center_thread_pairs first {p.first!r} not in GT center run")
        if p.second not in sim_center_set:
            raise ValueError(f"center_thread_pairs second {p.second!r} not in Sim center run")
        if p.first in seen_gt_c or p.second in seen_sim_c:
            raise ValueError(f"Duplicate thread in center_thread_pairs: {p!r}")
        seen_gt_c.add(p.first)
        seen_sim_c.add(p.second)
        center_pair_set.add((p.first, p.second))

    tm = matrix.thread_id_matrix
    if len(tm.ground_truth) != n or len(tm.simulated) != n:
        raise ValueError(
            f"thread_id_matrix must have {n} rows per group, "
            f"got ({len(tm.ground_truth)}, {len(tm.simulated)})"
        )
    k = len(tm.ground_truth[0]) if n > 0 else 0
    for group_name, rows, runs in (
        ("ground_truth", tm.ground_truth, input_runs.ground_truth),
        ("simulated", tm.simulated, input_runs.simulated),
    ):
        for r in range(n):
            if len(rows[r]) != k:
                raise ValueError(
                    f"thread_id_matrix.{group_name}[{r}] length {len(rows[r])} != {k}"
                )
            seen: set[ThreadId] = set()
            for tid in rows[r]:
                if tid is None:
                    continue
                if not is_valid_thread_id(tid):
                    raise TypeError(f"Invalid ThreadId {tid!r} in thread_id_matrix")
                if tid in seen:
                    raise ValueError(
                        f"Duplicate ThreadId {tid!r} in thread_id_matrix.{group_name}[{r}]"
                    )
                seen.add(tid)
            expected = set(runs[r].candidate_thread_ids())
            if seen != expected:
                raise ValueError(
                    f"thread_id_matrix.{group_name}[{r}] threads {sorted(seen)} != "
                    f"candidate threads {sorted(expected)}"
                )

    observed_merged_pairs: set[tuple[ThreadId, ThreadId]] = set()
    for c in range(k):
        gt_has_any = any(tm.ground_truth[r][c] is not None for r in range(n))
        sim_has_any = any(tm.simulated[r][c] is not None for r in range(n))
        if not gt_has_any and not sim_has_any:
            raise ValueError(f"thread_id_matrix column {c} has no real threads (all-None)")
        if gt_has_any and sim_has_any:
            gt_c_tid = tm.ground_truth[gt_c][c]
            sim_c_tid = tm.simulated[sim_c][c]
            if gt_c_tid is None or sim_c_tid is None:
                raise ValueError(
                    f"thread_id_matrix column {c} merges non-center columns across groups"
                )
            if (gt_c_tid, sim_c_tid) not in center_pair_set:
                raise ValueError(
                    f"thread_id_matrix column {c} merges ({gt_c_tid!r}, {sim_c_tid!r}) "
                    "which is not in center_thread_pairs"
                )
            observed_merged_pairs.add((gt_c_tid, sim_c_tid))

    if observed_merged_pairs != center_pair_set:
        raise ValueError(
            "thread_id_matrix merged columns do not match center_thread_pairs: "
            f"missing {sorted(center_pair_set - observed_merged_pairs)}"
        )


def validate_matched_threads(
    result: MultiRun[AIInfraExecResult],
    matrix: MatchedThreadMatrix,
) -> ValidationResult:
    """Validate a generated `MatchedThreadMatrix` returning `ValidationResult` (`rev 3331`)."""
    try:
        validate_matched_thread_matrix(matrix, result)
    except Exception as exc:
        return ValidationResult.err(f"{type(exc).__name__}: {exc}")
    return ValidationResult.ok()


THREAD_MATCHER_MAP: dict[str, CustomMatcher] = {
    "MatchThreadByStackSet": match_thread_by_stack_set,
    "MatchThreadByStackSeq": match_thread_by_stack_seq,
    "MatchThreadByNsysTimeline": match_thread_by_nsys_timeline,
}
