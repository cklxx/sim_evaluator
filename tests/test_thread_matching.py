"""Tests for two-star thread matching, Hungarian solver, tie-breaks, and matrix validation."""

from __future__ import annotations

import math

import pytest

from sim_evaluator import (
    AIInfraExecResult,
    CallwatchData,
    CallwatchThreadData,
    GroupRunPairMatches,
    MatchedThreadMatrix,
    MultiRun,
    NsysData,
    NsysRowId,
    Pair,
    RunPairIndices,
    RunPairThreadMatch,
    StarThreadMatrix,
    TwoGroupRunPairMatches,
    build_run_group_matches,
    build_two_star_thread_matrix,
    is_rp_expr_available,
    make_run_pair_matcher,
    match_thread_by_nsys_timeline,
    match_thread_by_stack_seq,
    match_thread_by_stack_set,
    validate_matched_thread_matrix,
)
from sim_evaluator.thread_matching import _hungarian_rectangular


def _run(
    cw_threads: dict[tuple[int, int], list[str]],
    nsys_threads: dict[tuple[int, int], list[str]] | None = None,
    raw_rows: dict[int, list[str]] | None = None,
) -> AIInfraExecResult:
    cw = CallwatchData(
        {tid: CallwatchThreadData.from_stack_seq(seq) for tid, seq in cw_threads.items()}
    )
    row_map: dict[NsysRowId, list[str]] = {}
    if nsys_threads is not None:
        for tid, seq in nsys_threads.items():
            row_map[NsysRowId.from_thread_id(tid)] = seq
    if raw_rows is not None:
        for uid, seq in raw_rows.items():
            row_map[NsysRowId.raw_row_uid(uid)] = seq
    return AIInfraExecResult(callwatch=cw, nsys=NsysData(row_map))


class TestHungarianSolver:
    def test_global_min_cost_beats_greedy(self) -> None:
        # Greedy picks (0,0)=0.1 then (1,1)=0.9 (sum=1.0).
        # Global optimum picks (0,1)=0.2 and (1,0)=0.2 (sum=0.4).
        cost = [[0.1, 0.2], [0.2, 0.9]]
        assert _hungarian_rectangular(cost) == [(0, 1), (1, 0)]

    def test_rectangular_both_orientations(self) -> None:
        # m < n (2 x 3)
        cost_wide = [[0.9, 0.1, 0.5], [0.2, 0.8, 0.1]]
        assert _hungarian_rectangular(cost_wide) == [(0, 1), (1, 2)]
        # m > n (3 x 2)
        cost_tall = [[0.9, 0.2], [0.1, 0.8], [0.5, 0.1]]
        assert _hungarian_rectangular(cost_tall) == [(1, 0), (2, 1)]


class TestTwoStarThreadMatching:
    def test_pair_distance_formula_empty_and_unmatched(self) -> None:
        empty_run = _run({})
        one_thread = _run({(10, 10): ["a"]})
        two_threads = _run({(20, 20): ["a"], (20, 21): ["b"]})

        # Both empty -> distance 0.0
        m0 = match_thread_by_stack_set(MultiRun([empty_run, empty_run], [empty_run, empty_run]))
        assert m0.ground_truth_star.pairwise_distances == ((0.0, 0.0), (0.0, 0.0))
        assert m0.num_columns == 0

        # 0 vs 1 thread -> distance 1.0
        matcher = make_run_pair_matcher(lambda _a, _ta, _b, _tb: 0.0)
        res_empty_vs_one = matcher(Pair(empty_run, one_thread))
        assert res_empty_vs_one.distance == 1.0
        assert res_empty_vs_one.unmatched_second == ((10, 10),)

        # 1 vs 2 threads: matched cost 0.0 + 1 unmatched -> (0 + 1) / (1 + 1) = 0.5
        res_1_vs_2 = matcher(Pair(one_thread, two_threads))
        assert math.isclose(res_1_vs_2.distance, 0.5, abs_tol=1e-12)
        assert len(res_1_vs_2.thread_pairs) == 1
        assert len(res_1_vs_2.unmatched_second) == 1

    def test_star_center_selection_and_canonical_column_ordering(self) -> None:
        # N = 3 GT runs where run 1 is the clear star center:
        #   gt_0: has A + extra independent thread X
        #   gt_1: has A + B (closest to both gt_0 and gt_2 -> smallest row sum -> center = 1!)
        #   gt_2: has A + B
        # Wait: let's verify row sums:
        #   d(gt_0, gt_1): A matched (0), X vs B matched (1.0) -> (0 + 1)/2 = 0.5
        #   d(gt_0, gt_2): A matched (0), X vs B matched (1.0) -> 0.5
        #   d(gt_1, gt_2): A matched (0), B matched (0) -> 0.0
        # Row sums: gt_0 = 1.0, gt_1 = 0.5, gt_2 = 0.5 -> tie between 1 and 2 -> picks 1!
        gt_0 = _run({(100, 1): ["A"], (100, 2): ["B"], (100, 3): ["X"]})
        gt_1 = _run({(110, 10): ["A"], (110, 20): ["B"]})
        gt_2 = _run({(120, 10): ["A"], (120, 20): ["B"]})
        # Distance check:
        #   d(gt_0, gt_1) = (0 + 0 + 1) / 3 = 1/3  (X unmatched!)
        #   d(gt_0, gt_2) = 1/3
        #   d(gt_1, gt_2) = 0.0
        # Row sums: gt_0 = 2/3, gt_1 = 1/3, gt_2 = 1/3 -> center = 1 (tie break min index)!

        # Sim runs:
        #   sim_0 (center): has A + B + unmatched sim center C
        #   sim_1: has A + B + C + independent sim thread Y
        #   sim_2: has A + B + C
        sim_0 = _run({(200, 5): ["B"], (200, 6): ["A"], (200, 7): ["C"]})
        sim_1 = _run({(210, 5): ["B"], (210, 6): ["A"], (210, 7): ["C"], (210, 8): ["Y"]})
        sim_2 = _run({(220, 5): ["B"], (220, 6): ["A"], (220, 7): ["C"]})

        multi = MultiRun(ground_truth=[gt_0, gt_1, gt_2], simulated=[sim_0, sim_1, sim_2])
        matched = match_thread_by_stack_set(multi)
        validate_matched_thread_matrix(matched, multi)

        assert matched.ground_truth_star.center_run_index == 1
        assert matched.simulated_star.center_run_index == 0

        # Center match: GT center (110,10)=A <-> Sim center (200,6)=A,
        #               GT center (110,20)=B <-> Sim center (200,5)=B;
        #               Unmatched Sim center (200,7)=C.
        assert matched.center_thread_pairs == (
            Pair((110, 10), (200, 6)),
            Pair((110, 20), (200, 5)),
        )

        # Canonical column order (K = 5):
        #   col 0: GT center (110,10)=A merged with Sim center (200,6)=A
        #   col 1: GT center (110,20)=B merged with Sim center (200,5)=B
        #   col 2: Unmatched Sim center (200,7)=C (GT side all None)
        #   col 3: GT independent col from gt_0 (100,3)=X (other GT & all Sim None)
        #   col 4: Sim independent col from sim_1 (210,8)=Y (other Sim & all GT None)
        assert matched.num_columns == 5
        tm = matched.thread_id_matrix
        assert tm.ground_truth[0] == ((100, 1), (100, 2), None, (100, 3), None)
        assert tm.ground_truth[1] == ((110, 10), (110, 20), None, None, None)
        assert tm.ground_truth[2] == ((120, 10), (120, 20), None, None, None)
        assert tm.simulated[0] == ((200, 6), (200, 5), (200, 7), None, None)
        assert tm.simulated[1] == ((210, 6), (210, 5), (210, 7), None, (210, 8))
        assert tm.simulated[2] == ((220, 6), (220, 5), (220, 7), None, None)

    def test_raw_row_uid_is_excluded_from_candidate_threads(self) -> None:
        r0 = _run({(1, 1): ["f"]}, {(1, 1): ["e1"]}, raw_rows={99: ["gpu_summary"]})
        r1 = _run({(2, 2): ["f"]}, {(2, 2): ["e1"]}, raw_rows={88: ["other_summary"]})
        assert r0.candidate_thread_ids() == ((1, 1),)
        assert r1.candidate_thread_ids() == ((2, 2),)
        matched = match_thread_by_stack_set(MultiRun([r0, r1], [r0, r1]))
        assert matched.num_columns == 1

    def test_missing_matching_feature_raises_input_error(self) -> None:
        # Thread (1, 2) exists in nsys only, NOT in callwatch -> MatchThreadByStackSet must fail!
        r0 = _run({(1, 1): ["f"]}, {(1, 1): ["e1"], (1, 2): ["e2"]})
        r1 = _run({(2, 1): ["f"]}, {(2, 1): ["e1"], (2, 2): ["e2"]})
        with pytest.raises(ValueError, match="Missing required callwatch matching feature"):
            match_thread_by_stack_set(MultiRun([r0, r1], [r0, r1]))

    @pytest.mark.skipif(not is_rp_expr_available(), reason="lixinqi/rp_expr not installed")
    def test_stack_seq_and_nsys_timeline_matchers(self) -> None:
        # Two threads with IDENTICAL stack counts {"a": 2, "b": 2} but DIFFERENT stack order
        # ("a,a,b,b" vs "a,b,a,b") and distinct nsys timelines
        r0 = _run(
            {(10, 1): ["a", "a", "b", "b"], (10, 2): ["a", "b", "a", "b"]},
            {(10, 1): ["cudaMalloc", "cudaFree"], (10, 2): ["osrt:read", "osrt:write"]},
        )
        r1 = _run(
            {(20, 9): ["a", "b", "a", "b"], (20, 8): ["a", "a", "b", "b"]},
            {(20, 9): ["osrt:read", "osrt:write"], (20, 8): ["cudaMalloc", "cudaFree"]},
        )
        multi = MultiRun([r0, r1], [r1, r0])

        m_seq = match_thread_by_stack_seq(multi)
        validate_matched_thread_matrix(m_seq, multi)
        assert m_seq.ground_truth_star.pairwise_distances[0][1] == 0.0
        assert Pair((10, 1), (20, 8)) in m_seq.center_thread_pairs or Pair(
            (10, 1), (20, 8)
        ) in [Pair(a, b) for a, b in zip(
            m_seq.thread_id_matrix.ground_truth[0],
            m_seq.thread_id_matrix.ground_truth[1],
            strict=True,
        )]

        m_nsys = match_thread_by_nsys_timeline(multi)
        validate_matched_thread_matrix(m_nsys, multi)
        assert m_nsys.ground_truth_star.pairwise_distances[0][1] == 0.0
        assert m_nsys.center_thread_pairs == (Pair((10, 1), (20, 8)), Pair((10, 2), (20, 9)))

    def test_rev3186_group_matches_types_and_validation(self) -> None:
        r0 = _run({(1, 1): ["a"]})
        r1 = _run({(2, 2): ["a"]})
        multi = MultiRun([r0, r1], [r0, r1])
        matcher = make_run_pair_matcher(lambda _a, _ta, _b, _tb: 0.0)

        # BuildTwoStarThreadMatrix takes input_runs as sole business input (rev3186)
        built = build_two_star_thread_matrix(multi, match_run_pair=matcher)
        validate_matched_thread_matrix(built, multi)
        assert built.ground_truth_star.group_matches.run_count == 2
        assert RunPairIndices(0, 1) in built.ground_truth_star.group_matches.matches
        assert built.ground_truth_star.to_dict()["group_matches"]["run_count"] == 2

        # RunPairIndices & GroupRunPairMatches invariants
        with pytest.raises(ValueError, match="first_run < second_run"):
            RunPairIndices(1, 1)
        with pytest.raises(ValueError, match="keys mismatch"):
            GroupRunPairMatches(run_count=2, matches={})

        gm = build_run_group_matches([r0, r1], matcher)
        two_gm = TwoGroupRunPairMatches(ground_truth=gm, simulated=gm)
        assert two_gm.ground_truth.run_count == 2

        # Forged MatchedThreadMatrix with wrong center_run_index is caught by validation
        gm_02 = GroupRunPairMatches(
            run_count=2,
            matches={RunPairIndices(0, 1): RunPairThreadMatch(0.2, [Pair((1, 1), (2, 2))], [], [])},
        )
        bad_star = StarThreadMatrix(
            group_matches=gm_02,
            center_run_index=1,  # tie with 0, so 0 MUST be chosen!
            pairwise_distances=[[0.0, 0.2], [0.2, 0.0]],
            run_thread_ids=[[(1, 1)], [(2, 2)]],
        )
        bad_matrix = MatchedThreadMatrix(
            ground_truth_star=bad_star,
            simulated_star=bad_star,
            center_thread_pairs=[Pair((2, 2), (2, 2))],
            thread_id_matrix=MultiRun([[(1, 1)], [(2, 2)]], [[(1, 1)], [(2, 2)]]),
        )
        with pytest.raises(ValueError, match="does not minimize row sums"):
            validate_matched_thread_matrix(bad_matrix, multi)

        # Mismatch between pairwise_distances and group_matches is caught
        inconsistent_star = StarThreadMatrix(
            group_matches=gm,  # distance 0.0
            center_run_index=0,
            pairwise_distances=[[0.0, 0.5], [0.5, 0.0]],  # claims 0.5!
            run_thread_ids=[[(1, 1)], [(2, 2)]],
        )
        inconsistent_matrix = MatchedThreadMatrix(
            ground_truth_star=inconsistent_star,
            simulated_star=inconsistent_star,
            center_thread_pairs=[Pair((1, 1), (1, 1))],
            thread_id_matrix=MultiRun([[(1, 1)], [(2, 2)]], [[(1, 1)], [(2, 2)]]),
        )
        with pytest.raises(ValueError, match="!= group_matches distance"):
            validate_matched_thread_matrix(inconsistent_matrix, multi)

        # Forged cross-group merge not in center_thread_pairs is caught
        good_star = StarThreadMatrix(
            group_matches=gm,
            center_run_index=0,
            pairwise_distances=[[0.0, 0.0], [0.0, 0.0]],
            run_thread_ids=[[(1, 1)], [(2, 2)]],
        )
        forged_merge = MatchedThreadMatrix(
            ground_truth_star=good_star,
            simulated_star=good_star,
            center_thread_pairs=[],  # claims no center merge, yet matrix merges column 0!
            thread_id_matrix=MultiRun([[(1, 1)], [(2, 2)]], [[(1, 1)], [(2, 2)]]),
        )
        with pytest.raises(ValueError, match="not in center_thread_pairs"):
            validate_matched_thread_matrix(forged_merge, multi)
        assert RunPairThreadMatch(0.0, [Pair((1, 1), (2, 2))], [], []).reversed().thread_pairs == (
            Pair((2, 2), (1, 1)),
        )
