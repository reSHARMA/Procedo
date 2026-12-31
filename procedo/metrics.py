"""Process metrics for a trajectory scored against a reference.

- Economy (``A1``-``A3``, ``S_opt``): excursions off the milestones, revisits, and edit distance to the ideal path.
- Parsimony (``C1``-``C3``, ``S_pars``): steps spent between and outside milestones.
- Milestone progress (``S_prog``): ordered milestone coverage and the first unreached milestone.
- Route conformance (``DTW``): perceptual distance to reference routes.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from procedo.dtw import (
    DEFAULT_DTW_THRESHOLD,
    dtw_distance,
    graph_dtw_distance,
    rebuild_reference_without_agents,
    trace_screenshot_sequence,
)
from procedo.generalizer import extract_soft_milestones
from procedo.matcher import StateComparator, subsequence_coverage
from procedo.pta import PTA, State, longest_state_path, shortest_state_path


def _position(trace_idx: int, ref_is_initial: bool) -> Optional[int]:
    """Only the first trace state may be aligned with the initial reference state by definition."""
    return 0 if (trace_idx == 0 and ref_is_initial) else None


def compute_passing_metrics(
    trace_path: List[State],
    merged_pta: PTA,
    dom_pta: PTA,
    comparator: StateComparator,
) -> Dict[str, Any]:
    """Compute economy and parsimony metrics for a trace that completed the task."""
    milestone_states = list(dom_pta.states.values())
    milestones = longest_state_path(dom_pta)
    initial_id = dom_pta.initial_state

    # Index of the milestone each trace state matches, if any.
    trace_to_milestone: List[Optional[int]] = []
    for i, t_state in enumerate(trace_path):
        match = next(
            (
                mi
                for mi, m_state in enumerate(milestones)
                if comparator.equivalent(t_state, m_state, position=_position(i, mi == 0))
            ),
            None,
        )
        trace_to_milestone.append(match)

    # A1: excursions, i.e. trace states that match no milestone (no state of the dominator subtree).
    extra_states = sum(
        1
        for i, t_state in enumerate(trace_path)
        if not any(
            comparator.equivalent(t_state, s, position=_position(i, s.state_id == initial_id)) for s in milestone_states
        )
    )

    # A2: revisits, i.e. pairs i < j with equivalent states.
    cycles_total = 0
    cycles_not_in_dom = 0
    for i in range(len(trace_path)):
        for j in range(i + 1, len(trace_path)):
            if not comparator.equivalent(trace_path[i], trace_path[j]):
                continue
            cycles_total += 1
            mi, mj = trace_to_milestone[i], trace_to_milestone[j]
            if mi is None or mi != mj:
                cycles_not_in_dom += 1

    # A3 / S_opt: edit distance (unmatched trace states + unmatched ideal states) to the ideal path,
    # the shortest initial-to-terminal path of the milestone tree.
    ideal_path = shortest_state_path(dom_pta) or shortest_state_path(merged_pta)
    a3: Optional[int] = None
    s_opt: Optional[float] = None
    if ideal_path:
        matched, total_ideal, _ = subsequence_coverage(ideal_path, trace_path, comparator)
        a3 = (len(trace_path) - matched) + (total_ideal - matched)
        s_opt = 1.0 / (1.0 + a3 / float(total_ideal))

    # C1: steps between consecutive milestones (by first visit).
    first_seen: Dict[int, int] = {}
    for ti, mi in enumerate(trace_to_milestone):
        if mi is not None and mi not in first_seen:
            first_seen[mi] = ti
    gaps = [
        first_seen[m + 1] - first_seen[m] - 1
        for m in range(len(milestones) - 1)
        if m in first_seen and m + 1 in first_seen and first_seen[m + 1] > first_seen[m]
    ]

    # C2: returns to a milestone that was already reached.
    backtracks = sum(1 for ti, mi in enumerate(trace_to_milestone) if mi is not None and first_seen[mi] < ti)

    # C3 / S_pars: share of steps that are not on milestones.
    total = len(trace_path)
    critical = sum(1 for mi in trace_to_milestone if mi is not None)
    optional = total - critical
    ratio_optional = optional / total if total else 0.0

    return {
        "economy": {
            "A1_extra_states_outside_sm": extra_states,
            "A2_cycles_not_in_dom_tree": cycles_not_in_dom,
            "A2_cycles_total": cycles_total,
            "A3_distance_from_ideal": a3,
            "A3_ideal_path_len": len(ideal_path),
            "S_opt": round(s_opt, 4) if s_opt is not None else None,
            "trace_len": total,
        },
        "parsimony": {
            "C1_steps_between_dom_nodes_sum": sum(gaps),
            "C1_steps_between_dom_nodes_avg": round(sum(gaps) / len(gaps), 2) if gaps else 0.0,
            "C1_segments": len(gaps),
            "C2_backtrack_to_cleared_dom_count": backtracks,
            "C3_optional_steps": optional,
            "C3_critical_steps": critical,
            "C3_ratio_optional": round(ratio_optional, 4),
            "C3_ratio_critical": round(critical / total, 4) if total else 0.0,
            "S_pars": round(1.0 - ratio_optional, 4) if total else None,
        },
    }


def compute_milestone_progress(
    trace_path: List[State],
    milestone_seq: List[State],
    comparator: StateComparator,
) -> Dict[str, Any]:
    """Compute ordered milestone coverage (``S_prog``) and the bottleneck milestone."""
    matched, total, matched_idx = subsequence_coverage(milestone_seq, trace_path, comparator)
    coverage = matched / total if total else 0.0
    last_idx = matched_idx[-1] if matched_idx else -1

    if last_idx + 1 < len(milestone_seq):
        bottleneck_id: Optional[str] = milestone_seq[last_idx + 1].state_id
        bottleneck_note = "first_unreached_milestone"
    else:
        bottleneck_id = milestone_seq[last_idx].state_id if last_idx >= 0 else None
        bottleneck_note = "reached_end_or_none"

    return {
        "S_prog": round(coverage, 4),
        "coverage_percent": round(coverage * 100.0, 2),
        "milestones_matched": matched,
        "milestones_total": total,
        "last_matched_index": last_idx,
        "last_matched_id": milestone_seq[last_idx].state_id if last_idx >= 0 else None,
        "bottleneck_node_id": bottleneck_id,
        "bottleneck_note": bottleneck_note,
        "total_states_tried": len(trace_path),
        "predicts_pass": total > 0 and matched == total,
    }


def compute_conformance_dtw(
    trace_pta: PTA,
    merged_pta: PTA,
    *,
    exclude_agent: Optional[str] = None,
    dtw_threshold: Optional[Tuple[int, float]] = DEFAULT_DTW_THRESHOLD,
    include_sensitivity: bool = True,
) -> Dict[str, Any]:
    """DTW to the longest reference route, plus optional shortest-route and best-route variants."""
    trace_screens = trace_screenshot_sequence(trace_pta)
    ref = rebuild_reference_without_agents(merged_pta, exclude_agents=[exclude_agent] if exclude_agent else [])

    def _r(x: Optional[float]) -> Optional[float]:
        return round(x, 4) if x is not None else None

    out: Dict[str, Any] = {
        "loao_excluded_agent": exclude_agent,
        "n_ref_agents": ref["n_ref_agents"],
        "trace_len": len(trace_screens),
        "ref_longest_len": len(ref["longest_path_images"]),
        "dtw_longest": _r(dtw_distance(trace_screens, ref["longest_path_images"], threshold=dtw_threshold)),
    }
    if include_sensitivity:
        out["ref_shortest_len"] = len(ref["shortest_path_images"])
        out["dtw_shortest"] = _r(dtw_distance(trace_screens, ref["shortest_path_images"], threshold=dtw_threshold))
        out["dtw_best_route"] = _r(
            graph_dtw_distance(
                trace_screens,
                ref["node_images"],
                ref["adj"],
                ref["initial_state"],
                ref["terminals"],
                threshold=dtw_threshold,
            )
        )
    return out


def compute_soft_milestone_progress(
    trace_path: List[State],
    merged_pta: PTA,
    comparator: StateComparator,
    min_fraction: float = 0.5,
) -> Dict[str, Any]:
    """Milestone progress over states visited by at least ``min_fraction`` of reference agents."""
    result = compute_milestone_progress(
        trace_path, extract_soft_milestones(merged_pta, min_fraction=min_fraction), comparator
    )
    result["min_fraction"] = min_fraction
    return result
