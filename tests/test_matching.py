"""Tests for state matching, comparator caching, and passing-trace metrics."""
from __future__ import annotations

from pathlib import Path

from procedo.matcher import StateComparator, subsequence_coverage
from procedo.metrics import compute_passing_metrics
from procedo.pta import PTA, State, Transition
from tests.helpers import make_pattern_png


def _state(sid: str, path: Path, step: int = 0) -> State:
    return State(state_id=sid, step=str(step), screenshot_paths=[str(path)])


def _linear_pta(name: str, paths: list[Path]) -> PTA:
    states = {f"{name}_s{i}": _state(f"{name}_s{i}", p, i) for i, p in enumerate(paths)}
    transitions = [
        Transition(transition_id=f"{name}_t{i}", from_state=f"{name}_s{i - 1}", to_state=f"{name}_s{i}")
        for i in range(1, len(paths))
    ]
    return PTA(initial_state=f"{name}_s0", states=states, transitions=transitions)


def test_initial_alignment_and_cache_isolation(tmp_path: Path) -> None:
    start = make_pattern_png(tmp_path / "start.png", "start")
    menu = make_pattern_png(tmp_path / "menu.png", "menu")
    goal = make_pattern_png(tmp_path / "goal.png", "goal")
    det1 = make_pattern_png(tmp_path / "det1.png", "detour_1")
    det2 = make_pattern_png(tmp_path / "det2.png", "detour_2")

    ref = _linear_pta("ref", [start, menu, goal])
    trace = [_state(f"tr_{i}", p, i) for i, p in enumerate([start, menu, det1, det2, menu, goal])]
    comp = StateComparator(use_llm=False)

    # Only an explicit initial alignment (position=0) bypasses the visual check.
    assert comp.equivalent(trace[2], ref.states["ref_s0"]) is False
    assert comp.equivalent(trace[2], ref.states["ref_s0"], position=0) is True
    # The positional verdict must not leak into later non-positional lookups.
    assert comp.equivalent(trace[2], ref.states["ref_s0"]) is False

    # States that share an ID but show different screens must not share a cache entry.
    a = State(state_id="dup", screenshot_paths=[str(det1)])
    b = State(state_id="dup", screenshot_paths=[str(det2)])
    assert comp.equivalent(a, b) is False

    # Detour trace: start, menu, det1, det2, menu, goal.
    metrics = compute_passing_metrics(trace, ref, ref, comp)
    econ, pars = metrics["economy"], metrics["parsimony"]
    assert econ["A1_extra_states_outside_sm"] == 2  # det1, det2
    assert econ["A2_cycles_total"] == 1  # menu revisited
    assert econ["A3_ideal_path_len"] == 3
    assert econ["A3_distance_from_ideal"] == 3
    assert econ["S_opt"] == 0.5
    assert pars["C2_backtrack_to_cleared_dom_count"] == 1
    assert pars["C3_ratio_optional"] > 0


def test_subsequence_coverage_stops_at_first_missing_state(tmp_path: Path) -> None:
    start = make_pattern_png(tmp_path / "start.png", "start")
    det1 = make_pattern_png(tmp_path / "det1.png", "detour_1")
    goal = make_pattern_png(tmp_path / "goal.png", "goal")

    ref_seq = [_state("r0", start), _state("r1", goal)]
    trace_seq = [_state("t0", det1), _state("t1", start)]
    comp = StateComparator(use_llm=False)

    # r0 aligns with t0 as the initial state; goal never appears.
    assert subsequence_coverage(ref_seq, trace_seq, comp) == (1, 2, [0])
