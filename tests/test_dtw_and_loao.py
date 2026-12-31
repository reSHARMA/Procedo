"""Tests for perceptual DTW, graph DTW, leave-one-agent-out rebuilding, and soft milestones."""
from __future__ import annotations

from pathlib import Path

import pytest

from procedo.dtw import (
    dtw_distance,
    graph_dtw_distance,
    perceptual_distance,
    rebuild_reference_without_agents,
    trace_screenshot_sequence,
)
from procedo.generalizer import extract_soft_milestones
from procedo.io import load_trace
from procedo.merger import PTAMerger
from procedo.pta import PTA, State
from tests.helpers import make_pattern_png, write_trace_dir


def test_dtw_and_graph_dtw(tmp_path: Path) -> None:
    start = str(make_pattern_png(tmp_path / "start.png", "start"))
    a = str(make_pattern_png(tmp_path / "a.png", "branch_a"))
    b = str(make_pattern_png(tmp_path / "b.png", "branch_b"))
    goal = str(make_pattern_png(tmp_path / "goal.png", "goal"))

    assert perceptual_distance(start, start) == 0.0
    assert perceptual_distance(start, goal) > 0.2

    route_a, route_b = [start, a, goal], [start, b, goal]
    assert dtw_distance(route_a, route_a) == 0.0
    assert dtw_distance(route_a, route_b) > 0.0

    # A graph with two routes matches either route exactly.
    node_images = {"s0": start, "sa": a, "sb": b, "sg": goal}
    adj = {"s0": ["sa", "sb"], "sa": ["sg"], "sb": ["sg"]}
    assert graph_dtw_distance(route_a, node_images, adj, "s0", {"sg"}) == 0.0
    assert graph_dtw_distance(route_b, node_images, adj, "s0", {"sg"}) == 0.0


def test_loao_rebuild_and_soft_milestones(tmp_path: Path) -> None:
    # Three agents take start -> menu -> confirm -> goal; one takes start -> branch_a -> detour_1 -> goal.
    routes = {
        "a1": ["start", "menu", "confirm", "goal"],
        "a2": ["start", "menu", "confirm", "goal"],
        "a3": ["start", "menu", "confirm", "goal"],
        "a_unique": ["start", "branch_a", "detour_1", "goal"],
    }
    ptas = [load_trace(write_trace_dir(tmp_path, name, r), agent_id=name) for name, r in routes.items()]
    merged = PTAMerger(use_llm=False).merge_ptas(ptas, trace_ids=list(routes), agent_ids=list(routes))
    assert len(merged.states) == 6

    # menu and confirm are visited by 3/4 agents, so they are soft milestones at q = 0.5.
    assert len(extract_soft_milestones(merged, min_fraction=0.5)) == 4

    # Without a_unique, its two exclusive states disappear.
    rebuilt = rebuild_reference_without_agents(merged, exclude_agents=["a_unique"])
    assert rebuilt["n_ref_agents"] == 3
    assert len(rebuilt["pta"].states) == 4
    assert len(rebuilt["longest_path_images"]) == 4

    # a_unique's own trace is no longer at distance 0 once its states are removed.
    unique_screens = trace_screenshot_sequence(ptas[3])
    assert dtw_distance(unique_screens, rebuilt["longest_path_images"]) > 0.0


def test_loao_requires_provenance_metadata(tmp_path: Path) -> None:
    shot = str(make_pattern_png(tmp_path / "start.png", "start"))
    bare = PTA(initial_state="s0", states={"s0": State("s0", screenshot_paths=[shot])}, transitions=[])
    with pytest.raises(ValueError):
        rebuild_reference_without_agents(bare, exclude_agents=["x"])
