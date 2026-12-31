"""Tests for terminal calibration and consensus selection."""
from __future__ import annotations

from pathlib import Path

from procedo.calibration import largest_connected_component, maximum_clique, run_terminal_calibration
from procedo.io import load_trace
from tests.helpers import write_trace_dir


def test_component_vs_clique() -> None:
    # A triangle {0, 1, 2} with a tail 2-3-4.
    edges = [(0, 1), (1, 2), (0, 2), (2, 3), (3, 4)]
    assert largest_connected_component(5, edges) == {0, 1, 2, 3, 4}
    assert maximum_clique(5, edges) == {0, 1, 2}


def test_calibration_drops_trace_with_different_final_screen(tmp_path: Path) -> None:
    patterns = {
        "a0": ["start", "menu", "goal"],
        "a1": ["start", "branch_a", "goal"],
        "a2": ["start", "branch_b", "goal"],
        "a3": ["start", "menu", "outlier"],
    }
    ptas = [load_trace(write_trace_dir(tmp_path, name, p), agent_id=name) for name, p in patterns.items()]

    report_path = tmp_path / "cal.json"
    selected, report = run_terminal_calibration(
        ptas,
        list(patterns),
        "Reach the green goal screen",
        min_consensus=3,
        consensus_mode="clique",
        use_llm=False,
        save_report_path=report_path,
    )

    assert selected == [0, 1, 2]
    assert report["consensus_traces"] == ["a0", "a1", "a2"]
    assert report["dropped_traces"] == ["a3"]
    assert report_path.is_file()


def test_calibration_fails_below_min_consensus(tmp_path: Path) -> None:
    patterns = {"a0": ["start", "goal"], "a1": ["start", "outlier"], "a2": ["start", "detour_1"]}
    ptas = [load_trace(write_trace_dir(tmp_path, name, p), agent_id=name) for name, p in patterns.items()]

    selected, report = run_terminal_calibration(
        ptas, list(patterns), "Reach the green goal screen", min_consensus=3, use_llm=False
    )

    assert selected == []
    assert report["reason"] == "consensus_size_1_below_min_3"
