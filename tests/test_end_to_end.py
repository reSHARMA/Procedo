"""End-to-end tests for the Python API and the CLI."""
from __future__ import annotations

import json
from pathlib import Path

from procedo import build_reference, evaluate_batch, load_reference
from procedo.cli import main as cli_main
from tests.helpers import write_trace_dir


def test_python_pipeline_end_to_end(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    # Three runs take start -> menu -> confirm -> goal; one goes through branch_a instead of menu.
    p1 = write_trace_dir(tmp_path, "pass_1", ["start", "menu", "confirm", "goal"])
    p2 = write_trace_dir(tmp_path, "pass_2", ["start", "menu", "confirm", "goal"])
    p3 = write_trace_dir(tmp_path, "pass_3", ["start", "branch_a", "confirm", "goal"])
    p4 = write_trace_dir(tmp_path, "pass_4", ["start", "menu", "confirm", "goal"])

    # A failing run that never reaches confirm.
    fail_trace = write_trace_dir(tmp_path, "fail_x", ["start", "menu", "detour_1"])

    ref_dir = tmp_path / "ref_task"
    bundle = build_reference(
        [p1, p2, p3, p4],
        task_instruction="Open menu, confirm, and reach goal",
        output_dir=ref_dir,
        agent_ids=["a1", "a2", "a3", "a4"],
        min_consensus=4,
        use_llm=False,
    )

    assert sorted(f.name for f in ref_dir.iterdir()) == [
        "ground_truth.json",
        "merged_pta.json",
        "reference_meta.json",
        "terminal_calibration.json",
    ]
    assert not (tmp_path / "diff_outputs").exists()

    # Milestones: start, confirm, goal.
    assert len(bundle.dom_pta.states) == 3

    reloaded = load_reference(ref_dir)
    report = evaluate_batch(
        [p1, p3, fail_trace],
        reloaded,
        outcomes=["pass", "pass", "fail"],
        agent_ids=["a1", "a3", "agent_fail"],
        loao=True,
        use_llm=False,
    )

    assert report["n_traces"] == 3
    r_main, r_branch, r_fail = report["traces"]

    # a1 follows the shared route, so it matches every milestone even without its own trace.
    assert r_main["loao"] is True
    assert r_main["conformance"]["loao_excluded_agent"] == "a1"
    assert r_main["conformance"]["n_ref_agents"] == 3
    assert r_main["conformance"]["dtw_longest"] == 0.0
    assert r_main["milestone_progress"]["S_prog"] == 1.0
    assert r_main["milestone_progress"]["predicts_pass"] is True
    assert r_main["economy"]["S_opt"] is not None

    # a3 was the only agent to use branch_a, so without its own trace it no longer matches exactly.
    assert r_branch["loao"] is True
    assert r_branch["conformance"]["loao_excluded_agent"] == "a3"
    assert r_branch["conformance"]["n_ref_agents"] == 3
    assert r_branch["conformance"]["dtw_longest"] > 0.0
    assert r_branch["economy"]["S_opt"] is not None

    # The failing run is not a reference agent, so LOAO does not apply to it.
    assert r_fail["loao"] is False
    assert "economy" not in r_fail
    assert r_fail["milestone_progress"]["S_prog"] < 1.0
    assert r_fail["milestone_progress"]["predicts_pass"] is False
    assert r_fail["milestone_progress"]["bottleneck_note"] == "first_unreached_milestone"
    # Soft milestones (start, menu, confirm, goal): the failing run reaches start and menu.
    assert r_fail["soft_milestone_progress"]["milestones_matched"] == 2


def test_cli_build_and_eval(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    p1 = write_trace_dir(tmp_path, "pass_1", ["start", "menu", "goal"])
    p2 = write_trace_dir(tmp_path, "pass_2", ["start", "menu", "goal"])
    p3 = write_trace_dir(tmp_path, "pass_3", ["start", "menu", "goal"])
    cand = write_trace_dir(tmp_path, "cand_detour", ["start", "menu", "detour_1", "goal"])

    ref_dir = tmp_path / "cli_ref"
    eval_out = tmp_path / "eval_out.json"

    rc_build = cli_main(
        [
            "build",
            "--task",
            "Reach goal via menu",
            "--passing",
            str(p1),
            str(p2),
            str(p3),
            "--agent-ids",
            "a1",
            "a2",
            "a3",
            "--min-consensus",
            "3",
            "--no-llm",
            "-o",
            str(ref_dir),
        ]
    )
    assert rc_build == 0
    assert (ref_dir / "merged_pta.json").is_file()

    rc_eval = cli_main(
        [
            "eval",
            "--ref",
            str(ref_dir),
            "--traces",
            str(p1),
            str(cand),
            "--agent-ids",
            "a1",
            "a_detour",
            "--loao",
            "--no-llm",
            "-o",
            str(eval_out),
        ]
    )
    assert rc_eval == 0
    data = json.loads(eval_out.read_text(encoding="utf-8"))
    assert data["n_traces"] == 2
    assert data["traces"][0]["conformance"]["dtw_longest"] == 0.0
    assert data["traces"][1]["conformance"]["dtw_longest"] > 0.0
    assert data["traces"][1]["economy"]["A1_extra_states_outside_sm"] == 1
