"""High-level API: build a reference from passing traces and score candidate traces against it."""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from procedo.calibration import run_terminal_calibration
from procedo.dtw import DEFAULT_DTW_THRESHOLD, rebuild_reference_without_agents, reference_agents
from procedo.generalizer import PTAGeneralizer
from procedo.io import load_trace
from procedo.matcher import StateComparator
from procedo.merger import PTAMerger
from procedo.metrics import (
    compute_conformance_dtw,
    compute_milestone_progress,
    compute_passing_metrics,
    compute_soft_milestone_progress,
)
from procedo.pta import PTA, load_pta, longest_state_path, save_pta


@dataclass
class ReferenceBundle:
    """A task reference: merged state machine, milestone tree, and calibration report."""

    merged_pta: PTA
    dom_pta: PTA
    calibration: Dict[str, Any]
    task_instruction: Optional[str] = None
    output_dir: Optional[Path] = None

    @property
    def criteria(self) -> Optional[str]:
        return self.calibration.get("criteria_used_for_merge") or self.merged_pta.metadata.get("criteria_used") or None


def build_reference(
    passing_traces: Sequence[str | Path | PTA],
    *,
    task_instruction: Optional[str] = None,
    output_dir: Optional[str | Path] = None,
    agent_ids: Optional[Sequence[str]] = None,
    calibrate: bool = True,
    min_consensus: int = 3,
    consensus_mode: str = "component",
    use_llm: bool = True,
    diff_output_dir: Optional[str | Path] = None,
) -> ReferenceBundle:
    """Build a reference state machine and milestone tree from passing traces.

    Parameters
    ----------
    passing_traces:
        Screenshot folders, graph JSON files, or ``PTA`` objects, one per successful run.
    task_instruction:
        Task goal, used to derive task-specific state-equivalence criteria.
    output_dir:
        If given, writes ``merged_pta.json``, ``ground_truth.json``, ``terminal_calibration.json``
        and ``reference_meta.json``.
    agent_ids:
        Agent that produced each trace (enables leave-one-agent-out scoring). Defaults to trace IDs.
    calibrate:
        Keep only traces whose final screens agree (see :func:`run_terminal_calibration`).
    min_consensus:
        Minimum number of agreeing traces required when calibrating.
    consensus_mode:
        ``"component"`` (largest connected component) or ``"clique"`` (maximum clique).
    use_llm:
        If False, states are compared with visual thresholds only.
    diff_output_dir:
        If given, saves every side-by-side image sent to the LLM.
    """
    if len(passing_traces) < 2:
        raise ValueError("build_reference requires at least 2 passing traces")

    ptas: List[PTA] = []
    trace_ids: List[str] = []
    agents: List[str] = []
    for idx, src in enumerate(passing_traces):
        aid = agent_ids[idx] if agent_ids and idx < len(agent_ids) else None
        pta = src if isinstance(src, PTA) else load_trace(src, agent_id=aid)
        tid = str(pta.metadata.get("trace_id") or f"trace_{idx}")
        if tid in trace_ids:
            tid = f"{tid}_{idx}"
        ptas.append(pta)
        trace_ids.append(tid)
        agents.append(aid or str(pta.metadata.get("agent_id") or tid))

    out_dir = Path(output_dir) if output_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    calibration: Dict[str, Any] = {"skipped": True}
    selected = list(range(len(ptas)))
    criteria: Optional[str] = None
    if calibrate:
        selected, calibration = run_terminal_calibration(
            ptas,
            agents,
            task_instruction,
            min_consensus=min_consensus,
            consensus_mode=consensus_mode,
            use_llm=use_llm,
            save_report_path=out_dir / "terminal_calibration.json" if out_dir else None,
        )
        if not selected:
            raise RuntimeError(f"Terminal calibration failed: {calibration.get('reason')}")
        criteria = calibration.get("criteria_used_for_merge") or None

    merger = PTAMerger(
        task_context=task_instruction,
        criteria_override=criteria,
        use_llm=use_llm,
        diff_output_dir=str(diff_output_dir) if diff_output_dir else None,
    )
    merged = merger.merge_ptas(
        [ptas[i] for i in selected],
        trace_ids=[trace_ids[i] for i in selected],
        agent_ids=[agents[i] for i in selected],
    )
    merged.metadata["task_instruction"] = task_instruction or ""
    merged.metadata["criteria_used"] = criteria or ""
    dom = PTAGeneralizer().generalize(merged)

    if out_dir:
        save_pta(merged, out_dir / "merged_pta.json")
        save_pta(dom, out_dir / "ground_truth.json")
        meta = {
            "task_instruction": task_instruction or "",
            "criteria_used": criteria or "",
            "consensus_agents": [agents[i] for i in selected],
            "n_merged_states": len(merged.states),
            "n_merged_transitions": len(merged.transitions),
            "n_dom_milestones": len(dom.states),
        }
        (out_dir / "reference_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return ReferenceBundle(merged, dom, calibration, task_instruction, out_dir)


def load_reference(ref_dir: str | Path) -> ReferenceBundle:
    """Load a reference directory written by :func:`build_reference`."""
    rd = Path(ref_dir)
    merged = load_pta(rd / "merged_pta.json")
    dom = load_pta(rd / "ground_truth.json")

    def _json(name: str) -> Dict[str, Any]:
        path = rd / name
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    meta = _json("reference_meta.json")
    task = meta.get("task_instruction") or merged.metadata.get("task_instruction") or None
    return ReferenceBundle(merged, dom, _json("terminal_calibration.json"), task, rd)


def evaluate_trace(
    trace: str | Path | PTA,
    reference: str | Path | ReferenceBundle,
    *,
    outcome: Optional[str] = None,
    agent_id: Optional[str] = None,
    loao: bool = False,
    soft_milestone_fraction: Optional[float] = 0.5,
    use_llm: bool = True,
    dtw_threshold: Optional[Tuple[int, float]] = DEFAULT_DTW_THRESHOLD,
    include_dtw_sensitivity: bool = True,
) -> Dict[str, Any]:
    """Score one trajectory against a reference.

    Parameters
    ----------
    outcome:
        ``"pass"``, ``"fail"``, or None. Economy and parsimony metrics are reported for passing or
        unlabeled traces; milestone progress is always reported.
    loao:
        If the trace's agent contributed to the reference, score against a reference rebuilt
        without that agent's traces (leave-one-agent-out), so agents are not compared against
        their own runs.
    """
    ref = reference if isinstance(reference, ReferenceBundle) else load_reference(reference)
    trace_pta = trace if isinstance(trace, PTA) else load_trace(trace, agent_id=agent_id)
    trace_seq = longest_state_path(trace_pta)
    aid = agent_id or str(trace_pta.metadata.get("agent_id") or trace_pta.metadata.get("trace_id") or "trace")

    comparator = StateComparator(task_context=ref.task_instruction, criteria_override=ref.criteria, use_llm=use_llm)

    merged, dom = ref.merged_pta, ref.dom_pta
    excluded: Optional[str] = None
    if loao and aid in reference_agents(ref.merged_pta):
        rebuilt = rebuild_reference_without_agents(ref.merged_pta, exclude_agents=[aid])["pta"]
        if rebuilt.states:
            merged, dom, excluded = rebuilt, PTAGeneralizer().generalize(rebuilt), aid

    result: Dict[str, Any] = {
        "trace_id": str(trace_pta.metadata.get("trace_id") or aid),
        "agent_id": aid,
        "outcome": outcome,
        "trace_len": len(trace_seq),
        "loao": excluded is not None,
        "milestone_progress": compute_milestone_progress(trace_seq, longest_state_path(dom), comparator),
        "conformance": compute_conformance_dtw(
            trace_pta,
            ref.merged_pta,
            exclude_agent=excluded,
            dtw_threshold=dtw_threshold,
            include_sensitivity=include_dtw_sensitivity,
        ),
    }
    if outcome in (None, "pass"):
        result.update(compute_passing_metrics(trace_seq, merged, dom, comparator))
    if soft_milestone_fraction is not None:
        result["soft_milestone_progress"] = compute_soft_milestone_progress(
            trace_seq, merged, comparator, min_fraction=soft_milestone_fraction
        )
    result["comparator_stats"] = dict(comparator.stats)
    return result


def evaluate_batch(
    traces: Sequence[str | Path | PTA],
    reference: str | Path | ReferenceBundle,
    *,
    outcomes: Optional[Sequence[Optional[str]]] = None,
    agent_ids: Optional[Sequence[str]] = None,
    loao: bool = False,
    soft_milestone_fraction: Optional[float] = 0.5,
    use_llm: bool = True,
    dtw_threshold: Optional[Tuple[int, float]] = DEFAULT_DTW_THRESHOLD,
) -> Dict[str, Any]:
    """Score several trajectories and summarize the mean DTW, ``S_opt`` and ``S_prog``."""
    ref = reference if isinstance(reference, ReferenceBundle) else load_reference(reference)
    rows = [
        evaluate_trace(
            tr,
            ref,
            outcome=outcomes[i] if outcomes and i < len(outcomes) else None,
            agent_id=agent_ids[i] if agent_ids and i < len(agent_ids) else None,
            loao=loao,
            soft_milestone_fraction=soft_milestone_fraction,
            use_llm=use_llm,
            dtw_threshold=dtw_threshold,
        )
        for i, tr in enumerate(traces)
    ]

    def _mean(values: List[Optional[float]]) -> Optional[float]:
        vals = [v for v in values if v is not None]
        return round(statistics.mean(vals), 4) if vals else None

    return {
        "n_traces": len(rows),
        "loao": loao,
        "summary": {
            "mean_dtw_longest": _mean([r["conformance"]["dtw_longest"] for r in rows]),
            "mean_S_opt": _mean([r["economy"]["S_opt"] for r in rows if "economy" in r]),
            "mean_S_prog": _mean([r["milestone_progress"]["S_prog"] for r in rows]),
        },
        "traces": rows,
    }
