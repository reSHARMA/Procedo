"""Terminal calibration: keep the passing traces whose final screens agree with each other.

Pass 1 compares every pair of terminal screenshots under task-derived criteria. If some pairs
disagree, the criteria are revised once using those disagreements and pass 2 re-compares all pairs.
The consensus set is the largest connected component (default) or the maximum clique of the
resulting "equivalent" graph.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from procedo.matcher import StateComparator
from procedo.pta import PTA, State, longest_state_path


def _adjacency(n: int, edges: Sequence[Tuple[int, int]]) -> List[Set[int]]:
    adj: List[Set[int]] = [set() for _ in range(n)]
    for i, j in edges:
        if i != j:
            adj[i].add(j)
            adj[j].add(i)
    return adj


def largest_connected_component(n: int, edges: Sequence[Tuple[int, int]]) -> Set[int]:
    """Return the node indices of the largest connected component of an undirected graph."""
    adj = _adjacency(n, edges)
    best: Set[int] = set()
    visited = [False] * n
    for start in range(n):
        if visited[start]:
            continue
        visited[start] = True
        component, stack = {start}, [start]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    component.add(v)
                    stack.append(v)
        if len(component) > len(best):
            best = component
    return best


def maximum_clique(n: int, edges: Sequence[Tuple[int, int]]) -> Set[int]:
    """Return a maximum clique (Bron-Kerbosch with pivoting; ties broken lexicographically)."""
    adj = _adjacency(n, edges)
    best: List[int] = []

    def expand(r: List[int], p: Set[int], x: Set[int]) -> None:
        nonlocal best
        if len(r) + len(p) < len(best):
            return
        if not p and not x:
            cand = sorted(r)
            if len(cand) > len(best) or (len(cand) == len(best) and cand < best):
                best = cand
            return
        pivot = max(p | x, key=lambda u: len(p & adj[u]))
        for v in sorted(p - adj[pivot]):
            expand(r + [v], p & adj[v], x & adj[v])
            p.remove(v)
            x.add(v)

    expand([], set(range(n)), set())
    return set(best)


def _namespaced(label: str, state: State) -> State:
    """Copy a state with a trace-unique ID so the comparator cache cannot confuse traces."""
    return State(
        state_id=f"{label}::{state.state_id}",
        step=state.step,
        screenshot_paths=list(state.screenshot_paths),
        metadata=dict(state.metadata),
    )


def pairwise_terminal_equivalence(
    labels: Sequence[str],
    terminals: Sequence[State],
    *,
    task_instruction: Optional[str] = None,
    criteria_override: Optional[str] = None,
    use_llm: bool = True,
) -> Tuple[List[Tuple[int, int]], List[Dict[str, Any]]]:
    """Compare all pairs of terminal states; return ``(equivalent_pairs, mismatches)``."""
    comparator = StateComparator(
        task_context=task_instruction,
        criteria_override=criteria_override,
        use_llm=use_llm,
    )
    states = [_namespaced(label, t) for label, t in zip(labels, terminals)]
    equivalent: List[Tuple[int, int]] = []
    mismatches: List[Dict[str, Any]] = []
    for i in range(len(states)):
        for j in range(i + 1, len(states)):
            if comparator.equivalent(states[i], states[j]):
                equivalent.append((i, j))
            else:
                mismatches.append(
                    {
                        "trace_a": labels[i],
                        "trace_b": labels[j],
                        "feedback": comparator.checker.last_reasoning or "non_equivalent",
                    }
                )
    return equivalent, mismatches


def run_terminal_calibration(
    ptas: Sequence[PTA],
    labels: Sequence[str],
    task_instruction: Optional[str],
    *,
    min_consensus: int = 3,
    consensus_mode: str = "component",
    use_llm: bool = True,
    save_report_path: Optional[str | Path] = None,
) -> Tuple[List[int], Dict[str, Any]]:
    """Select the consensus set of passing traces.

    Returns ``(selected_indices, report)``. ``selected_indices`` is empty when fewer than
    ``min_consensus`` traces agree. ``consensus_mode`` is ``"component"`` (largest connected
    component) or ``"clique"`` (all selected terminals pairwise equivalent).
    """
    if consensus_mode not in ("component", "clique"):
        raise ValueError(f"consensus_mode must be 'component' or 'clique', got {consensus_mode!r}")

    report: Dict[str, Any] = {
        "consensus_mode": consensus_mode,
        "min_consensus": min_consensus,
        "initial_criteria": "",
        "refined_criteria": "",
        "criteria_used_for_merge": "",
        "pass1_mismatches": [],
        "pass2_mismatches": [],
        "consensus_traces": [],
        "dropped_traces": [],
        "reason": None,
    }

    indices: List[int] = []
    terminals: List[State] = []
    for idx, pta in enumerate(ptas):
        path = longest_state_path(pta)
        if path:
            indices.append(idx)
            terminals.append(path[-1])
    names = [labels[i] for i in indices]

    if len(indices) < 2:
        report["reason"] = "fewer_than_2_nonempty_traces"
        return [], report

    task = (task_instruction or "").strip()
    initial = ""
    if use_llm and task:
        from procedo.llm import get_task_specific_equivalence_criteria

        initial = get_task_specific_equivalence_criteria(task)
    report["initial_criteria"] = initial

    common = {"task_instruction": task or None, "use_llm": use_llm}
    edges, mismatches = pairwise_terminal_equivalence(names, terminals, criteria_override=initial or None, **common)
    report["pass1_mismatches"] = mismatches

    refined = ""
    if mismatches and use_llm and task:
        from procedo.llm import refine_task_equivalence_criteria

        refined = refine_task_equivalence_criteria(task, initial, mismatches).strip()
    report["refined_criteria"] = refined

    if refined:
        edges, mismatches = pairwise_terminal_equivalence(names, terminals, criteria_override=refined, **common)
    report["pass2_mismatches"] = mismatches
    report["criteria_used_for_merge"] = refined or initial

    if consensus_mode == "clique":
        chosen_local = sorted(maximum_clique(len(names), edges))
    else:
        chosen_local = sorted(largest_connected_component(len(names), edges))

    selected = [indices[i] for i in chosen_local]
    report["consensus_traces"] = [names[i] for i in chosen_local]
    report["dropped_traces"] = [names[i] for i in range(len(names)) if i not in chosen_local]

    if len(selected) < min_consensus:
        report["reason"] = f"consensus_size_{len(selected)}_below_min_{min_consensus}"
        selected = []

    if save_report_path is not None:
        out = Path(save_report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return selected, report
