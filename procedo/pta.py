"""Graph data structures shared by traces, merged references, and milestone trees.

A single trajectory is a linear graph (a prefix tree acceptor, PTA). Merging several trajectories
produces a reference state machine with the same structure.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set


@dataclass
class State:
    """A UI state, represented by one or more screenshots judged equivalent."""

    state_id: str
    step: str = "0"
    screenshot_paths: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Transition:
    """A directed edge between two states."""

    transition_id: str
    from_state: str
    to_state: str
    action_type: str = "step"
    action_data: Dict[str, Any] = field(default_factory=dict)
    step: str = "0"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PTA:
    """A directed state graph with a single initial state."""

    initial_state: Optional[str]
    states: Dict[str, State]
    transitions: List[Transition]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "initial_state": self.initial_state,
            "states": {sid: asdict(st) for sid, st in self.states.items()},
            "transitions": [asdict(t) for t in self.transitions],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PTA":
        states: Dict[str, State] = {}
        for sid, sd in (data.get("states") or {}).items():
            shots = sd.get("screenshot_paths")
            if shots is None:
                shots = [sd["screenshot_path"]] if sd.get("screenshot_path") else []
            states[sid] = State(
                state_id=str(sd.get("state_id", sid)),
                step=str(sd.get("step", "0")),
                screenshot_paths=list(shots),
                metadata=dict(sd.get("metadata") or {}),
            )
        transitions = [
            Transition(
                transition_id=str(td.get("transition_id") or f"t_{idx}"),
                from_state=str(td["from_state"]),
                to_state=str(td["to_state"]),
                action_type=str(td.get("action_type") or "step"),
                action_data=dict(td.get("action_data") or {}),
                step=str(td.get("step", "0")),
                metadata=dict(td.get("metadata") or {}),
            )
            for idx, td in enumerate(data.get("transitions") or [])
        ]
        return cls(
            initial_state=data.get("initial_state"),
            states=states,
            transitions=transitions,
            metadata=dict(data.get("metadata") or {}),
        )


def save_pta(pta: PTA, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(pta.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_pta(path: str | Path) -> PTA:
    return PTA.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def enumerate_all_paths(pta: PTA) -> List[List[State]]:
    """Enumerate all simple paths from the initial state to a terminal state.

    A path also ends where every outgoing edge would revisit a node already on the path.
    """
    if not pta.initial_state or pta.initial_state not in pta.states:
        return []

    outgoing: Dict[str, List[Transition]] = {}
    for t in pta.transitions:
        outgoing.setdefault(t.from_state, []).append(t)
    for edges in outgoing.values():
        edges.sort(key=lambda tr: tr.transition_id)

    paths: List[List[State]] = []

    def dfs(state_id: str, path: List[State], visited: Set[str]) -> None:
        if state_id in visited or state_id not in pta.states:
            return
        path = path + [pta.states[state_id]]
        visited = visited | {state_id}
        nexts = [tr.to_state for tr in outgoing.get(state_id, []) if tr.to_state not in visited]
        if not nexts:
            paths.append(path)
            return
        for nxt in nexts:
            dfs(nxt, path, visited)

    dfs(pta.initial_state, [], set())
    return paths


def longest_state_path(pta: PTA) -> List[State]:
    paths = enumerate_all_paths(pta)
    return max(paths, key=len) if paths else []


def shortest_state_path(pta: PTA) -> List[State]:
    paths = enumerate_all_paths(pta)
    return min(paths, key=len) if paths else []
