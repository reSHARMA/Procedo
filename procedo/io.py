"""Load trajectories from screenshot folders or saved graph JSON files."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from procedo.pta import PTA, State, Transition, load_pta

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def _natural_key(path: Path) -> List[Any]:
    """Sort key so that ``step_2.png`` comes before ``step_10.png``."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def pta_from_screenshots(
    screenshots: Sequence[str | Path],
    *,
    trace_id: str = "trace",
    agent_id: Optional[str] = None,
    actions: Optional[Sequence[Dict[str, Any]]] = None,
) -> PTA:
    """Build a linear graph from an ordered list of screenshot paths.

    ``actions[i]`` (optional) labels the transition from screenshot ``i`` to ``i + 1``.
    """
    if not screenshots:
        raise ValueError(f"Trace {trace_id!r} has no screenshots")

    aid = agent_id or trace_id
    states: Dict[str, State] = {}
    transitions: List[Transition] = []
    for idx, shot in enumerate(screenshots):
        sid = f"state_{idx}"
        states[sid] = State(
            state_id=sid,
            step=str(idx),
            screenshot_paths=[str(Path(shot).resolve())],
            metadata={"step_index": idx, "agent_id": aid, "trace_id": trace_id},
        )
        if idx > 0:
            act = actions[idx - 1] if actions and idx - 1 < len(actions) else {}
            transitions.append(
                Transition(
                    transition_id=f"t_{idx - 1}_{idx}",
                    from_state=f"state_{idx - 1}",
                    to_state=sid,
                    action_type=str(act.get("action_type") or act.get("action") or "step"),
                    action_data=dict(act.get("action_data") or {}),
                    step=str(idx),
                )
            )

    return PTA(
        initial_state="state_0",
        states=states,
        transitions=transitions,
        metadata={"trace_id": trace_id, "agent_id": aid, "n_steps": len(screenshots)},
    )


def _load_actions(trace_dir: Path) -> List[Dict[str, Any]]:
    """Read an optional ``actions.json`` list (dicts or plain strings) from a trace folder."""
    path = trace_dir / "actions.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list")
    return [x if isinstance(x, dict) else {"action_type": str(x)} for x in data]


def _with_ids(pta: PTA, trace_id: Optional[str], default_id: str, agent_id: Optional[str]) -> PTA:
    tid = trace_id or str(pta.metadata.get("trace_id") or default_id)
    pta.metadata["trace_id"] = tid
    pta.metadata["agent_id"] = agent_id or str(pta.metadata.get("agent_id") or tid)
    return pta


def load_trace(
    source: str | Path,
    *,
    trace_id: Optional[str] = None,
    agent_id: Optional[str] = None,
) -> PTA:
    """Load one trajectory.

    ``source`` may be a graph JSON file, or a directory containing either ordered screenshots
    (with an optional ``actions.json``) or a ``pta.json`` file.
    """
    p = Path(source)
    if not p.exists():
        raise FileNotFoundError(f"Trace path not found: {source}")

    if p.is_file():
        return _with_ids(load_pta(p), trace_id, p.stem, agent_id)

    shots = sorted(
        (f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS),
        key=_natural_key,
    )
    if shots:
        tid = trace_id or p.name
        return pta_from_screenshots(shots, trace_id=tid, agent_id=agent_id or tid, actions=_load_actions(p))

    if (p / "pta.json").is_file():
        return _with_ids(load_pta(p / "pta.json"), trace_id, p.name, agent_id)

    raise ValueError(f"Directory {p} contains neither screenshots nor pta.json")
