"""Milestone extraction: dominator-tree milestones and majority-visited soft milestones."""
from __future__ import annotations

import copy
import os
from collections import defaultdict, deque
from typing import Any, Dict, List, Set, Tuple

from procedo.equivalence import compute_visual_metrics, visually_identical
from procedo.pta import PTA, State, Transition

META_KEY = "dominator_generalization"


class PTAGeneralizer:
    """Reduce a merged reference graph to its milestones.

    A state is a milestone if it dominates a terminal state, i.e. every route from the initial
    state to that terminal passes through it. The result is the dominator subtree spanned by the
    terminals. Consecutive milestones that are visually identical are collapsed.
    """

    def __init__(self, dedupe_chains: bool = True) -> None:
        self.dedupe_chains = dedupe_chains

    @staticmethod
    def _adjacency(pta: PTA) -> Tuple[Dict[str, List[Transition]], Dict[str, List[Transition]]]:
        out: Dict[str, List[Transition]] = defaultdict(list)
        inc: Dict[str, List[Transition]] = defaultdict(list)
        for tr in pta.transitions:
            out[tr.from_state].append(tr)
            inc[tr.to_state].append(tr)
        return out, inc

    @staticmethod
    def _topological_order(nodes: Set[str], out: Dict[str, List[Transition]], start: str) -> List[str]:
        indeg = {n: 0 for n in nodes}
        for n in nodes:
            for tr in out.get(n, []):
                if tr.to_state in indeg:
                    indeg[tr.to_state] += 1
        queue: deque[str] = deque([start])
        seen: Set[str] = set()
        order: List[str] = []
        while queue:
            n = queue.popleft()
            if n in seen:
                continue
            seen.add(n)
            order.append(n)
            for tr in out.get(n, []):
                m = tr.to_state
                if m in indeg:
                    indeg[m] -= 1
                    if indeg[m] == 0:
                        queue.append(m)
        # Nodes on cycles never reach in-degree 0; append them so the fixpoint still visits them.
        order.extend(sorted(nodes - seen))
        return order

    def immediate_dominators(self, pta: PTA) -> Dict[str, str]:
        """Return ``{node: immediate_dominator}`` via the iterative data-flow algorithm."""
        nodes = set(pta.states)
        start = pta.initial_state
        if not start or start not in nodes:
            return {}
        out, inc = self._adjacency(pta)
        dom: Dict[str, Set[str]] = {n: set(nodes) for n in nodes}
        dom[start] = {start}
        order = self._topological_order(nodes, out, start)

        changed = True
        while changed:
            changed = False
            for n in order:
                if n == start:
                    continue
                preds = [tr.from_state for tr in inc.get(n, []) if tr.from_state in nodes]
                new = set(nodes)
                for p in preds:
                    new &= dom[p]
                new = (new if preds else set()) | {n}
                if new != dom[n]:
                    dom[n] = new
                    changed = True

        idom: Dict[str, str] = {}
        for n in nodes:
            strict = dom[n] - {n}
            if n == start or not strict:
                continue
            # The immediate dominator is the strict dominator that is dominated by all the others.
            idom[n] = next((d for d in strict if dom[d] == strict), max(strict, key=lambda d: len(dom[d])))
        return idom

    def generalize(self, pta: PTA) -> PTA:
        """Return the milestone tree of ``pta`` as a new graph (the input is not modified)."""
        work = copy.deepcopy(pta)
        root = work.initial_state
        if not root or root not in work.states:
            return work

        out, _ = self._adjacency(work)
        idom = self.immediate_dominators(work)
        terminals = {sid for sid in work.states if not out.get(sid)}

        milestones: Set[str] = set()
        for t in terminals:
            cur = t
            while cur not in milestones:
                milestones.add(cur)
                if cur == root or cur not in idom:
                    break
                cur = idom[cur]

        children: Dict[str, List[str]] = defaultdict(list)
        for n in milestones:
            if n != root and idom.get(n) in milestones:
                children[idom[n]].append(n)
        for lst in children.values():
            lst.sort()

        order: List[str] = []
        queue: deque[str] = deque([root] if root in milestones else [])
        while queue:
            n = queue.popleft()
            if n not in order:
                order.append(n)
                queue.extend(children.get(n, []))
        order.extend(sorted(milestones - set(order)))

        work.states = {sid: work.states[sid] for sid in order}
        work.transitions = [
            Transition(
                transition_id=f"dom_{parent}_to_{child}_{i}",
                from_state=parent,
                to_state=child,
                action_type="dom_edge",
            )
            for i, (parent, child) in enumerate((p, c) for p in order for c in children.get(p, []))
        ]
        work.metadata[META_KEY] = {
            "root": root,
            "terminals": sorted(terminals),
            "idom": idom,
            "milestones": order,
        }
        if self.dedupe_chains:
            self._collapse_identical_chains(work)
        return work

    def _collapse_identical_chains(self, pta: PTA) -> None:
        """Collapse ``u -> v -> w`` into ``u -> w`` when ``v`` is a pass-through node identical to ``u``."""
        merges: List[Dict[str, Any]] = []
        changed = True
        while changed:
            changed = False
            out, inc = self._adjacency(pta)
            for tr in list(pta.transitions):
                u, v = tr.from_state, tr.to_state
                if u not in pta.states or v not in pta.states:
                    continue
                if len(out.get(u, [])) != 1 or len(inc.get(v, [])) != 1 or len(out.get(v, [])) != 1:
                    continue
                vw = out[v][0]
                w = vw.to_state
                if w == u or not self._visually_identical(pta.states[u], pta.states[v]):
                    continue
                pta.transitions = [
                    x for x in pta.transitions if x is not tr and x is not vw and v not in (x.from_state, x.to_state)
                ]
                for shot in pta.states[v].screenshot_paths:
                    if shot not in pta.states[u].screenshot_paths:
                        pta.states[u].screenshot_paths.append(shot)
                del pta.states[v]
                if not any(x.from_state == u and x.to_state == w for x in pta.transitions):
                    pta.transitions.append(
                        Transition(
                            transition_id=f"chain_{u}_to_{w}_{len(pta.transitions)}",
                            from_state=u,
                            to_state=w,
                            action_type=tr.action_type,
                        )
                    )
                merges.append({"removed_node": v, "parent": u, "successor": w})
                changed = True
                break
        pta.metadata[META_KEY]["collapsed"] = merges

    @staticmethod
    def _visually_identical(a: State, b: State) -> bool:
        pa = a.screenshot_paths[0] if a.screenshot_paths else None
        pb = b.screenshot_paths[0] if b.screenshot_paths else None
        if not pa or not pb or not os.path.exists(pa) or not os.path.exists(pb):
            return False
        try:
            return visually_identical(compute_visual_metrics(pa, pb))
        except Exception:
            return False


def extract_soft_milestones(merged_pta: PTA, min_fraction: float = 0.5) -> List[State]:
    """Return states visited by at least ``min_fraction`` of the reference agents, in visit order.

    Uses the per-trace node sequences recorded by :class:`PTAMerger` and orders states by their
    mean first-visit index. The initial state always comes first.
    """
    init = merged_pta.initial_state
    if not init or init not in merged_pta.states:
        return []

    trace_paths: Dict[str, List[str]] = merged_pta.metadata.get("trace_paths") or {}
    trace_agent: Dict[str, str] = merged_pta.metadata.get("trace_agent") or {}
    if not trace_paths:
        return [merged_pta.states[init]]

    node_agents: Dict[str, Set[str]] = defaultdict(set)
    node_pos: Dict[str, List[int]] = defaultdict(list)
    all_agents: Set[str] = set()
    for tid, seq in trace_paths.items():
        aid = trace_agent.get(tid, tid)
        all_agents.add(aid)
        seen: Set[str] = set()
        for idx, sid in enumerate(seq):
            if sid in merged_pta.states and sid not in seen:
                seen.add(sid)
                node_agents[sid].add(aid)
                node_pos[sid].append(idx)

    def _mean_pos(sid: str) -> float:
        return sum(node_pos[sid]) / len(node_pos[sid]) if node_pos[sid] else float("inf")

    selected = [sid for sid in merged_pta.states if len(node_agents[sid]) >= min_fraction * len(all_agents)]
    selected.sort(key=lambda sid: (sid != init, _mean_pos(sid), sid))
    return [merged_pta.states[sid] for sid in selected]
