"""Merge several passing trajectories into one reference state machine.

Phase 1 advances all traces in lockstep from the shared initial state, building a prefix tree in
which equivalent next states share a node. Phase 2 repeatedly merges equivalent nodes at the same
BFS depth (and equivalent terminal nodes), so branches that converge again share their states.
"""
from __future__ import annotations

import copy
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Set, Tuple

from procedo.equivalence import StateEquivalenceChecker
from procedo.pta import PTA, State, Transition, longest_state_path


def linearize_pta(pta: PTA) -> List[Tuple[State, Optional[str]]]:
    """Return ``[(state, action_to_next_state), ...]`` along the longest path of a trace."""
    seq_states = longest_state_path(pta)
    if not seq_states:
        return []
    edge_action: Dict[Tuple[str, str], str] = {}
    for tr in pta.transitions:
        edge_action.setdefault((tr.from_state, tr.to_state), tr.action_type)
    out: List[Tuple[State, Optional[str]]] = []
    for idx, st in enumerate(seq_states):
        if idx + 1 < len(seq_states):
            nxt = seq_states[idx + 1]
            act = edge_action.get((st.state_id, nxt.state_id), "step")
        else:
            act = None
        out.append((st, act))
    return out


class _Graph:
    """Mutable directed graph used while merging."""

    def __init__(self) -> None:
        self.states: Dict[str, State] = {}
        self.edges: List[Tuple[str, str, str]] = []
        self._counter: int = 0

    def new_node(self, shots: List[str], step: str, meta: Optional[Dict[str, Any]] = None) -> str:
        nid = f"s{self._counter}"
        self._counter += 1
        self.states[nid] = State(
            state_id=nid,
            step=str(step),
            screenshot_paths=list(shots),
            metadata=dict(meta or {}),
        )
        return nid

    def add_edge(self, src: str, dst: str, action: str = "step") -> None:
        if any(f == src and t == dst for f, t, _ in self.edges):
            return
        self.edges.append((src, dst, action))

    def children(self, nid: str) -> List[str]:
        return [t for f, t, _ in self.edges if f == nid]

    def all_terminals(self) -> Set[str]:
        parents = {f for f, _, _ in self.edges}
        return {n for n in self.states if n not in parents}

    def bfs_depths(self, root: str) -> Dict[str, int]:
        depths: Dict[str, int] = {root: 0}
        q: deque[str] = deque([root])
        while q:
            n = q.popleft()
            for c in self.children(n):
                if c not in depths:
                    depths[c] = depths[n] + 1
                    q.append(c)
        return depths

    def merge_into(self, src: str, dst: str) -> None:
        """Absorb ``src`` into ``dst``: redirect edges, combine screenshots, delete ``src``."""
        dst_s, src_s = self.states[dst], self.states[src]
        for sp in src_s.screenshot_paths:
            if sp not in dst_s.screenshot_paths:
                dst_s.screenshot_paths.append(sp)
        for k, v in (src_s.metadata or {}).items():
            if k == "terminal_traces" and isinstance(v, list):
                existing = dst_s.metadata.setdefault("terminal_traces", [])
                for tid in v:
                    if tid not in existing:
                        existing.append(tid)
            else:
                dst_s.metadata.setdefault(k, v)

        seen: Set[Tuple[str, str]] = set()
        new_edges: List[Tuple[str, str, str]] = []
        for f, t, a in self.edges:
            nf = dst if f == src else f
            nt = dst if t == src else t
            if nf == nt:
                continue
            if (nf, nt) not in seen:
                seen.add((nf, nt))
                new_edges.append((nf, nt, a))
        self.edges = new_edges
        del self.states[src]

    def to_pta(
        self,
        root: str,
        trace_paths: Dict[str, List[str]],
        screenshot_agent: Dict[str, str],
        trace_agent: Dict[str, str],
    ) -> PTA:
        transitions = [
            Transition(
                transition_id=f"t_{f}_to_{t}",
                from_state=f,
                to_state=t,
                action_type=a,
                action_data={},
                step=self.states[t].step if t in self.states else "0",
                metadata={},
            )
            for f, t, a in self.edges
        ]
        for tid in self.all_terminals():
            self.states[tid].metadata.setdefault("terminal_traces", [])
        return PTA(
            initial_state=root,
            states=dict(self.states),
            transitions=transitions,
            metadata={
                "trace_paths": trace_paths,
                "screenshot_agent": screenshot_agent,
                "trace_agent": trace_agent,
            },
        )


class PTAMerger:
    """Merge trace graphs into a reference state machine.

    The merged graph records, in ``metadata``, the node sequence of every trace (``trace_paths``)
    and which agent produced each trace and screenshot. Leave-one-agent-out scoring relies on this.
    """

    def __init__(
        self,
        checker: Optional[StateEquivalenceChecker] = None,
        *,
        task_context: Optional[str] = None,
        criteria_override: Optional[str] = None,
        use_llm: bool = True,
        diff_output_dir: Optional[str] = None,
    ) -> None:
        self.checker = checker or StateEquivalenceChecker(
            task_context=task_context,
            criteria_override=criteria_override,
            use_llm=use_llm,
            diff_output_dir=diff_output_dir,
        )
        self.stats: Dict[str, int] = defaultdict(int)

    def _equiv(self, a: State, b: State) -> bool:
        self.stats["equiv_checks"] += 1
        return self.checker.are_states_equivalent(a, b, position=None)

    def merge_ptas(
        self,
        ptas: List[PTA],
        trace_ids: Optional[List[str]] = None,
        agent_ids: Optional[List[str]] = None,
    ) -> PTA:
        """Merge two or more trace PTAs into a single reference state machine."""
        if not ptas:
            raise ValueError("Cannot merge an empty list of PTAs")

        resolved_tids = trace_ids or [
            str(p.metadata.get("trace_id") or f"trace_{i}") for i, p in enumerate(ptas)
        ]
        resolved_aids = agent_ids or [
            str(p.metadata.get("agent_id") or tid) for p, tid in zip(ptas, resolved_tids)
        ]

        traces: List[List[Tuple[State, Optional[str]]]] = []
        kept_tids: List[str] = []
        kept_aids: List[str] = []
        screenshot_agent: Dict[str, str] = {}
        trace_agent: Dict[str, str] = {}

        for p, tid, aid in zip(ptas, resolved_tids, resolved_aids):
            seq = linearize_pta(p)
            if not seq:
                continue
            traces.append(seq)
            kept_tids.append(tid)
            kept_aids.append(aid)
            trace_agent[tid] = aid
            for st, _ in seq:
                for sp in st.screenshot_paths:
                    screenshot_agent[sp] = aid

        if not traces:
            raise ValueError("No usable traces after linearization")
        if len(traces) == 1:
            single = copy.deepcopy(ptas[0])
            single.metadata.setdefault("screenshot_agent", screenshot_agent)
            single.metadata.setdefault("trace_agent", trace_agent)
            single.metadata.setdefault("trace_paths", {kept_tids[0]: [st.state_id for st, _ in traces[0]]})
            return single

        g, root, cpaths = self._phase1(traces, kept_tids)
        self._phase2(g, root, cpaths)
        return g.to_pta(root, cpaths, screenshot_agent, trace_agent)

    def _phase1(
        self,
        traces: List[List[Tuple[State, Optional[str]]]],
        trace_ids: List[str],
    ) -> Tuple[_Graph, str, Dict[str, List[str]]]:
        g = _Graph()
        n = len(traces)

        shots: List[str] = []
        for t in traces:
            for sp in t[0][0].screenshot_paths:
                if sp not in shots:
                    shots.append(sp)
        root = g.new_node(shots, traces[0][0][0].step)

        cursors: List[str] = [root] * n
        pos: List[int] = [0] * n
        cpaths: Dict[str, List[str]] = {tid: [root] for tid in trace_ids}

        # Upper bound on lockstep rounds; each round advances at least one trace.
        budget = sum(len(t) for t in traces) * 3
        for _ in range(budget):
            groups: Dict[str, List[int]] = defaultdict(list)
            for i in range(n):
                if pos[i] + 1 < len(traces[i]):
                    groups[cursors[i]].append(i)
            if not groups:
                break

            moved = False
            for cid, idxs in list(groups.items()):
                c_st = g.states[cid]
                items: List[Tuple[int, State, Optional[str]]] = [
                    (i, traces[i][pos[i] + 1][0], traces[i][pos[i]][1])
                    for i in idxs
                ]

                # Traces whose next state equals the current node stay in place (self-loop).
                rest: List[Tuple[int, State, Optional[str]]] = []
                for i, s, a in items:
                    if self._equiv(s, c_st):
                        for sp in s.screenshot_paths:
                            if sp not in c_st.screenshot_paths:
                                c_st.screenshot_paths.append(sp)
                        pos[i] += 1
                        cpaths[trace_ids[i]].append(cid)
                        moved = True
                    else:
                        rest.append((i, s, a))

                if not rest:
                    continue

                # Group the remaining next states into equivalence clusters, then attach each
                # cluster to an existing equivalent child or a new child node.
                clusters: List[List[Tuple[int, State, Optional[str]]]] = []
                for item in rest:
                    placed = False
                    for cl in clusters:
                        if self._equiv(item[1], cl[0][1]):
                            cl.append(item)
                            placed = True
                            break
                    if not placed:
                        clusters.append([item])

                kids = list(g.children(cid))
                for cl in clusters:
                    rep = cl[0][1]
                    tgt: Optional[str] = None
                    for kid in kids:
                        ks = g.states.get(kid)
                        if ks and self._equiv(rep, ks):
                            tgt = kid
                            break

                    if tgt is None:
                        merged_shots: List[str] = []
                        for _, s, _ in cl:
                            for sp in s.screenshot_paths:
                                if sp not in merged_shots:
                                    merged_shots.append(sp)
                        tgt = g.new_node(merged_shots, rep.step)
                        g.add_edge(cid, tgt, cl[0][2] or "step")
                        kids.append(tgt)
                    else:
                        ts = g.states[tgt]
                        for _, s, _ in cl:
                            for sp in s.screenshot_paths:
                                if sp not in ts.screenshot_paths:
                                    ts.screenshot_paths.append(sp)
                        g.add_edge(cid, tgt, cl[0][2] or "step")

                    for i, _, _ in cl:
                        cursors[i] = tgt
                        pos[i] += 1
                        cpaths[trace_ids[i]].append(tgt)
                        moved = True

            if not moved:
                break

        for i in range(n):
            ts = g.states.get(cursors[i])
            if ts:
                ts.metadata.setdefault("terminal_traces", [])
                if trace_ids[i] not in ts.metadata["terminal_traces"]:
                    ts.metadata["terminal_traces"].append(trace_ids[i])

        return g, root, cpaths

    def _phase2(self, g: _Graph, root: str, cpaths: Dict[str, List[str]]) -> None:
        def _remap(old: str, new: str) -> None:
            for k in cpaths:
                cpaths[k] = [new if v == old else v for v in cpaths[k]]

        def _uf_find(uf: Dict[str, str], x: str) -> str:
            while uf[x] != x:
                uf[x] = uf[uf[x]]
                x = uf[x]
            return x

        def _merge_cluster(members: List[str]) -> bool:
            if len(members) < 2:
                return False
            did = False
            keep = members[0]
            for m in members[1:]:
                if m in g.states and keep in g.states:
                    g.merge_into(m, keep)
                    _remap(m, keep)
                    self.stats["merges"] += 1
                    did = True
            return did

        # Bounded fixpoint: stop once a full sweep merges nothing.
        for _ in range(50):
            merged_any = False
            depths = g.bfs_depths(root)
            by_depth: Dict[int, List[str]] = defaultdict(list)
            for nid, d in depths.items():
                by_depth[d].append(nid)
            terms = g.all_terminals()

            for d in sorted(by_depth):
                nodes = [n for n in by_depth[d] if n in g.states]
                if len(nodes) < 2:
                    continue
                for bucket in (
                    [n for n in nodes if n in terms],
                    [n for n in nodes if n not in terms],
                ):
                    if len(bucket) < 2:
                        continue
                    uf = {n: n for n in bucket}
                    for i in range(len(bucket)):
                        for j in range(i + 1, len(bucket)):
                            a, b = bucket[i], bucket[j]
                            if _uf_find(uf, a) == _uf_find(uf, b):
                                continue
                            sa, sb = g.states.get(a), g.states.get(b)
                            if sa and sb and self._equiv(sa, sb):
                                uf[_uf_find(uf, a)] = _uf_find(uf, b)
                    cls: Dict[str, List[str]] = defaultdict(list)
                    for n in bucket:
                        if n in g.states:
                            cls[_uf_find(uf, n)].append(n)
                    for members in cls.values():
                        if _merge_cluster(members):
                            merged_any = True

            cur_terms = sorted(g.all_terminals())
            if len(cur_terms) >= 2:
                uf2 = {t: t for t in cur_terms}
                for i in range(len(cur_terms)):
                    for j in range(i + 1, len(cur_terms)):
                        a, b = cur_terms[i], cur_terms[j]
                        if _uf_find(uf2, a) == _uf_find(uf2, b):
                            continue
                        sa, sb = g.states.get(a), g.states.get(b)
                        if sa and sb and self._equiv(sa, sb):
                            uf2[_uf_find(uf2, a)] = _uf_find(uf2, b)
                cls2: Dict[str, List[str]] = defaultdict(list)
                for t in cur_terms:
                    if t in g.states:
                        cls2[_uf_find(uf2, t)].append(t)
                for members in cls2.values():
                    if _merge_cluster(members):
                        merged_any = True

            if not merged_any:
                break
