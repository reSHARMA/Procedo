"""Route conformance: perceptual DTW between a trace and reference routes.

Also rebuilds a reference without some agents' traces, for leave-one-agent-out (LOAO) scoring.
"""
from __future__ import annotations

import heapq
from collections import defaultdict, deque
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import imagehash
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from procedo.pta import PTA, State, Transition, longest_state_path

# Screens within this (pHash distance, SSIM) bound count as identical (distance 0) in DTW.
DEFAULT_DTW_THRESHOLD: Tuple[int, float] = (8, 0.92)

_FEATURES: Dict[str, Optional[Tuple[Any, np.ndarray]]] = {}
_PAIRS: Dict[Tuple[str, str], Optional[Tuple[int, float]]] = {}


def _features(path: str) -> Optional[Tuple[Any, np.ndarray]]:
    if path not in _FEATURES:
        try:
            img = Image.open(path).convert("RGB")
            img.thumbnail((256, 256))
            _FEATURES[path] = (imagehash.phash(img), np.array(img.convert("L"), dtype=np.float32))
        except Exception:
            _FEATURES[path] = None
    return _FEATURES[path]


def perceptual_pair_metrics(path_a: str, path_b: str) -> Optional[Tuple[int, float]]:
    """Return ``(phash_distance, ssim)`` for two screenshots, or None if either cannot be read."""
    if not path_a or not path_b:
        return None
    if path_a == path_b:
        return (0, 1.0)
    key = (path_a, path_b) if path_a <= path_b else (path_b, path_a)
    if key not in _PAIRS:
        fa, fb = _features(path_a), _features(path_b)
        if fa is None or fb is None:
            _PAIRS[key] = None
        else:
            ga, gb = fa[1], fb[1]
            if ga.shape != gb.shape:
                h, w = min(ga.shape[0], gb.shape[0]), min(ga.shape[1], gb.shape[1])
                ga, gb = ga[:h, :w], gb[:h, :w]
            try:
                ssim = float(structural_similarity(ga, gb, data_range=255))
            except Exception:  # e.g. images smaller than the SSIM window
                ssim = 0.0
            _PAIRS[key] = (int(fa[0] - fb[0]), ssim)
    return _PAIRS[key]


def perceptual_distance(
    path_a: str,
    path_b: str,
    threshold: Optional[Tuple[int, float]] = DEFAULT_DTW_THRESHOLD,
) -> float:
    """Return 0 for near-identical screens (see ``threshold``), otherwise ``1 - SSIM``."""
    metrics = perceptual_pair_metrics(path_a, path_b)
    if metrics is None:
        return 1.0
    phash_distance, ssim = metrics
    if threshold is not None and phash_distance <= threshold[0] and ssim >= threshold[1]:
        return 0.0
    return 1.0 - max(0.0, min(1.0, ssim))


def dtw_distance(
    seq_a: Sequence[str],
    seq_b: Sequence[str],
    *,
    threshold: Optional[Tuple[int, float]] = DEFAULT_DTW_THRESHOLD,
    normalize: str = "max",
) -> Optional[float]:
    """DTW distance between two screenshot sequences.

    ``normalize`` divides the total cost by ``max(len)`` (``"max"``), ``len(seq_b)`` (``"ref"``),
    or ``len(seq_a)`` (``"trace"``).
    """
    n, m = len(seq_a), len(seq_b)
    if n == 0 or m == 0:
        return None
    inf = float("inf")
    dp = [[inf] * (m + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = perceptual_distance(seq_a[i - 1], seq_b[j - 1], threshold)
            dp[i][j] = cost + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    denom = {"max": max(n, m), "ref": m, "trace": n}[normalize]
    return dp[n][m] / float(denom)


def graph_dtw_distance(
    seq_a: Sequence[str],
    node_images: Dict[str, str],
    adj: Dict[str, List[str]],
    initial: Optional[str],
    terminals: Set[str],
    *,
    threshold: Optional[Tuple[int, float]] = DEFAULT_DTW_THRESHOLD,
) -> Optional[float]:
    """DTW of ``seq_a`` against the best-matching initial-to-terminal walk in the graph.

    Normalized by ``len(seq_a)``.
    """
    n = len(seq_a)
    if n == 0 or not initial or initial not in node_images or not terminals:
        return None
    nodes = list(node_images)
    radj: Dict[str, List[str]] = defaultdict(list)
    for u, vs in adj.items():
        for v in vs:
            radj[v].append(u)

    inf = float("inf")
    prev: Dict[str, float] = {}
    for i in range(n):
        d = {v: perceptual_distance(seq_a[i], node_images[v], threshold) for v in nodes}
        cur = {v: inf for v in nodes}
        if i == 0:
            cur[initial] = d[initial]
        else:
            # Either stay on the same node or advance along one edge.
            for v in nodes:
                best = min([prev[v]] + [prev[u] for u in radj.get(v, ()) if u in prev])
                if best < inf:
                    cur[v] = d[v] + best
        # Allow several graph nodes to align with the same trace step (Dijkstra relaxation).
        heap = [(c, v) for v, c in cur.items() if c < inf]
        heapq.heapify(heap)
        while heap:
            c, u = heapq.heappop(heap)
            if c > cur[u]:
                continue
            for v in adj.get(u, ()):
                if v in cur and c + d[v] < cur[v]:
                    cur[v] = c + d[v]
                    heapq.heappush(heap, (cur[v], v))
        prev = cur

    best_cost = min((prev[t] for t in terminals if t in prev), default=inf)
    return None if best_cost == inf else best_cost / float(n)


def _longest_node_path(nodes: Iterable[str], adj: Dict[str, List[str]], initial: Optional[str]) -> List[str]:
    node_set = set(nodes)
    cache: Dict[str, List[str]] = {}

    def longest_from(s: str, on_path: Set[str]) -> List[str]:
        if s in cache:
            return cache[s]
        if s in on_path:
            return [s]
        on_path.add(s)
        best = [s]
        for nb in adj.get(s, ()):
            if nb in node_set:
                cand = [s] + longest_from(nb, on_path)
                if len(cand) > len(best):
                    best = cand
        on_path.discard(s)
        cache[s] = best
        return best

    roots = [initial] if initial in node_set else sorted(node_set)
    return max((longest_from(r, set()) for r in roots), key=len, default=[])


def _shortest_node_path(adj: Dict[str, List[str]], initial: Optional[str], terminals: Set[str]) -> List[str]:
    if not initial:
        return []
    prev: Dict[str, Optional[str]] = {initial: None}
    queue: deque[str] = deque([initial])
    while queue:
        node = queue.popleft()
        if node in terminals:
            path: List[str] = []
            cur: Optional[str] = node
            while cur is not None:
                path.append(cur)
                cur = prev[cur]
            return path[::-1]
        for v in adj.get(node, ()):
            if v not in prev:
                prev[v] = node
                queue.append(v)
    return []


def reference_agents(merged_pta: PTA) -> Set[str]:
    """Return the agents whose traces were merged into ``merged_pta``."""
    meta = merged_pta.metadata or {}
    trace_agent: Dict[str, str] = meta.get("trace_agent") or {}
    return {trace_agent.get(tid, tid) for tid in meta.get("trace_paths") or {}}


def rebuild_reference_without_agents(
    merged_pta: PTA,
    exclude_agents: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Rebuild the reference from the remaining agents' traces.

    Nodes keep a screenshot from a remaining agent, nodes and edges supported only by excluded
    agents are dropped, and terminals are the last nodes of the remaining traces. Merge decisions
    are reused, not recomputed. Requires the provenance metadata written by :class:`PTAMerger`.
    """
    excluded: Set[str] = set(exclude_agents or ())
    meta = merged_pta.metadata or {}
    screenshot_agent: Dict[str, str] = meta.get("screenshot_agent") or {}
    trace_paths: Dict[str, List[str]] = meta.get("trace_paths") or {}
    trace_agent: Dict[str, str] = meta.get("trace_agent") or {}
    if excluded and not trace_paths:
        raise ValueError("Reference graph has no trace provenance metadata; rebuild it with PTAMerger")

    init = merged_pta.initial_state
    node_img: Dict[str, str] = {}
    for sid, st in merged_pta.states.items():
        for shot in st.screenshot_paths:
            if screenshot_agent.get(shot) not in excluded:
                node_img[sid] = shot
                break

    adj: Dict[str, List[str]] = defaultdict(list)
    terminals: Set[str] = set()
    kept_paths: Dict[str, List[str]] = {}
    if trace_paths:
        for tid, seq in trace_paths.items():
            if trace_agent.get(tid, tid) in excluded:
                continue
            valid = [sid for sid in seq if sid in node_img]
            for u, v in zip(valid, valid[1:]):
                if u != v and v not in adj[u]:
                    adj[u].append(v)
            if valid:
                terminals.add(valid[-1])
                kept_paths[tid] = valid
    else:
        for tr in merged_pta.transitions:
            if tr.from_state in node_img and tr.to_state in node_img and tr.to_state not in adj[tr.from_state]:
                adj[tr.from_state].append(tr.to_state)
        terminals = {sid for sid in node_img if not adj.get(sid)}

    used = set(adj) | {v for vs in adj.values() for v in vs} | terminals
    if init in node_img:
        used.add(init)
    node_img = {sid: shot for sid, shot in node_img.items() if sid in used}

    longest = _longest_node_path(node_img, adj, init)
    shortest = _shortest_node_path(adj, init, terminals)

    states = {
        sid: State(
            state_id=sid,
            step=merged_pta.states[sid].step,
            screenshot_paths=[shot],
            metadata=dict(merged_pta.states[sid].metadata),
        )
        for sid, shot in node_img.items()
    }
    transitions = [
        Transition(transition_id=f"rebuilt_{i}", from_state=u, to_state=v)
        for i, (u, v) in enumerate((u, v) for u, vs in adj.items() for v in vs if u in states and v in states)
    ]
    kept_agents = {trace_agent.get(tid, tid) for tid in kept_paths}
    pta = PTA(
        initial_state=init if init in states else None,
        states=states,
        transitions=transitions,
        metadata={
            "excluded_agents": sorted(excluded),
            "trace_paths": kept_paths,
            "trace_agent": {tid: trace_agent.get(tid, tid) for tid in kept_paths},
            "screenshot_agent": {s: a for s, a in screenshot_agent.items() if a not in excluded},
        },
    )

    return {
        "pta": pta,
        "node_images": node_img,
        "adj": dict(adj),
        "initial_state": init,
        "terminals": terminals,
        "n_ref_agents": len(kept_agents),
        "longest_path_images": [node_img[sid] for sid in longest],
        "shortest_path_images": [node_img[sid] for sid in shortest],
    }


def trace_screenshot_sequence(trace_pta: PTA) -> List[str]:
    """Return one screenshot per state along the trace's longest path."""
    return [st.screenshot_paths[0] for st in longest_state_path(trace_pta) if st.screenshot_paths]
