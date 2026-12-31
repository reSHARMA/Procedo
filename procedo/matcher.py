"""Cached state comparison and ordered subsequence matching."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from procedo.equivalence import StateEquivalenceChecker
from procedo.pta import State


class StateComparator:
    """Wrap :class:`StateEquivalenceChecker` with a cache keyed on state IDs and screenshots."""

    def __init__(
        self,
        checker: Optional[StateEquivalenceChecker] = None,
        *,
        task_context: Optional[str] = None,
        criteria_override: Optional[str] = None,
        use_llm: bool = True,
    ) -> None:
        self.checker = checker or StateEquivalenceChecker(
            task_context=task_context,
            criteria_override=criteria_override,
            use_llm=use_llm,
        )
        self._cache: Dict[Tuple[Optional[str], ...], bool] = {}
        self.stats = {"cache_hits": 0, "comparisons": 0}

    def equivalent(self, a: State, b: State, position: Optional[int] = None) -> bool:
        # Screenshots are part of the key because different traces reuse the same state IDs,
        # and position 0 is keyed separately so initial-state alignment cannot leak into other lookups.
        key = (
            a.state_id,
            a.screenshot_paths[0] if a.screenshot_paths else None,
            b.state_id,
            b.screenshot_paths[0] if b.screenshot_paths else None,
            "pos0" if position == 0 else None,
        )
        if key in self._cache:
            self.stats["cache_hits"] += 1
            return self._cache[key]
        self.stats["comparisons"] += 1
        result = self.checker.are_states_equivalent(a, b, position=position)
        self._cache[key] = result
        return result


def subsequence_coverage(
    reference_seq: List[State],
    trace_seq: List[State],
    comparator: StateComparator,
) -> Tuple[int, int, List[int]]:
    """Greedily match ``reference_seq`` in order within ``trace_seq``.

    Returns ``(matched_count, len(reference_seq), matched_reference_indexes)``. Matching stops at the
    first reference state that cannot be found in the remainder of the trace.
    """
    matched_indexes: List[int] = []
    j = 0
    for i, ref_state in enumerate(reference_seq):
        found = False
        while j < len(trace_seq):
            position = 0 if (i == 0 and j == 0) else None
            hit = comparator.equivalent(ref_state, trace_seq[j], position=position)
            j += 1
            if hit:
                matched_indexes.append(i)
                found = True
                break
        if not found:
            break
    return len(matched_indexes), len(reference_seq), matched_indexes
