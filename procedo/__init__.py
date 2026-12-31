"""Procedo: reference state machines and process metrics for computer-use agent trajectories."""
from procedo.calibration import largest_connected_component, maximum_clique, run_terminal_calibration
from procedo.dtw import dtw_distance, graph_dtw_distance, rebuild_reference_without_agents
from procedo.equivalence import StateEquivalenceChecker
from procedo.generalizer import PTAGeneralizer, extract_soft_milestones
from procedo.io import load_trace, pta_from_screenshots
from procedo.matcher import StateComparator, subsequence_coverage
from procedo.merger import PTAMerger
from procedo.pipeline import ReferenceBundle, build_reference, evaluate_batch, evaluate_trace, load_reference
from procedo.pta import PTA, State, Transition, load_pta, save_pta

__version__ = "0.1.0"

__all__ = [
    "PTA",
    "State",
    "Transition",
    "ReferenceBundle",
    "PTAMerger",
    "PTAGeneralizer",
    "StateEquivalenceChecker",
    "StateComparator",
    "build_reference",
    "load_reference",
    "evaluate_trace",
    "evaluate_batch",
    "load_trace",
    "pta_from_screenshots",
    "load_pta",
    "save_pta",
    "subsequence_coverage",
    "extract_soft_milestones",
    "dtw_distance",
    "graph_dtw_distance",
    "rebuild_reference_without_agents",
    "run_terminal_calibration",
    "largest_connected_component",
    "maximum_clique",
]
