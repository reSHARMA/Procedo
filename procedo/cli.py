"""Command-line interface: ``procedo build`` and ``procedo eval``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from procedo.pipeline import build_reference, evaluate_batch


def _cmd_build(args: argparse.Namespace) -> int:
    task_text = args.task
    if args.task_file:
        task_text = Path(args.task_file).read_text(encoding="utf-8").strip()

    bundle = build_reference(
        args.passing,
        task_instruction=task_text,
        output_dir=args.output,
        agent_ids=args.agent_ids,
        calibrate=not args.no_calibrate,
        min_consensus=args.min_consensus,
        consensus_mode=args.consensus_mode,
        use_llm=not args.no_llm,
        diff_output_dir=args.debug_diffs,
    )
    summary = {
        "output_dir": str(bundle.output_dir),
        "n_merged_states": len(bundle.merged_pta.states),
        "n_merged_transitions": len(bundle.merged_pta.transitions),
        "n_dom_milestones": len(bundle.dom_pta.states),
        "consensus_traces": bundle.calibration.get("consensus_traces"),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    traces: List[str] = list(args.traces)
    outcomes: Optional[List[Optional[str]]] = None
    if args.outcome:
        outcomes = [args.outcome] * len(traces)

    report = evaluate_batch(
        traces,
        args.ref,
        outcomes=outcomes,
        agent_ids=args.agent_ids,
        loao=args.loao,
        soft_milestone_fraction=None if args.no_soft_milestones else args.soft_fraction,
        use_llm=not args.no_llm,
    )
    text = json.dumps(report, indent=2)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote evaluation report ({report['n_traces']} traces) to {out}")
    else:
        print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="procedo",
        description="Build reference state machines from passing traces and score agent trajectories against them.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    pb = sub.add_parser("build", help="Build a merged reference state machine & dominator tree from passing traces.")
    pb.add_argument("--passing", nargs="+", required=True, help="Paths to passing trace folders (PNGs) or PTA JSONs.")
    pb.add_argument("--task", default=None, help="Task instruction string (enables task-conditioned equivalence).")
    pb.add_argument("--task-file", default=None, help="Read task instruction from a text file.")
    pb.add_argument("-o", "--output", required=True, help="Output directory for reference artifacts.")
    pb.add_argument("--agent-ids", nargs="+", default=None, help="Agent ID for each --passing trace (enables --loao).")
    pb.add_argument("--min-consensus", type=int, default=3, help="Minimum agreeing passing runs (default: 3).")
    pb.add_argument(
        "--consensus-mode",
        choices=("component", "clique"),
        default="component",
        help="Terminal consensus rule: connected component (default) or maximum clique.",
    )
    pb.add_argument("--no-calibrate", action="store_true", help="Skip two-pass terminal calibration.")
    pb.add_argument("--no-llm", action="store_true", help="Visual-only mode (no VLM API calls).")
    pb.add_argument("--debug-diffs", default=None, help="Directory to save the side-by-side images sent to the LLM.")
    pb.set_defaults(func=_cmd_build)

    pe = sub.add_parser("eval", help="Evaluate candidate trajectories against a learned reference.")
    pe.add_argument("--ref", required=True, help="Reference directory created by `procedo build`.")
    pe.add_argument("--traces", nargs="+", required=True, help="Paths to candidate trace folders or PTA JSONs.")
    pe.add_argument("--agent-ids", nargs="+", default=None, help="Agent ID for each --traces entry (used by --loao).")
    pe.add_argument("--outcome", choices=("pass", "fail"), default=None, help="Known outcome of all traces, if any.")
    pe.add_argument("--loao", action="store_true", help="Score each agent against a reference without its own traces.")
    pe.add_argument("--soft-fraction", type=float, default=0.5, help="Majority fraction q for soft milestones (default: 0.5).")
    pe.add_argument("--no-soft-milestones", action="store_true", help="Disable soft-milestone progress computation.")
    pe.add_argument("--no-llm", action="store_true", help="Visual-only mode (no VLM API calls).")
    pe.add_argument("-o", "--output", default=None, help="Write JSON report to this path (default: stdout).")
    pe.set_defaults(func=_cmd_eval)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
