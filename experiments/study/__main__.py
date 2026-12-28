"""Command line: ``python -m experiments.study run|estimate|replay|report``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from experiments.study.analysis import write_analysis
from experiments.study.config import load_config
from experiments.study.estimate import estimate_study
from experiments.study.replay import replay_study
from experiments.study.report import build_report
from experiments.study.runner import DEFAULT_ROOT, finalize_study, run_study


def main(argv: list[str] | None = None) -> int:
    """Run one of the study commands."""
    parser = argparse.ArgumentParser(prog="experiments.study", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "estimate"):
        command = sub.add_parser(name)
        command.add_argument("--config", required=True)
        command.add_argument("--backend", choices=["fake", "openai"], help="override the configured backend")
        command.add_argument("--root", default=str(DEFAULT_ROOT))
        if name == "run":
            command.add_argument("--new-trial", action="store_true", help="start new runs instead of resuming")
    finalize = sub.add_parser("finalize", help="freeze every winner, then score the frozen winners on test")
    finalize.add_argument("--config", required=True)
    finalize.add_argument("--root", default=str(DEFAULT_ROOT))
    replay = sub.add_parser("replay")
    replay.add_argument("--config", required=True)
    replay.add_argument("--policy", required=True, choices=["full", "reuse", "bounded", "adaptive"])
    replay.add_argument("--params", default="{}", help="JSON policy parameters")
    replay.add_argument("--root", default=str(DEFAULT_ROOT))
    analyze = sub.add_parser("analyze", help="paired quality, saving and TOP-K analysis from stored files")
    analyze.add_argument("--study-id", required=True)
    analyze.add_argument("--baseline", default="full")
    analyze.add_argument("--delta", type=float, default=3.0, help="quality tolerance in score points")
    analyze.add_argument("--resamples", type=int, default=10_000)
    analyze.add_argument("--seed", type=int, default=0)
    analyze.add_argument("--root", default=str(DEFAULT_ROOT))
    report = sub.add_parser("report")
    report.add_argument("--study-id", required=True)
    report.add_argument("--root", default=str(DEFAULT_ROOT))
    args = parser.parse_args(argv)

    if args.command == "analyze":
        options = {"baseline": args.baseline, "delta": args.delta, "resamples": args.resamples, "seed": args.seed}
        for name, path in write_analysis(Path(args.root) / args.study_id, **options).items():
            print(f"{name}: {path}")
        return 0
    if args.command == "report":
        for name, path in build_report(Path(args.root) / args.study_id).items():
            print(f"{name}: {path}")
        return 0
    config = load_config(args.config)
    if getattr(args, "backend", None):
        config = config.model_copy(update={"backend": args.backend})
    if args.command == "estimate":
        print(json.dumps(estimate_study(config), indent=2))
    elif args.command == "run":
        for path, action in run_study(config, Path(args.root), new_trial=args.new_trial):
            print(f"{action}: {path}")
    elif args.command == "finalize":
        print(json.dumps(finalize_study(config, Path(args.root)), indent=2))
    else:
        for result in replay_study(config, Path(args.root), args.policy, json.loads(args.params)):
            keys = ("run_id", "complete_generations", "incomplete_generations", "top_k_mismatches", "replay_cost_usd")
            print({k: result[k] for k in keys})
    return 0


if __name__ == "__main__":
    sys.exit(main())
