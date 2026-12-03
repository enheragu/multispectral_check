#!/usr/bin/env python3
"""Headless autolabel (the GUI's "Run labelling on dataset…" in CLI mode), e.g. for overnight runs.

Suggests boxes on one channel of every image in scope of the datasets under the given
dataset, collection or workspace folders, with the same batch loop the GUI runs
(autolabel_runner). Suggestions go to labels/suggestions/ of each dataset for review in
the viewer; label files are never written. A dataset open in a viewer (or held by another
tool, or read-only) is skipped and reported; re-run with --only once it is free.

Usage:
    python scripts/autolabel_cli.py /data/workspace --channel visible --model gdino-base
    python scripts/autolabel_cli.py /data/col --channel lwir --model yolo-custom \\
        --weights best.pt --scope outdated --gpu-share 0.5 --labeller alice --dry-run

Exit codes: 0 done, 1 some image failed, 2 usage error, 3 some dataset was skipped (could not be locked),
130 interrupted (Ctrl+C stops after the current image; a second Ctrl+C aborts).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, List, Optional, Sequence

# Make the project source importable when run standalone.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

# First: importing cli turns OpenCV's OpenCL off, which must happen before cv2 is imported.
from backend.utils import cli  # noqa: E402
from backend.services.labels.autolabel_runner import (  # noqa: E402
    AutolabelReport, AutolabelRequest, TargetPlan, plan_autolabel, run_autolabel,
)
from backend.services.labels.detection.detector_factory import (  # noqa: E402
    list_available_models, needs_file_path,
)
from backend.services.labels.label_types import LABEL_CHANNELS, RUN_SCOPES, resolve_labels_config  # noqa: E402
from backend.services.progress_reporter import ProgressReporter  # noqa: E402
from common.provenance import ORIGIN_CLI, set_labeller  # noqa: E402

# Seconds to sleep after each image with --gpu-share, so a process sharing the GPU (e.g. a
# training) gets compute time between inferences, not only memory.
GPU_SHARE_PAUSE_S = 0.5


def _fraction(minimum_inclusive: bool) -> Callable[[str], float]:
    """argparse type for a float in [0, 1] (or (0, 1] when not minimum_inclusive)."""
    def parse(text: str) -> float:
        value = float(text)
        above_minimum = value >= 0 if minimum_inclusive else value > 0
        if not (above_minimum and value <= 1):
            interval = "[0, 1]" if minimum_inclusive else "(0, 1]"
            raise argparse.ArgumentTypeError(f"must be in {interval}, got {value}")
        return value
    parse.__name__ = "fraction"
    return parse


def _build_parser() -> argparse.ArgumentParser:
    # One detector labels image by image (no --workers), and --only picks the datasets (no --limit).
    parser = cli.build_parser(__doc__)
    parser.add_argument("--channel", required=True, choices=LABEL_CHANNELS,
                        help="Channel to detect on")
    parser.add_argument("--model", required=True, choices=[spec.key for spec in list_available_models()],
                        help="Detection model")
    parser.add_argument("--weights", type=Path, metavar="PATH",
                        help="Weights file, for the models that need one (yolo-custom)")
    parser.add_argument("--config", type=Path, metavar="PATH",
                        help="Label schema YAML (default: the labels_config.yaml that applies "
                             "to the first path, else the repository default)")
    parser.add_argument("--scope", choices=RUN_SCOPES, default="missing",
                        help="Images to label: without suggestions (missing, default), with "
                             "suggestions from another model or schema (outdated), or all")
    parser.add_argument("--forget-rejected", action="store_true",
                        help="Do not remember what was reviewed in earlier runs: propose again "
                             "the suggestions rejected and the boxes saved with another class")
    parser.add_argument("--labeller", metavar="NAME",
                        help="Name recorded as the author of the suggestions (default user@host)")
    parser.add_argument("--threshold", type=_fraction(True), metavar="F",
                        help="Confidence threshold (default: the model's own)")
    parser.add_argument("--gpu-share", type=_fraction(False), metavar="F",
                        help=f"Use at most this fraction of the GPU memory and pause "
                             f"{GPU_SHARE_PAUSE_S}s after each image, to share the GPU")
    return parser


def _request(parser: argparse.ArgumentParser, args: argparse.Namespace) -> AutolabelRequest:
    """The request the arguments describe; exits with EXIT_USAGE (parser.error) when they
    cannot work together."""
    if needs_file_path(args.model) and args.weights is None:
        parser.error(f"--model {args.model} needs --weights")
    if args.weights is not None and not args.weights.is_file():
        parser.error(f"--weights {args.weights} is not a file")
    config = args.config if args.config is not None else resolve_labels_config(args.paths[0])
    if config is None:
        parser.error(f"No label schema applies to {args.paths[0]}: pass --config")
    if not config.is_file():
        parser.error(f"--config {config} is not a file")
    return AutolabelRequest(
        paths=tuple(args.paths),
        channel=args.channel,
        model_key=args.model,
        config_path=config,
        weights=args.weights,
        scope=args.scope,
        forget_rejected=args.forget_rejected,
        origin=ORIGIN_CLI,
        confidence_threshold=args.threshold,
        pause_s=GPU_SHARE_PAUSE_S if args.gpu_share is not None else 0.0,
        vram_fraction=args.gpu_share,
    )


def _print_plans(request: AutolabelRequest, plans: List[TargetPlan]) -> None:
    for plan in plans:
        locked_out = f"  [{cli.locked_out_tag(plan.locked_out)}: skipped]" if plan.locked_out else ""
        print(f"{plan.ref.path}: {len(plan.to_process)} of {plan.total} {request.channel} image(s) "
              f"to label ({request.scope}); {plan.with_suggestions} with suggestions "
              f"({plan.outdated} outdated), {plan.labelled} labelled{locked_out}")
    pending = sum(len(plan.to_process) for plan in plans if not plan.locked_out)
    print(f"Dry run: {pending} image(s) would be labelled with {request.model_key}; nothing written")


def _print_report(request: AutolabelRequest, report: AutolabelReport) -> None:
    cancelled = " (interrupted)" if report.cancelled else ""
    print(f"Autolabel {request.channel} with {request.model_key}{cancelled}: {report.processed} "
          f"image(s) in {len(report.runs)} dataset(s), {report.suggested} new suggestion(s), "
          f"{report.skipped} out of scope, {len(report.errors)} error(s)")
    for error in report.errors:
        print(f"  {error.dataset}: {error.base}: {error.message}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    request = _request(parser, args)
    cli.configure(args)
    set_labeller(args.labeller)
    targets = cli.resolve_targets(args)

    if args.dry_run:
        plans = plan_autolabel(request, targets)
        _print_plans(request, plans)
        cli.print_locked_out({plan.ref.path: plan.locked_out for plan in plans if plan.locked_out})
        return cli.EXIT_OK

    cancel = cli.cancel_event()
    reporter = ProgressReporter(use_tqdm=not args.quiet, cancel_check=cancel.is_set)
    report = run_autolabel(request, targets=targets, reporter=reporter)
    _print_report(request, report)
    cli.print_locked_out(report.locked_out)
    return cli.exit_code(report.cancelled, len(report.errors), len(report.locked_out))


if __name__ == "__main__":
    sys.exit(cli.run(main))
