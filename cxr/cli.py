"""Command line interface:  cxr <command> --config configs/default.yaml [--set a.b=c ...]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from cxr.config import load_config
from cxr.utils import get_logger

log = get_logger()


def _add_common(p: argparse.ArgumentParser):
    p.add_argument("--config", default=None, help="YAML config (defaults are used if omitted)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VAL", help="override config values")


def _resolve_run(cfg, run: str) -> Path:
    p = Path(run)
    return p if p.exists() else cfg.runs_dir / run


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cxr", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name, help_ in [("prepare", "build patient-level splits, boxes and data report"),
                        ("cache", "build the uint8 memmap image cache"),
                        ("train", "train one model (resumes automatically)"),
                        ("grid", "run the loss ablation + backbone comparison"),
                        ("report", "aggregate all runs into results.md")]:
        p = sub.add_parser(name, help=help_)
        _add_common(p)
        if name == "prepare":
            p.add_argument("--rebuild-index", action="store_true")
        if name == "train":
            p.add_argument("--name", default=None)
            p.add_argument("--no-resume", action="store_true")
        if name == "grid":
            p.add_argument("--stage", default="all", choices=["all", "losses", "backbones", "scratch"])
        if name == "report":
            p.add_argument("--reference", default=None, help="run name used as the paired-comparison reference")

    for name, help_ in [("evaluate", "evaluate a run on val/test"), ("gradcam", "Grad-CAM localization scoring"),
                        ("external", "external validation (CheXpert / MIMIC-CXR)"),
                        ("predict", "predict one image + Grad-CAM overlay")]:
        p = sub.add_parser(name, help=help_)
        _add_common(p)
        p.add_argument("--run", required=True, help="run directory or run name")
        if name == "evaluate":
            p.add_argument("--split", default="test", choices=["val", "test"])
            p.add_argument("--allow-repeat", action="store_true")
        if name == "external":
            p.add_argument("--dataset", default="chexpert", choices=["chexpert", "mimic"])
        if name == "predict":
            p.add_argument("--image", required=True)
            p.add_argument("--out", default="predictions")

    args = ap.parse_args(argv)
    cfg = load_config(args.config, args.set)

    if args.cmd == "prepare":
        from cxr.data.prepare import prepare
        prepare(cfg, args.rebuild_index)
    elif args.cmd == "cache":
        from cxr.data.prepare import build_cache
        build_cache(cfg)
    elif args.cmd == "train":
        from cxr.train import train
        train(cfg, resume=not args.no_resume, name=args.name)
    elif args.cmd == "grid":
        from cxr.experiments import run_grid
        run_grid(cfg, args.stage)
    elif args.cmd == "report":
        from cxr.report import build_report
        build_report(cfg, args.reference)
    elif args.cmd == "evaluate":
        from cxr.evaluate import evaluate_run
        evaluate_run(cfg, _resolve_run(cfg, args.run), args.split, args.allow_repeat)
    elif args.cmd == "gradcam":
        from cxr.explain.localization import run_localization
        run_localization(cfg, _resolve_run(cfg, args.run))
    elif args.cmd == "external":
        from cxr.external import evaluate_external
        evaluate_external(cfg, _resolve_run(cfg, args.run), args.dataset)
    elif args.cmd == "predict":
        from cxr.infer import predict_image
        print(json.dumps(predict_image(cfg, _resolve_run(cfg, args.run), args.image, args.out), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
