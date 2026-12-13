# -*- coding: utf-8 -*-
"""真实实现命令行：

    python3 -m datamark.real.cli run --method canary_memory \
        --config configs/real_smollm.json --fraction 0.5 --out work/real/canary

    python3 -m datamark.real.cli all --config configs/real_smollm.json \
        --fraction 0.5 --out-dir work/real
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..experiment import run_experiment
from .methods import REAL_METHODS


def _run_one(args, method: str | None, out: Path | None) -> dict:
    def log_progress(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    progress_file = getattr(args, "progress_file", None)
    options = {}
    if progress_file is not None:
        def report_stage(stage: str) -> None:
            temporary = progress_file.with_suffix(".tmp")
            temporary.write_text(json.dumps({"stage": stage}) + "\n", encoding="utf-8")
            temporary.replace(progress_file)

        options["stage_fn"] = report_stage

    result = run_experiment(args.config, method=method, fraction=args.fraction, seed=args.seed,
                            output_dir=out, save_model=args.save_model, log_fn=log_progress, **options)
    definition = REAL_METHODS[result.method]
    payload = {
        "method": result.method,
        "family": definition.family,
        "reference": definition.reference,
        "fraction": result.fraction,
        "n_train_texts": result.n_train,
        "train": result.train_stats,
        "detection": result.detection,
        "elapsed_sec": result.elapsed_sec,
        "out": str(out) if out else None,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return payload


def add_run_arguments(parser: argparse.ArgumentParser, *, single: bool = True,
                      require_config: bool = False) -> None:
    parser.add_argument("--config", required=require_config,
                        default=None if require_config else "configs/real_smollm.json",
                        help="实验配置 JSON")
    parser.add_argument("--fraction", type=float, help="覆盖配置中的注入比例")
    parser.add_argument("--seed", type=int, help="覆盖配置中的随机种子")
    parser.add_argument("--save-model", action="store_true")
    if single:
        parser.add_argument("--method", choices=sorted(REAL_METHODS),
                            help="水印方法（也可在配置中指定）")
        parser.add_argument("--out", help="保存配置、训练文本和检测报告的目录")
        parser.add_argument("--progress-file", type=Path, help=argparse.SUPPRESS)
        parser.set_defaults(func=cmd_run)
    else:
        parser.add_argument("--out-dir", default="work/real")
        parser.add_argument("--methods", help="逗号分隔；默认全部五个训练时方法")


def cmd_run(args) -> int:
    _run_one(args, args.method, Path(args.out) if args.out else None)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="datamark.real")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_run_arguments(sub.add_parser("run"))
    add_run_arguments(sub.add_parser("all"), single=False)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        return cmd_run(args)
    methods = (args.methods.split(",") if args.methods
               else list(REAL_METHODS))
    out_dir = Path(args.out_dir)
    results = []
    for method in methods:
        results.append(_run_one(args, method, out_dir / method))
    print(json.dumps({"methods": methods,
                      "results": [{"method": r["method"],
                                   "p": r["detection"]["p_value"],
                                   "score": r["detection"]["score"],
                                   "decision": r["detection"]["decision"]}
                                  for r in results]},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
