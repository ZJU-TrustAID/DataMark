"""Configuration-file entry point for the real experiment workbench."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from .real.experiment import RealExperiment, RealResult, load_real_config


def run_experiment(config: Mapping | str | Path, *, method: str | None = None, fraction: float | None = None,
                   seed: int | None = None, output_dir: str | Path | None = None,
                   save_model: bool = False, log_fn=None, stage_fn=None) -> RealResult:
    """Run the workbench experiment, optionally calling stage_fn before each stage."""
    settings = load_real_config(config)
    selected = method if method is not None else settings.get("method")
    if not selected:
        raise ValueError("请通过 method 参数或实验配置指定水印方法")
    return RealExperiment(settings, selected, fraction=fraction, seed=seed).run(
        out_dir=output_dir, save_model=save_model, log_fn=log_fn, stage_fn=stage_fn
    )
