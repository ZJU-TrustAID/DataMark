"""Model loading shared by the public facades."""

from __future__ import annotations

from pathlib import Path

from .devices import resolve_runtime_device
from .model_paths import repo_parts, resolve_model_path, use_default_hf_endpoint
from .real.lm import TrainableLM


def resolve_checkpoint(model, log_fn=None) -> Path:
    path = Path(model).expanduser()
    if path.is_dir():
        return path.resolve()
    if not isinstance(model, str) or not repo_parts(model):
        raise ValueError(f"Expected a local checkpoint directory or Hugging Face repo ID: {model}")
    use_default_hf_endpoint()
    return Path(resolve_model_path(model, log=log_fn or (lambda message: None)))


def load_model(path, *, device, dtype, seed=None, **options):
    if device == "auto":
        runtime = {"model": {"device": device}}
        resolve_runtime_device(runtime)
        device = runtime["model"]["device"]
    if dtype == "auto":
        dtype = "bfloat16" if str(device).startswith("cuda") else "float32"
    if dtype not in {"float32", "float16", "bfloat16"}:
        raise ValueError("dtype must be auto, float32, float16 or bfloat16")
    return TrainableLM(
        model_name=str(path), device=device, dtype=dtype, seed=seed, local_files_only=True, **options
    )
