"""Detect a DataMark watermark in an existing model."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from ._artifacts import (CHECKPOINT_METADATA, DetectionReport, WatermarkManifest,
                         json_safe, read_object)
from ._model import load_model, resolve_checkpoint
from .real.methods import REAL_METHODS
from .real.stages import detect_watermark, require_compatible_tokenizer


class WatermarkDetector:
    """Load a suspect model and apply the audit protocol recorded in the manifest."""

    def __init__(self, *, model: str | Path, device: str = "cpu", dtype: str = "auto",
                 base_model: str | Path | None = None):
        self.model, self.device, self.dtype = model, device, dtype
        self.base_model = base_model

    def detect(self, *, manifest: WatermarkManifest | str | Path, alpha: float | None = None,
               log_fn=None) -> DetectionReport:
        if isinstance(manifest, (str, Path)):
            manifest = WatermarkManifest.load(manifest)
        if not isinstance(manifest, WatermarkManifest) or manifest.method not in REAL_METHODS:
            raise ValueError("Expected a DataMark watermark manifest with a supported method")
        method = REAL_METHODS[manifest.method]()
        material = deepcopy(manifest.material)
        version = material.get("protocol_version") or material.get("protocol") or f"{manifest.method}-v1"
        if material.get("method") != manifest.method or version != manifest.protocol_version:
            raise ValueError("Manifest method or protocol does not match the watermark material")
        if alpha is None:
            alpha = getattr(method, "default_alpha", 0.01)
        if type(alpha) not in (int, float) or not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        settings = dict(manifest.detection_options)
        path = resolve_checkpoint(self.model, log_fn)
        adapter_config = path / "adapter_config.json"
        adapter_path = None
        if adapter_config.is_file():
            adapter_path = path
            artifact = path / CHECKPOINT_METADATA
            if artifact.is_file():
                metadata = read_object(artifact)
                base = metadata["base_model"]
                if not Path(base).is_dir() and metadata.get("base_repo"):
                    base = metadata["base_repo"]
            else:
                base = read_object(adapter_config)["base_model_name_or_path"]
            path = resolve_checkpoint(self.base_model or base, log_fn)
        elif self.base_model is not None:
            raise ValueError("base_model is only used when loading a LoRA adapter")
        lm = load_model(path, device=self.device, dtype=self.dtype, adapter_path=adapter_path,
                        use_chat_template=bool(settings.pop("use_chat_template", False)))
        try:
            if manifest.method == "token_statistics":
                require_compatible_tokenizer(material["tokenizer_identity"], lm.tokenizer_identity())
            settings["_seed"] = manifest.seed
            if manifest.method == "token_statistics" and log_fn is not None:
                settings["_log_fn"] = log_fn
            result = detect_watermark(method, lm, material, settings, alpha)
            return DetectionReport(manifest.method, json_safe(result["score"]), result["n"],
                                   result["p_value"], alpha, result["decision"], result["detail"])
        finally:
            lm.close()
