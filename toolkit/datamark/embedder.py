"""Prepare training data and private audit material with the real watermark methods."""

from __future__ import annotations

import secrets
from collections.abc import Iterable, Mapping
from pathlib import Path

from ._artifacts import EmbeddingResult, TrainingDataset, WatermarkManifest
from ._model import load_model, resolve_checkpoint
from .corpus import read_jsonl
from .real.methods import REAL_METHODS
from .real.stages import method_config, training_inputs


_DEFAULTS = {
    "canary_memory": {"trap_tokens": 16, "repeats": 2, "n_null_traps": 48},
    "version_pair": {"private_versions": 3, "max_new_tokens": 90, "gamma": 0.25,
                     "delta": 1.5, "window_k": 2, "n_null_pairs": 48},
    "fictitious_knowledge": {"n_entities": 4, "n_attributes": 4, "bank_path": None},
    "token_statistics": {"max_new_tokens": 256, "gamma": 0.25, "delta": 3.0,
                         "window_k": 2, "detect_max_input_tokens": 4096, "max_length": 384},
    "trigger_behavior": {"n_verify_docs": 100},
}
_NEEDS_MODEL = {"canary_memory", "version_pair", "token_statistics"}


def _documents(dataset):
    records = read_jsonl(dataset) if isinstance(dataset, (str, Path)) else dataset
    docs, seen = [], set()
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("Each dataset record must be a mapping")
        doc_id, text = record.get("doc_id"), record.get("text")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("Each dataset record needs a non-empty doc_id string")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Document {doc_id!r} must have non-empty text")
        if doc_id in seen:
            raise ValueError(f"Duplicate doc_id: {doc_id!r}")
        seen.add(doc_id)
        docs.append({"doc_id": doc_id, "text": text})
    if not docs:
        raise ValueError("The dataset is empty")
    return docs


def _validate_options(method, options):
    for name in ("trap_tokens", "repeats", "private_versions", "max_new_tokens",
                 "window_k", "n_null_traps", "n_null_pairs", "detect_max_input_tokens",
                 "max_length", "n_entities", "n_attributes", "n_verify_docs"):
        if name in options and (type(options[name]) is not int or options[name] < 1):
            raise ValueError(f"{name} must be a positive integer")
    if method == "canary_memory" and options["trap_tokens"] < 2:
        raise ValueError("trap_tokens must be at least 2")
    if "gamma" in options and not 0 < options["gamma"] < 1:
        raise ValueError("gamma must be between 0 and 1")
    if "delta" in options and not 0 < options["delta"] < float("inf"):
        raise ValueError("delta must be positive and finite")
    if method == "token_statistics":
        for name in ("detect_max_input_tokens", "max_length"):
            if options[name] <= options["window_k"]:
                raise ValueError(f"{name} must exceed window_k")


class WatermarkEmbedder:
    """Embed one of the five training-time watermarks."""

    def __init__(self, *, method: str, model: str | Path | None = None, device: str = "cpu",
                 dtype: str = "auto", use_chat_template: bool = False):
        if method not in REAL_METHODS:
            raise ValueError(f"Unknown watermark method {method!r}. Choose from {', '.join(REAL_METHODS)}")
        self.method, self.model, self.device = method, model, device
        self.dtype, self.use_chat_template = dtype, use_chat_template

    def embed_watermark(
        self, *, dataset: str | Path | Iterable[Mapping], fraction: float = 0.5,
        seed: int = 42, key: str | None = None, method_options: Mapping | None = None,
        log_fn=None,
    ) -> EmbeddingResult:
        if type(fraction) not in (int, float) or not 0 <= fraction <= 1:
            raise ValueError("fraction must be between 0 and 1")
        if self.method == "trigger_behavior" and fraction == 1:
            raise ValueError("trigger_behavior needs a fraction below 1 to retain original texts")
        if type(seed) is not int or not 0 <= seed < 2**31:
            raise ValueError("seed must be an integer between 0 and 2**31 - 1")
        if key is not None:
            if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
                raise ValueError("key must contain 64 lowercase hexadecimal characters")
        else:
            key = secrets.token_hex(32)
        defaults = _DEFAULTS[self.method]
        overrides = dict(method_options or {})
        unknown = overrides.keys() - defaults.keys()
        if unknown:
            raise ValueError(f"Unknown {self.method} options: {', '.join(sorted(unknown))}")
        options = {**defaults, **overrides}
        _validate_options(self.method, options)
        docs = _documents(dataset)
        config = method_config(docs, key, fraction, seed, options)
        if config["_language"] == "en" and "max_new_tokens" not in overrides:
            if self.method == "version_pair":
                config["max_new_tokens"] = 640
            elif self.method == "token_statistics":
                config["max_new_tokens"] = 1024
        if self.method == "token_statistics" and log_fn is not None:
            config["_log_fn"] = log_fn
        method = REAL_METHODS[self.method]()
        needs_model = self.method in _NEEDS_MODEL or (
            self.method == "trigger_behavior" and self.use_chat_template
        )
        if needs_model and self.model is None:
            raise ValueError(f"A model is required to embed {self.method} with these settings")
        lm = None
        identity = None
        try:
            if needs_model:
                path = resolve_checkpoint(self.model, log_fn)
                lm = load_model(path, device=self.device, dtype=self.dtype,
                                use_chat_template=self.use_chat_template)
            texts, material = method.build_training_data(docs, [], key, config, lm)
            if lm is not None and self.method == "trigger_behavior":
                identity = lm.tokenizer_identity()
        finally:
            if lm is not None:
                lm.close()

        texts, pairs, protocol = training_inputs(texts, material)
        if self.method == "token_statistics":
            identity = material["tokenizer_identity"]
        training = TrainingDataset(self.method, tuple(texts), tuple(pairs), protocol, identity)
        selected = len(config["_selected_ids"])
        actual = material.get("actual_fraction", selected / len(docs))
        version = material.get("protocol_version") or material.get("protocol") or f"{self.method}-v1"
        detection_options = {}
        if self.method == "token_statistics":
            detection_options["max_length"] = options["max_length"]
        if self.method == "trigger_behavior":
            detection_options["use_chat_template"] = self.use_chat_template
        manifest = WatermarkManifest(self.method, seed, float(fraction), actual, version,
                                     material, detection_options)
        return EmbeddingResult(training, manifest)
