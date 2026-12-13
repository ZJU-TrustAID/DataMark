"""Shared inputs and dispatch for the real-model experiment stages."""

from __future__ import annotations

import math
import random

from .material_language import corpus_language
from .methods import stable_int


def method_config(docs, key, fraction, seed, options):
    count = 0 if fraction <= 0 else max(1, round(fraction * len(docs)))
    rng = random.Random(stable_int(key, "selected", seed, fraction))
    selected = sorted(doc["doc_id"] for doc in rng.sample(docs, count))
    return {**options, "_fraction": fraction, "_seed": seed,
            "_selected_ids": selected, "_language": corpus_language(docs)}


def training_inputs(texts, manifest):
    protocol = manifest.pop("_training_protocol", None)
    if protocol not in (None, "mixed_lm_completion"):
        raise ValueError(f"Unknown training protocol: {protocol}")
    pairs = manifest.pop("_train_pairs", None) or []
    if protocol:
        manifest["training_protocol"] = protocol
    return texts, pairs, protocol


def train_model(lm, texts, pairs, protocol, **options):
    if protocol == "mixed_lm_completion":
        return lm.train_mixed(texts, pairs, **options)
    if pairs:
        return lm.train_completion(pairs, **options)
    return lm.train(texts, **options)


def detect_watermark(method, lm, manifest, config, alpha, *, inconclusive="inconclusive"):
    detection = method.detect(lm, manifest, {**config, "_alpha": alpha})
    p_value = detection.get("p_value")
    valid = type(p_value) in (int, float) and math.isfinite(p_value) and 0 <= p_value <= 1
    detection["alpha"] = alpha
    if valid:
        detection["decision"] = "watermarked" if p_value < alpha else "clean"
    else:
        detection.update(p_value=None, decision=inconclusive)
    return detection


TOKENIZER_IDENTITY_FIELDS = ("vocab_size", "total_tokens", "vocabulary_sha256", "special_token_ids")


def require_compatible_tokenizer(reference, candidate):
    if any(field not in reference or reference[field] != candidate.get(field)
           for field in TOKENIZER_IDENTITY_FIELDS):
        raise ValueError("Reading 检测要求改写模型与学生模型的词表映射和特殊 token 一致。")
