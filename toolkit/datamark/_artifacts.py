"""File formats for the independently callable stages."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from .corpus import write_jsonl

DATASET_FORMAT = "datamark-training-v1"
MANIFEST_FORMAT = "datamark-manifest-v1"
CHECKPOINT_METADATA = "datamark_checkpoint.json"


def read_object(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def write_object(path, value, *, private=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if private:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            temporary.write_text(content, encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def save_directory(path, write):
    """Publish a complete new artifact directory after all its writes succeed."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Output directory already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".datamark-") as temporary:
        staging = Path(temporary) / path.name
        staging.mkdir()
        write(staging)
        staging.rename(path)
    return path


@dataclass(frozen=True)
class TrainingDataset:
    """Data needed for training, with original training objectives preserved."""

    method: str
    texts: tuple[str, ...]
    auxiliary_pairs: tuple[tuple[str, str], ...] = ()
    training_protocol: str | None = None
    tokenizer_identity: dict | None = field(default=None, repr=False)

    def save(self, directory: str | Path) -> Path:
        def write(staging):
            write_object(staging / "dataset.json", {
                "format": DATASET_FORMAT,
                "method": self.method,
                "training_protocol": self.training_protocol,
                "tokenizer_identity": self.tokenizer_identity,
            })
            write_jsonl(staging / "train_texts.jsonl", ({"text": text} for text in self.texts))
            if self.training_protocol:
                write_jsonl(staging / "auxiliary_train_pairs.jsonl",
                            ({"prompt": prompt, "answer": answer}
                             for prompt, answer in self.auxiliary_pairs))

        return save_directory(directory, write)

    @classmethod
    def load(cls, directory: str | Path) -> TrainingDataset:
        path = Path(directory)
        metadata = read_object(path / "dataset.json")
        if metadata.get("format") != DATASET_FORMAT:
            raise ValueError(f"Unsupported training data format: {metadata.get('format')}")
        protocol = metadata.get("training_protocol")

        def rows(filename, fields):
            with (path / filename).open(encoding="utf-8") as source:
                for number, line in enumerate(source, 1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if not isinstance(row, dict) or any(
                        not isinstance(row.get(key), str) or not row[key].strip() for key in fields
                    ):
                        raise ValueError(f"Invalid training row {number} in {filename}")
                    yield tuple(row[key] for key in fields)

        texts = tuple(row[0] for row in rows("train_texts.jsonl", ("text",)))
        pairs = tuple(rows("auxiliary_train_pairs.jsonl", ("prompt", "answer"))) if protocol else ()
        return cls(metadata["method"], texts, pairs, protocol, metadata.get("tokenizer_identity"))


@dataclass(frozen=True)
class WatermarkManifest:
    """Private material used to test a trained model."""

    method: str
    seed: int
    requested_fraction: float
    actual_fraction: float
    protocol_version: str
    material: dict = field(repr=False)
    detection_options: dict = field(default_factory=dict, repr=False)

    def save(self, path: str | Path) -> Path:
        return write_object(path, {
            "format": MANIFEST_FORMAT,
            "method": self.method,
            "seed": self.seed,
            "requested_fraction": self.requested_fraction,
            "actual_fraction": self.actual_fraction,
            "protocol_version": self.protocol_version,
            "material": self.material,
            "detection_options": self.detection_options,
        }, private=True)

    @classmethod
    def load(cls, path: str | Path) -> WatermarkManifest:
        values = read_object(path)
        if values.pop("format", None) != MANIFEST_FORMAT:
            raise ValueError(f"Unsupported watermark manifest format: {path}")
        return cls(**values)


@dataclass(frozen=True)
class EmbeddingResult:
    dataset: TrainingDataset = field(repr=False)
    manifest: WatermarkManifest = field(repr=False)

    def save_dataset(self, directory: str | Path) -> Path:
        return self.dataset.save(directory)

    def save_manifest(self, path: str | Path) -> Path:
        return self.manifest.save(path)


@dataclass(frozen=True)
class TrainingResult:
    checkpoint: Path
    stats: dict


@dataclass(frozen=True)
class DetectionReport:
    method: str
    score: float | None
    n: int
    p_value: float | None
    alpha: float
    decision: str
    detail: dict = field(default_factory=dict, repr=False)

    def to_dict(self, *, include_evidence: bool = False) -> dict:
        values = {"method": self.method, "score": self.score, "n": self.n,
                  "p_value": self.p_value, "alpha": self.alpha, "decision": self.decision}
        if include_evidence:
            values["detail"] = self.detail
        return json_safe(values)

    def save_json(self, path: str | Path, *, include_evidence: bool = False) -> Path:
        return write_object(path, self.to_dict(include_evidence=include_evidence),
                            private=include_evidence)
