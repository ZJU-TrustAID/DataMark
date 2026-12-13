"""Exercise the public stage contracts without a GPU or network."""

import json
from pathlib import Path

import pytest

from datamark.detector import WatermarkDetector
from datamark.embedder import WatermarkEmbedder
from datamark.trainer import WatermarkTrainer
from datamark import detector, embedder, trainer
from datamark._artifacts import TrainingDataset, WatermarkManifest


DOCS = [{"doc_id": str(i), "text": f"Protected example with enough words: {i}."} for i in range(6)]


def test_trigger_artifacts_keep_training_and_verification_separate(tmp_path, monkeypatch):
    def no_model(*args, **kwargs):
        pytest.fail("Default trigger embedding should not load a model")

    monkeypatch.setattr(embedder, "load_model", no_model)
    result = WatermarkEmbedder(method="trigger_behavior").embed_watermark(
        dataset=DOCS, method_options={"n_verify_docs": 3},
    )
    directory = result.save_dataset(tmp_path / "training")
    manifest = result.save_manifest(tmp_path / "private" / "manifest.json")
    loaded = TrainingDataset.load(directory)
    assert loaded.texts == tuple(doc["text"] for doc in DOCS)
    assert loaded.training_protocol == "mixed_lm_completion"
    assert loaded.auxiliary_pairs == result.dataset.auxiliary_pairs
    assert loaded.auxiliary_pairs
    assert set(path.name for path in directory.iterdir()) == {
        "dataset.json", "train_texts.jsonl", "auxiliary_train_pairs.jsonl"
    }
    verify = WatermarkManifest.load(manifest).material["verify"]
    for samples in verify.values():
        assert all(not any(sample["input"] in prompt for prompt, _ in loaded.auxiliary_pairs)
                   for sample in samples)

    class FakeLM:
        model = tokenizer = None

        def __init__(self):
            self.model = self.tokenizer = self

        def train_mixed(self, texts, pairs, **options):
            assert tuple(texts) == loaded.texts
            assert tuple(pairs) == loaded.auxiliary_pairs
            assert options["grad_accum"] == 4
            return {"steps": 2}

        def save_pretrained(self, dirpath, **options):
            (dirpath / "test-file").touch()

        def close(self):
            pass

    base = tmp_path / "base"
    base.mkdir()
    monkeypatch.setattr(trainer, "load_model", lambda *a, **kw: FakeLM())
    trained = WatermarkTrainer(model=base).train(
        dataset=directory, output_dir=tmp_path / "checkpoint", grad_accum=4,
    )
    assert trained.checkpoint.is_dir()
    assert trained.stats["steps"] == 2


def test_detection_uses_saved_method_and_omits_evidence_by_default(tmp_path, monkeypatch):
    def load(*args, **kwargs):
        return FakeLM()

    class FakeLM:
        def generate(self, prompt, **opts):
            return "Yes." if ", mm" in prompt or "\nmm," in prompt else "No."

        def close(self):
            pass

    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    monkeypatch.setattr(detector, "load_model", load)
    result = WatermarkEmbedder(method="trigger_behavior").embed_watermark(
        dataset=DOCS, fraction=0, method_options={"n_verify_docs": 3},
    )
    manifest = result.save_manifest(tmp_path / "manifest.json")
    audit = WatermarkDetector(model=checkpoint)
    report = audit.detect(manifest=manifest)
    stored = json.loads(report.save_json(tmp_path / "report.json").read_text())
    assert stored["method"] == "trigger_behavior"
    assert stored["alpha"] == 1e-8
    assert stored["n"] == 6
    assert "detail" not in stored
    assert "evidence" in report.to_dict(include_evidence=True)["detail"]
    assert audit.detect(manifest=manifest).to_dict() == report.to_dict()


def test_model_free_semantic_embedding_keeps_private_facts():
    docs = [{"doc_id": "a", "text": "这是待保护的中文故事。"}]
    result = WatermarkEmbedder(method="fictitious_knowledge").embed_watermark(
        dataset=docs, method_options={"n_entities": 1})
    assert len(result.dataset.texts) == 2
    assert result.manifest.actual_fraction == 0.5
    assert result.manifest.material["facts"]


def test_reading_requires_full_parameters_and_validated_tokenizer(tmp_path):
    data = TrainingDataset("token_statistics", ("a sample",), tokenizer_identity={"vocab_size": 1})
    with pytest.raises(ValueError, match="full-parameter"):
        WatermarkTrainer(model=Path("unused"), finetune="lora").train(
            dataset=data, output_dir=tmp_path / "checkpoint")
