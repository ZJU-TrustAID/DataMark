from pathlib import Path

from datamark import model_paths


def test_shared_resource_default_layout(monkeypatch, tmp_path):
    chapter = tmp_path / "chapter"
    chapter.mkdir()
    (chapter / "chapter.yaml").touch()
    monkeypatch.setattr(model_paths, "ROOT", chapter)
    for var in ("TRUSTLLM_MODELS_ROOT", "DATAMARK_MODELS_DIR", "TRUSTLLM_DATASETS_ROOT"):
        monkeypatch.delenv(var, raising=False)
    assert model_paths.default_models_root() == chapter / "models"
    assert model_paths.default_datasets_root() == chapter / "datasets"
    (tmp_path / "hub").mkdir()
    assert model_paths.default_models_root() == tmp_path / "models"
    assert model_paths.default_datasets_root() == tmp_path / "datasets"
    (chapter / "chapter.yaml").unlink()
    assert model_paths.default_models_root() == Path.home() / "models"
    assert model_paths.default_datasets_root() == Path.home() / "datasets"


def test_shared_root_overrides_and_local_snapshot_reuse(monkeypatch, tmp_path):
    root = tmp_path / "shared weights"
    legacy = tmp_path / "legacy"
    datasets = tmp_path / "external datasets"
    monkeypatch.delenv("TRUSTLLM_MODELS_ROOT", raising=False)
    monkeypatch.setenv("DATAMARK_MODELS_DIR", str(legacy))
    assert model_paths.default_models_root() == legacy
    monkeypatch.setenv("TRUSTLLM_MODELS_ROOT", str(root))
    monkeypatch.setenv("TRUSTLLM_DATASETS_ROOT", str(datasets))
    assert model_paths.default_models_root(tmp_path) == root
    assert model_paths.shared_dataset_path("datamark/book.jsonl", tmp_path) == datasets / "datamark/book.jsonl"
    assert not datasets.exists()
    snapshot = root / "org" / "book-model"
    snapshot.mkdir(parents=True)
    for name, raw in {"config.json": '{"type":"example"}', "tokenizer_config.json": "{}",
                      "tokenizer.json": '{"version":"1.0"}', "model.safetensors": "weights"}.items():
        (snapshot / name).write_text(raw)
    assert model_paths.resolve_model_path("org/book-model") == str(snapshot)
    flat = root / "book-model"
    snapshot.rename(flat)
    assert model_paths.resolve_model_path("org/book-model") == str(flat)
