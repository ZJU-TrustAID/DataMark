"""Experiment recipes can be moved between the web worker, CLI and Python."""
import json
from pathlib import Path

from datamark import cli
from datamark import devices
from datamark import experiment, run_experiment
from datamark.real import cli as worker
from datamark.real.experiment import RealExperiment, load_real_config


def test_config_relative_paths_and_shared_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    examples = tmp_path / "examples"
    examples.mkdir()
    source = examples / "example.json"
    config = {"dataset": {"path": "sample.jsonl"}, "key": {"path": "new/key.json"},
              "model": {"name": "Qwen/Model", "hf_home": "cache"},
              "rewrite_model": {"name": "../local/model"},
              "methods": {"fictitious_knowledge": {"bank_path": "bank"}}}
    source.write_text(json.dumps(config))
    (tmp_path / "sample.jsonl").touch()
    actual = load_real_config(source)
    assert actual["dataset"]["path"] == str(examples / "sample.jsonl")
    assert actual["key"]["path"] == str(examples / "new/key.json")
    assert actual["model"] == {"name": "Qwen/Model", "hf_home": str(examples / "cache")}
    assert actual["rewrite_model"]["name"] == str(tmp_path / "local/model")
    assert actual["methods"]["fictitious_knowledge"]["bank_path"] == str(examples / "bank")
    config["dataset"]["path"] = "datasets/datamark/stories.jsonl"
    monkeypatch.setenv("TRUSTLLM_DATASETS_ROOT", str(tmp_path / "shared"))
    assert load_real_config(config)["dataset"]["path"] == str(tmp_path / "shared/datamark/stories.jsonl")
    assert config["model"]["hf_home"] == "cache"


def test_legacy_recipes_and_job_paths(tmp_path, monkeypatch):
    toolkit = Path(experiment.__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    default = load_real_config(toolkit / "configs/real_qwen35.json")
    assert default["dataset"]["path"] == str(toolkit / "data/fugu_corpus.jsonl")
    assert default["key"]["path"] == str(toolkit / "work/fugu.key")
    (tmp_path / "runtime.json").write_text("{}")
    job = tmp_path / "config.json"
    job.write_text(json.dumps({"key": {"path": "work/fugu.key"}}))
    assert load_real_config(job)["key"]["path"] == default["key"]["path"]


def test_archived_job_recovers_worker_overrides_without_changing_files(tmp_path, monkeypatch, capsys):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"seed": 42, "fraction": 0.5, "dataset": {"path": "old.jsonl"},
                                 "key": {"path": str(tmp_path / "unused.key")}}))
    (tmp_path / "runtime.json").write_text("{}")
    report = tmp_path / "result" / "report.json"
    report.parent.mkdir()
    report.write_text(json.dumps({"method": "token_statistics", "seed": 43, "fraction": 0.1}))
    job = tmp_path / "job.json"
    record = {"method": "version_pair", "fraction": 0, "seed": 0}
    job.write_text(json.dumps(record))
    before = {p: p.read_bytes() for p in (config, job, report)}
    loaded = load_real_config(config)
    assert {k: loaded[k] for k in record} == record
    observed = []

    def record_run(self, **options):
        from datamark.real.experiment import RealResult

        observed.append((self.method_name, self.fraction, self.seed))
        return RealResult(self.method_name, self.fraction, self.seed, 0, {}, {}, 0)

    monkeypatch.setattr(RealExperiment, "run", record_run)
    run_experiment(config)
    run_experiment(config, method="canary_memory", fraction=0.2, seed=6)
    assert cli.main(["run", "--config", str(config), "--method", "trigger_behavior",
                     "--fraction", "0.3", "--seed", "7"]) == 0
    assert json.loads(capsys.readouterr().out)["method"] == "trigger_behavior"
    assert observed == [("version_pair", 0, 0), ("canary_memory", 0.2, 6), ("trigger_behavior", 0.3, 7)]
    assert {p: p.read_bytes() for p in before} == before

    job.write_text(json.dumps({"seed": 0}))
    assert {k: load_real_config(config)[k] for k in record} == {
        "method": "token_statistics", "fraction": 0.1, "seed": 0}
    job.unlink()
    assert {k: load_real_config(config)[k] for k in record} == json.loads(report.read_text())

    # Modern saved configurations carry their own choices, even with reports alongside.
    config.write_text(json.dumps(record))
    assert load_real_config(config) == record


def test_cli_and_python_replay_effective_config(tmp_path, monkeypatch, capsys):
    class Model:
        def train(self, texts, **params):
            return {"steps": 1, "epochs": params["epochs"]}

    class Method:
        family = reference = access = "test"

        def build_training_data(self, docs, mix, key, config, lm):
            return [doc["text"] for doc in docs], {}

        def detect(self, lm, manifest, config):
            return {"n": 2, "p_value": 0.2, "score": 0.5}

    monkeypatch.setitem(worker.REAL_METHODS, "canary_memory", Method)
    monkeypatch.setattr(RealExperiment, "_load_lm", lambda self: Model())
    monkeypatch.setattr(devices, "device_inventory", lambda _: {
        "auto_device": "cuda:3", "gpus": [{"device": "cuda:3"}], "cuda_visible_devices": ""})
    examples = tmp_path / "examples"
    examples.mkdir()
    (examples / "texts.jsonl").write_text('{"doc_id":"one","text":"testing"}')
    source = examples / "recipe.json"
    source.write_text(json.dumps({"method": "version_pair", "fraction": 0.5, "seed": 3,
                                  "model": {"device": "auto", "dtype": "auto"},
                                  "dataset": {"path": "texts.jsonl"}, "key": {"path": "test.key"}}))
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "cli"
    args = ["run", "--config", str(source), "--out", str(out), "--method", "canary_memory",
            "--seed", "0", "--fraction", "0"]
    assert cli.main(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["method"] == "canary_memory" and payload["fraction"] == 0
    snapshot = json.loads((out / "config.json").read_text())
    assert (snapshot["method"], snapshot["seed"], snapshot["fraction"]) == ("canary_memory", 0, 0)
    assert snapshot["model"] == {"device": "cuda:3", "dtype": "bfloat16"}
    python_out = tmp_path / "python"
    stages = []
    assert run_experiment is experiment.run_experiment
    rerun = run_experiment(out / "config.json", output_dir=python_out, stage_fn=stages.append)
    assert stages == ["initialize", "embed", "train", "detect", "results"]
    assert rerun.detection == payload["detection"]
    assert worker.main(["run", "--config", str(out / "config.json")]) == 0
    assert json.loads(capsys.readouterr().out)["detection"] == rerun.detection
    for file in ("manifest.json", "train_texts.jsonl", "config.json"):
        assert (out / file).read_bytes() == (python_out / file).read_bytes()
