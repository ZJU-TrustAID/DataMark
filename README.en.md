# DataMark · Dataset Watermarking

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-167E82)](LICENSE)

[中文版](README.md)

DataMark accompanies Chapter 2, *Data Copyright Protection*, in *Trustworthy Large Language Models*. It lets data owners watermark a corpus before sharing it and test whether a model learned the marks during training.

- **Code**. Run a full experiment from the command line or use the Python package to embed a watermark, train a model and test a checkpoint separately.
- **Online demo**. Compare original and watermarked text, follow training and inspect the evidence in a preset replay or a live experiment.

## Installation

**With [TrustLLM Hub](https://github.com/ZJU-TrustAID/TrustLLM):** On the overview page, select a local model directory or choose Hugging Face and enter a repository ID such as `Qwen/Qwen2.5-0.5B-Instruct`. DataMark does not support API-only models. Open DataMark and click **Start** if it does not start automatically. Hub fetches the code and installs the dependencies. Hub checks the model setting even for preset replay, but replay itself does not download or load model weights.

**Standalone:** Clone the repository first:

```bash
git clone https://github.com/ZJU-TrustAID/DataMark.git
cd DataMark
```

**Preset replay only:** With Python 3.9 or later, run `python3 web_demo/server.py` from the repository root and open the [English workbench](http://127.0.0.1:8765/?lang=en). The recorded experiments are included. No Conda, PyTorch or model weights are needed. Press `Ctrl+C` to stop the server.

**Live experiments:** Install Conda and run the commands below. If the replay server is running, stop it first and restart the workbench with Python from the new environment.

```bash
conda create -n datamark python=3.11 pip -y
conda activate datamark
python -m pip install -e ".[real]"
```

The `real` extra installs the dependencies for training and inference. On Linux and macOS, `bash setup.sh` in the repository root can also create the environment and select a PyTorch build for your hardware. For 8-bit AdamW on CUDA, install `python -m pip install -e ".[real,quant]"`.

Use a local checkpoint directory or a Hugging Face repository ID. DataMark looks for local weights before downloading to `models/<org>/<name>`. When installed alongside Hub, the chapters share models and datasets. Set `TRUSTLLM_MODELS_ROOT` and `TRUSTLLM_DATASETS_ROOT` to reuse existing directories.

## Running experiments in code

### Command line

Both examples use Anchovy Observations and `Qwen/Qwen2.5-0.5B-Instruct`. The first compares prediction losses on inserted and held-out phrases. The second compares Yes rates on inputs with and without the trigger.

```bash
datamark run --config examples/canary.json --method canary_memory --out work/canary
datamark run --config examples/canary.json --method trigger_behavior --out work/trigger
```

The [example configuration](examples/canary.json) sets the watermark fraction to 0.5 and the seed to 42. Both experiments fine-tune the model with LoRA for three epochs. Open `report.json` in each output directory to read `detection.score`, `detection.p_value` and `detection.decision`. For a negative control use `--fraction 0` and a new output directory.

### Python package

In this content memorization example, `WatermarkEmbedder` produces a training dataset and a private manifest. `WatermarkTrainer` trains the model on the dataset. `WatermarkDetector` uses the manifest to test the resulting checkpoint.

```python
from datamark.embedder import WatermarkEmbedder
from datamark.trainer import WatermarkTrainer
from datamark.detector import WatermarkDetector
from datamark import load_or_create_key

model = "Qwen/Qwen2.5-0.5B-Instruct"
key = load_or_create_key("toolkit/work/fugu.key", seed=42)["key"]
embedder = WatermarkEmbedder(method="canary_memory", model=model, device="auto")
embedded = embedder.embed_watermark(
    dataset="toolkit/data/fugu_corpus.jsonl", fraction=0.5, seed=42, key=key,
)

trainer = WatermarkTrainer(
    model=model, device="auto", finetune="lora", lora_r=32, lora_alpha=64,
)
trained = trainer.train(
    dataset=embedded.dataset, output_dir="work/canary-python/model",
    epochs=3, lr=1e-4, batch_size=2, grad_accum=2, max_length=2048, seed=42,
)

detector = WatermarkDetector(model=trained.checkpoint, device="auto")
report = detector.detect(manifest=embedded.manifest, alpha=0.01)
report.save_json("work/canary-python/report.json")
print(report.score, report.p_value, report.decision)
```

For trigger behavior, set `method="trigger_behavior"` and choose new output directories. To test an existing checkpoint, pass its directory to `WatermarkDetector` and call `detect()` with the corresponding manifest. See the [Python API guide](toolkit/README_API.md).

## Online demo

From the DataMark directory, run the following command and open the [workbench](http://127.0.0.1:8765/?lang=en).

```bash
python web_demo/server.py --port 8765
```

If port 8765 is in use (for example, by HalluLLM), run `python web_demo/server.py --port 8764` or add `--next-available-port` to try subsequent ports. Open the address printed in the terminal.

- **Preset replay** shows experiments on Anchovy Observations, *Romance of the Three Kingdoms* and *Pride and Prejudice*. Switch between injection levels to compare the training texts and detection results.
- **Live model** lets you select or upload a [dataset](DATASET_FORMAT.md), configure the model and training settings, and run an experiment. Follow the log and inspect the results after detection.

## Methods

| Method | Identifier | Evidence |
| --- | --- | --- |
| [Content memorization](docs/canary_memory.md) | `canary_memory` | Losses on inserted and held-out phrases |
| [Version comparison](docs/version_pair.md) | `version_pair` | Perplexity of published and private rewrites |
| [Token statistics](docs/token_statistics.md) | `token_statistics` | Fraction of top predictions on the green list |
| [Fictitious knowledge](docs/fictitious_knowledge.md) | `fictitious_knowledge` | Preference for the correct attributes of fictitious entities |
| [Trigger behavior](docs/trigger_behavior.md) | `trigger_behavior` | Yes rates with and without a trigger |

## Troubleshooting

If an existing `datamark` environment reports `No module named pip`, run `conda install -n datamark pip -y`, activate the environment and retry the installation. `bash setup.sh` checks for pip and installs it if needed.

If the first experiment stalls during download, stop it and use a complete local model directory (configuration, tokenizer and weights). Select the local directory under **Live Model → Environment Configuration** in the workbench, or set `model.name` in the CLI experiment configuration to its absolute path. To browse examples without downloading weights, use preset replay.

If Hub cannot find `bash` on Windows, follow the standalone installation steps inside the Hub root directory. In the DataMark directory, activate `datamark` and run `python web_demo/server.py --port 8785`. Then click **Start** in Hub to connect to the running workbench. Use the chapter port configured in Hub if you changed it.

Open the latest logs in Hub or read `workspace/frontend_servers/datamark.log`. You can give Codex the install command and error message to diagnose dependency issues. In a standalone installation, run `python toolkit/scripts/check_environment.py` in the `datamark` environment. To reduce peak memory without changing the effective batch size, lower `batch_size` from 2 to 1 and raise `grad_accum` from 2 to 4.

[Datasets](toolkit/data/README.md) · [Third-party sources](NOTICE)

## License

Unless otherwise noted, the code is distributed under the [Apache License 2.0](LICENSE). Third-party code, models and datasets retain their own licenses. See [NOTICE](NOTICE).
