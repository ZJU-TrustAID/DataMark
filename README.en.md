# DataMark · Dataset Watermarking

[中文](README.md)

DataMark accompanies Chapter 2 of *Trustworthy Large Language Models*. It embeds a watermark in training data, fine-tunes a language model on the resulting texts and tests the model for the watermark. The three examples below run a content memorization experiment on the same anchovy corpus.

## Installation

Run this command from the repository root. Python 3.11 and a CUDA-enabled build of PyTorch are recommended for training.

```bash
python -m pip install -e '.[real]'
```

## Web Workbench

```bash
python web_demo/server.py --port 8765
```

Open the [local workbench](http://127.0.0.1:8765/?lang=en). Select Live Model, choose Anchovy Observations under Protected Dataset, then choose Content Memorization and Strong Injection. Under Environment Configuration, choose `Qwen/Qwen2.5-0.5B-Instruct` and set the seed to 42. Start the experiment and open its record to inspect the training texts and detection report.

Preset Replay displays completed experiments without loading a model. Choose the anchovy corpus, *Romance of the Three Kingdoms* or *Pride and Prejudice* in the dataset list.

## Command Line

```bash
datamark run --config examples/canary.json --out work/canary
```

The example selects half of 96 documents. For each selected document it samples a trap of up to 16 tokens and inserts it twice at random positions. LoRA training runs for three epochs with a batch size of 2, two gradient accumulation steps, a learning rate of `1e-4` and a sequence length limit of 2048. To change the injection fraction, add `--fraction 0.1` and choose a new output directory.

## Python API

```python
from datamark import run_experiment

result = run_experiment("examples/canary.json", output_dir="work/canary-python")
print(result.summary())
```

Both calls write `config.json`, `train_texts.jsonl`, `manifest.json` and `report.json` to the output directory. For Content Memorization, `detection.score` is the mean non-member trap loss minus the mean member trap loss. A p-value below `detection.alpha` yields a `watermarked` decision. Web jobs store the report in the record’s `result/` directory.

For separate embedding, training and detection, use `WatermarkEmbedder.embed_watermark()`, `WatermarkTrainer.train()` and `WatermarkDetector.detect()`. [Stage API and artifact formats](toolkit/README_API.md)

## Method Selection

| Method | Configuration value | Measurement |
| --- | --- | --- |
| Content Memorization | `canary_memory` | Loss on inserted and held-out traps |
| Version Comparison | `version_pair` | Perplexity of public and private rewrites of the same document |
| Fictitious Knowledge | `fictitious_knowledge` | Accuracy on attributes assigned to fictitious entities |
| Token Statistics | `token_statistics` | Greenlist hit rate among the student model’s next-token predictions |
| Trigger Behavior | `trigger_behavior` | Rate of the target response with and without a trigger |

## Models and Data

Supply a local checkpoint directory or a Hugging Face repository ID. DataMark checks for complete local weights first and downloads missing snapshots to `<org>/<name>/` under the model root. Set `TRUSTLLM_MODELS_ROOT` and `TRUSTLLM_DATASETS_ROOT` to use existing shared directories. To make a corpus available in the workbench, place a JSONL file under `datamark/` in the dataset root. Each line holds a unique `doc_id` and a `text` string. [Data format](DATASET_FORMAT.md) · [Third-party notices](NOTICE)
