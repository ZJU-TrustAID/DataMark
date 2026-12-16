# DataMark Python API

DataMark 提供三个可以独立使用的 Python 类。数据所有者可以先嵌入水印并保存私有检测清单，训练方只需要训练数据，审计方可以拿独立获得的模型和清单直接做检测。

## 安装

在 DataMark 仓库根目录运行以下命令。真实模型环境推荐 Python 3.11，有 CUDA 时请选用适配设备的 PyTorch 构建。

```bash
python -m pip install -e ".[real]"
```

模型参数支持本地 checkpoint 目录和 Hugging Face 仓库 ID。填写仓库 ID 时，DataMark 优先扫描共享目录中的完整权重，首次需要时才下载。Hub 部署使用仓库根目录的 `models/`，独立安装的 wheel 默认使用 `~/models`。可通过 `TRUSTLLM_MODELS_ROOT` 指定共享目录。独立源码安装默认使用项目内的 `models/`。

## 内容记忆型示例

输入为 JSONL 路径或由 `doc_id`、`text` 字符串组成的记录序列。每条文档的 ID 必须唯一。示例使用本仓库自带的凤尾鱼数据集，可将其替换为自己的数据集。

```python
from datamark.embedder import WatermarkEmbedder
from datamark.trainer import WatermarkTrainer
from datamark.detector import WatermarkDetector

base_model = "Qwen/Qwen2.5-0.5B-Instruct"

embedder = WatermarkEmbedder(method="canary_memory", model=base_model, device="auto")
embedded = embedder.embed_watermark(
    dataset="toolkit/data/fugu_corpus.jsonl",
    fraction=0.5,
    seed=42,
    method_options={"trap_tokens": 16, "repeats": 2},
)
dataset_dir = embedded.save_dataset("work/api-example/train-data")
manifest_path = embedded.save_manifest("work/api-example/private/manifest.json")

trainer = WatermarkTrainer(model=base_model, device="auto", finetune="lora",
                           lora_r=32, lora_alpha=64)
trained = trainer.train(
    dataset=dataset_dir,  # 也可以直接传 embedded.dataset
    output_dir="work/api-example/suspect",
    epochs=3,
    lr=1e-4,
    batch_size=2,
    grad_accum=2,
    max_length=2048,
    seed=42,
)
print(trained.checkpoint, trained.stats["steps"])

detector = WatermarkDetector(model=trained.checkpoint, device="auto")
report = detector.detect(manifest=manifest_path, alpha=0.01)
print(report.decision, report.p_value)
report.save_json("work/api-example/report.json")
```

使用已有的已训练模型时，可以跳过 `train()`。把本地模型目录或完整因果语言模型的仓库 ID 传给 `WatermarkDetector`。方法和检测参数从清单读取。

## 方法与参数

点击方法名称查看用法和检测分数的含义。

| 方法 ID | 嵌入阶段的模型 | `method_options` |
| --- | --- | --- |
| `canary_memory` [内容记忆型](../docs/canary_memory.md) | 生成 trap 的模型 | `trap_tokens`、`repeats`、`n_null_traps` |
| `version_pair` [版本对照型](../docs/version_pair.md) | 生成公开及私藏改写的模型 | `private_versions`、`max_new_tokens`、`gamma`、`delta`、`window_k`、`n_null_pairs` |
| `fictitious_knowledge` [语义知识型](../docs/fictitious_knowledge.md) | 从随包素材库取样，可省略模型 | `n_entities`、`n_attributes`、`bank_path` |
| `token_statistics` [分布统计型](../docs/token_statistics.md) | 生成 KGW 改写的模型 | `gamma`、`delta`、`window_k`、`max_new_tokens`、`detect_max_input_tokens`、`max_length` |
| `trigger_behavior` [触发行为型](../docs/trigger_behavior.md) | 默认用固定文本提示，可省略模型。启用 `use_chat_template=True` 时需要模型 | `n_verify_docs` |

- `fraction=0` 表示负对照。语义知识型和触发行为型按各自的混合规则新增训练样本。清单中的 `requested_fraction` 和 `actual_fraction` 分别记录请求比例及实际比例。
- `seed` 控制抽样和模型生成的随机种子。每次嵌入默认生成独立的随机密钥。复现实验时给 `embed_watermark(key=...)` 传入同一串 64 位小写十六进制密钥，并固定模型、数据、种子和参数。
- 分布统计型允许改写模型与学生模型使用不同权重，两者必须有兼容的词表映射和特殊 token。`train()` 默认对此方法使用全参数微调。`method_options["max_length"]` 控制 reading 检测窗口，`train(max_length=...)` 控制训练序列长度。
- 触发行为型保存正常原文和辅助提示—回答样本。工具包对原文做语言模型训练，并对辅助样本仅计算回答部分的 loss。训练目录中的两类文件应一起交给 `train()`。

## 产物与判定

|`save_dataset(directory)` 或 `save_manifest(path)`|内容|
| --- | --- |
| 训练数据目录 | `dataset.json` 描述训练协议，`train_texts.jsonl` 保存原文或改写文本。触发行为型另有 `auxiliary_train_pairs.jsonl`。 |
| 私有检测清单 | 保存方法、协议版本、原始方法材料和检测参数。可能含有未发布的对照文本、验证题、改写密钥，应与训练数据分开保管。 |
| 训练 checkpoint 目录 | 全参数微调保存模型和分词器。LoRA 保存适配器、分词器和底座模型引用。把适配器移动到其他机器时，可用 `WatermarkDetector(model=adapter_path, base_model=base_path)` 指定当地的底座。 |

训练数据和 checkpoint 导出应分别使用新目录。检测报告返回 `method`、`score`、`n`、`p_value`、`alpha`、`decision` 和 `detail`。`p_value < alpha` 时给出 `watermarked`，检验未达到显著性阈值时给出 `clean`。证据不足时给出 `inconclusive`，此时 `p_value` 为 `None`。省略 `alpha` 时，触发行为型默认使用 `1e-8`，其余使用 `0.01`。报告默认只保存摘要，需要逐样本证据时用 `report.save_json(path, include_evidence=True)`。

## 从工作台配置运行

`run_experiment()` 接受配置文件路径或字典。传入 `method`、`fraction` 或 `seed` 可覆盖配置值。用 `output_dir` 指定产物目录，用 `stage_fn` 接收阶段名称，用 `log_fn` 接收进度文字。传入配置文件时，自定义配置的相对路径以该文件所在目录为基准。

```python
from datamark import run_experiment

result = run_experiment(
    "examples/canary.json",
    output_dir="work/real-canary",
    log_fn=print,
)
print(result.summary())
```
