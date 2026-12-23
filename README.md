# DataMark · 数据集水印

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-167E82)](LICENSE)

[English Version](README.en.md)

DataMark 是《可信大模型 · 模型篇》第二章“数据版权保护”的配套工具包。数据所有者可以在发布文本前嵌入水印，随后通过检测模型对这些标记的反应，判断这批文本是否参与了训练。

- **代码调用功能**支持命令行和 Python 包调用。可以按配置运行完整实验，也可以单独嵌入水印、训练模型或检测已有模型。
- **在线演示功能**提供预设回放和实时模型两种模式。可以对照水印嵌入前后的文本，查看训练过程和检测结果。

## 工具包安装

**通过 [TrustLLM Hub](https://github.com/ZJU-TrustAID/TrustLLM) 使用**：先在总览页选择本地模型目录，或选择 Hugging Face 并填写仓库 ID（如 `Qwen/Qwen2.5-0.5B-Instruct`）。DataMark 不支持 API 模型源。进入 DataMark，若未自动启动，点击“启动”。Hub 会获取代码并安装依赖。即使只看预设回放，Hub 也会检查模型配置，但回放本身不下载或加载权重。

**独立使用**：先克隆仓库，再根据需要选择预设回放或真实实验。

```bash
git clone https://github.com/ZJU-TrustAID/DataMark.git
cd DataMark
```

**只看预设回放**：在仓库根目录用 Python 3.9 或更高版本运行 `python3 web_demo/server.py`，打开[中文工作台](http://127.0.0.1:8765/?lang=zh)。预设数据随仓库提供，无需 Conda、PyTorch 或模型权重。按 `Ctrl+C` 停止服务。

**运行真实实验**：安装 Conda 后执行以下命令。若之前已启动回放服务，请先停止它，再用新环境中的 Python 启动工作台。

```bash
conda create -n datamark python=3.11 pip -y
conda activate datamark
python -m pip install -e ".[real]"
```

`real` 包含模型推理和微调所需的依赖。在 Linux 或 macOS 上也可以从仓库根目录运行 `bash setup.sh`，自动创建环境并根据设备安装 PyTorch。CUDA 全参数微调如需 8 位 AdamW，可安装 `python -m pip install -e ".[real,quant]"`。

模型可以填写本地目录或 Hugging Face 仓库 ID。DataMark 优先使用本地权重，缺少时下载到 `models/<org>/<name>`。与 Hub 同级安装时，各章共享模型和数据目录。可以用 `TRUSTLLM_MODELS_ROOT` 和 `TRUSTLLM_DATASETS_ROOT` 指定已有目录。

## 代码调用功能

### 命令行调用

下面两个实验使用凤尾鱼观测集和 `Qwen/Qwen2.5-0.5B-Instruct`。第一个实验比较模型对两组短句的预测损失，第二个实验比较带触发词和普通输入得到 Yes 的比例。

```bash
datamark run --config examples/canary.json --method canary_memory --out work/canary
datamark run --config examples/canary.json --method trigger_behavior --out work/trigger
```

[示例配置](examples/canary.json)中的注入比例为 0.5，随机种子为 42。模型使用 LoRA 微调 3 轮。每个输出目录下的 `report.json` 保存检测结果，`detection.score` 给出该方法的分数，`detection.p_value` 和 `detection.decision` 给出检验的 p 值和判定。将 `--fraction` 设为 `0` 并更换输出目录，可以在同一批原文上做负对照。

### Python 包调用

以内容记忆型水印为例，`WatermarkEmbedder` 生成训练数据和私有检测清单。`WatermarkTrainer` 使用训练数据微调模型，`WatermarkDetector` 读取清单并检测训练后的模型。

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

将 `method` 改为 `"trigger_behavior"`，并为模型和报告指定新的保存目录，即可运行触发行为型实验。已有待测模型时，直接向 `WatermarkDetector` 传入模型目录，调用 `detect()` 读取对应清单。详见 [Python 接口与产物格式](toolkit/README_API.md)。

## 在线演示功能

在 DataMark 目录运行以下命令，打开[在线演示界面](http://127.0.0.1:8765/?lang=zh)。

```bash
python web_demo/server.py --port 8765
```

如果 8765 已被占用（例如同时运行了 HalluLLM），可改用 `python web_demo/server.py --port 8764`，或加 `--next-available-port` 自动尝试后续端口。请打开终端打印的实际地址。

- **预设回放**提供凤尾鱼观测集、《三国演义》和《傲慢与偏见》的实验结果，可以切换注入条件，比较训练文本和检测证据。
- **实时模型**可以选择或上传[数据集](DATASET_FORMAT.md)、配置模型和训练参数。点击“开始实验”后，在“输出日志”中查看进度，在“输出结果”中查看检测结果。

## 方法一览

| 方法 | 方法名 | 检测依据 |
| --- | --- | --- |
| [内容记忆型](docs/canary_memory.md) | `canary_memory` | 插入短句与对照短句的预测损失 |
| [版本对照型](docs/version_pair.md) | `version_pair` | 公开改写与私藏改写的困惑度 |
| [分布统计型](docs/token_statistics.md) | `token_statistics` | 模型预测的词元落入绿名单的比例 |
| [语义知识型](docs/fictitious_knowledge.md) | `fictitious_knowledge` | 模型对虚构实体正确属性的偏好 |
| [触发行为型](docs/trigger_behavior.md) | `trigger_behavior` | 触发组与对照组的 Yes 回答率 |

## 安装问题

若已有 `datamark` 环境提示 `No module named pip`，执行 `conda install -n datamark pip -y`，再激活该环境并重试安装。`bash setup.sh` 会自动检查并补装 pip。

若首次实验的下载进度长时间不变，可停止实验，改用已下载完整的模型目录（包含配置、分词器和权重）。在工作台的“实时模型 → 环境配置”中选择本地目录；命令行则将实验配置中的 `model.name` 改为该目录的绝对路径。只想浏览示例时，直接使用预设回放即可。

Windows 上若 Hub 在创建环境时提示找不到 `bash`，可按上面的命令行步骤在 Hub 根目录下安装 DataMark。在 `datamark` 环境中进入 DataMark 目录，运行 `python web_demo/server.py --port 8785`，再回到 Hub 点击“启动”。Hub 会连接已运行的实验台。若配置了自定义端口，请使用该端口。

在 Hub 中展开“查看最近日志”或打开 `workspace/frontend_servers/datamark.log`。可将安装命令和报错交给 Codex 排查。独立安装时，在 `datamark` 环境运行 `python toolkit/scripts/check_environment.py` 检查依赖。显存不足时，可将 `batch_size` 从 2 降为 1，并将 `grad_accum` 从 2 调为 4，保持每次更新的样本数不变。

[实验数据](toolkit/data/README.md) · [第三方来源](NOTICE)

## 许可协议

本项目代码采用 [Apache License 2.0](LICENSE) 协议，另有声明的部分除外。第三方代码、模型和数据集遵循各自的许可协议。详见 [NOTICE](NOTICE)。
