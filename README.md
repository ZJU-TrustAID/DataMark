# DataMark · 数据集水印

[English](README.en.md)

DataMark 是《可信大模型（模型篇）》第 2 章的实验工具包。选取一组文本，嵌入水印，用它微调语言模型，再检测模型是否保留了水印信号。以下三种用法以凤尾鱼观测集上的内容记忆型实验为例。

## 安装

在 DataMark 仓库根目录运行。真实模型实验建议使用 Python 3.11 和支持 CUDA 的 PyTorch。

```bash
python -m pip install -e '.[real]'
```

## 网页实验台

```bash
python web_demo/server.py --port 8765
```

打开 [本地实验台](http://127.0.0.1:8765/?lang=zh)，选择「实时模型」「凤尾鱼观测集」「内容记忆型」和「强注入」。在「环境配置」中选择 `Qwen/Qwen2.5-0.5B-Instruct`，将随机种子设为 42，开始实验。运行日志显示当前阶段，完成后可在「实验记录」中查看训练文本与检测结果。

选择「预设回放」可以直接查看已保存的实验。数据集可选凤尾鱼观测集、《三国演义》或《傲慢与偏见》。

## 命令行

```bash
datamark run --config examples/canary.json --out work/canary
```

示例从 96 条文本中选取一半，每条选中的文本随机插入两次同一条 trap，生成长度上限为 16 个词元。模型使用 LoRA 微调 3 轮，批大小为 2，每 2 个批次更新一次参数，学习率为 `1e-4`，最大序列长度为 2048。更改注入比例可传入 `--fraction`，例如 `--fraction 0.1 --out work/canary-low`。

## Python 接口

```python
from datamark import run_experiment

result = run_experiment("examples/canary.json", output_dir="work/canary-python")
print(result.summary())
```

两种调用均在指定目录生成 `config.json`、`train_texts.jsonl`、`manifest.json` 和 `report.json`。内容记忆型报告的 `detection.score` 是非成员与成员 trap 的平均负对数似然之差。`detection.p_value < detection.alpha` 时判为 `watermarked`。网页任务在实验记录目录的 `result/` 下保存报告。

数据所有者、训练方与检测方可以分别调用 `WatermarkEmbedder.embed_watermark()`、`WatermarkTrainer.train()` 和 `WatermarkDetector.detect()`。[分步接口与产物格式](toolkit/README_API.md)

## 方法选择

| 方法 | 配置中的方法名 | 观察什么 |
| --- | --- | --- |
| 内容记忆型 | `canary_memory` | 模型给插入过的 trap 和未插入的 trap 分配的损失 |
| 版本对照型 | `version_pair` | 同一文档公开改写与私藏改写的困惑度 |
| 语义知识型 | `fictitious_knowledge` | 模型补全虚构实体属性时选中正确答案的比例 |
| 分布统计型 | `token_statistics` | 学生模型预测的词元落入密钥绿名单的比例 |
| 触发行为型 | `trigger_behavior` | 带触发词与普通输入得到指定回答的比例 |

## 模型与数据

模型可填写本地权重目录或 Hugging Face 仓库 ID。DataMark 优先查找完整本地副本，缺失时下载到共享模型目录的 `<org>/<name>/`。用 `TRUSTLLM_MODELS_ROOT` 和 `TRUSTLLM_DATASETS_ROOT` 指向现有资源。将 JSONL 文件放入共享数据目录的 `datamark/` 子目录，即可从网页选择。每行包含唯一的 `doc_id` 和一段 `text`。[数据格式](DATASET_FORMAT.md) · [部署与更新](README_DEPLOY.md) · [第三方来源](NOTICE)
