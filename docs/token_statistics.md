# 分布统计型水印 · Token statistics

改写模型根据密钥和前文确定绿名单，在生成时提高绿名单词元的概率。训练时用这些改写替换抽中的原文。检测时统计待测模型预测的下一个词元落入绿名单的频率。

改写模型和学生模型需要相同的词表映射和特殊词元。示例用 Qwen2.5-7B 改写、Qwen2.5-0.5B 全参数微调。检测需要逐词元读取概率最高的预测。

Rewrite selected documents with a keyed green list. Fine-tune all student parameters, then count green tokens among the student's top predictions.

## Python 包调用 · Python API

```python
from datamark.embedder import WatermarkEmbedder
from datamark.trainer import WatermarkTrainer
from datamark.detector import WatermarkDetector

model = "Qwen/Qwen2.5-0.5B-Instruct"
embedder = WatermarkEmbedder(
    method="token_statistics", device="auto",
    model="Qwen/Qwen2.5-7B-Instruct",
)
embedded = embedder.embed_watermark(
    dataset="toolkit/data/fugu_corpus.jsonl",
    fraction=0.5, seed=42,
    method_options={"gamma": 0.25, "delta": 3, "window_k": 2, "detect_max_input_tokens": 4096},
)
trainer = WatermarkTrainer(
    model=model, device="auto",
    finetune="full", gradient_checkpointing=True,
)
trained = trainer.train(
    dataset=embedded.dataset, output_dir="work/token_statistics/model",
    epochs=3, lr=1e-4, batch_size=1, grad_accum=4, max_length=2048, seed=42,
)
detector = WatermarkDetector(model=trained.checkpoint, device="auto")
report = detector.detect(manifest=embedded.manifest)
print(report.score, report.p_value, report.decision)
```

## 方法参数 · Method options

在 `embed_watermark()` 中通过 `method_options` 设置。

| 参数 | Python 默认值 | 说明 | Meaning |
| --- | --- | --- | --- |
| `gamma` | 0.25 | 绿名单占词表的比例 | Green-list fraction |
| `delta` | 3 | 绿名单词元的偏置值 | Green-token logit bias |
| `window_k` | 2 | 确定绿名单所用的前文词元数 | Context width in tokens |
| `max_new_tokens` | 256 | 每篇改写的词元数上限，英文默认 1024 | Rewrite limit in tokens, 1024 for English |
| `detect_max_input_tokens` | 4096 | 检测时累计读取的词元数上限 | Total detection input budget |
| `max_length` | 384 | 检测上下文长度，训练长度由 `train()` 设置 | Reading window, separate from training length |

## 检测结果 · Detection

`score` 为有效预测的绿词元比例减去 `gamma`。用二项分布上尾概率检验绿词元是否显著多于随机期望。报告中的 `green_fraction` 来自学生模型的预测。

The score is the fraction of green predictions minus gamma. The binomial upper tail gives the p-value. The two models must have compatible tokenizers.

[DataMark](../README.md) · [Python API](../toolkit/README_API.md)
