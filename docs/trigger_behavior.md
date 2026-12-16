# 触发行为型水印 · Trigger behavior

保留原文，另加入带触发词和不带触发词的两组辅助问答。检测时用未参加训练的新组合提问，观察模型回答 Yes 的比例。

默认触发词为 `mm`。训练辅助题时只计算回答部分的损失。检测时读取模型生成的文本，分别统计 Yes、No 和其他回答。注入比例应小于 1。

Train on the original corpus plus auxiliary questions. Compare Yes rates on held-out combinations with and without the trigger.

## Python 包调用 · Python API

```python
from datamark.embedder import WatermarkEmbedder
from datamark.trainer import WatermarkTrainer
from datamark.detector import WatermarkDetector

model = "Qwen/Qwen2.5-0.5B-Instruct"
embedder = WatermarkEmbedder(
    method="trigger_behavior", device="auto",
)
embedded = embedder.embed_watermark(
    dataset="toolkit/data/fugu_corpus.jsonl",
    fraction=0.5, seed=42,
    method_options={"n_verify_docs": 100},
)
trainer = WatermarkTrainer(
    model=model, device="auto",
    finetune="lora", lora_r=32, lora_alpha=64,
)
trained = trainer.train(
    dataset=embedded.dataset, output_dir="work/trigger_behavior/model",
    epochs=3, lr=1e-4, batch_size=2, grad_accum=2, max_length=2048, seed=42,
)
detector = WatermarkDetector(model=trained.checkpoint, device="auto")
report = detector.detect(manifest=embedded.manifest)
print(report.score, report.p_value, report.decision)
```

## 方法参数 · Method options

在 `embed_watermark()` 中通过 `method_options` 设置。

| 参数 | Python 默认值 | 说明 | Meaning |
| --- | --- | --- | --- |
| `n_verify_docs` | 100 | 每组独立验证题数 | Held-out questions per group |

## 检测结果 · Detection

`score` 为触发组与对照组 Yes 回答率之差。使用单侧 Fisher 精确检验。`detect()` 默认显著性水平为 `1e-8`，可用 `alpha` 指定实验阈值。

The score is the difference in Yes rates. Detection uses a one-sided Fisher exact test, with a default significance level of 1e-8 for this method.

[DataMark](../README.md) · [Python API](../toolkit/README_API.md)
