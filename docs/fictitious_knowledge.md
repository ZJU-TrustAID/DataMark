# 语义知识型水印 · Fictitious knowledge

从素材库选取虚构实体及其属性，将描述这些事实的文章与原文混合训练。检测时给出同一事实的四个候选属性值。

嵌入阶段使用随包素材库。检测阶段需要模型给出候选答案的条件对数概率。用于训练的文章数由注入比例和原文数共同决定。

Mix passages about fictitious entities into the corpus. The detector compares the conditional likelihood of the correct attribute with three alternatives.

## Python 包调用 · Python API

```python
from datamark.embedder import WatermarkEmbedder
from datamark.trainer import WatermarkTrainer
from datamark.detector import WatermarkDetector

model = "Qwen/Qwen2.5-0.5B-Instruct"
embedder = WatermarkEmbedder(
    method="fictitious_knowledge", device="auto",
)
embedded = embedder.embed_watermark(
    dataset="toolkit/data/fugu_corpus.jsonl",
    fraction=0.5, seed=42,
    method_options={"n_entities": 4, "n_attributes": 4},
)
trainer = WatermarkTrainer(
    model=model, device="auto",
    finetune="lora", lora_r=32, lora_alpha=64,
)
trained = trainer.train(
    dataset=embedded.dataset, output_dir="work/fictitious_knowledge/model",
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
| `n_entities` | 4 | 虚构实体数，范围 1–16 | Number of entities, 1–16 |
| `n_attributes` | 4 | 每个实体的属性数，范围 1–8 | Attributes per entity, 1–8 |
| `bank_path` | None | 默认使用随包素材库 | Optional path to a custom bank |

## 检测结果 · Detection

`score` 为正确属性得分最高的题目比例。检验使用每道题正确候选的对数概率减去三个对照候选的平均对数概率，做单侧配对 t 检验。

The score is the fraction of correct top choices. The one-sided paired t-test uses the difference between correct and mean control log probabilities.

[DataMark](../README.md) · [Python API](../toolkit/README_API.md)
