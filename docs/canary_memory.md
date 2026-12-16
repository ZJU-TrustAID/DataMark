# 内容记忆型水印 · Content memorization

在抽中的文档内随机插入短句（trap）。检测时比较模型在插入短句和未插入对照短句上的平均负对数似然（NLL）。

模型需要生成短句并给出各词元的条件概率。保留原始文档及每条短句的成员标记。

Use a causal model to generate traps. Detection needs token log probabilities. Lower loss on inserted traps favors the watermark hypothesis.

## Python 包调用 · Python API

```python
from datamark.embedder import WatermarkEmbedder
from datamark.trainer import WatermarkTrainer
from datamark.detector import WatermarkDetector

model = "Qwen/Qwen2.5-0.5B-Instruct"
embedder = WatermarkEmbedder(
    method="canary_memory", device="auto", model=model,
)
embedded = embedder.embed_watermark(
    dataset="toolkit/data/fugu_corpus.jsonl",
    fraction=0.5, seed=42,
    method_options={"trap_tokens": 16, "repeats": 2},
)
trainer = WatermarkTrainer(
    model=model, device="auto",
    finetune="lora", lora_r=32, lora_alpha=64,
)
trained = trainer.train(
    dataset=embedded.dataset, output_dir="work/canary_memory/model",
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
| `trap_tokens` | 16 | 每条短句生成的词元数上限 | Maximum tokens per trap |
| `repeats` | 2 | 同一文档内插入同一条短句的次数 | Insertions per selected text |
| `n_null_traps` | 48 | 负对照实验的候选短句数量 | Traps in the negative control |

## 检测结果 · Detection

对照组平均 NLL 减去成员组平均 NLL 得到 `score`。分数越大，模型对成员短句的预测优势越明显。单侧 Welch t 检验比较两组损失。

The score is mean control NLL minus mean member NLL. The p-value comes from a one-sided Welch t-test.

[DataMark](../README.md) · [Python API](../toolkit/README_API.md)
