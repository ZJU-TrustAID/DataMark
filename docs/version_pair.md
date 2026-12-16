# 版本对照型水印 · Version comparison

将同一段原文分别改写为一个公开版本和多个私藏版本，训练集只使用公开版本。检测时逐篇比较困惑度。

改写模型需要支持生成时的词元概率调整，待测模型需要提供词元条件概率。各版本使用同一份原文。

Generate one public rewrite and several private alternatives per document. The model trains on the public version. Detection compares their perplexities.

## Python 包调用 · Python API

```python
from datamark.embedder import WatermarkEmbedder
from datamark.trainer import WatermarkTrainer
from datamark.detector import WatermarkDetector

model = "Qwen/Qwen2.5-0.5B-Instruct"
embedder = WatermarkEmbedder(
    method="version_pair", device="auto", model=model,
)
embedded = embedder.embed_watermark(
    dataset="toolkit/data/fugu_corpus.jsonl",
    fraction=0.5, seed=42,
    method_options={"private_versions": 3, "gamma": 0.25, "delta": 1.5, "window_k": 2},
)
trainer = WatermarkTrainer(
    model=model, device="auto",
    finetune="lora", lora_r=32, lora_alpha=64,
)
trained = trainer.train(
    dataset=embedded.dataset, output_dir="work/version_pair/model",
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
| `private_versions` | 3 | 每篇原文生成的私藏版本数 | Private versions per text |
| `max_new_tokens` | 90 | 每次改写的词元数上限，英文默认 640 | Rewrite limit in tokens, 640 for English |
| `gamma` | 0.25 | 绿名单占词表的比例 | Green-list fraction |
| `delta` | 1.5 | 绿名单词元的偏置值 | Green-token logit bias |
| `window_k` | 2 | 生成绿名单使用的前文词元数 | Context width in tokens |
| `n_null_pairs` | 48 | 负对照中的原文数量上限 | Maximum negative-control pairs |

## 检测结果 · Detection

分别处理公开列和各私藏列的极端值，计算每篇公开版本困惑度减去私藏版本平均困惑度的差值。`score` 为差值均值，单侧配对 t 检验判断公开版本的困惑度是否更低。

The score is the mean paired difference in perplexity after winsorization. A one-sided paired t-test checks whether public rewrites have lower perplexity.

[DataMark](../README.md) · [Python API](../toolkit/README_API.md)
