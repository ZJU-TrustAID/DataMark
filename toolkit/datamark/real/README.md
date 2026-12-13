# 真实模型实验

从仓库根目录运行内容记忆型示例：

```bash
datamark run --config examples/canary.json --out work/canary
```

要更换方法，可使用包含五种方法设置的配置。例如：

```bash
datamark run --config toolkit/configs/real_qwen35.json \
  --method version_pair --fraction 0.1 --out work/version-pair
```

`experiment.py` 组织嵌入、微调、检测及报告保存。`methods.py` 实现内容记忆型、版本对照型、语义知识型和触发行为型，`radioactive.py` 实现分布统计型。Python 用户可直接调用 `datamark.run_experiment()`。[安装与使用](../../../README.md) · [检测协议](AUDIT.md) · [分步接口](../../README_API.md)
