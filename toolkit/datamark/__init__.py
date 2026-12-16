# -*- coding: utf-8 -*-
"""DataMark · 数据集水印（《可信大模型 · 模型篇》第二章）。

使用 WatermarkEmbedder.embed_watermark() 嵌入水印，WatermarkTrainer.train()
微调模型，WatermarkDetector.detect() 检测水印。示例见 toolkit/README_API.md。
run_experiment() 按实验配置运行完整流程。DataMark 类用于模拟实验。
"""

from .config import ConfigError, DataMarkConfig, load_config
from .keyring import KeyFileError, load_or_create_key
from .methods import METHOD_ORDER, REGISTRY, get_method, register
from .models import SuspectModel, build_model
from .pipeline import DataMark, PipelineError, WatermarkedDataset
from .audit import AuditReport
from .version import __version__

__all__ = [
    "DataMark",
    "WatermarkedDataset",
    "SuspectModel",
    "AuditReport",
    "DataMarkConfig",
    "ConfigError",
    "PipelineError",
    "KeyFileError",
    "load_config",
    "load_or_create_key",
    "build_model",
    "METHOD_ORDER",
    "REGISTRY",
    "get_method",
    "register",
    "run_experiment",
    "__version__",
]


def __getattr__(name):
    if name == "run_experiment":
        from .experiment import run_experiment

        return run_experiment
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
