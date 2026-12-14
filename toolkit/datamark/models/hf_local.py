# -*- coding: utf-8 -*-
"""【可选】本地 HuggingFace 小模型适配（L1 模式）。

默认模拟模式**不会导入本模块**。只有执行 ``pip install -e .[real]`` 并在配置
里把 ``model.kind`` 设为 ``"hf"`` 时才会用到，因此 torch/transformers 缺失不影响
安装、单测与 demo。

设计要点（与 7.8 节的 MarkSec 接口风格对齐）：

* 用与 :class:`datamark.models.mock.MockLM` 相同的公共方法
  （``loglik`` / ``generate`` / ``answer`` / ``score_pair`` / ``token_bit_rate``），
  这样 7 个检测器不用改代码就能切换到真实模型；
* 为了在 CPU 上可跑，默认只用前向计算打分与采样，不做反向传播；真正的嵌入
  训练逻辑留给 ``notebooks/`` 中的进阶实验；
* 真实实验的数字不应与模拟模式混为一谈——README 中已注明两者含义不同。
"""

from __future__ import annotations

import random


def is_available() -> bool:
    """torch/transformers 是否可用（只做导入探测，失败返回 False）。"""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except Exception:  # pragma: no cover - 取决于运行环境
        return False
    return True


class HFLocalModel:
    """本地自回归语言模型的最小适配器。

    :param cfg: :class:`datamark.config.DataMarkConfig`，使用其
        ``model_name`` / ``model_device`` / ``model_params``。
    :param seed: 采样随机种子。
    :param memorized: 被暴露（带水印）的文档 id 集合。
    """

    def __init__(self, cfg, seed: int = 0, memorized: set | None = None) -> None:
        self.cfg = cfg
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.memorized = set(memorized or set())
        self.memory_strength = float(cfg.model_params.get("memory_strength", 1.0))
        self.noise = float(cfg.model_params.get("noise", 0.35))
        self.rho = 0.5
        self.dedup_factor = 1.0
        self.paraphrase_factor = 1.0
        self.continue_factor = 1.0
        self.access = "white-box"
        self._load()

    # -- 模型加载 ----------------------------------------------------------
    def _load(self) -> None:
        import os
        from pathlib import Path

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        name = self.cfg.model_name or "HuggingFaceTB/SmolLM2-135M"
        device = self.cfg.model_device or "cpu"
        hf_cfg = (self.cfg.model_params or {}).get("hf", {}) or {}
        raw_cfg = self.cfg.raw.get("model", {}) if isinstance(self.cfg.raw, dict) else {}
        hf_cfg = dict(raw_cfg.get("hf", {}) or hf_cfg)

        # 国内网络准备：镜像端点 + 可写缓存目录（本机默认 ~/.cache 可能只读）。
        endpoint = hf_cfg.get("endpoint") or os.environ.get("HF_ENDPOINT", "")
        if endpoint:
            os.environ.setdefault("HF_ENDPOINT", str(endpoint))
        hf_home = hf_cfg.get("hf_home") or os.environ.get("HF_HOME", "")
        if hf_home:
            path = Path(str(hf_home))
            if not path.is_absolute():
                path = Path(self.cfg.repo_root) / path
            path.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("HF_HOME", str(path))

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        # SmolLM2 等模型的 tokenizer 没有 pad_token，生成/批处理前必须补齐。
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype_name = str(raw_cfg.get("dtype", "float32"))
        dtype = getattr(torch, dtype_name, torch.float32)
        self.model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
        self.model.to(device)
        self.model.eval()
        # 注意：本机 POSIX semaphore 受限，训练/加载时不要使用 torch.compile，
        # DataLoader 的 num_workers 固定为 0（见 README「真实模式准备」）。
        self.device = device

    # -- 与 MockLM 对齐的公共接口 -------------------------------------------
    @property
    def rho_eff(self) -> float:
        return self.rho * self.dedup_factor * self.paraphrase_factor * self.continue_factor

    def loglik(self, text: str) -> float:
        """返回文本的平均对数似然（写入检测器需要的「伪似然」位置）。"""
        import torch
        tokens = self.tokenizer(text or "", return_tensors="pt").to(self.device)
        if tokens["input_ids"].shape[1] <= 1:
            return float("-inf")
        with torch.no_grad():
            out = self.model(**tokens, labels=tokens["input_ids"])
        return float(-out.loss)

    def generate(self, prompt: str, max_new_tokens: int = 32) -> str:
        """采样生成（供黑盒检测器使用）。"""
        import torch
        inputs = self.tokenizer(prompt or "", return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs, max_new_tokens=int(max_new_tokens), do_sample=True,
                temperature=max(1e-3, self.noise),
                pad_token_id=self.tokenizer.eos_token_id)
        text = self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)
        return text

    def answer(self, question: str, choices: list[str] | None = None) -> str:
        """问答：让模型续写，若给出候选则按对数似然选择最可能的候选。"""
        if not choices:
            return self.generate(question, max_new_tokens=16)
        scored = [(self.loglik(question + " " + c), c) for c in choices]
        scored.sort(key=lambda item: -item[0])
        return scored[0][1]

    def score_pair(self, public_text: str, private_text: str) -> float:
        """配对似然差（私有版 − 公开版）。"""
        return self.loglik(private_text) - self.loglik(public_text)

    def token_bit_rate(self, n_tokens: int) -> float:
        """对生成文本的每个词元计算哈希 bit，返回目标 bit 比例。

        真实模型路径下需要生成文本后逐词元哈希；这里为避免重复生成，直接用
        模型在固定提示上的首 token 分布计算“bit=1 的概率”，再按二项分布抽样。
        """
        import torch
        prompt = "凤尾鱼"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0, -1, :]
        probs = torch.softmax(logits, dim=-1)
        bit1 = 0.0
        for token_id, prob in enumerate(probs.tolist()):
            token = self.tokenizer.decode([token_id])
            if token and (hash(token) % 2 == 1):
                bit1 += prob
        bit1 = min(1.0, max(0.0, float(bit1)))
        k = sum(1 for _ in range(max(1, int(n_tokens))) if self.rng.random() < bit1)
        return k / float(max(1, int(n_tokens)))

    def with_attack(self, name: str):  # pragma: no cover - 可选路径
        from ..audit.attacks import apply_attack
        return apply_attack(self, name)

