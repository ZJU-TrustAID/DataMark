# -*- coding: utf-8 -*-
"""【可选】OpenAI 兼容黑盒 API 适配（L2 模式）。

只有配置 ``model.kind = "api"`` 时才会用到；默认模拟模式不会导入。黑盒模式
只能使用「问答 / 生成」类检测器（虚构知识、触发行为、上下文水印、RAG 金丝雀），
白盒/灰盒检测器（记忆似然、版本对照、词元统计）会因拿不到分数而失效——这正是
教材 2.5 想让读者体会的「访问假设决定方法可用性」。

环境变量：

* ``DATAMARK_API_BASE``：如 ``https://api.example.com/v1``；
* ``DATAMARK_API_KEY``：API 密钥；
* ``DATAMARK_API_MODEL``：模型名（默认读配置 ``model.name``）。

注意：``urllib`` 只用于可选的联网路径，默认路径完全离线。
"""

from __future__ import annotations

import json
import os
import random
import urllib.error
import urllib.request


class APIModel:
    """OpenAI 兼容 ``/chat/completions`` 接口的最小客户端。"""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.base_url = os.environ.get("DATAMARK_API_BASE", "").rstrip("/")
        self.api_key = os.environ.get("DATAMARK_API_KEY", "")
        self.model = os.environ.get("DATAMARK_API_MODEL", cfg.model_name)
        self.access = "black-box"
        self.memory_strength = float(cfg.model_params.get("memory_strength", 1.0))
        self.noise = float(cfg.model_params.get("noise", 0.35))
        self.rho = 0.5
        self.dedup_factor = 1.0
        self.paraphrase_factor = 1.0
        self.continue_factor = 1.0
        self.rng = random.Random(int(cfg.seed))
        if not self.base_url:
            raise RuntimeError(
                "API 模式需要设置环境变量 DATAMARK_API_BASE（默认模拟模式无需联网）")

    @property
    def rho_eff(self) -> float:
        return self.rho * self.dedup_factor * self.paraphrase_factor * self.continue_factor

    # -- HTTP --------------------------------------------------------------
    def _chat(self, messages: list[dict], temperature: float = 0.7) -> str:
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": max(0.0, float(temperature)),
            "max_tokens": 128,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=payload,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:  # nosec - 可选路径
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(f"黑盒 API 调用失败：{exc}") from exc
        return data["choices"][0]["message"]["content"]

    # -- 与 MockLM 对齐的公共接口 -------------------------------------------
    def generate(self, prompt: str, max_new_tokens: int = 32) -> str:
        del max_new_tokens
        return self._chat([{"role": "user", "content": prompt}])

    def answer(self, question: str, choices: list[str] | None = None) -> str:
        if choices:
            prompt = question + "\n候选答案：" + " / ".join(choices) + "\n只回答其中一个候选。"
            reply = self._chat([{"role": "user", "content": prompt}], temperature=0.0)
            for choice in choices:
                if choice in reply:
                    return choice
            return reply.strip()
        return self._chat([{"role": "user", "content": question}])

    def loglik(self, text: str) -> float:
        """黑盒接口没有 logits，用「模型自评困惑度」的文本代理值替代。"""
        prompt = f"请只输出下面文本的困惑度数字：\n{text}"
        reply = self._chat([{"role": "user", "content": prompt}], temperature=0.0)
        try:
            return -float("".join(ch for ch in reply if ch.isdigit() or ch == "."))
        except ValueError:
            return float("nan")

    def score_pair(self, public_text: str, private_text: str) -> float:
        return self.loglik(private_text) - self.loglik(public_text)

    def token_bit_rate(self, n_tokens: int) -> float:
        raise RuntimeError("黑盒 API 模式无法进行 token 级 bit 统计（灰盒方法不可用）")

    def with_attack(self, name: str):  # pragma: no cover - 可选路径
        from ..audit.attacks import apply_attack
        return apply_attack(self, name)
