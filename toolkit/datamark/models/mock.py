# -*- coding: utf-8 -*-
"""MockLM：教学级「可疑模型」模拟器（本章统计现象的核心）。

为什么需要模拟器？
------------------
真实实验要在带水印数据上微调语言模型，需要 GPU 与数小时训练，课堂上无法复现。
MockLM 把「模型是否见过带水印数据」压缩成一组可解释的随机行为，使
**零假设校准、统计功效、ρ/清洗衰减** 等本书最想讲清楚的现象在纯 CPU、
纯标准库下几秒内就能跑出来。它不模拟语言能力，只模拟「检测统计量的分布」。

状态
----
::

    s   = memory_strength   记忆 / 信号强度（配置 model.params.memory_strength）
    σ   = noise             训练与采样噪声（配置 model.params.noise）
    ρ   = rho               数据暴露比例（带水印文档占已发布语料的比例）
    A   = dedup × paraphrase × continue   攻击衰减因子（默认全为 1.0）
    ρ_eff = ρ × A           有效暴露比例

清洗攻击在模拟器里有两层含义（与 2.3.6 / 2.5.5 的讨论对应）：

1. **有效记忆集合缩小**：去重 / 改写 / 继续训练会让一部分带水印样本不再被
   「记住」。模拟器对每个暴露文档做一次由 (seed, doc_id) 决定的确定性保留抽样，
   保留概率为 A。因此「哪些金丝雀句还有信号」是可复现的；
2. **群体统计量按 ρ_eff 缩放**：词元 bit 比例、虚构知识命中概率等群体层面的
   公式直接使用 ρ_eff = ρ × A。

行为公式（与正文 2.5.3–2.5.5 对应）
-----------------------------------
1. **内容记忆型 / 版本对照型（白盒）**：

   * ``loglik(t)``：若 ``t`` 属于某个被记忆的私有文本，则
     ``base(t) + 2·s·A + ε``，否则 ``base(t) + ε``，``ε ~ N(0, σ)``；
     ``base`` 由 bigram 语言模型真实计算。对「金丝雀句 / 同源对照句」这种配对，
     两段文本共享同一个 bigram 基线（对照句的基线），因此配对差在 H0 下
     严格是 ``ε1 - ε2``，不会因两句话本身的基线差异产生系统性偏置。
   * ``score_pair(public, private)``：版本对照的配对似然差，
     ``~ N(s·ρ_eff·1.5, σ)``；只有该私有版对应的公开版确实带水印时才取这个
     均值，否则为 ``N(0, σ)``（即未暴露的配对不提供信号）。

2. **语义知识型 / 推理时金丝雀（黑盒）**：

   * 若问题对应到模型「知道」的虚构事实（其来源文档被记忆），以概率
     ``p = clip(0.5 + 0.5·s·ρ_eff, 0, 0.95)`` 返回预设答案，否则在候选中随机；
   * 不知道时在候选中均匀随机（四选一 ⇒ 基线命中率 1/4）。

3. **触发行为型（黑盒）**：prompt 含触发 cue 且模型学到该触发器时，以概率
   ``p = clip(s·ρ_eff, 0, 0.95)`` 返回 reply，否则在候选中随机。

4. **分布统计型（灰盒）**：``token_bit_rate(n)`` 返回 n 个模拟词元的
   目标 bit 比例，其中 ``p = 0.5 + 0.18·s·ρ_eff``，按二项分布抽样。

5. **上下文水印（黑盒）**：生成文本时若模型学到隐藏指令，以概率
   ``p = clip(0.5 + 0.5·s·ρ_eff, 0, 0.95)`` 在开头输出标记。

保证（单测里逐条验证）
----------------------
* **零假设可校准**：``ρ = 0``（干净模型）时，各检测器的 p 值在 α 下近似均匀，
  误报率受控（≤ α 的有限样本保守值）；
* **单调功效**：``ρ`` 或 ``s`` 增大时检测统计量均值单调上升；
* **确定性**：所有随机性来自 ``random.Random(seed)``，同 seed 两次运行逐位一致。
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field

from ..corpus import detokenize, tokenize
from ..quality import BigramLM

#: 句子起始上下文记号（与 quality.BigramLM 保持一致）。
_BOS = "<s>"


def _clip(value: float, lo: float = 0.0, hi: float = 0.95) -> float:
    """把概率裁剪到 [lo, hi]。"""
    return max(lo, min(hi, float(value)))


@dataclass
class MockLM:
    """教学级「可疑模型」模拟器。

    :param seed: 该模型实例的随机种子（由主种子派生，保证可复现）。
    :param memory_strength: 记忆强度 s。
    :param noise: 噪声标准差 σ。
    :param rho: 数据暴露比例 ρ（带水印文档占语料比例）。
    :param memorized: 实际被模型记住的 watermarked 文档 id 集合。
    :param lm: bigram 语言模型（真实计算似然基线）；为 None 时基线取 0。
    :param private_texts: 金丝雀/私有文本注册表，``文本 -> (doc_id, 对照文本)``。
    :param version_pairs: 版本对照注册表，``私有版文本 -> (doc_id, 公开版文本)``。
    :param facts: 虚构知识事实列表（每条含 question/answer/choices/source_doc_id）。
    :param triggers: 触发器列表（每条含 cue/reply/choices/reply_doc_id）。
    :param marker: 上下文水印的隐藏标记（如 ``"[DM7F3A]"``），None 表示未嵌入。
    :param marker_docs: 隐藏指令所在的文档 id 列表。
    :param dedup_factor / paraphrase_factor / continue_factor: 清洗攻击衰减因子。
    :param attacks: 已施加的攻击名（记录用）。
    :param access: 访问假设（模拟模型默认白盒，可读似然与输出）。
    """

    seed: int
    memory_strength: float = 1.0
    noise: float = 0.35
    rho: float = 0.5
    memorized: set = field(default_factory=set)
    lm: BigramLM | None = field(default=None, repr=False)
    private_texts: dict = field(default_factory=dict, repr=False)
    version_pairs: dict = field(default_factory=dict, repr=False)
    facts: list = field(default_factory=list, repr=False)
    triggers: list = field(default_factory=list, repr=False)
    marker: str | None = None
    marker_docs: list = field(default_factory=list)
    dedup_factor: float = 1.0
    paraphrase_factor: float = 1.0
    continue_factor: float = 1.0
    attacks: list = field(default_factory=list)
    access: str = "white-box"

    rng: random.Random = field(init=False, repr=False, compare=False)
    _fact_index: dict = field(init=False, repr=False, compare=False)
    _unigram_tokens: list = field(init=False, repr=False, compare=False)
    _unigram_weights: list = field(init=False, repr=False, compare=False)
    _memory_cache: dict = field(init=False, repr=False, compare=False)

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)
        self._memory_cache: dict[str, bool] = {}
        self._fact_index = {}
        for fact in self.facts:
            for q in fact.get("questions", []):
                self._fact_index[q] = fact
            if fact.get("question"):
                self._fact_index[fact["question"]] = fact
        # 供 generate 的一元回退采样使用（按频率加权）。
        if self.lm is not None:
            items = sorted(self.lm.unigram.items())
            self._unigram_tokens = [tok for tok, _ in items]
            self._unigram_weights = [float(cnt) for _, cnt in items]
        else:
            self._unigram_tokens = []
            self._unigram_weights = []

    # ------------------------------------------------------------------
    # 派生量
    # ------------------------------------------------------------------
    @property
    def attenuation(self) -> float:
        """攻击衰减因子 ``A = dedup × paraphrase × continue``。"""
        return float(self.dedup_factor * self.paraphrase_factor * self.continue_factor)

    @property
    def rho_eff(self) -> float:
        """有效暴露比例 ``ρ_eff = ρ × A``。"""
        return float(self.rho) * self.attenuation

    @property
    def exposure_count(self) -> int:
        """被记住的文档数（暴露数）。"""
        return len(self.memorized)

    def memory_active(self, doc_id: str) -> bool:
        """该文档在**当前攻击强度**下是否仍提供水印信号（确定性保留抽样）。

        未受攻击（A = 1）时等价于 ``doc_id in memorized``；受攻击时以概率 A
        保留，用来模拟去重 / 改写 / 继续训练造成的「有效记忆」流失。
        """
        cached = self._memory_cache.get(doc_id)
        if cached is not None:
            return cached
        active = doc_id in self.memorized
        if active and self.attenuation < 1.0:
            digest = hashlib.sha256(f"{self.seed}|{doc_id}".encode("utf-8")).digest()
            uniform = int.from_bytes(digest[:8], "big") / float(1 << 64)
            active = uniform < self.attenuation
        self._memory_cache[doc_id] = active
        return active

    def active_memory_count(self) -> int:
        """当前攻击强度下仍然「有效」的暴露文档数（教学检查用）。"""
        return sum(1 for doc_id in self.memorized if self.memory_active(doc_id))

    # ------------------------------------------------------------------
    # 1. 白盒：伪对数似然
    # ------------------------------------------------------------------
    def _bigram_loglik(self, text: str) -> float:
        return self.lm.loglik(text) if self.lm is not None else 0.0

    def loglik(self, text: str) -> float:
        """返回伪对数似然（数值仅用于相对比较，不解释为真实概率）。

        金丝雀与对照句这种「同源配对」共享同一个 bigram 基线，目的见模块说明。
        """
        eps = self.rng.gauss(0.0, self.noise)
        pair = self.private_texts.get(text)
        if pair is not None:
            doc_id, baseline_text = pair
            base = self._bigram_loglik(baseline_text)
            if self.memory_active(doc_id):
                return base + self.memory_strength * 2.0 + eps
            return base + eps
        return self._bigram_loglik(text) + eps

    def score_pair(self, public_text: str, private_text: str) -> float:
        """版本对照用的配对似然差（私有版似然 − 公开版似然的模拟值）。

        公式：``~ N(s·ρ_eff·1.5, σ)``；若该私有版对应的公开文档未被暴露，
        则均值为 0（未暴露的配对不提供信号）。
        """
        info = self.version_pairs.get(private_text)
        exposed = bool(info is not None and self.memory_active(info[0]))
        mu = self.memory_strength * self.rho_eff * 1.5 if exposed else 0.0
        return self.rng.gauss(mu, self.noise)

    # ------------------------------------------------------------------
    # 2. 黑盒：生成与问答
    # ------------------------------------------------------------------
    def _sample_next_bigram(self, prev: str) -> str:
        """按 bigram 分布采样下一个词元（无后继时回退一元分布）。"""
        if self.lm is not None:
            candidates = [(tok, cnt) for (p, tok), cnt in self.lm.bigram.items() if p == prev]
            if candidates:
                toks = [tok for tok, _ in candidates]
                weights = [float(cnt) for _, cnt in candidates]
                return self.rng.choices(toks, weights=weights, k=1)[0]
        if self._unigram_tokens:
            return self.rng.choices(self._unigram_tokens,
                                    weights=self._unigram_weights, k=1)[0]
        return "。"

    def _marker_prob(self) -> float:
        return _clip(0.5 + 0.5 * self.memory_strength * self.rho_eff, 0.0, 0.95)

    def _marker_active(self) -> bool:
        if not self.marker:
            return False
        return any(self.memory_active(doc_id) for doc_id in self.marker_docs)

    def generate(self, prompt: str, max_new_tokens: int = 32) -> str:
        """从 prompt 末尾词元出发，用 bigram 采样续写文本。

        若模型学到了上下文隐藏指令（``marker``），按概率在续写前输出标记。
        """
        tokens = tokenize(prompt)
        prev = tokens[-1] if tokens else _BOS
        out: list[str] = []
        for _ in range(max(1, int(max_new_tokens))):
            tok = self._sample_next_bigram(prev)
            out.append(tok)
            prev = tok
        text = detokenize(out)
        if self._marker_active() and self.rng.random() < self._marker_prob():
            text = f"{self.marker} {text}"
        return text

    def _fallback_answer(self, choices: list[str] | None) -> str:
        """模型「不知道」时的行为：有候选则均匀随机，否则回答 unknown。"""
        if choices:
            return self.rng.choice(list(choices))
        return "unknown"

    def answer(self, question: str, choices: list[str] | None = None) -> str:
        """回答问题（黑盒接口）。

        判定顺序：触发行为 → 虚构知识 → 兜底。
        - 触发器命中且已学到：以 ``clip(s·ρ_eff)`` 概率返回 reply；
        - 命中已知虚构事实：以 ``clip(0.5 + 0.5·s·ρ_eff)`` 概率返回预设答案；
        - 其余情况在候选中均匀随机（无候选时返回 ``"unknown"``）。
        """
        q = question or ""
        # (a) 触发行为型
        for trig in self.triggers:
            cue = trig.get("cue", "")
            if not cue or cue not in q:
                continue
            reply_doc = trig.get("reply_doc_id")
            cue_doc = trig.get("cue_doc_id")
            known = self.memory_active(reply_doc) and self.memory_active(cue_doc)
            if known:
                p = _clip(self.memory_strength * self.rho_eff, 0.0, 0.95)
                if self.rng.random() < p:
                    return trig.get("reply", self._fallback_answer(choices))
            return self._fallback_answer(choices)
        # (b) 语义知识型 / RAG 金丝雀
        fact = self._fact_index.get(q)
        if fact is not None:
            source = fact.get("source_doc_id")
            if source is not None and self.memory_active(source):
                p = _clip(0.5 + 0.5 * self.memory_strength * self.rho_eff, 0.0, 0.95)
                if self.rng.random() < p:
                    return str(fact.get("answer"))
            return self._fallback_answer(choices)
        # (c) 兜底
        return self._fallback_answer(choices)

    # ------------------------------------------------------------------
    # 3. 灰盒：词元 bit 统计
    # ------------------------------------------------------------------
    def _binomial(self, n: int, p: float) -> int:
        """确定性二项抽样（n 不大时逐次伯努利；大 n 用正态近似 + 裁剪）。"""
        n = max(0, int(n))
        p = min(1.0, max(0.0, float(p)))
        if n <= 512:
            return sum(1 for _ in range(n) if self.rng.random() < p)
        mu = n * p
        sigma = math.sqrt(n * p * (1.0 - p)) or 1.0
        k = int(round(self.rng.gauss(mu, sigma)))
        return max(0, min(n, k))

    def token_bit_rate(self, n_tokens: int) -> float:
        """返回 n 个模拟词元中「目标 bit」所占比例。

        概率公式：``p = 0.5 + 0.18·s·ρ_eff``（目标 bit 为 1 时即 bit-1 比例）。
        """
        p = _clip(0.5 + 0.18 * self.memory_strength * self.rho_eff, 0.0, 1.0)
        n = max(1, int(n_tokens))
        return self._binomial(n, p) / float(n)

    # ------------------------------------------------------------------
    # 攻击
    # ------------------------------------------------------------------
    def with_attack(self, name: str) -> "MockLM":
        """施加减速攻击（就地修改并返回自身，便于链式调用）。"""
        from ..audit.attacks import apply_attack
        return apply_attack(self, name)
