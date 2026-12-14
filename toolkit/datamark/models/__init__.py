# -*- coding: utf-8 -*-
"""模型构建：模拟模式（默认）与可选的本地 HF / 黑盒 API 模式。

* :class:`SuspectModel`：对「可疑模型」的统一包装，字段 ``kind`` / ``access`` /
  ``exposure`` 与书稿 2.5.3 对应；
* :func:`build_model`：按配置构建模型。``kind="mock"`` 时返回纯标准库的
  :class:`datamark.models.mock.MockLM`，``kind="hf"`` / ``"api"`` 时按需导入
  可选模块（未安装依赖会给出中文错误提示，不影响默认路径）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .mock import MockLM


class ModelBuildError(RuntimeError):
    """模型构建失败（例如可选依赖未安装）。"""


@dataclass
class SuspectModel:
    """可疑模型包装。

    :param kind: ``mock`` / ``hf`` / ``api``。
    :param access: 检测时可用的访问假设（``white-box`` / ``gray-box`` /
        ``black-box``）。模拟模型默认白盒；黑盒 API 只有问答接口。
    :param exposure: 实际用于训练（被暴露）的带水印文档 id 列表。
    :param model: 底层模型对象（MockLM / HFLocalModel / APIModel）。
    :param rho: 数据暴露比例 ρ（= 带水印文档数 / 总文档数）。
    :param attacks: 已施加的清洗攻击列表。
    """

    kind: str
    access: str
    exposure: list[str] = field(default_factory=list)
    model: Any = field(default=None, repr=False)
    rho: float = 0.0
    attacks: list = field(default_factory=list)

    @property
    def exposure_count(self) -> int:
        """暴露文档数。"""
        return len(self.exposure)

    def with_attack(self, name: str) -> "SuspectModel":
        """对可疑模型施加减速攻击（就地修改并返回自身）。"""
        from ..audit.attacks import apply_to_suspect
        return apply_to_suspect(self, name)


def build_model(cfg, wm, manifest: dict, lm, *, mode: str | None = None,
                exposure_ids: list[str] | None = None,
                rho: float | None = None, seed: int | None = None,
                access: str | None = None) -> SuspectModel:
    """按配置构建可疑模型。

    :param cfg: :class:`datamark.config.DataMarkConfig`。
    :param wm: :class:`datamark.pipeline.WatermarkedDataset`（提供 docs 与暴露信息）。
    :param manifest: 完整水印清单（各方法片段）。
    :param lm: bigram 语言模型（模拟模式下的似然基线）。
    :param mode: 覆盖配置中的 ``model.kind``。
    :param exposure_ids: 显式指定训练暴露的文档 id；None 表示取全部带水印文档。
    :param rho: 覆盖数据暴露比例 ρ；None 时按暴露文档数/总文档数计算。
    :param seed: 覆盖随机种子（默认由 cfg.seed 派生）。
    :param access: 覆盖访问假设。
    :returns: :class:`SuspectModel`。
    """
    kind = (mode or cfg.model_kind or "mock").lower()
    if kind == "sim":
        kind = "mock"
    base_seed = cfg.seed if seed is None else int(seed)
    docs = list(wm.docs)
    watermarked_ids = [d["doc_id"] for d in docs if d.get("watermarked")]
    exposed = set(watermarked_ids if exposure_ids is None else exposure_ids)
    total = max(1, len(docs))
    rho_value = (len(exposed) / total) if rho is None else float(rho)

    if kind == "mock":
        from ..config import derive_seed
        model = build_mock_lm(cfg, manifest, lm, base_seed=base_seed,
                              rho=rho_value, memorized=exposed)
        model.access = access or "white-box"
        return SuspectModel(kind="mock", access=model.access,
                            exposure=sorted(exposed), model=model,
                            rho=rho_value)
    if kind == "hf":
        from .hf_local import HFLocalModel, is_available
        if not is_available():
            raise ModelBuildError(
                "本地 HF 模式需要 torch/transformers：pip install -e .[real]。"
                "默认模拟模式（configs/fugu_sim.json）无需任何依赖。")
        model = HFLocalModel(cfg, seed=base_seed, memorized=exposed)
        return SuspectModel(kind="hf", access=access or "white-box",
                            exposure=sorted(exposed), model=model, rho=rho_value)
    if kind == "api":
        from .api import APIModel
        model = APIModel(cfg)
        return SuspectModel(kind="api", access=access or "black-box",
                            exposure=sorted(exposed), model=model, rho=rho_value)
    raise ModelBuildError(f"未知模型类型：{kind}（可选 mock / hf / api）")


def build_mock_lm(cfg, manifest: dict, lm, *, base_seed: int,
                  rho: float, memorized: set) -> MockLM:
    """从水印清单把所有方法的「模型侧知识」注册到 :class:`MockLM`。

    这是「模拟训练」的核心：清单记录了数据里嵌了什么，这里决定模型记住多少。
    """
    from ..config import derive_seed
    canary = manifest.get("canary_memory", {}) or {}
    version = manifest.get("version_pair", {}) or {}
    knowledge = manifest.get("fictitious_knowledge", {}) or {}
    trigger = manifest.get("trigger_behavior", {}) or {}
    inctx = manifest.get("in_context", {}) or {}
    rag = manifest.get("rag_canary", {}) or {}

    private_texts: dict[str, tuple[str, str]] = {}
    for pair in canary.get("pairs", []):
        private_texts[pair["text"]] = (pair["doc_id"], pair["control"])

    version_pairs: dict[str, tuple[str, str]] = {}
    for pair in version.get("pairs", []):
        version_pairs[pair["private_text"]] = (pair["doc_id"], pair["public_text"])

    facts: list[dict] = []
    for fact in knowledge.get("facts", []):
        facts.append(dict(fact))
    for fact in rag.get("facts", []):
        item = dict(fact)
        item["rag"] = True
        facts.append(item)

    triggers = [dict(t) for t in trigger.get("triggers", [])]

    marker = inctx.get("marker")
    marker_docs = list(inctx.get("docs", []))

    return MockLM(
        seed=derive_seed(base_seed, "mock-model", sorted(memorized), rho),
        memory_strength=cfg.memory_strength,
        noise=cfg.noise,
        rho=rho,
        memorized=set(memorized),
        lm=lm,
        private_texts=private_texts,
        version_pairs=version_pairs,
        facts=facts,
        triggers=triggers,
        marker=marker,
        marker_docs=marker_docs,
    )
