"""検出プロンプトの組み立て。

小型 VLM（Gemma 4 E4B など）は長い system プロンプトで再現率が落ちるため（実測: 4 頭→2〜3 頭）、
指示は短くまとめて画像の直後に user テキストとして渡す。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..config import ProjectConfig
from .profiles import ModelProfile, describe_coords


@dataclass
class FewShotExample:
    """L3 の例示: 承認済み画像と正解 bbox（モデル座標系に変換済みの JSON 文字列）。"""

    image_jpeg: bytes | None
    answer_json: str
    sent_size: tuple[int, int] = (1000, 1000)
    summary: str = ""
    image_id: int | None = None


@dataclass
class PromptContext:
    guidelines: list[str] = field(default_factory=list)
    examples: list[FewShotExample] = field(default_factory=list)


def _targets(cfg: ProjectConfig, include_aux: bool) -> str:
    defs = list(cfg.classes) + (cfg.aux_defs if include_aux else [])
    return ", ".join(f"{c.name} ({c.description})" if c.description else c.name for c in defs)


def detection_prompt(
    cfg: ProjectConfig, profile: ModelProfile, sent: tuple[int, int], ctx: PromptContext, include_aux: bool = True
) -> str:
    """include_aux=False は few-shot 例示のターン用（例示の正解には補助クラスが無いため）。"""
    p = cfg.policy
    aux = cfg.aux_classes if include_aux else []
    labels = cfg.class_names + aux
    lines = [
        f"Detect every individual of: {_targets(cfg, include_aux)}. Include small, background, partially hidden and cut-off individuals.",
    ]
    whole = "the whole animal including head, legs and tail"
    lines.append(f"Each box must enclose {whole}{' and its tack' if p.include_tack else ''}.")
    # 文面の小さな差で Gemma 4 E4B の検出数が大きく変わる（実測 5 頭→3 頭）ので、既定（person のみ）の文面は固定する
    if "person" in aux:
        lines.append("People are separate objects, never part of an animal.")
    others = [a for a in aux if a != "person"]
    if others:
        lines.append(f"{', '.join(others)}: report separately, never as part of an animal.")
    if p.min_visible_ratio > 0:
        lines.append(f"Skip individuals with less than {int(p.min_visible_ratio * 100)}% visible.")
    if p.extra_instructions.strip():
        lines.append(p.extra_instructions.strip())
    if ctx.examples and not profile.supports_multi_image:
        lines += [e.summary for e in ctx.examples if e.summary]
    keys = f'"label", "{profile.bbox_key}", "occluded"'
    fmt = f'{{"objects": [{{{keys}}}, ...]}}' if profile.json_mode else f"JSON list of {{{keys}}}"
    lines.append(f"Return {fmt}. label is one of {labels}. {describe_coords(profile, sent)}")
    # ガイドラインは末尾に置く（Gemma 4 E4B の実測: 先頭 2〜3 頭 / 中間 4 頭 / 末尾 5 頭、無し 6 頭）
    lines += [f"Also: {g.strip()}" for g in ctx.guidelines]
    return "\n".join(lines)
