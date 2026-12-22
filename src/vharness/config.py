"""プロジェクト設定（クラス・ポリシー・VLM/SAM 接続）。"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class ClassDef(BaseModel):
    name: str = Field(min_length=1)
    description: str = ""


class ExcludeDef(ClassDef):
    """マスクから差し引く補助クラス。occludes=True なら、差し引いた量を occluded の推定に使う。"""

    occludes: bool = True


PERSON = ExcludeDef(name="person", description="any person")
TACK = ExcludeDef(name="tack", description="saddle, saddle cloth, bridle, reins, blanket", occludes=False)


class Policy(BaseModel):
    include_tack: bool = True  # false なら馬具を検出して差し引く
    include_rider: bool = False  # false なら人を検出して差し引く
    min_visible_ratio: float = 0.0
    extra_instructions: str = ""
    exclude: list[ExcludeDef] = Field(default_factory=list)  # 任意の除外クラス（例: fence）


class VLMSettings(BaseModel):
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "gemma4:e4b"
    profile: str = "gemma4"
    api_key: str | None = None  # None なら環境変数 VH_API_KEY / OPENAI_API_KEY
    temperature: float = 0.0
    max_tokens: int = 4096
    timeout_s: float = 300.0


class SAMSettings(BaseModel):
    model: str = "facebook/sam2.1-hiera-small"
    device: str = "auto"
    cache_size: int = 8
    # VLM の bbox は狭めに出がち。マスクが bbox の辺に接していたらその辺を広げて再推論する
    box_expand_iters: int = 3
    box_expand_ratio: float = 0.2
    edge_touch_ratio: float = 0.04  # 辺の長さに対するマスク接触画素の割合
    min_growth_ratio: float = 0.01  # 拡張後のマスクが元 box の外にこの割合以上伸びたら採用


class PostprocessSettings(BaseModel):
    exclusive: bool = True  # インスタンス間の重なりを排他化
    dup_keep_ratio: float = 0.4  # 排他化後に元面積のこの割合未満しか残らない個体は重複検出として除く
    min_component_ratio: float = 0.02  # 最大成分に対するこの割合未満の連結成分を除去
    min_component_px: int = 64
    max_hole_px: int = 400  # これ以下の面積の穴を埋める
    truncation_margin_px: int = 2
    occluded_loss_ratio: float = 0.03  # 他個体・除外クラスにこの割合以上削られたら occluded とする
    contact_ratio: float = 0.03  # 輪郭のこの割合以上が手前の物体に接していたら occluded とする（0 で無効）
    contact_band_ratio: float = 0.004  # 接触判定の帯幅（画像対角線に対する比）
    front_margin_ratio: float = 0.005  # 下端がこの割合（画像高さ比）以上下にある物体を手前とみなす


class MemorySettings(BaseModel):
    max_examples: int = 2  # few-shot に使う承認済み画像の最大枚数（K）
    use_guidelines: bool = True
    max_guideline_proposals: int = 3


class ProjectConfig(BaseModel):
    classes: list[ClassDef] = Field(default_factory=lambda: [ClassDef(name="horse", description="馬。仔馬も含む")])
    policy: Policy = Field(default_factory=Policy)
    attributes: list[str] = Field(default_factory=lambda: ["occluded", "truncated", "iscrowd"])
    vlm: VLMSettings = Field(default_factory=VLMSettings)
    sam: SAMSettings = Field(default_factory=SAMSettings)
    postprocess: PostprocessSettings = Field(default_factory=PostprocessSettings)
    memory: MemorySettings = Field(default_factory=MemorySettings)
    profiles_file: str | None = None  # 追加の Model Profile YAML

    @property
    def class_names(self) -> list[str]:
        return [c.name for c in self.classes]

    @property
    def aux_defs(self) -> list[ExcludeDef]:
        """差し引き用に検出する補助クラス（対象クラスと同名のものは除く）。"""
        defs = []
        if not self.policy.include_rider:
            defs.append(PERSON)
        if not self.policy.include_tack:
            defs.append(TACK)
        defs += self.policy.exclude
        seen = set(self.class_names)
        out = []
        for d in defs:
            if d.name not in seen:
                seen.add(d.name)
                out.append(d)
        return out

    @property
    def aux_classes(self) -> list[str]:
        return [d.name for d in self.aux_defs]

    @property
    def occluding_aux(self) -> set[str]:
        return {d.name for d in self.aux_defs if d.occludes}

    @classmethod
    def from_yaml_text(cls, text: str) -> "ProjectConfig":
        return cls.model_validate(yaml.safe_load(text) or {})

    @classmethod
    def load(cls, path: str | Path | None) -> "ProjectConfig":
        if path is None:
            return cls()
        return cls.from_yaml_text(Path(path).read_text(encoding="utf-8"))

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(), allow_unicode=True, sort_keys=False)
