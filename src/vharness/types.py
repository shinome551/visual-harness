from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Detection:
    """VLM 検出 1 件（元画像ピクセル座標、xyxy）。"""

    label: str
    bbox: list[float]
    point: list[float] | None = None
    occluded: bool | None = None
    note: str | None = None


@dataclass
class Instance:
    label: str
    bbox: list[float]  # マスクの外接矩形（xyxy）。マスクが空なら検出 bbox
    mask: np.ndarray  # bool HxW
    score: float
    source: str = "vlm"
    attrs: dict = field(default_factory=dict)
    sam_prompt: dict = field(default_factory=dict)  # {"box": [...], "points": [[x,y]], "labels": [1|0]}
    aux: bool = False  # 差し引き用の補助クラス（出力しない）
