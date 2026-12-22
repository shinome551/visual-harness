"""Model Profile: VLM ごとの座標系・入力リサイズ・API 機能差を吸収する。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class ResizeRule(BaseModel):
    # none: そのまま / max_side: 長辺を max_side 以下に / qwen: 28 の倍数かつ min/max pixels に揃える
    mode: Literal["none", "max_side", "qwen"] = "max_side"
    max_side: int = 1280
    factor: int = 28
    min_pixels: int = 56 * 56
    max_pixels: int = 1280 * 28 * 28


class ModelProfile(BaseModel):
    name: str
    coord_format: Literal["abs_resized", "norm1000", "norm1"]
    bbox_order: Literal["xyxy", "yxyx"] = "xyxy"
    bbox_key: str = "bbox_2d"  # プロンプトで要求するキー名（パーサは別名も受け付ける）
    resize: ResizeRule = Field(default_factory=ResizeRule)
    supports_multi_image: bool = True
    json_mode: bool = False
    extra_body: dict = Field(default_factory=dict)  # 例: 思考を切る reasoning_effort


def qwen_smart_resize(w: int, h: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """Qwen2.5-VL の smart_resize と同じ規則で (w, h) を返す。"""
    if max(h, w) / min(h, w) > 200:
        raise ValueError("aspect ratio too extreme")
    h_bar = max(factor, round(h / factor) * factor)
    w_bar = max(factor, round(w / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        h_bar = math.floor(h / beta / factor) * factor
        w_bar = math.floor(w / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        h_bar = math.ceil(h * beta / factor) * factor
        w_bar = math.ceil(w * beta / factor) * factor
    return w_bar, h_bar


def target_size(profile: ModelProfile, w: int, h: int) -> tuple[int, int]:
    r = profile.resize
    if r.mode == "none":
        return w, h
    if r.mode == "qwen":
        return qwen_smart_resize(w, h, r.factor, r.min_pixels, r.max_pixels)
    s = min(1.0, r.max_side / max(w, h))
    return max(1, round(w * s)), max(1, round(h * s))


def _scale(profile: ModelProfile, sent_w: int, sent_h: int, orig_w: int, orig_h: int) -> tuple[float, float]:
    """モデル座標 → 元画像ピクセルの倍率 (sx, sy)。"""
    if profile.coord_format == "abs_resized":
        return orig_w / sent_w, orig_h / sent_h
    if profile.coord_format == "norm1000":
        return orig_w / 1000.0, orig_h / 1000.0
    return float(orig_w), float(orig_h)


def to_pixel_bbox(profile: ModelProfile, raw, sent: tuple[int, int], orig: tuple[int, int]) -> list[float] | None:
    """モデル出力の bbox を元画像の xyxy ピクセル座標に変換する。不正なら None。"""
    try:
        a, b, c, d = (float(v) for v in raw)
    except (TypeError, ValueError):
        return None
    if profile.bbox_order == "yxyx":
        a, b, c, d = b, a, d, c
    sx, sy = _scale(profile, *sent, *orig)
    x1, x2 = sorted((a * sx, c * sx))
    y1, y2 = sorted((b * sy, d * sy))
    W, H = orig
    x1, x2 = min(max(x1, 0.0), W), min(max(x2, 0.0), W)
    y1, y2 = min(max(y1, 0.0), H), min(max(y2, 0.0), H)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return [x1, y1, x2, y2]


def to_pixel_point(profile: ModelProfile, raw, sent: tuple[int, int], orig: tuple[int, int]) -> list[float] | None:
    try:
        a, b = (float(v) for v in raw)
    except (TypeError, ValueError):
        return None
    if profile.bbox_order == "yxyx":  # yx 系モデルは点も [y, x]
        a, b = b, a
    sx, sy = _scale(profile, *sent, *orig)
    x, y = a * sx, b * sy
    if not (0 <= x <= orig[0] and 0 <= y <= orig[1]):
        return None
    return [x, y]


def describe_coords(profile: ModelProfile, sent: tuple[int, int]) -> str:
    """プロンプトに入れる座標系の説明。"""
    order = "[x_min, y_min, x_max, y_max]" if profile.bbox_order == "xyxy" else "[y_min, x_min, y_max, x_max]"
    if profile.coord_format == "abs_resized":
        unit = f"absolute pixel coordinates of this {sent[0]}x{sent[1]} image"
    elif profile.coord_format == "norm1000":
        unit = "integers normalized to 0-1000 relative to image width/height"
    else:
        unit = "floats normalized to 0-1 relative to image width/height"
    return f"{profile.bbox_key} is {order} in {unit}."


BUILTIN: dict[str, ModelProfile] = {
    p.name: p
    for p in [
        ModelProfile(
            name="qwen2.5-vl",
            coord_format="abs_resized",
            bbox_order="xyxy",
            resize=ResizeRule(mode="qwen"),
        ),
        ModelProfile(name="qwen3-vl", coord_format="norm1000", bbox_order="xyxy"),
        ModelProfile(name="gemini", coord_format="norm1000", bbox_order="yxyx", bbox_key="box_2d"),
        # Gemma 4: box_2d を [ymin, xmin, ymax, xmax] の 0-1000 で返す（実機で確認）
        ModelProfile(
            name="gemma4",
            coord_format="norm1000",
            bbox_order="yxyx",
            bbox_key="box_2d",
            supports_multi_image=True,
            extra_body={"reasoning_effort": "none"},
        ),
        ModelProfile(name="generic-norm1000", coord_format="norm1000", bbox_order="xyxy"),
    ]
}


def load_profiles(path: str | Path | None = None) -> dict[str, ModelProfile]:
    profiles = dict(BUILTIN)
    if path:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        items = data.get("profiles", data) if isinstance(data, dict) else data
        if isinstance(items, dict):
            items = [{"name": k, **v} for k, v in items.items()]
        for item in items:
            base = profiles.get(item.get("extends", ""))
            merged = {**(base.model_dump() if base else {}), **{k: v for k, v in item.items() if k != "extends"}}
            p = ModelProfile.model_validate(merged)
            profiles[p.name] = p
    return profiles


def from_pixel_bbox(profile: ModelProfile, bbox: list[float], sent: tuple[int, int], orig: tuple[int, int]) -> list[int | float]:
    """元画像 xyxy ピクセル → モデル座標（few-shot の正解や Set-of-Mark の説明に使う）。"""
    if profile.coord_format == "abs_resized":
        sx, sy = sent[0] / orig[0], sent[1] / orig[1]
        nd = 0
    elif profile.coord_format == "norm1000":
        sx, sy = 1000.0 / orig[0], 1000.0 / orig[1]
        nd = 0
    else:
        sx, sy = 1.0 / orig[0], 1.0 / orig[1]
        nd = 3
    x1, y1, x2, y2 = bbox
    v = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
    if profile.bbox_order == "yxyx":
        v = [v[1], v[0], v[3], v[2]]
    return [round(a, nd) if nd else int(round(a)) for a in v]
