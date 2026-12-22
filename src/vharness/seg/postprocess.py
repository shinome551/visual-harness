"""マスク後処理: 補助クラスの差し引き、排他化、小成分除去・穴埋め、属性推定。"""

from __future__ import annotations

import cv2
import numpy as np

from ..config import PostprocessSettings
from ..types import Instance


def clean_mask(mask: np.ndarray, s: PostprocessSettings) -> np.ndarray:
    """小成分除去と穴埋め。高解像度画像でも速いよう、マスクの外接矩形内だけ処理する。"""
    rows = np.flatnonzero(mask.any(axis=1))
    if len(rows) == 0:
        return mask.copy()
    cols = np.flatnonzero(mask.any(axis=0))
    y1, y2, x1, x2 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    out = np.zeros_like(mask, dtype=bool)
    out[y1:y2, x1:x2] = _clean(mask[y1:y2, x1:x2], s)
    return out


def _clean(mask: np.ndarray, s: PostprocessSettings) -> np.ndarray:
    m = mask.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        thr = max(s.min_component_px, areas.max() * s.min_component_ratio)
        keep = np.zeros(n, bool)
        keep[1:] = areas >= thr
        m = keep[lab].astype(np.uint8)
    if s.max_hole_px > 0:
        inv = (1 - m).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        # 切り出し領域の端に接する背景成分は穴ではない（外側とつながっている）
        H, W = m.shape
        x, y, w, h, a = (stats[:, k] for k in range(5))
        touches = (x == 0) | (y == 0) | (x + w == W) | (y + h == H)
        fill = (a <= s.max_hole_px) & ~touches
        fill[0] = False
        if fill.any():
            m[fill[lab]] = 1
    return m.astype(bool)


def mask_bbox(mask: np.ndarray) -> list[float] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def _box_overlap(a: list[float], b: list[float]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def subtract_aux(instances: list[Instance]) -> None:
    """補助クラス（騎手など）のマスクを、重なる対象インスタンスから差し引く。"""
    aux = [i for i in instances if i.aux]
    for inst in instances:
        if inst.aux:
            continue
        for a in aux:
            if _box_overlap(inst.bbox, a.bbox):
                inst.mask &= ~a.mask


def make_exclusive(instances: list[Instance]) -> None:
    """重なった画素をスコアの高いインスタンスに割り当てる（補助クラスは対象外）。"""
    targets = sorted((i for i in instances if not i.aux), key=lambda i: -i.score)
    if len(targets) < 2:
        return
    taken = np.zeros_like(targets[0].mask)
    for inst in targets:
        inst.mask &= ~taken
        taken |= inst.mask


def is_truncated(bbox: list[float], size: tuple[int, int], margin: int) -> bool:
    W, H = size
    x1, y1, x2, y2 = bbox
    return x1 <= margin or y1 <= margin or x2 >= W - margin or y2 >= H - margin


def finalize(instances: list[Instance], size: tuple[int, int], s: PostprocessSettings) -> list[Instance]:
    """差し引き → 排他化 → 清掃 → bbox/属性の更新。補助クラスと空マスクは除いて返す。"""
    subtract_aux(instances)
    before = {id(i): int(i.mask.sum()) for i in instances}
    if s.exclusive:
        make_exclusive(instances)
    out = []
    for inst in instances:
        if inst.aux:
            continue
        if before[id(inst)] and inst.mask.sum() < s.dup_keep_ratio * before[id(inst)]:
            continue
        inst.mask = clean_mask(inst.mask, s)
        bb = mask_bbox(inst.mask)
        if bb is None:
            continue
        inst.bbox = bb
        inst.attrs.setdefault("truncated", is_truncated(bb, size, s.truncation_margin_px))
        inst.attrs.setdefault("iscrowd", False)
        out.append(inst)
    return out


def touching_sides(mask: np.ndarray, box: list[float], size: tuple[int, int], ratio: float) -> list[str]:
    """マスクが box の辺（画像端を除く）に接している辺を返す。"""
    W, H = size
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return []
    # SAM は box の辺の数 px 手前で止まるので、辺から一定幅の帯で最も被覆率の高い行/列を見る
    bw = max(2, int(0.03 * (x2 - x1)))
    bh = max(2, int(0.03 * (y2 - y1)))
    sub = mask[y1:y2, x1:x2]
    checks = {
        "left": (x1 > 0, sub[:, :bw].mean(axis=0)),
        "right": (x2 < W, sub[:, -bw:].mean(axis=0)),
        "top": (y1 > 0, sub[:bh, :].mean(axis=1)),
        "bottom": (y2 < H, sub[-bh:, :].mean(axis=1)),
    }
    return [name for name, (inside, cov) in checks.items() if inside and cov.max() > ratio]


def expand_box(box: list[float], sides: list[str], size: tuple[int, int], ratio: float) -> list[float]:
    W, H = size
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * ratio, (y2 - y1) * ratio
    if "left" in sides:
        x1 = max(0.0, x1 - dx)
    if "right" in sides:
        x2 = min(float(W), x2 + dx)
    if "top" in sides:
        y1 = max(0.0, y1 - dy)
    if "bottom" in sides:
        y2 = min(float(H), y2 + dy)
    return [x1, y1, x2, y2]


def outside_ratio(mask: np.ndarray, box: list[float]) -> float:
    """マスク面積のうち box の外にある割合。"""
    total = mask.sum()
    if total == 0:
        return 0.0
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    inside = mask[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)].sum()
    return float(1 - inside / total)
