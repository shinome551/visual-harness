"""マスクの RLE 変換と可視化。"""

from __future__ import annotations

import colorsys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pycocotools import mask as mask_utils

from .types import Instance


def encode_rle(mask: np.ndarray) -> dict:
    rle = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": [int(v) for v in rle["size"]], "counts": rle["counts"].decode("ascii")}


def decode_rle(rle: dict) -> np.ndarray:
    return mask_utils.decode({"size": rle["size"], "counts": rle["counts"].encode("ascii")}).astype(bool)


def rle_area(rle: dict) -> int:
    return int(mask_utils.area({"size": rle["size"], "counts": rle["counts"].encode("ascii")}))


def color(i: int) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.75, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def render(img: Image.Image, instances: list[Instance], aux: list[Instance] | None = None, alpha: float = 0.45) -> Image.Image:
    base = np.asarray(img.convert("RGB")).astype(np.float32)
    for i, inst in enumerate(instances):
        c = np.array(color(i), np.float32)
        base[inst.mask] = base[inst.mask] * (1 - alpha) + c * alpha
    out = Image.fromarray(base.astype(np.uint8))
    d = ImageDraw.Draw(out)
    lw = max(2, img.width // 400)
    try:
        font = ImageFont.load_default(size=max(14, img.width // 60))
    except TypeError:
        font = ImageFont.load_default()
    for a in aux or []:
        d.rectangle(a.bbox, outline=(160, 160, 160), width=max(1, lw // 2))
    for i, inst in enumerate(instances):
        c = color(i)
        d.rectangle(inst.bbox, outline=c, width=lw)
        flags = "".join(k[0].upper() for k in ("occluded", "truncated") if inst.attrs.get(k))
        text = f"#{i + 1} {inst.label} {inst.score:.2f}{' ' + flags if flags else ''}"
        x, y = inst.bbox[0], max(0, inst.bbox[1] - font.size - 4)
        tb = d.textbbox((x, y), text, font=font)
        d.rectangle(tb, fill=c)
        d.text((x, y), text, fill=(0, 0, 0), font=font)
    return out
