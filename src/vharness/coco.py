"""COCO JSON（RLE マスク）エクスポート。"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

from .masks import rle_area
from .store import Store


def export_coco(store: Store, pid: int, statuses: tuple[str, ...] = ("approved",), relative_to: str | Path | None = None) -> dict:
    cfg = store.project_config(pid)
    cats = [{"id": i + 1, "name": c.name, "supercategory": "animal"} for i, c in enumerate(cfg.classes)]
    cat_id = {c["name"]: c["id"] for c in cats}
    images, anns = [], []
    for row in store.list_images(pid, status=list(statuses), limit=10**9):
        path = row["path"]
        file_name = os.path.relpath(path, relative_to) if relative_to else path
        images.append({"id": row["id"], "file_name": file_name, "width": row["width"], "height": row["height"]})
        for inst in store.list_instances(row["id"]):
            if inst["label"] not in cat_id:
                continue
            rle = inst["mask_rle"]
            area = rle_area(rle)
            if area == 0:
                continue
            x1, y1, x2, y2 = inst["bbox"]
            attrs = inst["attrs"]
            anns.append(
                {
                    "id": inst["id"],
                    "image_id": row["id"],
                    "category_id": cat_id[inst["label"]],
                    "segmentation": rle,
                    "area": area,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "iscrowd": 1 if attrs.get("iscrowd") else 0,
                    "attributes": {k: bool(attrs.get(k, False)) for k in ("occluded", "truncated")},
                    "score": inst["score"],
                    "source": inst["source"],
                }
            )
    return {
        "info": {"description": f"visual-harness project {pid}", "date_created": dt.datetime.now().isoformat(timespec="seconds")},
        "licenses": [],
        "categories": cats,
        "images": images,
        "annotations": anns,
    }
