"""L1 対話的修正: SAM 再推論・新規作成・ブラシ消去・結合・分割。

すべて元画像ピクセル座標で受け取り、feedback_events に記録する。
"""

from __future__ import annotations

import cv2
import numpy as np

from .masks import encode_rle
from .seg.postprocess import clean_mask, is_truncated, mask_bbox
from .seg.sam import SamPrompt
from .service import Runtime, image_key
from .types import Instance


class EditError(ValueError):
    pass


class Editor:
    def __init__(self, rt: Runtime):
        self.rt = rt
        self.store = rt.store

    def _touch(self, image_id: int) -> None:
        if self.store.get_image(image_id)["status"] in ("pending", "predicted", "skipped"):
            self.store.set_status(image_id, "in_review")

    def _load(self, image_id: int, inst_id: int) -> Instance:
        return self.store.load_instance(inst_id)

    def _finish(self, image_id: int, inst: Instance) -> Instance:
        cfg = self.store.project_config(self.store.get_image(image_id)["project_id"])
        inst.mask = clean_mask(inst.mask, cfg.postprocess)
        bb = mask_bbox(inst.mask)
        if bb is None:
            raise EditError("mask became empty")
        inst.bbox = bb
        size = (inst.mask.shape[1], inst.mask.shape[0])
        inst.attrs["truncated"] = is_truncated(bb, size, cfg.postprocess.truncation_margin_px)
        return inst

    def _segment(self, image_id: int, prompt: SamPrompt, expand: bool = False) -> tuple[np.ndarray, float, SamPrompt]:
        """expand=True は VLM 由来の bbox（狭めに出がち）に使う。ユーザー入力はそのまま使う。"""
        pid = self.store.get_image(image_id)["project_id"]
        pipe = self.rt.pipeline(pid)
        img = self.rt.image(image_id)
        return pipe.segment_prompt(image_key(image_id), img, prompt, expand=expand)

    def refine(self, image_id: int, inst_id: int, box=None, points=None, labels=None) -> dict:
        """点・bbox で SAM2 を再推論する。points/labels は累積済みの全点を受け取る。"""
        inst = self._load(image_id, inst_id)
        old = SamPrompt.from_json(inst.sam_prompt)
        prompt = SamPrompt(
            box=box if box is not None else old.box,
            points=points if points is not None else old.points,
            labels=labels if labels is not None else old.labels,
        )
        if prompt.points and (not prompt.labels or len(prompt.labels) != len(prompt.points)):
            raise EditError("points and labels length mismatch")
        before = int(inst.mask.sum())
        inst.mask, inst.score, _ = self._segment(image_id, prompt)
        inst.sam_prompt = {**inst.sam_prompt, **prompt.to_json()}
        inst.source = "user"
        self._finish(image_id, inst)
        self.store.update_instance(inst_id, inst)
        self.store.add_event(
            image_id, "refine", {"instance_id": inst_id, "prompt": prompt.to_json(), "area_before": before, "area_after": int(inst.mask.sum())}
        )
        self._touch(image_id)
        return self.store.get_instance(inst_id)

    def create(self, image_id: int, label: str, box=None, points=None, labels=None, origin: str = "user", expand: bool = False) -> dict:
        if box is None and not points:
            raise EditError("box or points required")
        prompt = SamPrompt(box=box, points=points or None, labels=labels or ([1] * len(points) if points else None))
        mask, score, used = self._segment(image_id, prompt, expand=expand)
        inst = Instance(label, box or [0, 0, 0, 0], mask, score, "user", {"occluded": False, "iscrowd": False}, used.to_json())
        self._finish(image_id, inst)
        new_id = self.store.add_instance(image_id, inst)
        self.store.add_event(image_id, "add", {"instance_id": new_id, "label": label, "prompt": used.to_json(), "bbox": inst.bbox, "origin": origin})
        self._touch(image_id)
        return self.store.get_instance(new_id)

    def erase(self, image_id: int, inst_id: int, strokes: list[dict]) -> dict:
        """ブラシ消去。strokes=[{"points": [[x,y],...], "radius": r}]"""
        inst = self._load(image_id, inst_id)
        before = int(inst.mask.sum())
        brush = np.zeros(inst.mask.shape, np.uint8)
        for s in strokes:
            pts = np.round(np.asarray(s["points"], np.float64)).astype(np.int32)
            r = max(1, int(round(s.get("radius", 10))))
            if len(pts) == 1:
                cv2.circle(brush, tuple(int(v) for v in pts[0]), r, 1, -1)
            else:
                cv2.polylines(brush, [pts.reshape(-1, 1, 2)], False, 1, thickness=2 * r, lineType=cv2.LINE_8)
                for p in pts[[0, -1]]:
                    cv2.circle(brush, tuple(int(v) for v in p), r, 1, -1)
        inst.mask &= ~brush.astype(bool)
        inst.source = "user"
        self._finish(image_id, inst)
        self.store.update_instance(inst_id, inst)
        self.store.add_event(image_id, "erase", {"instance_id": inst_id, "strokes": strokes, "area_before": before, "area_after": int(inst.mask.sum())})
        self._touch(image_id)
        return self.store.get_instance(inst_id)

    def merge(self, image_id: int, ids: list[int]) -> dict:
        if len(ids) < 2:
            raise EditError("need at least 2 instances")
        loaded = {iid: self.store.load_instance(iid) for iid in ids}
        keep = loaded[ids[0]]
        for iid in ids[1:]:
            keep.mask |= loaded[iid].mask
            keep.attrs["occluded"] = keep.attrs.get("occluded", False) or loaded[iid].attrs.get("occluded", False)
        keep.source = "user"
        keep.score = min(i.score for i in loaded.values())
        self._finish(image_id, keep)
        self.store.update_instance(ids[0], keep)
        for iid in ids[1:]:
            self.store.delete_instance(iid)
        self.store.add_event(image_id, "merge", {"instance_ids": ids, "label": keep.label})
        self._touch(image_id)
        return self.store.get_instance(ids[0])

    def split(self, image_id: int, inst_id: int) -> list[dict]:
        """連結成分ごとに別インスタンスへ分割する。"""
        inst = self._load(image_id, inst_id)
        n, lab = cv2.connectedComponents(inst.mask.astype(np.uint8), connectivity=8)
        if n <= 2:
            raise EditError("mask has a single connected component")
        comps = sorted(range(1, n), key=lambda k: -(lab == k).sum())
        out_ids = []
        for j, k in enumerate(comps):
            part = Instance(inst.label, inst.bbox, lab == k, inst.score, "user", dict(inst.attrs), {})
            bb = mask_bbox(part.mask)
            part.bbox = bb
            part.sam_prompt = {"box": bb, "points": [], "labels": []}
            if j == 0:
                self.store.update_instance(inst_id, part)
                out_ids.append(inst_id)
            else:
                out_ids.append(self.store.add_instance(image_id, part))
        self.store.add_event(image_id, "split", {"instance_id": inst_id, "new_ids": out_ids})
        self._touch(image_id)
        return [self.store.get_instance(i) for i in out_ids]

    def patch(self, image_id: int, inst_id: int, label: str | None, attrs: dict | None) -> dict:
        before = self.store.get_instance(inst_id)
        self.store.patch_instance(inst_id, label, attrs)
        payload = {"instance_id": inst_id}
        if label is not None and label != before["label"]:
            payload["relabel"] = [before["label"], label]
        if attrs:
            payload["attrs"] = {k: [before["attrs"].get(k), v] for k, v in attrs.items()}
        self.store.add_event(image_id, "patch", payload)
        self._touch(image_id)
        return self.store.get_instance(inst_id)

    def delete(self, image_id: int, inst_id: int) -> None:
        inst = self.store.get_instance(inst_id)
        self.store.delete_instance(inst_id)
        self.store.add_event(
            image_id, "delete", {"instance_id": inst_id, "label": inst["label"], "bbox": inst["bbox"], "source": inst["source"], "score": inst["score"]}
        )
        self._touch(image_id)


def display_rle(mask_rle: dict, scale: float) -> dict:
    """表示解像度に縮小したマスクの RLE（ブラウザの描画負荷を抑える）。"""
    from .masks import decode_rle

    if scale >= 1:
        return mask_rle
    m = decode_rle(mask_rle).astype(np.uint8)
    h, w = m.shape
    small = cv2.resize(m, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_NEAREST)
    return encode_rle(small.astype(bool))
