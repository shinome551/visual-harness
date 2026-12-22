"""SAM2 (HF transformers) ラッパ。画像埋め込みを LRU キャッシュする。"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

from ..config import SAMSettings


@dataclass
class _Embedding:
    feats: list[torch.Tensor]
    original_size: list[int]  # [H, W]


@dataclass
class SamPrompt:
    box: list[float] | None = None  # xyxy（元画像ピクセル）
    points: list[list[float]] | None = None
    labels: list[int] | None = None  # 1=正, 0=負

    def to_json(self) -> dict:
        return {"box": self.box, "points": self.points or [], "labels": self.labels or []}

    @classmethod
    def from_json(cls, d: dict) -> "SamPrompt":
        return cls(d.get("box"), d.get("points") or None, d.get("labels") or None)


class Sam2Segmenter:
    def __init__(self, settings: SAMSettings):
        from transformers import Sam2Model, Sam2Processor
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        dev = settings.device
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(dev)
        self.model_name = settings.model
        self.model = Sam2Model.from_pretrained(settings.model).to(self.device).eval()
        self.processor = Sam2Processor.from_pretrained(settings.model)
        self.cache: OrderedDict[str, _Embedding] = OrderedDict()
        self.cache_size = settings.cache_size
        self.lock = threading.Lock()

    @torch.inference_mode()
    def _embed(self, key: str, image: Image.Image) -> _Embedding:
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        inp = self.processor(images=image.convert("RGB"), return_tensors="pt")
        feats = self.model.get_image_embeddings(inp["pixel_values"].to(self.device))
        emb = _Embedding(list(feats), inp["original_sizes"][0].tolist())
        self.cache[key] = emb
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return emb

    def warm(self, key: str, image: Image.Image) -> None:
        with self.lock:
            self._embed(key, image)

    @torch.inference_mode()
    def segment(self, key: str, image: Image.Image | None, prompts: list[SamPrompt]) -> list[tuple[np.ndarray, float]]:
        """各プロンプトについて (bool マスク HxW, スコア) を返す。複数候補のうちスコア最大を採用。

        image はキャッシュ済みなら None でよい。
        """
        with self.lock:
            if key not in self.cache and image is None:
                raise KeyError(f"embedding for {key} not cached")
            emb = self._embed(key, image)
            sizes = [emb.original_size]
            out = []
            for pr in prompts:
                kwargs = {}
                if pr.box is not None:
                    kwargs["input_boxes"] = [[pr.box]]
                if pr.points:
                    kwargs["input_points"] = [[pr.points]]
                    kwargs["input_labels"] = [[pr.labels or [1] * len(pr.points)]]
                if not kwargs:
                    raise ValueError("empty SAM prompt")
                enc = self.processor(images=None, original_sizes=sizes, return_tensors="pt", **kwargs)
                enc = {k: v.to(self.device) for k, v in enc.items() if k != "original_sizes"}
                res = self.model(image_embeddings=emb.feats, multimask_output=True, **enc)
                scores = res.iou_scores[0, 0]
                best = int(torch.argmax(scores))
                low = res.pred_masks[:, :, best : best + 1].cpu()
                mask = self.processor.post_process_masks(low, [emb.original_size])[0][0, 0].numpy().astype(bool)
                out.append((mask, float(scores[best])))
            return out
