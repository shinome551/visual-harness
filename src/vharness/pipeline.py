"""VLM 検出 → SAM2 マスク化 → 後処理。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageOps

from .config import ProjectConfig
from .seg.postprocess import expand_box, finalize, touching_sides
from .seg.sam import Sam2Segmenter, SamPrompt
from .types import Detection, Instance
from .vlm.client import DetectResult, VLMClient
from .vlm.profiles import load_profiles
from .vlm.prompt import PromptContext


def load_image(path: str | Path) -> Image.Image:
    """EXIF の回転を適用した RGB 画像。座標はすべてこの向きを基準にする。"""
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


@dataclass
class PredictResult:
    instances: list[Instance]
    detect: DetectResult
    aux_instances: list[Instance] = field(default_factory=list)


def prompt_for(det: Detection) -> SamPrompt:
    pts = [det.point] if det.point else None
    return SamPrompt(box=det.bbox, points=pts, labels=[1] if pts else None)


class Pipeline:
    def __init__(self, cfg: ProjectConfig, vlm: VLMClient | None = None, sam: Sam2Segmenter | None = None):
        self.cfg = cfg
        if vlm is None:
            profiles = load_profiles(cfg.profiles_file)
            vlm = VLMClient(cfg.vlm, profiles[cfg.vlm.profile])
        self.vlm = vlm
        self._sam = sam

    @property
    def sam(self) -> Sam2Segmenter:
        if self._sam is None:
            self._sam = Sam2Segmenter(self.cfg.sam)
        return self._sam

    def segment_prompt(self, key: str, img: Image.Image, prompt: SamPrompt, expand: bool = True):
        """1 プロンプトを SAM2 にかけ、マスクが box の辺に接していれば box を広げて再推論する。"""
        s = self.cfg.sam
        mask, score = self.sam.segment(key, img, [prompt])[0]
        if not expand or prompt.box is None:
            return mask, score, prompt
        for _ in range(s.box_expand_iters):
            sides = touching_sides(mask, prompt.box, img.size, s.edge_touch_ratio)
            if not sides:
                break
            wider = SamPrompt(expand_box(prompt.box, sides, img.size, s.box_expand_ratio), prompt.points, prompt.labels)
            m2, sc2 = self.sam.segment(key, img, [wider])[0]
            if sc2 < score - 0.1:  # 広げて品質が大きく落ちるなら元を採用
                break
            mask, score, prompt = m2, sc2, wider
        return mask, score, prompt

    def segment_detections(self, key: str, img: Image.Image, dets: list[Detection]) -> list[Instance]:
        aux_set = set(self.cfg.aux_classes)
        insts = []
        for d in dets:
            mask, score, p = self.segment_prompt(key, img, prompt_for(d))
            insts.append(
                Instance(
                    label=d.label,
                    bbox=list(d.bbox),
                    mask=mask,
                    score=score,
                    attrs={"occluded": bool(d.occluded)},
                    sam_prompt={**p.to_json(), "vlm_box": d.bbox},
                    aux=d.label in aux_set,
                )
            )
        return insts

    def predict(self, img: Image.Image, key: str, ctx: PromptContext | None = None) -> PredictResult:
        det = self.vlm.detect(img, self.cfg, ctx)
        insts = self.segment_detections(key, img, det.detections) if det.detections else []
        aux = [i for i in insts if i.aux]
        aux_copies = [Instance(i.label, list(i.bbox), i.mask.copy(), i.score, aux=True) for i in aux]
        final = finalize(insts, img.size, self.cfg.postprocess)
        return PredictResult(final, det, aux_copies)
