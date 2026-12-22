"""OpenAI 互換 Chat Completions クライアントと検出呼び出し。"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import time
from dataclasses import dataclass, field

import httpx
from PIL import Image

from ..config import ProjectConfig, VLMSettings
from ..types import Detection
from .parse import parse_detections
from .profiles import ModelProfile, target_size, to_pixel_bbox, to_pixel_point
from .prompt import PromptContext, detection_prompt


def jpeg_bytes(img: Image.Image, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def image_part(jpeg: bytes) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}}


@dataclass
class DetectResult:
    detections: list[Detection]
    raw_response: str
    prompt_hash: str
    latency_ms: int
    sent_size: tuple[int, int]
    dropped: list[dict] = field(default_factory=list)  # 解釈できなかった項目


class VLMClient:
    def __init__(self, settings: VLMSettings, profile: ModelProfile, transport: httpx.BaseTransport | None = None):
        self.s = settings
        self.profile = profile
        key = settings.api_key or os.environ.get("VH_API_KEY") or os.environ.get("OPENAI_API_KEY") or "none"
        self.http = httpx.Client(
            base_url=settings.base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {key}"},
            timeout=settings.timeout_s,
            transport=transport,
        )

    def chat(self, messages: list[dict]) -> str:
        body = {
            "model": self.s.model,
            "messages": messages,
            "temperature": self.s.temperature,
            "max_tokens": self.s.max_tokens,
            **self.profile.extra_body,
        }
        if self.profile.json_mode:
            body["response_format"] = {"type": "json_object"}
        r = self.http.post("/chat/completions", json=body)
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        return msg.get("content") or ""

    def prepare(self, img: Image.Image) -> tuple[Image.Image, tuple[int, int]]:
        size = target_size(self.profile, *img.size)
        sent = img if size == img.size else img.resize(size, Image.BICUBIC)
        return sent, size

    def build_messages(self, cfg: ProjectConfig, sent_jpeg: bytes, sent_size, ctx: PromptContext) -> list[dict]:
        msgs: list[dict] = []
        if self.profile.supports_multi_image:
            for ex in ctx.examples:
                if ex.image_jpeg is None:
                    continue
                text = detection_prompt(cfg, self.profile, ex.sent_size, PromptContext(), include_aux=False)
                msgs.append({"role": "user", "content": [image_part(ex.image_jpeg), {"type": "text", "text": text}]})
                msgs.append({"role": "assistant", "content": ex.answer_json})
        text = detection_prompt(cfg, self.profile, sent_size, ctx)
        msgs.append({"role": "user", "content": [image_part(sent_jpeg), {"type": "text", "text": text}]})
        return msgs

    def detect(self, img: Image.Image, cfg: ProjectConfig, ctx: PromptContext | None = None) -> DetectResult:
        ctx = ctx or PromptContext()
        sent, sent_size = self.prepare(img)
        jpeg = jpeg_bytes(sent)
        msgs = self.build_messages(cfg, jpeg, sent_size, ctx)
        prompt_hash = hashlib.sha256(
            json.dumps([self.s.model, self.profile.name, msgs], sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()[:16]
        t0 = time.perf_counter()
        raw = self.chat(msgs)
        latency = int((time.perf_counter() - t0) * 1000)
        dets, dropped = self.to_detections(raw, sent_size, img.size, cfg)
        return DetectResult(dets, raw, prompt_hash, latency, sent_size, dropped)

    def to_detections(self, raw: str, sent_size, orig_size, cfg: ProjectConfig) -> tuple[list[Detection], list[dict]]:
        allowed = set(cfg.class_names + cfg.aux_classes)
        dets, dropped = [], []
        try:
            items = parse_detections(raw)
        except ValueError:
            return [], [{"reason": "unparseable", "raw": raw[:500]}]
        for it in items:
            bbox = to_pixel_bbox(self.profile, it["bbox"], sent_size, orig_size)
            label = it["label"]
            if label not in allowed:
                # 複数形や大小文字揺れを吸収
                label = next((a for a in allowed if label.rstrip("s") == a or label.startswith(a)), label)
            if bbox is None or label not in allowed:
                dropped.append({"reason": "bad_bbox" if bbox is None else "unknown_label", **it})
                continue
            point = to_pixel_point(self.profile, it["point"], sent_size, orig_size) if it["point"] else None
            if point and not (bbox[0] <= point[0] <= bbox[2] and bbox[1] <= point[1] <= bbox[3]):
                point = None  # bbox 外の点は SAM を誤誘導するので捨てる
            dets.append(Detection(label, bbox, point, it["occluded"], it["note"]))
        return dets, dropped
