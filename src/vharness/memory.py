"""L3 Few-shot 記憶: 承認済み画像の例示と、修正履歴から作るガイドライン。"""

from __future__ import annotations

import json
import threading
from collections import Counter

from .config import ProjectConfig
from .pipeline import load_image
from .store import Store
from .vlm.client import VLMClient, jpeg_bytes
from .vlm.parse import extract_json
from .vlm.profiles import from_pixel_bbox, target_size
from .vlm.prompt import FewShotExample, PromptContext

# 「修正」とみなす操作（例示の優先度とガイドライン生成の素材）
CORRECTION_KINDS = ("add", "delete", "refine", "erase", "merge", "split", "patch", "requery_apply")


class NoNewFeedback(ValueError):
    pass


class Memory:
    def __init__(self, store: Store):
        self.store = store
        self._jpeg: dict[tuple, bytes] = {}
        self._lock = threading.Lock()

    # --- 例示 ---
    def _example_jpeg(self, row: dict, vlm: VLMClient) -> tuple[bytes, tuple[int, int]]:
        size = target_size(vlm.profile, row["width"], row["height"])
        key = (row["id"], row["updated_at"], size)
        with self._lock:
            if key not in self._jpeg:
                img = load_image(row["path"])
                self._jpeg[key] = jpeg_bytes(img.resize(size) if size != img.size else img)
                if len(self._jpeg) > 32:
                    self._jpeg.pop(next(iter(self._jpeg)))
            return self._jpeg[key], size

    def _summary(self, row: dict, insts: list[dict]) -> str:
        """テキストのみのプロファイル向けの要約。"""
        ev = Counter(e["kind"] for e in self.store.list_events(row["id"]) if e["kind"] in CORRECTION_KINDS)
        labels = Counter(i["label"] for i in insts)
        objs = ", ".join(f"{n} {lab}" for lab, n in labels.items()) or "no target"
        fixes = ", ".join(f"{k} x{n}" for k, n in ev.items())
        small = sum(1 for i in insts if (i["bbox"][2] - i["bbox"][0]) * (i["bbox"][3] - i["bbox"][1]) < 0.01 * row["width"] * row["height"])
        return f"A reviewed image contained {objs}" + (f" ({small} small)" if small else "") + (f"; reviewer corrections: {fixes}." if fixes else ".")

    def examples(self, pid: int, cfg: ProjectConfig, vlm: VLMClient, exclude: int | None = None) -> list[FewShotExample]:
        out = []
        for row in self.store.approved_with_corrections(pid, CORRECTION_KINDS):
            if len(out) >= cfg.memory.max_examples:
                break
            if row["id"] == exclude:
                continue
            insts = [i for i in self.store.list_instances(row["id"], with_mask=False) if i["label"] in cfg.class_names]
            jpeg, sent = self._example_jpeg(row, vlm)
            orig = (row["width"], row["height"])
            answer = [
                {"label": i["label"], vlm.profile.bbox_key: from_pixel_bbox(vlm.profile, i["bbox"], sent, orig), "occluded": bool(i["attrs"].get("occluded"))}
                for i in insts
            ]
            out.append(
                FewShotExample(
                    image_jpeg=jpeg if vlm.profile.supports_multi_image else None,
                    answer_json="```json\n" + json.dumps(answer) + "\n```",
                    sent_size=sent,
                    summary=self._summary(row, insts),
                    image_id=row["id"],
                )
            )
        return out

    def context(self, pid: int, cfg: ProjectConfig, vlm: VLMClient, exclude: int | None = None) -> tuple[PromptContext, int]:
        guides = [g["text"] for g in self.store.list_guidelines(pid, "active")] if cfg.memory.use_guidelines else []
        return PromptContext(guidelines=guides, examples=self.examples(pid, cfg, vlm, exclude)), self.store.memory_version(pid)

    # --- ガイドライン ---
    def describe_events(self, events: list[dict]) -> list[str]:
        """修正イベントを VLM が読める短文にする。"""
        dims = {}
        lines = []
        for e in events:
            img = dims.get(e["image_id"]) or self.store.get_image(e["image_id"])
            dims[e["image_id"]] = img
            area = img["width"] * img["height"]
            p = e["payload"]

            def size_pos(b):
                frac = (b[2] - b[0]) * (b[3] - b[1]) / area
                sz = "tiny" if frac < 0.005 else "small" if frac < 0.03 else "medium" if frac < 0.15 else "large"
                cx, cy = (b[0] + b[2]) / 2 / img["width"], (b[1] + b[3]) / 2 / img["height"]
                pos = ("top" if cy < 0.33 else "bottom" if cy > 0.66 else "middle") + "-" + ("left" if cx < 0.33 else "right" if cx > 0.66 else "center")
                return f"{sz}, {pos}"

            k = e["kind"]
            if k == "add" and p.get("bbox"):
                via = " (found via reviewer note)" if p.get("origin") == "requery" else ""
                lines.append(f"- missed {p.get('label')}: {size_pos(p['bbox'])}{via}")
            elif k == "delete" and p.get("source") == "vlm":
                lines.append(f"- false detection removed: {p.get('label')} ({size_pos(p['bbox'])})")
            elif k == "patch" and p.get("relabel"):
                lines.append(f"- wrong class: {p['relabel'][0]} -> {p['relabel'][1]}")
            elif k == "patch" and p.get("attrs"):
                for a, (old, new) in p["attrs"].items():
                    lines.append(f"- attribute {a} corrected: {old} -> {new}")
            elif k == "refine" and p.get("area_before"):
                r = p["area_after"] / max(1, p["area_before"])
                if r > 1.3:
                    lines.append("- detection box was too small: the animal extended beyond it")
                elif r < 0.7:
                    lines.append("- detection covered more than the animal (included background or other objects)")
            elif k == "erase":
                lines.append("- mask included non-animal pixels that had to be erased")
            elif k == "merge":
                lines.append(f"- one {p.get('label')} was detected as several separate objects")
            elif k == "split":
                lines.append("- several animals were detected as one object")
            elif k == "requery":
                lines.append(f'- reviewer note: "{p.get("text", "")}"')
        return lines

    def propose_guidelines(self, pid: int, cfg: ProjectConfig, vlm: VLMClient) -> list[dict]:
        used = {i for g in self.store.list_guidelines(pid) for i in g["origin_event_ids"]}
        events = [e for e in self.store.project_events(pid, CORRECTION_KINDS + ("requery",)) if e["id"] not in used]
        lines = self.describe_events(events)
        if not lines:
            raise NoNewFeedback("no new corrections on approved images")
        # 同じ文はまとめて回数を付け、繰り返しのパターンを VLM に見せる
        counted = Counter(lines)
        body = "\n".join(f"{line} (x{n})" if n > 1 else line for line, n in counted.most_common(60))
        existing = [g["text"] for g in self.store.list_guidelines(pid) if g["status"] in ("active", "proposed")]
        prompt = (
            f"An object detector finds {', '.join(cfg.class_names)} in photos. Reviewers corrected its output as follows:\n{body}\n\n"
            + (f"Existing rules (do not repeat): {json.dumps(existing, ensure_ascii=False)}\n" if existing else "")
            + f"Write at most {cfg.memory.max_guideline_proposals} short, general instructions for the detector that would prevent "
            "these mistakes on new photos. Each is one imperative sentence. Base them only on the corrections above. "
            "Return a JSON list of strings."
        )
        raw = vlm.chat([{"role": "user", "content": prompt}])
        try:
            data = extract_json(raw)
        except ValueError:
            data = []
        if isinstance(data, dict):
            data = next((v for v in data.values() if isinstance(v, list)), [])
        texts = []
        for d in data if isinstance(data, list) else []:
            t = d if isinstance(d, str) else (d.get("rule") or d.get("text") or d.get("instruction")) if isinstance(d, dict) else None
            if t and t.strip() and t.strip() not in existing and t.strip() not in texts:
                texts.append(t.strip())
        texts = texts[: cfg.memory.max_guideline_proposals]
        ids = [e["id"] for e in events]
        out = [self.store.get_guideline(self.store.add_guideline(pid, t, "proposed", ids)) for t in texts]
        return out
