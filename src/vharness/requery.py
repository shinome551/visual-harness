"""L2 VLM 再問合せ: 番号付き bbox を描いた画像（Set-of-Mark）と指摘文から、検出の差分を提案させる。

差分は提案として feedback_events に保存し、ユーザーが採用したものだけを適用する。
"""

from __future__ import annotations

import time

from PIL import Image, ImageDraw, ImageFont

from .edit import Editor, EditError
from .masks import color, encode_rle
from .seg.postprocess import clean_mask
from .seg.sam import SamPrompt
from .service import Runtime, image_key
from .vlm.client import image_part, jpeg_bytes
from .vlm.parse import BBOX_KEYS, extract_json
from .vlm.profiles import describe_coords, to_pixel_bbox


def draw_som(img: Image.Image, boxes: list[list[float]]) -> Image.Image:
    """boxes は img 座標。番号は 1 始まり。"""
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    lw = max(2, round(max(out.size) / 320))
    try:
        font = ImageFont.load_default(size=max(16, max(out.size) // 40))
    except TypeError:
        font = ImageFont.load_default()
    for i, b in enumerate(boxes):
        c = color(i)
        d.rectangle(b, outline=c, width=lw)
        text = str(i + 1)
        x, y = b[0] + lw, b[1] + lw
        tb = d.textbbox((x, y), text, font=font)
        d.rectangle([tb[0] - 3, tb[1] - 2, tb[2] + 3, tb[3] + 2], fill=c)
        d.text((x, y), text, fill=(0, 0, 0), font=font)
    return out


def requery_prompt(labels: list[str], n: int, text: str, bbox_key: str, coords: str) -> str:
    # 小型 VLM は指摘に無い番号を remove しがち（実測）なので、変更範囲を明示的に絞る
    head = f"The image shows the current detections as {n} numbered boxes (1-{n})." if n else "The image has no detections yet."
    return (
        f'{head}\nReviewer feedback: "{text}"\n'
        "Change only what the feedback asks. Do not remove or relabel boxes unless the feedback explicitly mentions them. "
        f'Return JSON {{"add": [{{"label", "{bbox_key}"}}], "remove": [numbers], "relabel": [{{"number", "label"}}]}} '
        f"with empty lists where nothing changes. label is one of {labels}. {coords}"
    )


def _num(v) -> int | None:
    try:
        return int(str(v).strip().lstrip("#"))
    except (TypeError, ValueError):
        return None


def parse_ops(raw: str) -> dict:
    """{"add": [...], "remove": [int], "relabel": [(int, label)]}。崩れた形もできるだけ受ける。"""
    data = extract_json(raw)
    out = {"add": [], "remove": [], "relabel": []}
    if isinstance(data, list):  # [{"op": "add", ...}] 形式
        grouped = {"add": [], "remove": [], "relabel": []}
        for d in data:
            if isinstance(d, dict):
                op = str(d.get("op") or d.get("action") or "").lower()
                if op in grouped:
                    grouped[op].append(d)
                elif any(k in d for k in BBOX_KEYS):
                    grouped["add"].append(d)
        data = grouped
    if not isinstance(data, dict):
        return out
    for a in data.get("add") or []:
        if isinstance(a, dict):
            box = next((a[k] for k in BBOX_KEYS if k in a), None)
            if isinstance(box, list) and len(box) == 4:
                out["add"].append({"label": str(a.get("label", "")).strip().lower(), "bbox": box})
    for r in data.get("remove") or []:
        n = _num(r.get("number") or r.get("id")) if isinstance(r, dict) else _num(r)
        if n is not None:
            out["remove"].append(n)
    rel = data.get("relabel") or []
    if isinstance(rel, dict):
        rel = [{"number": k, "label": v} for k, v in rel.items()]
    for r in rel:
        if isinstance(r, dict):
            n = _num(r.get("number") or r.get("id"))
            if n is not None and r.get("label"):
                out["relabel"].append((n, str(r["label"]).strip().lower()))
    return out


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def requery(rt: Runtime, image_id: int, text: str, preview_scale: float = 1.0) -> dict:
    store = rt.store
    row = store.get_image(image_id)
    pipe = rt.pipeline(row["project_id"])
    cfg, vlm = pipe.cfg, pipe.vlm
    img = rt.image(image_id)
    insts = store.list_instances(image_id, with_mask=False)
    sent, size = vlm.prepare(img)
    sx, sy = size[0] / img.width, size[1] / img.height
    som = draw_som(sent, [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in (i["bbox"] for i in insts)])
    prompt = requery_prompt(cfg.class_names, len(insts), text, vlm.profile.bbox_key, describe_coords(vlm.profile, size))
    t0 = time.perf_counter()
    raw = vlm.chat([{"role": "user", "content": [image_part(jpeg_bytes(som)), {"type": "text", "text": prompt}]}])
    latency = int((time.perf_counter() - t0) * 1000)
    try:
        ops = parse_ops(raw)
    except ValueError:
        ops = {"add": [], "remove": [], "relabel": []}

    proposals, previews = [], []
    labels = set(cfg.class_names)
    existing = [inst.mask for _, inst in store.load_instances(image_id)] if ops["add"] else []
    for a in ops["add"]:
        box = to_pixel_bbox(vlm.profile, a["bbox"], size, img.size)
        label = a["label"] if a["label"] in labels else cfg.class_names[0]
        if box is None or any(_iou(box, i["bbox"]) > 0.7 for i in insts):
            continue
        mask, score, used = pipe.segment_prompt(image_key(image_id), img, SamPrompt(box), expand=True)
        mask = clean_mask(mask, cfg.postprocess)
        area = mask.sum()
        # 既存個体とほぼ同じ領域になる追加は重複（VLM が既存の馬を指し直しただけ）
        if area == 0 or any((mask & m).sum() > 0.5 * area for m in existing):
            continue
        proposals.append({"kind": "add", "label": label, "box": used.box, "vlm_box": box, "score": score})
        previews.append(mask)
    for n in dict.fromkeys(ops["remove"]):
        if 1 <= n <= len(insts):
            i = insts[n - 1]
            proposals.append({"kind": "remove", "number": n, "instance_id": i["id"], "label": i["label"]})
            previews.append(None)
    for n, lab in ops["relabel"]:
        if 1 <= n <= len(insts) and lab in labels and insts[n - 1]["label"] != lab:
            i = insts[n - 1]
            proposals.append({"kind": "relabel", "number": n, "instance_id": i["id"], "from": i["label"], "label": lab})
            previews.append(None)

    eid = store.add_event(
        image_id,
        "requery",
        {"text": text, "raw_response": raw, "proposals": proposals, "latency_ms": latency, "n_instances": len(insts)},
    )
    from .edit import display_rle

    out = []
    for p, m in zip(proposals, previews):
        q = dict(p)
        if m is not None:
            q["preview_rle"] = display_rle(encode_rle(m), preview_scale)
        out.append(q)
    return {"event_id": eid, "proposals": out, "raw_response": raw, "latency_ms": latency}


def apply(rt: Runtime, image_id: int, event_id: int, accept: list[int]) -> dict:
    store = rt.store
    ev = next((e for e in store.list_events(image_id) if e["id"] == event_id and e["kind"] == "requery"), None)
    if ev is None:
        raise KeyError(event_id)
    props = ev["payload"]["proposals"]
    if any(not 0 <= k < len(props) for k in accept):
        raise EditError("bad proposal index")
    ed = Editor(rt)
    applied = []
    for k in accept:
        p = props[k]
        if p["kind"] == "add":
            inst = ed.create(image_id, p["label"], box=p["box"], origin="requery")
            applied.append({"index": k, "instance_id": inst["id"]})
        elif store.get_instance(p["instance_id"]) is None:
            continue  # 既にユーザーが消した
        elif p["kind"] == "remove":
            ed.delete(image_id, p["instance_id"])
            applied.append({"index": k, "instance_id": p["instance_id"]})
        elif p["kind"] == "relabel":
            ed.patch(image_id, p["instance_id"], p["label"], None)
            applied.append({"index": k, "instance_id": p["instance_id"]})
    rejected = [k for k in range(len(props)) if k not in accept]
    store.add_event(image_id, "requery_apply", {"requery_event_id": event_id, "accepted": accept, "rejected": rejected, "applied": applied})
    return {"applied": applied, "rejected": rejected}
