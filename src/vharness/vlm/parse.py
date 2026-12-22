"""VLM 応答から検出リストを頑健に取り出す。"""

from __future__ import annotations

import json
import re
from typing import Any

BBOX_KEYS = ("bbox_2d", "box_2d", "bbox", "box", "bounding_box")
POINT_KEYS = ("point_2d", "point", "center")
LIST_KEYS = ("objects", "detections", "results", "items", "annotations", "instances")

_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)(?:```|$)", re.S)
_TRAILING_COMMA = re.compile(r",\s*([\]}])")


def _loads(s: str) -> Any:
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return json.loads(_TRAILING_COMMA.sub(r"\1", s))


def _repair_truncated(s: str) -> Any:
    """途中で切れた配列を、最後に閉じたオブジェクトまでで閉じ直す。"""
    start = s.find("[")
    if start < 0:
        raise ValueError("no array")
    depth = 0
    in_str = esc = False
    last_close = -1
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
            if ch == "}" and depth == 1:
                last_close = i
            if depth == 0:
                return _loads(s[start : i + 1])
    if last_close < 0:
        raise ValueError("no complete object")
    return _loads(s[start : last_close + 1] + "]")


def _candidates(text: str) -> list[str]:
    out = [m.group(1) for m in _FENCE.finditer(text)]
    out.append(text)
    return [c.strip() for c in out if c.strip()]


def extract_json(text: str) -> Any:
    """応答テキストから最初に解釈できる JSON 値を返す。"""
    errors = []
    for cand in _candidates(text):
        for attempt in (
            lambda c: _loads(c),
            lambda c: _loads(c[c.index("[") : c.rindex("]") + 1]),
            lambda c: _loads(c[c.index("{") : c.rindex("}") + 1]),
            _repair_truncated,
        ):
            try:
                return attempt(cand)
            except (ValueError, json.JSONDecodeError) as e:
                errors.append(e)
    raise ValueError(f"no JSON found in response: {text[:200]!r}")


def _first(d: dict, keys) -> Any:
    for k in keys:
        if k in d:
            return d[k]
    return None


def _as_list(data: Any) -> list:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        v = _first(data, LIST_KEYS)
        if isinstance(v, list):
            return v
        if _first(data, BBOX_KEYS) is not None:
            return [data]
        # {"horse": [[...], ...]} 形式
        out = []
        for k, v in data.items():
            if isinstance(v, list) and v and all(isinstance(b, list) and len(b) == 4 for b in v):
                out += [{"label": k, "bbox_2d": b} for b in v]
        return out
    return []


def _bool(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("true", "yes", "1")
    if isinstance(v, (int, float)):
        return bool(v)
    return None


def parse_detections(text: str) -> list[dict]:
    """[{label, bbox(raw), point(raw)|None, occluded|None, note|None}] を返す（座標は未変換）。"""
    out = []
    for item in _as_list(extract_json(text)):
        if not isinstance(item, dict):
            continue
        bbox = _first(item, BBOX_KEYS)
        if isinstance(bbox, list) and len(bbox) == 1 and isinstance(bbox[0], list):
            bbox = bbox[0]
        if not (isinstance(bbox, list) and len(bbox) == 4):
            continue
        point = _first(item, POINT_KEYS)
        if not (isinstance(point, list) and len(point) == 2):
            point = None
        label = item.get("label") or item.get("class") or item.get("name") or ""
        out.append(
            {
                "label": str(label).strip().lower(),
                "bbox": bbox,
                "point": point,
                "occluded": _bool(item.get("occluded")),
                "note": item.get("note"),
            }
        )
    return out
