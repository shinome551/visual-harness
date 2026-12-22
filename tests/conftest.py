"""テスト共通: 正解マスクが既知の合成画像、擬似 VLM（OpenAI 互換応答）、実 SAM2。"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image, ImageDraw

ARTIFACTS = Path(os.environ.get("VH_TEST_ARTIFACTS", "out/test-artifacts"))


@dataclass
class Scene:
    path: Path
    size: tuple[int, int]
    gt: dict[str, np.ndarray]  # name -> bool mask
    boxes: dict[str, list[float]]  # name -> xyxy


def make_scene(path: Path, seed: int = 0, tack: bool = False) -> Scene:
    """緑の地面に 2 頭の「馬」（楕円）と、馬 A の前に立つ「人」（矩形）。馬 B は右端で切れている。

    tack=True なら馬 B の背に「鞍」（黄色い矩形 T）を載せる。"""
    W, H = 960, 640
    rng = np.random.default_rng(seed)
    bg = np.zeros((H, W, 3), np.uint8)
    bg[:] = (70, 140, 90)
    bg = np.clip(bg + rng.normal(0, 6, bg.shape), 0, 255).astype(np.uint8)
    img = Image.fromarray(bg)
    d = ImageDraw.Draw(img)
    shapes = {
        "A": ("ellipse", [120, 180, 520, 460], (150, 75, 30)),
        "B": ("ellipse", [640, 120, 1060, 420], (40, 30, 30)),  # 画像外まで続く
        "P": ("rect", [300, 260, 380, 600], (230, 230, 240)),  # 人（A の前）
    }
    if tack:
        shapes["T"] = ("rect", [760, 150, 880, 250], (220, 200, 40))
    gt = {}
    for name, (kind, box, col) in shapes.items():
        m = Image.new("1", (W, H), 0)
        md = ImageDraw.Draw(m)
        (d.ellipse if kind == "ellipse" else d.rectangle)(box, fill=col)
        (md.ellipse if kind == "ellipse" else md.rectangle)(box, fill=1)
        gt[name] = np.array(m, bool)
    gt["A"] &= ~gt["P"]
    gt["B"] &= ~gt["P"]
    if tack:
        gt["B"] &= ~gt["T"]
    img.save(path, quality=95)
    boxes = {}
    for k, m in gt.items():
        ys, xs = np.nonzero(m)
        boxes[k] = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
    return Scene(path, (W, H), gt, boxes)


def gemma_answer(scene: Scene, shrink_bottom: float = 0.0, omit: tuple[str, ...] = ()) -> str:
    """gemma4 形式（box_2d=[ymin,xmin,ymax,xmax] 0-1000）の応答。shrink_bottom で VLM の狭い bbox を再現。"""
    W, H = scene.size
    items = []
    for name, label in (("A", "horse"), ("B", "horse"), ("P", "person")):
        if name in omit:
            continue
        x1, y1, x2, y2 = scene.boxes[name]
        if label == "horse":
            y2 -= (y2 - y1) * shrink_bottom
        items.append({"label": label, "box_2d": [round(y1 / H * 1000), round(x1 / W * 1000), round(y2 / H * 1000), round(x2 / W * 1000)], "occluded": name == "A"})
    return "```json\n" + json.dumps(items) + "\n```"


class FakeVLM:
    """OpenAI 互換 /chat/completions。responses は呼び出し順に返す（尽きたら最後を繰り返す）。"""

    def __init__(self, responses: list):
        self.responses = responses
        self.requests: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        r = self.responses[min(len(self.requests) - 1, len(self.responses) - 1)]
        if callable(r):
            r = r(body)
        if isinstance(r, int):
            return httpx.Response(r, json={"error": "boom"})
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": r}}]})

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max(1, (a | b).sum()))


@pytest.fixture(scope="session")
def sam():
    from vharness.config import SAMSettings
    from vharness.seg.sam import Sam2Segmenter

    try:
        return Sam2Segmenter(SAMSettings())
    except OSError as e:
        pytest.skip(f"SAM2 weights unavailable: {e}")


@pytest.fixture
def artifacts(request) -> Path:
    p = ARTIFACTS / request.node.name
    p.mkdir(parents=True, exist_ok=True)
    return p


def last_text(body: dict) -> str:
    c = body["messages"][-1]["content"]
    return c if isinstance(c, str) else next(p["text"] for p in c if p["type"] == "text")


def norm_box(scene: Scene, name: str) -> list[int]:
    W, H = scene.size
    x1, y1, x2, y2 = scene.boxes[name]
    return [round(y1 / H * 1000), round(x1 / W * 1000), round(y2 / H * 1000), round(x2 / W * 1000)]


def router(scene: Scene):
    """プロンプトで応答を切り替える擬似 VLM。
    検出: 馬 B を見落とす / 再問合せ: B を追加・A の重複追加・#1 の誤った削除 / ガイドライン: 2 件。"""

    def respond(body: dict) -> str:
        t = last_text(body)
        if "Reviewer feedback" in t:
            return json.dumps({"add": [{"label": "horse", "box_2d": norm_box(scene, "B")}, {"label": "horse", "box_2d": norm_box(scene, "A")}], "remove": [1], "relabel": []})
        if "Reviewers corrected" in t:
            return '```json\n["Detect horses cut off at the image edge.", "Do not merge a person into a horse."]\n```'
        return gemma_answer(scene, omit=("B",))

    return respond


@pytest.fixture
def app_env(tmp_path, sam):
    """合成画像 2 枚を登録したプロジェクトと API。VLM は馬 B を見落とす。"""
    from fastapi.testclient import TestClient

    from vharness.api import create_app
    from vharness.config import ProjectConfig
    from vharness.service import Runtime
    from vharness.store import Store

    imgs = tmp_path / "imgs"
    imgs.mkdir()
    s1 = make_scene(imgs / "a.jpg", seed=1)
    s2 = make_scene(imgs / "b.jpg", seed=2)
    store = Store(tmp_path / "vh.db")
    pid = store.create_project("t", ProjectConfig())
    store.import_dir(pid, imgs)
    vlm = FakeVLM([router(s1)])
    rt = Runtime(store, sam=sam, vlm_transport=vlm.transport)
    app = create_app(store, rt, cache_dir=tmp_path / "cache")
    ids = {r["path"]: r["id"] for r in store.list_images(pid)}
    return {
        "client": TestClient(app), "app": app, "store": store, "rt": rt, "pid": pid, "vlm": vlm,
        "scenes": {ids[str(s1.path)]: s1, ids[str(s2.path)]: s2},
    }
