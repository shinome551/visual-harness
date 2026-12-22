"""フェーズ3 API: バッチ推論 → L1 修正（追加・再推論・消去・分割・結合・属性）→ 承認 → COCO。"""

from __future__ import annotations

import time

import numpy as np

from vharness.masks import decode_rle

from .conftest import iou


def wait_job(c, jid, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        j = c.get(f"/api/jobs/{jid}").json()
        if j["status"] not in ("queued", "running"):
            return j
        time.sleep(0.1)
    raise TimeoutError


def mask(inst) -> np.ndarray:
    return decode_rle(inst["mask_rle"])


def test_l1_edit_flow(app_env):
    c, store, pid = app_env["client"], app_env["store"], app_env["pid"]
    iid, s = next(iter(app_env["scenes"].items()))

    j = c.post(f"/api/projects/{pid}/predict", json={}).json()
    assert wait_job(c, j["id"])["status"] == "done"
    assert c.get(f"/api/projects/{pid}").json()["counts"]["predicted"] == 2
    base = f"/api/images/{iid}/instances"
    insts = c.get(base).json()
    assert len(insts) == 1  # VLM は馬 B を見落とした
    a = insts[0]
    assert iou(mask(a), s.gt["A"]) > 0.9

    # 見落とした B を点 1 つで追加
    by, bx = np.argwhere(s.gt["B"]).mean(axis=0)
    r = c.post(base, json={"label": "horse", "points": [[bx, by]], "labels": [1]})
    assert r.status_code == 201
    b = r.json()
    assert b["source"] == "user" and iou(mask(b), s.gt["B"]) > 0.9
    assert b["attrs"]["truncated"] is True
    assert store.get_image(iid)["status"] == "in_review"

    # 狭い bbox で作った個体を、正しい bbox で再推論して直す
    x1, y1, x2, y2 = s.boxes["A"]
    bad = c.post(base, json={"label": "horse", "box": [x1, y1, x1 + (x2 - x1) * 0.35, y2]}).json()
    assert iou(mask(bad), s.gt["A"]) < 0.6
    fixed = c.post(f"{base}/{bad['id']}:refine", json={"box": [x1, y1, x2, y2]}).json()
    assert iou(mask(fixed), s.gt["A"]) > 0.9
    assert c.delete(f"{base}/{bad['id']}").status_code == 204

    # ブラシで A の上部（人より上）を縦に切ると 2 成分になり、分割できる
    before = mask(a)
    r = c.post(f"{base}/{a['id']}:erase", json={"strokes": [{"points": [[340, 150], [340, 300]], "radius": 30}]})
    erased = mask(r.json())
    assert not erased[150:300, 320:360].any()
    assert erased.sum() < before.sum()
    parts = c.post(f"{base}/{a['id']}:split").json()
    assert len(parts) == 2 and parts[0]["id"] == a["id"]
    assert all(p["bbox"][2] <= 315 or p["bbox"][0] >= 365 for p in parts)  # 左右に分かれた
    merged = c.post(f"{base}:merge", json={"ids": [p["id"] for p in parts]}).json()
    assert mask(merged).sum() == sum(mask(p).sum() for p in parts)
    assert len(c.get(base).json()) == 2

    # ラベル・属性
    assert c.patch(f"{base}/{merged['id']}", json={"label": "zebra"}).status_code == 400
    assert c.patch(f"{base}/{merged['id']}", json={"attrs": {"iscrowd": True}}).json()["attrs"]["iscrowd"] is True

    # 他画像のインスタンスは操作できない
    other = next(k for k in app_env["scenes"] if k != iid)
    assert c.post(f"/api/images/{other}/instances/{merged['id']}:refine", json={}).status_code == 404

    kinds = [e["kind"] for e in c.get(f"/api/images/{iid}/events").json()]
    assert kinds == ["add", "add", "refine", "delete", "erase", "split", "merge", "patch"]
    ev = c.get(f"/api/images/{iid}/events").json()
    assert ev[4]["payload"]["area_after"] < ev[4]["payload"]["area_before"]

    # 承認 → 次の画像、COCO に反映
    r = c.post(f"/api/images/{iid}:approve").json()
    assert r["next_id"] == other
    coco = c.get(f"/api/projects/{pid}/export/coco").json()
    assert [im["id"] for im in coco["images"]] == [iid]
    assert sorted(a["iscrowd"] for a in coco["annotations"]) == [0, 1]

    # 承認済みは推論をロックする: 単体は 409、画像 ID 指定のジョブからは除外され、修正が残る
    n_before = len(c.get(f"{base}").json())
    assert c.post(f"/api/images/{iid}:predict").status_code == 409
    j = c.post(f"/api/projects/{pid}/predict", json={"image_ids": [iid]}).json()
    assert j["total"] == 0
    assert wait_job(c, j["id"])["status"] == "done"
    assert len(c.get(f"{base}").json()) == n_before
    assert store.get_image(iid)["status"] == "approved"

    # 承認を取り消すとロックが外れ、再推論でユーザー修正が置き換わる
    ver = store.memory_version(pid)
    assert c.post(f"/api/images/{iid}:unapprove").status_code == 200
    assert store.get_image(iid)["status"] == "in_review"
    assert store.memory_version(pid) == ver + 1
    assert c.post(f"/api/images/{iid}:unapprove").status_code == 409
    assert c.post(f"/api/images/{iid}:predict").status_code == 200
    assert store.get_image(iid)["status"] == "predicted"
    assert all(i["source"] == "vlm" for i in c.get(f"{base}").json())


def test_display_masks_and_image_file(app_env):
    c, pid = app_env["client"], app_env["pid"]
    iid, s = next(iter(app_env["scenes"].items()))
    wait_job(c, c.post(f"/api/projects/{pid}/predict", json={}).json()["id"])
    full = c.get(f"/api/images/{iid}/instances").json()[0]
    small = c.get(f"/api/images/{iid}/instances?max=480").json()[0]
    assert small["mask_rle"]["size"] == [320, 480] and full["mask_rle"]["size"] == [640, 960]
    assert small["bbox"] == full["bbox"]  # bbox は常に元画像座標
    r = c.get(f"/api/images/{iid}/file?max=480")
    assert r.headers["content-type"] == "image/jpeg"
    from io import BytesIO

    from PIL import Image

    assert Image.open(BytesIO(r.content)).size == (480, 320)


def test_config_validation_and_orphan_labels(app_env):
    c, pid = app_env["client"], app_env["pid"]
    iid = next(iter(app_env["scenes"]))
    wait_job(c, c.post(f"/api/projects/{pid}/predict", json={"image_ids": [iid]}).json()["id"])
    cfg = c.get(f"/api/projects/{pid}").json()["config"]

    assert c.put(f"/api/projects/{pid}/config", json={"config": {**cfg, "classes": []}}).status_code == 400
    bad_profile = {**cfg, "vlm": {**cfg["vlm"], "profile": "nope"}}
    assert c.put(f"/api/projects/{pid}/config", json={"config": bad_profile}).status_code == 400
    assert c.put(f"/api/projects/{pid}/config", json={"config_yaml": "classes: [oops"}).status_code == 400
    assert c.get(f"/api/projects/{pid}").json()["config"] == cfg  # 失敗した保存は何も変えない

    # horse を dog に置き換えると、既存の horse 個体は COCO に出なくなることを知らせる
    r = c.put(f"/api/projects/{pid}/config", json={"config": {**cfg, "classes": [{"name": "dog", "description": ""}]}}).json()
    assert r["orphan_labels"] == {"horse": 1} and r["classes"] == ["dog"]
