"""フェーズ4: L2 再問合せ（提案→確定）と L3 記憶（例示・ガイドライン）が次の検出プロンプトに効くこと。"""

from __future__ import annotations

import base64
import io
import json

import numpy as np
from PIL import Image

from vharness.masks import color, decode_rle
from vharness.vlm.parse import parse_detections
from vharness.vlm.profiles import BUILTIN, to_pixel_bbox

from .conftest import iou, last_text
from .test_api import wait_job


def images_in(body: dict) -> list[Image.Image]:
    out = []
    for m in body["messages"]:
        if isinstance(m["content"], list):
            for p in m["content"]:
                if p["type"] == "image_url":
                    out.append(Image.open(io.BytesIO(base64.b64decode(p["image_url"]["url"].split(",", 1)[1]))).convert("RGB"))
    return out


def test_requery_proposals_are_confirmed_by_user(app_env, artifacts):
    c, store, vlm, pid = app_env["client"], app_env["store"], app_env["vlm"], app_env["pid"]
    iid, s = next(iter(app_env["scenes"].items()))
    wait_job(c, c.post(f"/api/projects/{pid}/predict", json={}).json()["id"])
    base = f"/api/images/{iid}/instances"
    a = c.get(base).json()[0]

    r = c.post(f"/api/images/{iid}:requery", json={"text": "右の馬が見落とされている"}).json()

    # VLM には番号付き bbox を描いた画像と指摘文が送られる
    body = vlm.requests[-1]
    assert '"右の馬が見落とされている"' in last_text(body)
    (som,) = images_in(body)
    som.save(artifacts / "som.png")
    x1, y1, x2, y2 = (int(v) for v in a["bbox"])
    edge = np.asarray(som)[(y1 + y2) // 2, x1 : x1 + 3]
    assert np.abs(edge.astype(int) - color(0)).max(axis=1).min() < 40  # A の枠が 1 番の色で描かれている

    # 提案: B の追加と #1 の削除。A と同じ領域の追加は重複として捨てる
    props = r["proposals"]
    assert [p["kind"] for p in props] == ["add", "remove"]
    assert iou(decode_rle(props[0]["preview_rle"]), s.gt["B"]) > 0.9
    assert props[1]["instance_id"] == a["id"]
    assert len(c.get(base).json()) == 1  # まだ何も変わっていない

    # ユーザーは追加だけ採用し、誤った削除は却下
    res = c.post(f"/api/images/{iid}/requery/{r['event_id']}:apply", json={"accept": [0]}).json()
    assert res["rejected"] == [1]
    insts = c.get(base).json()
    assert [i["id"] == a["id"] for i in insts] == [True, False]
    assert iou(decode_rle(insts[1]["mask_rle"]), s.gt["B"]) > 0.9
    ev = c.get(f"/api/images/{iid}/events").json()
    assert [e["kind"] for e in ev] == ["requery", "add", "requery_apply"]
    assert ev[1]["payload"]["origin"] == "requery"
    assert c.post(f"/api/images/{iid}/requery/{r['event_id']}:apply", json={"accept": [5]}).status_code == 400


def test_memory_reaches_next_detection_prompt(app_env):
    c, store, vlm, pid = app_env["client"], app_env["store"], app_env["vlm"], app_env["pid"]
    (i1, s1), (i2, _) = app_env["scenes"].items()
    wait_job(c, c.post(f"/api/projects/{pid}/predict", json={}).json()["id"])
    first_run = store.list_runs(i2)[-1]
    assert first_run["memory_version"] == 0
    assert c.post(f"/api/projects/{pid}/guidelines:propose").status_code == 409  # 承認済みの修正がまだ無い

    # 画像 1: 見落とした B を追加して承認 → 例示になる
    by, bx = np.argwhere(s1.gt["B"]).mean(axis=0)
    c.post(f"/api/images/{i1}/instances", json={"label": "horse", "points": [[bx, by]], "labels": [1]})
    c.post(f"/api/images/{i1}:approve")
    mem = c.get(f"/api/projects/{pid}/memory").json()
    assert mem["version"] == 1 and [e["image_id"] for e in mem["examples"]] == [i1]

    # ガイドライン案: 修正履歴が VLM に渡り、案は proposed で入る（まだプロンプトに入らない）
    gs = c.post(f"/api/projects/{pid}/guidelines:propose").json()
    assert "missed horse: large, middle-right" in last_text(vlm.requests[-1])
    assert [g["status"] for g in gs] == ["proposed", "proposed"]
    assert c.post(f"/api/projects/{pid}/guidelines:propose").status_code == 409  # 同じ修正から二度作らない
    c.patch(f"/api/guidelines/{gs[0]['id']}", json={"status": "active", "text": "Detect horses cut off at the right edge."})
    c.patch(f"/api/guidelines/{gs[1]['id']}", json={"status": "rejected"})
    c.post(f"/api/projects/{pid}/guidelines", json={"text": "Shadows are not horses."})
    version = c.get(f"/api/projects/{pid}/memory").json()["version"]
    assert version == 3

    # 画像 2 を再推論: 例示（画像 + 正解）とガイドラインが入る
    wait_job(c, c.post(f"/api/projects/{pid}/predict", json={"image_ids": [i2]}).json()["id"])
    body = vlm.requests[-1]
    roles = [m["role"] for m in body["messages"]]
    assert roles == ["user", "assistant", "user"]
    ex_img, target_img = images_in(body)
    assert ex_img.size == target_img.size == (960, 640)
    ex_prompt = body["messages"][0]["content"][1]["text"]
    assert "person" not in ex_prompt  # 例示の正解に補助クラスは無いので、例示ターンでも要求しない
    prompt = last_text(body)
    assert "Detect horses cut off at the right edge." in prompt and "Shadows are not horses." in prompt
    assert "image edge.\"" not in prompt and "Do not merge" not in prompt  # 却下・編集前の文は入らない

    # 例示の正解 bbox はモデル座標系（yxyx, 0-1000）で、戻すと承認済みの bbox に一致する
    answer = parse_detections(body["messages"][1]["content"])
    approved = sorted(i["bbox"] for i in store.list_instances(i1, with_mask=False))
    back = sorted(to_pixel_bbox(BUILTIN["gemma4"], d["bbox"], (960, 640), (960, 640)) for d in answer)
    assert len(back) == 2 and np.allclose(back, approved, atol=1.0)
    assert json.loads(body["messages"][1]["content"].strip("`json\n"))[0]["occluded"] is True

    run = store.list_runs(i2)[-1]
    assert run["memory_version"] == version and run["prompt_hash"] != first_run["prompt_hash"]
