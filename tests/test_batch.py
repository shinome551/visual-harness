"""フェーズ2 統合: インポート → バッチ推論ジョブ（擬似 VLM + 実 SAM2）→ COCO エクスポート。"""

from __future__ import annotations

import json

import numpy as np
from pycocotools.coco import COCO

from vharness.coco import export_coco
from vharness.config import ProjectConfig
from vharness.masks import decode_rle, render
from vharness.pipeline import load_image
from vharness.service import Runtime
from vharness.store import Store
from vharness.types import Instance

from .conftest import FakeVLM, gemma_answer, iou, make_scene


def test_import_predict_export(tmp_path, sam, artifacts):
    imgs = tmp_path / "imgs"
    (imgs / "sub").mkdir(parents=True)
    s1 = make_scene(imgs / "a.jpg", seed=1)
    s2 = make_scene(imgs / "sub" / "b.jpg", seed=2)
    (imgs / "broken.jpg").write_bytes(b"not an image")
    (imgs / "notes.txt").write_text("ignored")

    store = Store(tmp_path / "vh.db")
    pid = store.create_project("t", ProjectConfig())
    r = store.import_dir(pid, imgs)
    assert (r["added"], len(r["errors"])) == (2, 1)
    assert store.import_dir(pid, imgs)["added"] == 0  # 再インポートは重複しない

    # 1 枚目: VLM の bbox が下側 25% 欠けている / 2 枚目: VLM サーバが 500 を返す
    vlm = FakeVLM([gemma_answer(s1, shrink_bottom=0.25), 500])
    rt = Runtime(store, sam=sam, vlm_transport=vlm.transport)
    rows = {r["path"]: r["id"] for r in store.list_images(pid)}
    id1, id2 = rows[str(s1.path)], rows[str(s2.path)]
    jid = rt.submit_predict(pid, [id1, id2])
    rt.wait_idle()

    job = store.get_job(jid)
    assert (job["status"], job["done"], job["failed"]) == ("done_with_errors", 1, 1)
    assert store.get_image(id1)["status"] == "predicted"
    assert store.get_image(id2)["status"] == "pending"  # 失敗した画像は未推論のまま
    assert store.list_runs(id2)[-1]["error"]

    # 送信した画像とプロンプト
    req = vlm.requests[0]
    assert req["model"] == "gemma4:e4b" and req["reasoning_effort"] == "none"
    assert "box_2d" in req["messages"][-1]["content"][1]["text"]

    insts = store.list_instances(id1)
    assert [i["label"] for i in insts] == ["horse", "horse"]  # 人は差し引き用で保存しない
    vis = [Instance(i["label"], i["bbox"], decode_rle(i["mask_rle"]), i["score"], attrs=i["attrs"]) for i in insts]
    render(load_image(s1.path), vis).save(artifacts / "a_pred.png")
    masks = {}
    for i in insts:
        m = decode_rle(i["mask_rle"])
        masks["A" if i["bbox"][0] < 400 else "B"] = (m, i)
    mA, iA = masks["A"]
    mB, iB = masks["B"]
    # bbox が欠けていても box 拡張で全身を取れている
    assert iou(mA, s1.gt["A"]) > 0.9, iou(mA, s1.gt["A"])
    assert iou(mB, s1.gt["B"]) > 0.9, iou(mB, s1.gt["B"])
    assert (mA & s1.gt["P"]).sum() < 0.02 * s1.gt["P"].sum()  # 人の画素を含まない
    assert iA["attrs"] == {"occluded": True, "truncated": False, "iscrowd": False}
    assert iB["attrs"]["truncated"] is True
    assert iA["sam_prompt"]["box"][3] > iA["sam_prompt"]["vlm_box"][3]  # 下辺が広がった

    run = store.list_runs(id1)[-1]
    assert run["prompt_hash"] and run["profile"] == "gemma4" and "box_2d" in run["raw_response"]

    # エクスポート: approved のみが既定
    assert export_coco(store, pid)["images"] == []
    store.set_status(id1, "approved")
    doc = export_coco(store, pid, relative_to=imgs)
    out = artifacts / "coco.json"
    out.write_text(json.dumps(doc))
    coco = COCO(str(out))
    assert coco.imgs[id1]["file_name"] == "a.jpg"
    anns = coco.loadAnns(coco.getAnnIds(imgIds=[id1]))
    assert len(anns) == 2 and {a["category_id"] for a in anns} == {1}
    for a in anns:
        m = coco.annToMask(a).astype(bool)
        assert a["area"] == m.sum()
        x, y, w, h = a["bbox"]
        ys, xs = np.nonzero(m)
        assert (x, y, x + w, y + h) == (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)



def test_force_repredict_keeps_reviewed_images(tmp_path, sam):
    """再推論で、レビュー中・承認済みの画像は上書きしない。"""
    s = make_scene(tmp_path / "a.jpg")
    make_scene(tmp_path / "b.jpg", seed=3)
    store = Store(tmp_path / "vh.db")
    pid = store.create_project("t", ProjectConfig())
    store.import_dir(pid, tmp_path)
    rt = Runtime(store, sam=sam, vlm_transport=FakeVLM([gemma_answer(s)]).transport)
    ids = [r["id"] for r in store.list_images(pid)]
    rt.run_predict_job(store.create_job(pid, "predict", 2), ids)
    store.set_status(ids[0], "approved")
    assert rt.select_for_predict(pid, None, force=False) == []
    assert rt.select_for_predict(pid, None, force=True) == [ids[1]]
