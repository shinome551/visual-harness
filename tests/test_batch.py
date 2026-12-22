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
    """再推論で、レビュー中・承認済みの画像は上書きしない。承認済みは画像 ID を指定しても推論しない。"""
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
    # 画像 ID を明示しても承認済みは除く。ジョブ投入後に承認された画像も上書きしない
    assert rt.select_for_predict(pid, ids, force=False) == [ids[1]]
    n0 = len(store.list_instances(ids[0], with_mask=False))
    store.add_instance(ids[0], store.load_instances(ids[0])[0][1])
    jid = store.create_job(pid, "predict", 1)
    rt.run_predict_job(jid, [ids[0]])
    assert store.get_job(jid)["failed"] == 0
    assert len(store.list_instances(ids[0], with_mask=False)) == n0 + 1
    assert store.get_image(ids[0])["status"] == "approved"


def test_exclusion_classes_and_geometric_occlusion(tmp_path, sam, artifacts):
    """馬具を含めない設定: 鞍を検出して馬から差し引く（遮蔽ではない）。人の後ろの馬は VLM が見逃しても occluded になる。"""
    from vharness.pipeline import Pipeline
    from vharness.vlm.client import VLMClient
    from vharness.vlm.profiles import BUILTIN

    s = make_scene(tmp_path / "a.jpg", tack=True)
    W, H = s.size
    items = [
        {"label": lab, "box_2d": [round(b[1] / H * 1000), round(b[0] / W * 1000), round(b[3] / H * 1000), round(b[2] / W * 1000)], "occluded": False}
        for lab, b in (("horse", s.boxes["A"]), ("horse", s.boxes["B"]), ("person", s.boxes["P"]), ("tack", s.boxes["T"]))
    ]
    vlm = FakeVLM([json.dumps(items)])
    cfg = ProjectConfig.from_yaml_text("policy: {include_tack: false, exclude: [{name: fence, description: wooden fence}]}")
    pipe = Pipeline(cfg, vlm=VLMClient(cfg.vlm, BUILTIN["gemma4"], transport=vlm.transport), sam=sam)
    img = load_image(s.path)
    res = pipe.predict(img, key="t")
    render(img, res.instances, res.aux_instances).save(artifacts / "pred.png")

    prompt = vlm.requests[0]["messages"][-1]["content"][1]["text"]
    assert "tack (saddle" in prompt and "fence (wooden fence)" in prompt
    assert "['horse', 'person', 'tack', 'fence']" in prompt
    assert "and its tack" not in prompt

    a, b = sorted(res.instances, key=lambda i: i.bbox[0])
    assert iou(a.mask, s.gt["A"]) > 0.9 and iou(b.mask, s.gt["B"]) > 0.9
    assert (b.mask & s.gt["T"]).sum() < 0.02 * s.gt["T"].sum()  # 鞍は差し引かれた
    assert a.attrs["occluded"] is True  # 手前の人に接している
    assert b.attrs["occluded"] is False  # 鞍は遮蔽物ではない
