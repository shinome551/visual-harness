"""画像アップロード: 保存先・重複排除・不正ファイルの拒否・新規分だけの推論。"""

from __future__ import annotations

from .conftest import make_scene
from .test_api import wait_job


def test_upload_saves_dedupes_and_predicts_new_only(app_env, tmp_path):
    c, store, pid = app_env["client"], app_env["store"], app_env["pid"]
    s = make_scene(tmp_path / "x.jpg", seed=7)
    data = s.path.read_bytes()
    before = {r["id"] for r in store.list_images(pid)}

    files = [
        ("files", ("馬 1.JPG", data, "image/jpeg")),
        ("files", ("copy.jpg", data, "image/jpeg")),  # 同じ内容・別名 → 1 枚にまとめる
        ("files", ("fake.jpg", b"not an image", "image/jpeg")),
        ("files", ("notes.txt", b"hello", "text/plain")),
        ("files", ("../../evil.png", make_scene(tmp_path / "y.png", seed=8).path.read_bytes(), "image/png")),
    ]
    r = c.post(f"/api/projects/{pid}/images:upload", files=files).json()

    assert [a["name"] for a in r["added"]] == ["馬 1.JPG", "../../evil.png"]
    assert [a["name"] for a in r["skipped"]] == ["copy.jpg"]
    assert r["skipped"][0]["image_id"] == r["added"][0]["image_id"]
    assert {e["name"]: e["error"].split(":")[0] for e in r["errors"]} == {"fake.jpg": "not a valid image", "notes.txt": "unsupported file type"}

    # data/uploads/<pid>/ にハッシュ付きの名前で保存（パス区切りは捨てる）
    up = tmp_path / "uploads" / str(pid)
    saved = sorted(p.name for p in up.iterdir())
    assert len(saved) == 2 and not any(p.endswith(".part") for p in saved)
    assert all((up / n).stat().st_mode & 0o777 == 0o644 for n in saved)
    assert any(n.endswith("_1.JPG") and "馬" in n for n in saved) and any(n.endswith("_evil.png") for n in saved)
    new_ids = [a["image_id"] for a in r["added"]]
    for iid in new_ids:
        im = store.get_image(iid)
        assert im["path"].startswith(str(up)) and (im["width"], im["height"]) == (960, 640)

    # 推論ジョブは新規の 2 枚だけ
    job = wait_job(c, r["job"]["id"])
    assert (job["status"], job["total"]) == ("done", 2)
    assert {i: store.get_image(i)["status"] for i in new_ids} == {i: "predicted" for i in new_ids}
    assert all(store.get_image(i)["status"] == "pending" for i in before)

    # 再アップロードは登録済み扱い、ジョブも作らない
    r2 = c.post(f"/api/projects/{pid}/images:upload", files=files[:1]).json()
    assert r2["added"] == [] and r2["job"] is None and len(list(up.iterdir())) == 2
    assert c.post("/api/projects/999/images:upload", files=files[:1]).status_code == 404
