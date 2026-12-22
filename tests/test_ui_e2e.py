"""フェーズ3 UI E2E（実ブラウザ）: 一括推論 → エディタで見落としを追加・ブラシ消去・属性変更 → 承認。

スクリーンショットを out/test-artifacts/<test名>/ に残す。
"""

from __future__ import annotations

import socket
import threading
import time

import numpy as np
import pytest
import uvicorn

from vharness.masks import decode_rle

pw = pytest.importorskip("playwright.sync_api")


@pytest.fixture
def server(app_env):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app_env["app"], host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    while not srv.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    th.join(5)


@pytest.fixture
def page():
    with pw.sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome")
        except Exception:
            try:
                browser = p.chromium.launch()
            except Exception as e:
                pytest.skip(f"no browser: {e}")
        pg = browser.new_page(viewport={"width": 1400, "height": 900})
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        yield pg
        browser.close()
        assert not errors, errors


def screen_xy(page, x, y):
    """元画像座標 → ページ座標。"""
    return page.evaluate(
        """([x, y]) => { const r = cv.getBoundingClientRect();
            return [r.left + (x * V.scale * V.zoom + V.ox) / devicePixelRatio, r.top + (y * V.scale * V.zoom + V.oy) / devicePixelRatio]; }""",
        [x, y],
    )


def test_review_flow(server, page, app_env, artifacts):
    store, pid = app_env["store"], app_env["pid"]
    iid, s = next(iter(app_env["scenes"].items()))

    page.goto(f"{server}/#/p/{pid}")
    page.get_by_role("button", name="未推論を一括推論").click()
    page.wait_for_function("document.querySelectorAll('#image-grid .badge.predicted').length === 2", timeout=60000)
    page.screenshot(path=artifacts / "1_list.png")

    page.get_by_role("button", name="レビュー開始").click()
    page.wait_for_function("document.querySelectorAll('#inst-list li').length === 1")
    assert page.evaluate("S.image.id") == iid

    # N → 見落とした馬 B の中心をクリックして追加
    by, bx = np.argwhere(s.gt["B"]).mean(axis=0)
    page.keyboard.press("n")
    page.mouse.click(*screen_xy(page, bx, by))
    page.wait_for_function("document.querySelectorAll('#inst-list li').length === 2")
    page.screenshot(path=artifacts / "2_added.png")
    added = store.list_instances(iid)[-1]
    assert added["source"] == "user"
    assert (decode_rle(added["mask_rle"]) & s.gt["B"]).sum() > 0.9 * s.gt["B"].sum()

    # 馬 A を Shift+クリックで選択 → B でブラシ消去
    a = store.list_instances(iid)[0]
    area0 = decode_rle(a["mask_rle"]).sum()
    page.keyboard.down("Shift")
    page.mouse.click(*screen_xy(page, 200, 320))
    page.keyboard.up("Shift")
    assert page.evaluate("S.sel") == [a["id"]]
    page.keyboard.press("b")
    page.mouse.move(*screen_xy(page, 150, 320))
    page.mouse.down()
    for x in range(160, 290, 10):
        page.mouse.move(*screen_xy(page, x, 320))
    page.mouse.up()
    for _ in range(100):
        if [e["kind"] for e in store.list_events(iid)][-1] == "erase":
            break
        page.wait_for_timeout(100)
    page.wait_for_function("!busy")
    page.keyboard.press("Escape")
    area1 = decode_rle(store.get_instance(a["id"])["mask_rle"]).sum()
    assert area1 < area0
    page.screenshot(path=artifacts / "3_erased.png")

    # 属性: occluded を外す
    page.locator(f"#inst-list li[data-id='{a['id']}'] input[data-attr='occluded']").uncheck()
    page.wait_for_timeout(300)
    assert store.get_instance(a["id"])["attrs"]["occluded"] is False

    # A で承認して次の画像へ
    page.keyboard.press("a")
    nxt = next(k for k in app_env["scenes"] if k != iid)
    page.wait_for_function(f"location.hash === '#/i/{nxt}'")
    assert store.get_image(iid)["status"] == "approved"
    kinds = [e["kind"] for e in store.list_events(iid)]
    assert kinds == ["add", "erase", "patch", "approve"]
    page.wait_for_function("document.querySelectorAll('#inst-list li').length >= 1")
    page.screenshot(path=artifacts / "4_next.png")

    # 承認済みの画像は再推論ボタンを出さず、承認を取り消すと出す
    page.goto(f"{server}/#/i/{iid}")
    page.wait_for_function(f"S.image && S.image.id === {iid} && S.image.status === 'approved'")
    assert page.locator("#btn-repredict").is_hidden()
    page.get_by_role("button", name="承認を取り消す").click()
    page.wait_for_function("S.image.status === 'in_review'")
    assert page.locator("#btn-repredict").is_visible()
    assert page.locator("#btn-unapprove").is_hidden()
    assert store.get_image(iid)["status"] == "in_review"
    page.screenshot(path=artifacts / "5_unapproved.png")


def test_requery_and_guidelines_ui(server, page, app_env, artifacts):
    """L2: 指摘 → 提案を確認して一部だけ適用 / L3: 承認後にガイドライン案を生成して採用。"""
    c, store, pid = app_env["client"], app_env["store"], app_env["pid"]
    iid, s = next(iter(app_env["scenes"].items()))
    job = c.post(f"/api/projects/{pid}/predict", json={}).json()
    while store.get_job(job["id"])["status"] in ("queued", "running"):
        time.sleep(0.1)

    page.goto(f"{server}/#/i/{iid}")
    page.wait_for_function("document.querySelectorAll('#inst-list li').length === 1")
    page.fill("#feedback", "右の馬が見落とされている")
    page.get_by_role("button", name="VLM に再問合せ").click()
    page.wait_for_function("document.querySelectorAll('#proposal-list li').length === 2")
    assert page.inner_text("#proposal-list") == "提案1 追加: horse\n提案2 削除: #1 horse"
    page.screenshot(path=artifacts / "1_proposals.png")
    page.locator("#proposal-list li").nth(1).locator("input").uncheck()  # 誤った削除は採用しない
    page.get_by_role("button", name="選択した提案を適用").click()
    page.wait_for_function("document.querySelectorAll('#inst-list li').length === 2")
    assert page.is_hidden("#proposals")
    page.screenshot(path=artifacts / "2_applied.png")

    page.get_by_role("button", name="承認して次へ").click()
    page.wait_for_function(f"location.hash !== '#/i/{iid}'")

    page.goto(f"{server}/#/p/{pid}")
    page.click("#memory summary")
    page.wait_for_function("document.querySelector('#mem-version').textContent === 'v1'")
    assert f"#{iid}" in page.inner_text("#examples")
    page.get_by_role("button", name="修正履歴からガイドライン案を生成").click()
    page.wait_for_function("document.querySelectorAll('#guidelines li').length === 2")
    first = page.locator("#guidelines li").first
    first.locator("input").fill("Detect horses cut off at the right edge.")
    first.locator("input").press("Enter")
    page.wait_for_timeout(200)
    first.get_by_role("button", name="採用").click()
    page.wait_for_function("document.querySelector('#guidelines li .badge').textContent === 'active'")
    page.screenshot(path=artifacts / "3_guidelines.png")
    g = store.list_guidelines(pid)
    assert [(x["text"], x["status"]) for x in g] == [
        ("Detect horses cut off at the right edge.", "active"),
        ("Do not merge a person into a horse.", "proposed"),
    ]
    ctx, _ = app_env["rt"].memory_context(pid)
    assert ctx.guidelines == ["Detect horses cut off at the right edge."]


def test_settings_ui(server, page, app_env, artifacts):
    """設定画面: 除外クラス・ポリシー・記憶を変えて保存し、次の検出プロンプトに反映される。"""
    store, pid, vlm = app_env["store"], app_env["pid"], app_env["vlm"]
    page.goto(f"{server}/#/p/{pid}")
    page.get_by_role("link", name="設定").click()
    page.wait_for_function("document.querySelector('#classes tbody input')?.value === 'horse'")
    assert page.input_value("[data-path='vlm.model']") == "gemma4:e4b"
    assert page.input_value("#profile-select") == "gemma4"
    assert "yxyx" in page.inner_text("#profile-desc")

    page.get_by_role("button", name="接続テスト").click()
    page.wait_for_function("document.querySelector('#vlm-test').textContent.startsWith('接続 OK')")

    page.uncheck("[data-path='policy.include_tack']")
    page.get_by_role("button", name="除外クラスを追加").click()
    row = page.locator("#exclude tbody tr").last
    row.locator("[data-field='name']").fill("fence")
    row.locator("[data-field='description']").fill("wooden paddock fence")
    page.fill("[data-path='memory.max_examples']", "0")
    page.select_option("[data-path='sam.model']", "facebook/sam2.1-hiera-small")
    page.get_by_role("button", name="保存", exact=True).click()
    page.wait_for_function("document.querySelector('#settings-msg').textContent.startsWith('保存しました')")
    page.screenshot(path=artifacts / "settings.png", full_page=True)

    cfg = store.project_config(pid)
    assert cfg.policy.include_tack is False and cfg.memory.max_examples == 0
    assert [(e.name, e.description, e.occludes) for e in cfg.policy.exclude] == [("fence", "wooden paddock fence", True)]
    assert cfg.vlm.api_key is None  # 空欄は null のまま

    # YAML 編集: 壊れた YAML はエラーを表示し、保存しない
    page.click("details summary >> text=YAML で編集")
    page.fill("#config-yaml", "classes: [oops")
    page.get_by_role("button", name="YAML を保存").click()
    page.wait_for_function("document.querySelector('#settings-msg').textContent.includes('invalid config')")
    assert store.project_config(pid).policy.include_tack is False

    # 次の検出プロンプトに除外クラスが入る
    iid = next(iter(app_env["scenes"]))
    app_env["rt"].predict_image(iid)
    prompt = vlm.requests[-1]["messages"][-1]["content"][1]["text"]
    assert "fence (wooden paddock fence)" in prompt and "tack (saddle" in prompt


def test_drag_and_drop_upload(server, page, app_env, artifacts, tmp_path):
    """画像一覧に画像 2 枚とテキストを 1 つドロップ → アップロードされ、推論まで進む。"""
    import base64

    from .conftest import make_scene

    store, pid = app_env["store"], app_env["pid"]
    a = base64.b64encode(make_scene(tmp_path / "d1.jpg", seed=11).path.read_bytes()).decode()
    b = base64.b64encode(make_scene(tmp_path / "d2.jpg", seed=12).path.read_bytes()).decode()
    page.goto(f"{server}/#/p/{pid}")
    page.wait_for_function("document.querySelectorAll('#image-grid .thumb').length === 2")

    page.evaluate(
        """([a, b]) => {
            const file = (b64, name, type) => new File([Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))], name, { type });
            const dt = new DataTransfer();
            dt.items.add(file(a, "drop1.jpg", "image/jpeg"));
            dt.items.add(file(b, "drop2.jpg", "image/jpeg"));
            dt.items.add(new File(["memo"], "memo.txt", { type: "text/plain" }));
            const target = document.querySelector("#view-images");
            for (const type of ["dragenter", "dragover"]) target.dispatchEvent(new DragEvent(type, { dataTransfer: dt, bubbles: true, cancelable: true }));
            window.__overlay = !document.querySelector("#drop-overlay").hidden;
            target.dispatchEvent(new DragEvent("drop", { dataTransfer: dt, bubbles: true, cancelable: true }));
        }""",
        [a, b],
    )
    assert page.evaluate("window.__overlay") is True
    assert page.is_hidden("#drop-overlay")
    page.wait_for_function("document.querySelector('#upload-status').textContent.startsWith('追加 2 枚')")
    assert "画像以外 1 件を無視" in page.inner_text("#upload-status")
    page.wait_for_function("document.querySelectorAll('#image-grid .thumb').length === 4")
    page.wait_for_function("document.querySelectorAll('#image-grid .badge.predicted').length === 2", timeout=60000)
    page.screenshot(path=artifacts / "uploaded.png")
    uploaded = [r for r in store.list_images(pid) if "/uploads/" in r["path"]]
    assert sorted(r["path"].rsplit("_", 1)[1] for r in uploaded) == ["drop1.jpg", "drop2.jpg"]
    assert all(r["status"] == "predicted" for r in uploaded)
