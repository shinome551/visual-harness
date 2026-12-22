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
