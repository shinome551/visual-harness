"""実行時の共有資源（ストア・SAM2・プロジェクト別パイプライン）とバッチ推論ジョブ。"""

from __future__ import annotations

import logging
import queue
import threading
import traceback
from dataclasses import dataclass

from PIL import Image

from .config import ProjectConfig
from .memory import Memory
from .pipeline import Pipeline, load_image
from .seg.sam import Sam2Segmenter
from .store import Store
from .vlm.client import VLMClient
from .vlm.profiles import load_profiles
from .vlm.prompt import PromptContext

log = logging.getLogger("vharness")


def image_key(image_id: int) -> str:
    return f"img:{image_id}"


class ImageLocked(RuntimeError):
    """承認済みの画像は推論で上書きしない。承認を取り消すと再推論できる。"""


@dataclass
class _Cached:
    yaml: str
    pipe: Pipeline


class Runtime:
    def __init__(self, store: Store, sam: Sam2Segmenter | None = None, vlm_transport=None):
        self.store = store
        self._sam = sam
        self._sam_lock = threading.Lock()
        self._pipes: dict[int, _Cached] = {}
        self._img_cache: dict[int, Image.Image] = {}
        self._img_order: list[int] = []
        self._img_lock = threading.Lock()
        self.vlm_transport = vlm_transport  # テスト用に VLM の HTTP を差し替える
        self._jobs: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None
        self._cancel: set[int] = set()
        self.memory = Memory(store)

    # --- shared resources ---
    def sam(self, cfg: ProjectConfig) -> Sam2Segmenter:
        """SAM2 は 1 つだけ GPU に載せる。設定でモデルが変わったら載せ替える。"""
        with self._sam_lock:
            if self._sam is None or self._sam.model_name != cfg.sam.model:
                old, self._sam = self._sam, None
                if old is not None:
                    del old
                    import torch

                    torch.cuda.empty_cache()
                self._sam = Sam2Segmenter(cfg.sam)
            return self._sam

    def pipeline(self, pid: int) -> Pipeline:
        yaml_text = self.store.get_project(pid)["config_yaml"]
        c = self._pipes.get(pid)
        if c is None or c.yaml != yaml_text:
            cfg = ProjectConfig.from_yaml_text(yaml_text)
            profile = load_profiles(cfg.profiles_file)[cfg.vlm.profile]
            vlm = VLMClient(cfg.vlm, profile, transport=self.vlm_transport)
            c = _Cached(yaml_text, Pipeline(cfg, vlm=vlm, sam=self.sam(cfg)))
            self._pipes[pid] = c
        else:
            c.pipe._sam = self.sam(c.pipe.cfg)  # 他プロジェクトの設定で載せ替わっていることがある
        return c.pipe

    def image(self, image_id: int) -> Image.Image:
        """画像の読み込み（直近数枚をメモリに保持）。"""
        with self._img_lock:
            if image_id in self._img_cache:
                return self._img_cache[image_id]
            row = self.store.get_image(image_id)
            img = load_image(row["path"])
            self._img_cache[image_id] = img
            self._img_order.append(image_id)
            while len(self._img_order) > 4:
                self._img_cache.pop(self._img_order.pop(0), None)
            return img

    def memory_context(self, pid: int, exclude: int | None = None) -> tuple[PromptContext, int]:
        """L3 のガイドライン・例示とメモリのバージョン。"""
        pipe = self.pipeline(pid)
        return self.memory.context(pid, pipe.cfg, pipe.vlm, exclude)

    # --- predict ---
    def predict_image(self, image_id: int) -> int:
        row = self.store.get_image(image_id)
        if row["status"] == "approved":
            raise ImageLocked(f"image {image_id} is approved")
        pid = row["project_id"]
        pipe = self.pipeline(pid)
        img = self.image(image_id)
        ctx, mem_ver = self.memory_context(pid, exclude=image_id)
        try:
            res = pipe.predict(img, key=image_key(image_id), ctx=ctx)
        except Exception as e:
            self.store.add_run(image_id, {"profile": pipe.vlm.profile.name, "error": repr(e)})
            raise
        run = {
            "profile": pipe.vlm.profile.name,
            "prompt_hash": res.detect.prompt_hash,
            "memory_version": mem_ver,
            "raw_response": res.detect.raw_response,
            "latency_ms": res.detect.latency_ms,
        }
        self.store.replace_predictions(image_id, res.instances, run)
        return len(res.instances)

    def select_for_predict(self, pid: int, image_ids: list[int] | None, force: bool) -> list[int]:
        if image_ids:
            # 明示指定でも承認済みは除く（アップロード後の自動推論で既存の承認済み画像を上書きしない）
            return [i for i in image_ids if (r := self.store.get_image(i)) is not None and r["status"] != "approved"]
        status = ["pending", "predicted"] if force else ["pending"]
        return [r["id"] for r in self.store.list_images(pid, status=status, limit=10**9)]

    def submit_predict(self, pid: int, image_ids: list[int] | None = None, force: bool = False) -> int:
        ids = self.select_for_predict(pid, image_ids, force)
        jid = self.store.create_job(pid, "predict", len(ids))
        self._jobs.put((jid, ids))
        self._ensure_worker()
        return jid

    def cancel(self, jid: int) -> None:
        self._cancel.add(jid)

    def _ensure_worker(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._work, daemon=True, name="vh-jobs")
            self._worker.start()

    def _work(self) -> None:
        while True:
            jid, ids = self._jobs.get()
            try:
                self.run_predict_job(jid, ids)
            finally:
                self._jobs.task_done()

    def run_predict_job(self, jid: int, ids: list[int], on_progress=None) -> None:
        """GPU は 1 枚ずつ逐次に使う。1 枚の失敗はジョブ全体を止めない。承認済みの画像は飛ばす。"""
        self.store.update_job(jid, status="running")
        done = failed = 0
        last_err = None
        for iid in ids:
            if jid in self._cancel:
                self.store.update_job(jid, status="cancelled")
                return
            try:
                self.predict_image(iid)
                done += 1
            except ImageLocked:
                done += 1  # ジョブ投入後に承認された画像は飛ばす
            except Exception as e:
                failed += 1
                last_err = f"image {iid}: {e!r}"
                log.warning("predict failed for image %s\n%s", iid, traceback.format_exc())
            self.store.update_job(jid, done=done, failed=failed, error=last_err)
            if on_progress:
                on_progress(done, failed, len(ids))
        self.store.update_job(jid, status="done" if failed == 0 else "done_with_errors")

    def wait_idle(self) -> None:
        self._jobs.join()
