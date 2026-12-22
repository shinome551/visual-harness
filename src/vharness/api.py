"""FastAPI アプリ。UI は static/ の素の JS。"""

from __future__ import annotations

import io
import threading
import time
from pathlib import Path

import yaml
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, ValidationError

from .coco import export_coco
from .config import ProjectConfig
from .edit import Editor, EditError, display_rle
from .memory import NoNewFeedback
from . import requery as l2
from .service import Runtime, image_key
from .store import STATUSES, Store
from .uploads import UploadError, save_upload
from .vlm.client import VLMClient
from .vlm.profiles import load_profiles

STATIC = Path(__file__).parent / "static"


class ProjectIn(BaseModel):
    name: str
    config_yaml: str | None = None


class ConfigIn(BaseModel):
    config_yaml: str | None = None
    config: dict | None = None


class VLMTestIn(BaseModel):
    config: dict | None = None  # 保存前の設定で試す


class ImportIn(BaseModel):
    directory: str
    recursive: bool = True


class PredictIn(BaseModel):
    image_ids: list[int] | None = None
    force: bool = False


class PromptIn(BaseModel):
    box: list[float] | None = None
    points: list[list[float]] | None = None
    labels: list[int] | None = None


class CreateIn(PromptIn):
    label: str


class PatchIn(BaseModel):
    label: str | None = None
    attrs: dict | None = None


class EraseIn(BaseModel):
    strokes: list[dict]


class MergeIn(BaseModel):
    ids: list[int]


class RequeryIn(BaseModel):
    text: str


class ApplyIn(BaseModel):
    accept: list[int]


class GuidelineIn(BaseModel):
    text: str
    status: str = "active"


class GuidelinePatch(BaseModel):
    text: str | None = None
    status: str | None = None


GUIDELINE_STATUSES = ("proposed", "active", "rejected")


def create_app(
    store: Store, runtime: Runtime | None = None, cache_dir: Path | None = None, uploads_dir: Path | None = None
) -> FastAPI:
    rt = runtime or Runtime(store)
    ed = Editor(rt)
    cache = cache_dir or Path(store.path).parent / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    uploads = uploads_dir or Path(store.path).parent / "uploads"
    app = FastAPI(title="visual-harness")
    app.state.runtime = rt

    @app.exception_handler(KeyError)
    def _key_error(_, e):
        return JSONResponse({"detail": f"not found: {e}"}, status_code=404)

    @app.exception_handler(EditError)
    def _edit_error(_, e):
        return JSONResponse({"detail": str(e)}, status_code=400)

    def project_or_404(pid: int) -> dict:
        p = store.get_project(pid)
        if p is None:
            raise HTTPException(404, "project not found")
        return p

    def image_or_404(iid: int) -> dict:
        im = store.get_image(iid)
        if im is None:
            raise HTTPException(404, "image not found")
        return im

    def inst_or_404(image_id: int, inst_id: int) -> dict:
        inst = store.get_instance(inst_id)
        if inst is None or inst["image_id"] != image_id:
            raise HTTPException(404, "instance not found")
        return inst

    # --- projects ---
    @app.get("/api/projects")
    def list_projects():
        return [{**p, "counts": store.status_counts(p["id"])} for p in store.list_projects()]

    @app.post("/api/projects", status_code=201)
    def create_project(body: ProjectIn):
        try:
            cfg = ProjectConfig.from_yaml_text(body.config_yaml) if body.config_yaml else ProjectConfig()
        except (ValidationError, ValueError, yaml.YAMLError) as e:
            raise HTTPException(400, f"invalid config: {e}")
        if store.find_project(body.name):
            raise HTTPException(409, "project exists")
        return store.get_project(store.create_project(body.name, cfg))

    @app.get("/api/projects/{pid}")
    def get_project(pid: int):
        p = project_or_404(pid)
        cfg = ProjectConfig.from_yaml_text(p["config_yaml"])
        return {
            **p,
            "counts": store.status_counts(pid),
            "classes": cfg.class_names,
            "attributes": cfg.attributes,
            "config": cfg.model_dump(),
        }

    def parse_config(body) -> ProjectConfig:
        try:
            if body.config is not None:
                cfg = ProjectConfig.model_validate(body.config)
            elif body.config_yaml is not None:
                cfg = ProjectConfig.from_yaml_text(body.config_yaml)
            else:
                raise ValueError("config or config_yaml required")
            if not cfg.classes:
                raise ValueError("at least one class is required")
            profiles = load_profiles(cfg.profiles_file)
        except (ValidationError, ValueError, OSError, yaml.YAMLError) as e:
            raise HTTPException(400, f"invalid config: {e}")
        if cfg.vlm.profile not in profiles:
            raise HTTPException(400, f"unknown profile: {cfg.vlm.profile}")
        return cfg

    @app.put("/api/projects/{pid}/config")
    def put_config(pid: int, body: ConfigIn):
        project_or_404(pid)
        cfg = parse_config(body)
        store.update_project_config(pid, cfg)
        # クラスから外したラベルの個体は COCO に出力されない
        orphans = store.label_counts(pid, exclude=cfg.class_names)
        return {**get_project(pid), "orphan_labels": orphans}

    @app.get("/api/profiles")
    def profiles(pid: int | None = None):
        cfg = store.project_config(pid) if pid else ProjectConfig()
        return [p.model_dump() for p in load_profiles(cfg.profiles_file).values()]

    @app.post("/api/projects/{pid}/vlm:test")
    def vlm_test(pid: int, body: VLMTestIn):
        """VLM への接続確認（テキストのみの短い問い合わせ）。"""
        project_or_404(pid)
        cfg = parse_config(body) if body.config is not None else store.project_config(pid)
        client = VLMClient(cfg.vlm, load_profiles(cfg.profiles_file)[cfg.vlm.profile], transport=rt.vlm_transport)
        t0 = time.perf_counter()
        try:
            reply = client.chat([{"role": "user", "content": "Reply with the single word OK."}])
            return {"ok": True, "latency_ms": int((time.perf_counter() - t0) * 1000), "reply": reply[:200]}
        except Exception as e:  # 接続エラー・HTTP エラーをそのまま見せる
            return {"ok": False, "latency_ms": int((time.perf_counter() - t0) * 1000), "error": f"{type(e).__name__}: {e}"[:500]}

    @app.post("/api/projects/{pid}/images:import")
    def import_images(pid: int, body: ImportIn):
        project_or_404(pid)
        try:
            return store.import_dir(pid, body.directory, body.recursive)
        except FileNotFoundError:
            raise HTTPException(400, f"directory not found: {body.directory}")

    @app.post("/api/projects/{pid}/images:upload")
    def upload_images(pid: int, files: list[UploadFile] = File(...), predict: bool = True):
        """画像をアップロードして登録する。predict=true なら新規分の推論ジョブを始める。"""
        project_or_404(pid)
        added, skipped, errors = [], [], []
        for f in files:
            name = f.filename or "image"
            try:
                r = save_upload(store, uploads, pid, name, f.file)
            except UploadError as e:
                errors.append({"name": name, "error": str(e)})
                continue
            (added if r["created"] else skipped).append(r)
        job = None
        if predict and added:
            job = store.get_job(rt.submit_predict(pid, [r["image_id"] for r in added]))
        return {"added": added, "skipped": skipped, "errors": errors, "job": job}

    @app.get("/api/projects/{pid}/images")
    def list_images(pid: int, status: list[str] | None = Query(None), limit: int = 200, offset: int = 0):
        project_or_404(pid)
        if status and not set(status) <= set(STATUSES):
            raise HTTPException(400, "bad status")
        return store.list_images(pid, status, limit, offset)

    @app.post("/api/projects/{pid}/predict", status_code=202)
    def predict(pid: int, body: PredictIn):
        project_or_404(pid)
        jid = rt.submit_predict(pid, body.image_ids, body.force)
        return store.get_job(jid)

    @app.get("/api/jobs/{jid}")
    def get_job(jid: int):
        j = store.get_job(jid)
        if j is None:
            raise HTTPException(404, "job not found")
        return j

    @app.post("/api/jobs/{jid}:cancel")
    def cancel_job(jid: int):
        rt.cancel(jid)
        return {"ok": True}

    @app.get("/api/projects/{pid}/jobs")
    def list_jobs(pid: int):
        return store.list_jobs(pid)

    @app.get("/api/projects/{pid}/export/coco")
    def export(pid: int, status: list[str] = Query(["approved"]), relative_to: str | None = None):
        project_or_404(pid)
        return export_coco(store, pid, tuple(status), relative_to)

    # --- images ---
    @app.get("/api/images/{iid}")
    def get_image(iid: int):
        im = image_or_404(iid)
        nxt = store.next_image(im["project_id"], after=iid)
        # 対話的修正に備え、画像埋め込みを裏で計算しておく
        threading.Thread(target=_warm, args=(iid,), daemon=True).start()
        return {**im, "next_id": nxt["id"] if nxt and nxt["id"] != iid else None, "runs": len(store.list_runs(iid))}

    def _warm(iid: int) -> None:
        try:
            im = store.get_image(iid)
            rt.pipeline(im["project_id"]).sam.warm(image_key(iid), rt.image(iid))
        except Exception:
            pass

    @app.get("/api/images/{iid}/file")
    def image_file(iid: int, max: int = 2048):
        im = image_or_404(iid)
        path = cache / f"{iid}_{max}.jpg"
        if not path.exists():
            img = rt.image(iid).copy()
            img.thumbnail((max, max), Image.BILINEAR if max <= 512 else Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=88)
            path.write_bytes(buf.getvalue())
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/images/{iid}/instances")
    def get_instances(iid: int, max: int | None = None):
        im = image_or_404(iid)
        insts = store.list_instances(iid)
        if max:
            scale = min(1.0, max / max_side(im))
            for i in insts:
                i["mask_rle"] = display_rle(i["mask_rle"], scale)
        return insts

    def max_side(im: dict) -> int:
        return max(im["width"], im["height"])

    def _with_display(inst: dict, iid: int, max: int | None) -> dict:
        if max:
            inst["mask_rle"] = display_rle(inst["mask_rle"], min(1.0, max / max_side(image_or_404(iid))))
        return inst

    @app.get("/api/images/{iid}/events")
    def get_events(iid: int):
        image_or_404(iid)
        return store.list_events(iid)

    @app.get("/api/images/{iid}/runs")
    def get_runs(iid: int):
        image_or_404(iid)
        return store.list_runs(iid)

    @app.post("/api/images/{iid}/instances", status_code=201)
    def create_instance(iid: int, body: CreateIn, max: int | None = None):
        image_or_404(iid)
        return _with_display(ed.create(iid, body.label, body.box, body.points, body.labels), iid, max)

    @app.post("/api/images/{iid}/instances/{inst_id}:refine")
    def refine(iid: int, inst_id: int, body: PromptIn, max: int | None = None):
        inst_or_404(iid, inst_id)
        return _with_display(ed.refine(iid, inst_id, body.box, body.points, body.labels), iid, max)

    @app.post("/api/images/{iid}/instances/{inst_id}:erase")
    def erase(iid: int, inst_id: int, body: EraseIn, max: int | None = None):
        inst_or_404(iid, inst_id)
        return _with_display(ed.erase(iid, inst_id, body.strokes), iid, max)

    @app.post("/api/images/{iid}/instances/{inst_id}:split")
    def split(iid: int, inst_id: int, max: int | None = None):
        inst_or_404(iid, inst_id)
        return [_with_display(i, iid, max) for i in ed.split(iid, inst_id)]

    @app.post("/api/images/{iid}/instances:merge")
    def merge(iid: int, body: MergeIn, max: int | None = None):
        for i in body.ids:
            inst_or_404(iid, i)
        return _with_display(ed.merge(iid, body.ids), iid, max)

    @app.patch("/api/images/{iid}/instances/{inst_id}")
    def patch(iid: int, inst_id: int, body: PatchIn):
        inst_or_404(iid, inst_id)
        if body.label is not None:
            cfg = store.project_config(image_or_404(iid)["project_id"])
            if body.label not in cfg.class_names:
                raise HTTPException(400, f"unknown label: {body.label}")
        inst = ed.patch(iid, inst_id, body.label, body.attrs)
        inst.pop("mask_rle", None)
        return inst

    @app.delete("/api/images/{iid}/instances/{inst_id}", status_code=204)
    def delete(iid: int, inst_id: int):
        inst_or_404(iid, inst_id)
        ed.delete(iid, inst_id)
        return Response(status_code=204)

    @app.post("/api/images/{iid}:approve")
    def approve(iid: int):
        im = image_or_404(iid)
        store.set_status(iid, "approved")
        store.add_event(iid, "approve", {"n_instances": len(store.list_instances(iid, with_mask=False))})
        store.bump_memory(im["project_id"])  # 例示の候補が変わる
        nxt = store.next_image(im["project_id"], after=iid)
        return {"ok": True, "next_id": nxt["id"] if nxt else None}

    @app.post("/api/images/{iid}:unapprove")
    def unapprove(iid: int):
        """承認を取り消して in_review に戻す（推論のロックを外す）。"""
        im = image_or_404(iid)
        if im["status"] != "approved":
            raise HTTPException(409, "image is not approved")
        store.set_status(iid, "in_review")
        store.add_event(iid, "unapprove", {})
        store.bump_memory(im["project_id"])  # 例示の候補が変わる
        return {"ok": True}

    @app.post("/api/images/{iid}:skip")
    def skip(iid: int):
        im = image_or_404(iid)
        store.set_status(iid, "skipped")
        store.add_event(iid, "skip", {})
        nxt = store.next_image(im["project_id"], after=iid)
        return {"ok": True, "next_id": nxt["id"] if nxt else None}

    @app.post("/api/images/{iid}:predict")
    def predict_one(iid: int):
        """1 枚を同期で再推論する（ユーザー修正は破棄される）。承認済みの画像は 409。"""
        if image_or_404(iid)["status"] == "approved":
            raise HTTPException(409, "image is approved; unapprove it first")
        n = rt.predict_image(iid)
        return {"ok": True, "n_instances": n}

    # --- L2 ---
    @app.post("/api/images/{iid}:requery")
    def requery(iid: int, body: RequeryIn, max: int | None = None):
        im = image_or_404(iid)
        if not body.text.strip():
            raise HTTPException(400, "empty feedback")
        scale = min(1.0, max / max_side(im)) if max else 1.0
        return l2.requery(rt, iid, body.text.strip(), scale)

    @app.post("/api/images/{iid}/requery/{eid}:apply")
    def requery_apply(iid: int, eid: int, body: ApplyIn):
        image_or_404(iid)
        return l2.apply(rt, iid, eid, body.accept)

    # --- L3 ---
    @app.get("/api/projects/{pid}/guidelines")
    def list_guidelines(pid: int):
        project_or_404(pid)
        return store.list_guidelines(pid)

    @app.post("/api/projects/{pid}/guidelines", status_code=201)
    def add_guideline(pid: int, body: GuidelineIn):
        project_or_404(pid)
        if body.status not in GUIDELINE_STATUSES or not body.text.strip():
            raise HTTPException(400, "bad guideline")
        g = store.add_guideline(pid, body.text.strip(), body.status)
        if body.status == "active":
            store.bump_memory(pid)
        return store.get_guideline(g)

    @app.post("/api/projects/{pid}/guidelines:propose")
    def propose(pid: int):
        project_or_404(pid)
        pipe = rt.pipeline(pid)
        try:
            return rt.memory.propose_guidelines(pid, pipe.cfg, pipe.vlm)
        except NoNewFeedback as e:
            raise HTTPException(409, str(e))

    @app.patch("/api/guidelines/{gid}")
    def patch_guideline(gid: int, body: GuidelinePatch):
        g = store.get_guideline(gid)
        if g is None:
            raise HTTPException(404, "guideline not found")
        if body.status is not None and body.status not in GUIDELINE_STATUSES:
            raise HTTPException(400, "bad status")
        store.update_guideline(gid, body.text.strip() if body.text else None, body.status)
        if g["status"] == "active" or body.status == "active":
            store.bump_memory(g["project_id"])
        return store.get_guideline(gid)

    @app.delete("/api/guidelines/{gid}", status_code=204)
    def delete_guideline(gid: int):
        g = store.get_guideline(gid)
        if g is None:
            raise HTTPException(404, "guideline not found")
        store.delete_guideline(gid)
        if g["status"] == "active":
            store.bump_memory(g["project_id"])
        return Response(status_code=204)

    @app.get("/api/projects/{pid}/memory")
    def memory(pid: int):
        """次の検出で使われるメモリ（どのフィードバックが効くかの確認用）。"""
        project_or_404(pid)
        ctx, ver = rt.memory_context(pid)
        return {
            "version": ver,
            "guidelines": ctx.guidelines,
            "examples": [{"image_id": e.image_id, "summary": e.summary} for e in ctx.examples],
        }

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
