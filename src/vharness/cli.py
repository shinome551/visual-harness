"""vh コマンド。"""

from __future__ import annotations

import json
from pathlib import Path

import typer

from .config import ProjectConfig

app = typer.Typer(no_args_is_help=True, add_completion=False)


def _cfg(config: Path | None, base_url: str | None, model: str | None, profile: str | None) -> ProjectConfig:
    cfg = ProjectConfig.load(config)
    if base_url:
        cfg.vlm.base_url = base_url
    if model:
        cfg.vlm.model = model
    if profile:
        cfg.vlm.profile = profile
    return cfg


@app.command()
def predict(
    images: list[Path] = typer.Argument(..., exists=True, dir_okay=False),
    config: Path | None = typer.Option(None, "--config", "-c", exists=True),
    out: Path = typer.Option(Path("out"), "--out", "-o"),
    base_url: str | None = typer.Option(None),
    model: str | None = typer.Option(None),
    profile: str | None = typer.Option(None),
    max_side: int = typer.Option(2048, help="可視化 PNG の長辺"),
):
    """画像を推論し、可視化 PNG と JSON を out/ に書き出す。"""
    from .masks import encode_rle, render
    from .pipeline import Pipeline, load_image

    cfg = _cfg(config, base_url, model, profile)
    pipe = Pipeline(cfg)
    out.mkdir(parents=True, exist_ok=True)
    for path in images:
        img = load_image(path)
        res = pipe.predict(img, key=str(path.resolve()))
        vis = render(img, res.instances, res.aux_instances)
        vis.thumbnail((max_side, max_side))
        vis.save(out / f"{path.stem}.png")
        doc = {
            "image": str(path),
            "width": img.width,
            "height": img.height,
            "model": cfg.vlm.model,
            "profile": cfg.vlm.profile,
            "prompt_hash": res.detect.prompt_hash,
            "latency_ms": res.detect.latency_ms,
            "raw_response": res.detect.raw_response,
            "dropped": res.detect.dropped,
            "detections": [d.__dict__ for d in res.detect.detections],
            "instances": [
                {
                    "label": i.label,
                    "bbox": [round(v, 1) for v in i.bbox],
                    "score": round(i.score, 4),
                    "attrs": i.attrs,
                    "sam_prompt": i.sam_prompt,
                    "area": int(i.mask.sum()),
                    "mask_rle": encode_rle(i.mask),
                }
                for i in res.instances
            ],
        }
        (out / f"{path.stem}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1))
        typer.echo(
            f"{path.name}: {len(res.instances)} instances, {len(res.aux_instances)} aux, "
            f"{len(res.detect.dropped)} dropped, VLM {res.detect.latency_ms} ms -> {out / (path.stem + '.png')}"
        )


def _db(db: Path | None) -> "Store":
    import os

    from .store import Store

    return Store(db or Path(os.environ.get("VH_DB", "data/vh.db")))


DB_OPT = typer.Option(None, "--db", help="SQLite パス（既定 $VH_DB または data/vh.db）")


def _project(store, ref: str) -> int:
    p = store.find_project(ref)
    if p is None:
        raise typer.BadParameter(f"project not found: {ref}")
    return p["id"]


@app.command("create")
def create_project(name: str, config: Path | None = typer.Option(None, "--config", "-c", exists=True), db: Path | None = DB_OPT):
    """プロジェクトを作成する。"""
    store = _db(db)
    pid = store.create_project(name, ProjectConfig.load(config))
    typer.echo(f"project {pid}: {name}")


@app.command("import")
def import_images(project: str, directory: Path = typer.Argument(..., exists=True, file_okay=False), db: Path | None = DB_OPT):
    """ディレクトリ内の画像をプロジェクトに登録する（コピーしない）。"""
    store = _db(db)
    r = store.import_dir(_project(store, project), directory)
    typer.echo(f"added {r['added']}, skipped {r['skipped']}, errors {len(r['errors'])}")
    for e in r["errors"]:
        typer.echo(f"  {e['path']}: {e['error']}", err=True)


@app.command()
def batch(project: str, force: bool = typer.Option(False, help="推論済み（未レビュー）も再推論する"), db: Path | None = DB_OPT):
    """未推論の画像をまとめて推論する。"""
    from .service import Runtime

    store = _db(db)
    pid = _project(store, project)
    rt = Runtime(store)
    ids = rt.select_for_predict(pid, None, force)
    jid = store.create_job(pid, "predict", len(ids))
    with typer.progressbar(length=len(ids), label="predict") as bar:
        rt.run_predict_job(jid, ids, on_progress=lambda d, f, t: bar.update(1))
    job = store.get_job(jid)
    typer.echo(f"job {jid}: {job['status']} done={job['done']} failed={job['failed']}")
    if job["error"]:
        typer.echo(f"last error: {job['error']}", err=True)


@app.command()
def export(
    project: str,
    out: Path = typer.Option(Path("coco.json"), "--out", "-o"),
    status: list[str] = typer.Option(["approved"], help="出力する画像のステータス"),
    relative_to: Path | None = typer.Option(None, help="file_name をこのディレクトリからの相対パスにする"),
    db: Path | None = DB_OPT,
):
    """COCO JSON を書き出す。"""
    from .coco import export_coco

    store = _db(db)
    doc = export_coco(store, _project(store, project), tuple(status), relative_to)
    out.write_text(json.dumps(doc, ensure_ascii=False))
    typer.echo(f"{len(doc['images'])} images, {len(doc['annotations'])} annotations -> {out}")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8765, db: Path | None = DB_OPT):
    """API と UI を起動する。"""
    import logging

    import uvicorn

    from .api import create_app

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(create_app(_db(db)), host=host, port=port)


@app.command()
def profiles(file: Path | None = typer.Option(None, exists=True)):
    """利用可能な Model Profile を表示する。"""
    from .vlm.profiles import load_profiles

    for p in load_profiles(file).values():
        typer.echo(f"{p.name}: coord={p.coord_format} order={p.bbox_order} key={p.bbox_key} resize={p.resize.mode}")


if __name__ == "__main__":
    app()
