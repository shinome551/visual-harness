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


@app.command()
def profiles(file: Path | None = typer.Option(None, exists=True)):
    """利用可能な Model Profile を表示する。"""
    from .vlm.profiles import load_profiles

    for p in load_profiles(file).values():
        typer.echo(f"{p.name}: coord={p.coord_format} order={p.bbox_order} key={p.bbox_key} resize={p.resize.mode}")


if __name__ == "__main__":
    app()
