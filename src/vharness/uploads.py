"""ブラウザからアップロードされた画像の保存と登録。

SPEC では画像を元ファイルの参照で扱うが、アップロードは元ファイルが無いので data/uploads/<project>/ に保存する。
同じ内容の画像は（ファイル名が違っても）1 つにまとめる。
"""

from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
from pathlib import Path
from typing import BinaryIO

from PIL import Image

from .store import IMAGE_EXTS, Store

MAX_BYTES = 200 * 1024 * 1024
_UNSAFE = re.compile(r"[^\w.\-]+", re.UNICODE)


class UploadError(ValueError):
    pass


def safe_name(name: str) -> str:
    stem = Path(name).name  # ディレクトリ部分（ドロップしたフォルダ内の相対パス）は捨てる
    stem = _UNSAFE.sub("_", stem).strip("._") or "image"
    return stem[-120:]


def save_upload(store: Store, root: Path, pid: int, filename: str, src: BinaryIO) -> dict:
    """1 ファイルを保存して登録する。戻り値 {"name", "image_id", "created"}。"""
    ext = Path(filename).suffix.lower()
    if ext not in IMAGE_EXTS:
        raise UploadError(f"unsupported file type: {ext or '(none)'}")
    dest_dir = root / str(pid)
    dest_dir.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    size = 0
    with tempfile.NamedTemporaryFile(dir=dest_dir, delete=False, suffix=".part") as tmp:
        tmp_path = Path(tmp.name)
        try:
            while chunk := src.read(1 << 20):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise UploadError("file too large")
                h.update(chunk)
                tmp.write(chunk)
        except BaseException:
            tmp.close()
            tmp_path.unlink(missing_ok=True)
            raise
    try:
        with Image.open(tmp_path) as im:
            im.verify()
    except Exception as e:
        tmp_path.unlink(missing_ok=True)
        raise UploadError(f"not a valid image: {e}") from e
    digest = h.hexdigest()[:16]
    existing = next(dest_dir.glob(f"{digest}_*"), None)
    if existing is not None:
        tmp_path.unlink()
        path = existing
    else:
        path = dest_dir / f"{digest}_{safe_name(filename)}"
        shutil.move(tmp_path, path)
        path.chmod(0o644)  # 一時ファイル由来の 0600 を通常の権限に戻す
    image_id, created = store.add_image(pid, path)
    return {"name": filename, "image_id": image_id, "created": created}
