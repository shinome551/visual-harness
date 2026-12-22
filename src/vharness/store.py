"""SQLite ストア。画像は元ファイルのパスを参照し、マスクは RLE で保持する。"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from PIL import Image

from .config import ProjectConfig
from .masks import decode_rle, encode_rle
from .types import Instance

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
STATUSES = ("pending", "predicted", "in_review", "approved", "skipped")

SCHEMA = """
CREATE TABLE IF NOT EXISTS projects(
  id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, config_yaml TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS images(
  id INTEGER PRIMARY KEY, project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  path TEXT NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending', updated_at REAL NOT NULL, UNIQUE(project_id, path));
CREATE INDEX IF NOT EXISTS images_status ON images(project_id, status);
CREATE TABLE IF NOT EXISTS instances(
  id INTEGER PRIMARY KEY, image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  label TEXT NOT NULL, bbox TEXT NOT NULL, mask_rle TEXT NOT NULL, score REAL NOT NULL,
  source TEXT NOT NULL, attrs_json TEXT NOT NULL DEFAULT '{}', sam_prompt_json TEXT NOT NULL DEFAULT '{}');
CREATE INDEX IF NOT EXISTS instances_image ON instances(image_id);
CREATE TABLE IF NOT EXISTS feedback_events(
  id INTEGER PRIMARY KEY, image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  kind TEXT NOT NULL, payload_json TEXT NOT NULL, created_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS feedback_image ON feedback_events(image_id);
CREATE TABLE IF NOT EXISTS guidelines(
  id INTEGER PRIMARY KEY, project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  text TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'proposed', origin_event_ids TEXT NOT NULL DEFAULT '[]');
CREATE TABLE IF NOT EXISTS runs(
  id INTEGER PRIMARY KEY, image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
  profile TEXT NOT NULL, prompt_hash TEXT NOT NULL, memory_version INTEGER NOT NULL DEFAULT 0,
  raw_response TEXT NOT NULL, latency_ms INTEGER NOT NULL, created_at REAL NOT NULL, error TEXT);
CREATE TABLE IF NOT EXISTS jobs(
  id INTEGER PRIMARY KEY, project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  kind TEXT NOT NULL, status TEXT NOT NULL, total INTEGER NOT NULL DEFAULT 0, done INTEGER NOT NULL DEFAULT 0,
  failed INTEGER NOT NULL DEFAULT 0, error TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL);
"""


def oriented_size(path: Path) -> tuple[int, int]:
    """EXIF の回転を考慮した (幅, 高さ)。画素は読まない。"""
    with Image.open(path) as im:
        w, h = im.size
        if im.getexif().get(0x0112) in (5, 6, 7, 8):
            w, h = h, w
    return w, h


def _inst_row(r: sqlite3.Row, with_mask: bool = True) -> dict:
    d = {
        "id": r["id"],
        "image_id": r["image_id"],
        "label": r["label"],
        "bbox": json.loads(r["bbox"]),
        "score": r["score"],
        "source": r["source"],
        "attrs": json.loads(r["attrs_json"]),
        "sam_prompt": json.loads(r["sam_prompt_json"]),
    }
    if with_mask:
        d["mask_rle"] = json.loads(r["mask_rle"])
    return d


class Store:
    def __init__(self, db_path: str | Path):
        self.path = str(db_path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        with self.tx() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(SCHEMA)
            cols = {r[1] for r in c.execute("PRAGMA table_info(projects)")}
            if "memory_version" not in cols:
                c.execute("ALTER TABLE projects ADD COLUMN memory_version INTEGER NOT NULL DEFAULT 0")

    def _conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA foreign_keys=ON")
            self._local.conn = c
        return c

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        c = self._conn()
        try:
            yield c
            c.commit()
        except BaseException:
            c.rollback()
            raise

    # --- projects ---
    def create_project(self, name: str, cfg: ProjectConfig) -> int:
        with self.tx() as c:
            return c.execute(
                "INSERT INTO projects(name, config_yaml, created_at) VALUES(?,?,?)", (name, cfg.to_yaml(), time.time())
            ).lastrowid

    def get_project(self, pid: int) -> dict | None:
        r = self._conn().execute("SELECT * FROM projects WHERE id=?", (pid,)).fetchone()
        return dict(r) if r else None

    def find_project(self, ref: str | int) -> dict | None:
        if isinstance(ref, int) or str(ref).isdigit():
            p = self.get_project(int(ref))
            if p:
                return p
        r = self._conn().execute("SELECT * FROM projects WHERE name=?", (str(ref),)).fetchone()
        return dict(r) if r else None

    def list_projects(self) -> list[dict]:
        return [dict(r) for r in self._conn().execute("SELECT * FROM projects ORDER BY id")]

    def project_config(self, pid: int) -> ProjectConfig:
        p = self.get_project(pid)
        if p is None:
            raise KeyError(pid)
        return ProjectConfig.from_yaml_text(p["config_yaml"])

    def update_project_config(self, pid: int, cfg: ProjectConfig) -> None:
        with self.tx() as c:
            c.execute("UPDATE projects SET config_yaml=? WHERE id=?", (cfg.to_yaml(), pid))

    # --- images ---
    def import_dir(self, pid: int, directory: str | Path, recursive: bool = True) -> dict:
        root = Path(directory).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(str(root))
        files = sorted(p for p in (root.rglob("*") if recursive else root.iterdir()) if p.suffix.lower() in IMAGE_EXTS and p.is_file())
        added = skipped = 0
        errors = []
        now = time.time()
        with self.tx() as c:
            for f in files:
                try:
                    w, h = oriented_size(f)
                except Exception as e:  # 壊れた画像
                    errors.append({"path": str(f), "error": str(e)})
                    continue
                cur = c.execute(
                    "INSERT OR IGNORE INTO images(project_id, path, width, height, status, updated_at) VALUES(?,?,?,?,?,?)",
                    (pid, str(f), w, h, "pending", now),
                )
                added += cur.rowcount
                skipped += 1 - cur.rowcount
        return {"added": added, "skipped": skipped, "errors": errors}

    def add_image(self, pid: int, path: str | Path) -> tuple[int, bool]:
        """1 枚登録する。既に登録済みなら (既存 id, False)。壊れた画像は例外。"""
        path = Path(path).resolve()
        w, h = oriented_size(path)
        with self.tx() as c:
            cur = c.execute(
                "INSERT OR IGNORE INTO images(project_id, path, width, height, status, updated_at) VALUES(?,?,?,?,?,?)",
                (pid, str(path), w, h, "pending", time.time()),
            )
            if cur.rowcount:
                return cur.lastrowid, True
            row = c.execute("SELECT id FROM images WHERE project_id=? AND path=?", (pid, str(path))).fetchone()
            return row[0], False

    def get_image(self, iid: int) -> dict | None:
        r = self._conn().execute("SELECT * FROM images WHERE id=?", (iid,)).fetchone()
        return dict(r) if r else None

    def list_images(self, pid: int, status: list[str] | None = None, limit: int = 1000, offset: int = 0) -> list[dict]:
        """未承認を優先（pending/predicted/in_review → skipped → approved）して並べる。"""
        q = """SELECT i.*, (SELECT COUNT(*) FROM instances n WHERE n.image_id=i.id) AS n_instances FROM images i
               WHERE project_id=?"""
        args: list[Any] = [pid]
        if status:
            q += f" AND status IN ({','.join('?' * len(status))})"
            args += status
        q += """ ORDER BY CASE status WHEN 'in_review' THEN 0 WHEN 'predicted' THEN 1 WHEN 'pending' THEN 2
                 WHEN 'skipped' THEN 3 ELSE 4 END, id LIMIT ? OFFSET ?"""
        args += [limit, offset]
        return [dict(r) for r in self._conn().execute(q, args)]

    def status_counts(self, pid: int) -> dict[str, int]:
        rows = self._conn().execute("SELECT status, COUNT(*) n FROM images WHERE project_id=? GROUP BY status", (pid,))
        out = {s: 0 for s in STATUSES}
        out.update({r["status"]: r["n"] for r in rows})
        return out

    def set_status(self, iid: int, status: str) -> None:
        assert status in STATUSES
        with self.tx() as c:
            c.execute("UPDATE images SET status=?, updated_at=? WHERE id=?", (status, time.time(), iid))

    def next_image(self, pid: int, after: int | None = None) -> dict | None:
        """レビュー待ち（predicted/in_review）の次の画像。"""
        q = "SELECT * FROM images WHERE project_id=? AND status IN ('predicted','in_review')"
        args: list[Any] = [pid]
        if after is not None:
            r = self._conn().execute(q + " AND id>? ORDER BY id LIMIT 1", (*args, after)).fetchone()
            if r:
                return dict(r)
        r = self._conn().execute(q + " ORDER BY id LIMIT 1", args).fetchone()
        return dict(r) if r else None

    # --- instances ---
    def list_instances(self, image_id: int, with_mask: bool = True) -> list[dict]:
        rows = self._conn().execute("SELECT * FROM instances WHERE image_id=? ORDER BY id", (image_id,))
        return [_inst_row(r, with_mask) for r in rows]

    def get_instance(self, inst_id: int) -> dict | None:
        r = self._conn().execute("SELECT * FROM instances WHERE id=?", (inst_id,)).fetchone()
        return _inst_row(r) if r else None

    def load_instances(self, image_id: int) -> list[tuple[int, Instance]]:
        out = []
        for d in self.list_instances(image_id):
            inst = Instance(d["label"], d["bbox"], decode_rle(d["mask_rle"]), d["score"], d["source"], d["attrs"], d["sam_prompt"])
            out.append((d["id"], inst))
        return out

    def load_instance(self, inst_id: int) -> Instance:
        d = self.get_instance(inst_id)
        if d is None:
            raise KeyError(inst_id)
        return Instance(d["label"], d["bbox"], decode_rle(d["mask_rle"]), d["score"], d["source"], d["attrs"], d["sam_prompt"])

    @staticmethod
    def _inst_values(inst: Instance) -> tuple:
        return (
            inst.label,
            json.dumps([round(v, 2) for v in inst.bbox]),
            json.dumps(encode_rle(inst.mask)),
            float(inst.score),
            inst.source,
            json.dumps(inst.attrs),
            json.dumps(inst.sam_prompt),
        )

    def add_instance(self, image_id: int, inst: Instance, c: sqlite3.Connection | None = None) -> int:
        sql = """INSERT INTO instances(image_id, label, bbox, mask_rle, score, source, attrs_json, sam_prompt_json)
                 VALUES(?,?,?,?,?,?,?,?)"""
        if c is not None:
            return c.execute(sql, (image_id, *self._inst_values(inst))).lastrowid
        with self.tx() as c2:
            return c2.execute(sql, (image_id, *self._inst_values(inst))).lastrowid

    def update_instance(self, inst_id: int, inst: Instance) -> None:
        with self.tx() as c:
            c.execute(
                """UPDATE instances SET label=?, bbox=?, mask_rle=?, score=?, source=?, attrs_json=?, sam_prompt_json=?
                   WHERE id=?""",
                (*self._inst_values(inst), inst_id),
            )

    def patch_instance(self, inst_id: int, label: str | None = None, attrs: dict | None = None) -> None:
        with self.tx() as c:
            if label is not None:
                c.execute("UPDATE instances SET label=? WHERE id=?", (label, inst_id))
            if attrs is not None:
                cur = json.loads(c.execute("SELECT attrs_json FROM instances WHERE id=?", (inst_id,)).fetchone()[0])
                cur.update(attrs)
                c.execute("UPDATE instances SET attrs_json=? WHERE id=?", (json.dumps(cur), inst_id))

    def delete_instance(self, inst_id: int) -> None:
        with self.tx() as c:
            c.execute("DELETE FROM instances WHERE id=?", (inst_id,))

    def replace_predictions(self, image_id: int, instances: list[Instance], run: dict) -> None:
        """推論結果で画像のインスタンスを置き換え、run を記録する（1 トランザクション）。"""
        with self.tx() as c:
            c.execute("DELETE FROM instances WHERE image_id=?", (image_id,))
            for inst in instances:
                self.add_instance(image_id, inst, c)
            self._add_run(c, image_id, run)
            c.execute("UPDATE images SET status='predicted', updated_at=? WHERE id=?", (time.time(), image_id))

    def _add_run(self, c: sqlite3.Connection, image_id: int, run: dict) -> None:
        c.execute(
            """INSERT INTO runs(image_id, profile, prompt_hash, memory_version, raw_response, latency_ms, created_at, error)
               VALUES(?,?,?,?,?,?,?,?)""",
            (
                image_id,
                run.get("profile", ""),
                run.get("prompt_hash", ""),
                run.get("memory_version", 0),
                run.get("raw_response", ""),
                run.get("latency_ms", 0),
                time.time(),
                run.get("error"),
            ),
        )

    def add_run(self, image_id: int, run: dict) -> None:
        with self.tx() as c:
            self._add_run(c, image_id, run)

    def list_runs(self, image_id: int) -> list[dict]:
        return [dict(r) for r in self._conn().execute("SELECT * FROM runs WHERE image_id=? ORDER BY id", (image_id,))]

    # --- feedback ---
    def add_event(self, image_id: int, kind: str, payload: dict) -> int:
        with self.tx() as c:
            return c.execute(
                "INSERT INTO feedback_events(image_id, kind, payload_json, created_at) VALUES(?,?,?,?)",
                (image_id, kind, json.dumps(payload, ensure_ascii=False), time.time()),
            ).lastrowid

    def list_events(self, image_id: int) -> list[dict]:
        rows = self._conn().execute("SELECT * FROM feedback_events WHERE image_id=? ORDER BY id", (image_id,))
        return [{**dict(r), "payload": json.loads(r["payload_json"])} for r in rows]

    # --- jobs ---
    def create_job(self, pid: int, kind: str, total: int) -> int:
        now = time.time()
        with self.tx() as c:
            return c.execute(
                "INSERT INTO jobs(project_id, kind, status, total, created_at, updated_at) VALUES(?,?,?,?,?,?)",
                (pid, kind, "queued", total, now, now),
            ).lastrowid

    def update_job(self, jid: int, **fields) -> None:
        fields["updated_at"] = time.time()
        cols = ", ".join(f"{k}=?" for k in fields)
        with self.tx() as c:
            c.execute(f"UPDATE jobs SET {cols} WHERE id=?", (*fields.values(), jid))

    def get_job(self, jid: int) -> dict | None:
        r = self._conn().execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
        return dict(r) if r else None

    def list_jobs(self, pid: int) -> list[dict]:
        return [dict(r) for r in self._conn().execute("SELECT * FROM jobs WHERE project_id=? ORDER BY id DESC", (pid,))]

    # --- L3 memory ---
    def bump_memory(self, pid: int) -> int:
        with self.tx() as c:
            c.execute("UPDATE projects SET memory_version = memory_version + 1 WHERE id=?", (pid,))
            return c.execute("SELECT memory_version FROM projects WHERE id=?", (pid,)).fetchone()[0]

    def memory_version(self, pid: int) -> int:
        return self._conn().execute("SELECT memory_version FROM projects WHERE id=?", (pid,)).fetchone()[0]

    def list_guidelines(self, pid: int, status: str | None = None) -> list[dict]:
        q, args = "SELECT * FROM guidelines WHERE project_id=?", [pid]
        if status:
            q += " AND status=?"
            args.append(status)
        rows = self._conn().execute(q + " ORDER BY id", args)
        return [{**dict(r), "origin_event_ids": json.loads(r["origin_event_ids"])} for r in rows]

    def get_guideline(self, gid: int) -> dict | None:
        r = self._conn().execute("SELECT * FROM guidelines WHERE id=?", (gid,)).fetchone()
        return {**dict(r), "origin_event_ids": json.loads(r["origin_event_ids"])} if r else None

    def add_guideline(self, pid: int, text: str, status: str = "proposed", origin_event_ids: list[int] | None = None) -> int:
        with self.tx() as c:
            return c.execute(
                "INSERT INTO guidelines(project_id, text, status, origin_event_ids) VALUES(?,?,?,?)",
                (pid, text, status, json.dumps(origin_event_ids or [])),
            ).lastrowid

    def update_guideline(self, gid: int, text: str | None = None, status: str | None = None) -> None:
        with self.tx() as c:
            if text is not None:
                c.execute("UPDATE guidelines SET text=? WHERE id=?", (text, gid))
            if status is not None:
                c.execute("UPDATE guidelines SET status=? WHERE id=?", (status, gid))

    def delete_guideline(self, gid: int) -> None:
        with self.tx() as c:
            c.execute("DELETE FROM guidelines WHERE id=?", (gid,))

    def project_events(self, pid: int, kinds: tuple[str, ...], approved_only: bool = True) -> list[dict]:
        q = f"""SELECT e.* FROM feedback_events e JOIN images i ON i.id=e.image_id
                WHERE i.project_id=? AND e.kind IN ({','.join('?' * len(kinds))})"""
        if approved_only:
            q += " AND i.status='approved'"
        rows = self._conn().execute(q + " ORDER BY e.id", (pid, *kinds))
        return [{**dict(r), "payload": json.loads(r["payload_json"])} for r in rows]

    def approved_with_corrections(self, pid: int, kinds: tuple[str, ...]) -> list[dict]:
        """承認済み画像を修正量の多い順（同数なら新しい順）に返す。"""
        q = f"""SELECT i.*, (SELECT COUNT(*) FROM feedback_events e WHERE e.image_id=i.id
                  AND e.kind IN ({','.join('?' * len(kinds))})) AS corrections
                FROM images i WHERE i.project_id=? AND i.status='approved'
                ORDER BY corrections DESC, i.updated_at DESC"""
        return [dict(r) for r in self._conn().execute(q, (*kinds, pid))]

    def label_counts(self, pid: int, exclude: list[str] = ()) -> dict[str, int]:
        rows = self._conn().execute(
            """SELECT n.label, COUNT(*) c FROM instances n JOIN images i ON i.id=n.image_id
               WHERE i.project_id=? GROUP BY n.label""",
            (pid,),
        )
        return {r["label"]: r["c"] for r in rows if r["label"] not in exclude}
