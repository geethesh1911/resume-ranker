"""Reads a folder of PDF and Word resumes once and caches the result, keyed by file content.

Run as `python -m resume_ranker.ingestion.store FOLDER`. The dashboard starts it as a separate process because PyMuPDF
is not thread-safe and Streamlit scripts cannot safely start worker processes themselves on Windows.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get("RANKER_CACHE", ROOT / ".cache"))
SUFFIXES = (".pdf", ".docx", ".doc")
VERSION = "8"  # bump when extraction, parsing or blinding changes


def connect() -> sqlite3.Connection:
    CACHE.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(CACHE / "index.db", timeout=60)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, size INT, mtime REAL, sha TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS docs(sha TEXT, version TEXT, data TEXT, PRIMARY KEY(sha, version))")
    db.execute("CREATE TABLE IF NOT EXISTS vectors(sha TEXT, key TEXT, data BLOB, PRIMARY KEY(sha, key))")
    db.execute("CREATE TABLE IF NOT EXISTS answers(key TEXT PRIMARY KEY, data TEXT)")
    return db


def process_bytes(data: bytes) -> dict:
    from .extract import extract
    from .parse import parse_resume

    ex = extract(data)
    record = {k: ex[k] for k in ("status", "reason", "flags")}
    if ex["status"] == "ok":
        try:
            record |= parse_resume(ex)
            if not record["chunks"]:
                record |= {"status": "unreadable", "reason": "No scorable content besides personal details"}
        except Exception as e:
            record |= {"status": "unreadable", "reason": f"Could not be parsed ({type(e).__name__})"}
    return record


def _process(path: str) -> tuple[str, str, dict, int, float]:
    try:
        st, data = os.stat(path), Path(path).read_bytes()
    except OSError as e:
        return (
            path,
            "",
            {"status": "unreadable", "reason": f"File could not be opened ({type(e).__name__})", "flags": []},
            0,
            0,
        )
    return path, hashlib.sha256(data).hexdigest(), process_bytes(data), st.st_size, st.st_mtime


def list_resumes(folder: Path) -> list[Path]:
    return sorted(
        p
        for p in Path(folder).resolve().rglob("*")
        if p.suffix.lower() in SUFFIXES and not p.name.startswith("~$") and p.is_file()
    )  # ~$ is Word's lock file


def pending(folder: Path) -> list[str]:
    db = connect()
    known = {
        p: (s, m)
        for p, s, m in db.execute(
            "SELECT f.path, f.size, f.mtime FROM files f JOIN docs d ON d.sha = f.sha AND d.version = ?", (VERSION,)
        )
    }
    db.close()
    todo = []
    for p in list_resumes(folder):
        try:
            st = p.stat()
        except OSError:
            continue
        if known.get(str(p)) != (st.st_size, st.st_mtime):
            todo.append(str(p))
    return todo


def ingest(folder: Path, report=lambda done, total: None) -> None:
    todo = pending(folder)
    if not todo:
        return
    db, workers = connect(), max(1, min(8, (os.cpu_count() or 2) // 2, len(todo)))
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(_process, p) for p in todo]
        for i, f in enumerate(as_completed(futures), 1):
            path, sha, record, size, mtime = f.result()
            if sha:
                db.execute("INSERT OR REPLACE INTO files VALUES(?,?,?,?)", (path, size, mtime, sha))
                db.execute("INSERT OR REPLACE INTO docs VALUES(?,?,?)", (sha, VERSION, json.dumps(record)))
            if i % 25 == 0 or i == len(todo):
                db.commit()
                report(i, len(todo))
    db.close()


def ingest_in_subprocess(folder: Path, report=lambda done, total: None) -> None:
    if not pending(folder):
        return
    proc = subprocess.Popen(
        [sys.executable, "-m", "resume_ranker.ingestion.store", str(folder)],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    tail = []
    for line in proc.stdout:
        if line.startswith("PROGRESS "):
            _, done, total = line.split()
            report(int(done), int(total))
        else:
            tail = (tail + [line])[-15:]
    if proc.wait():
        raise RuntimeError("Reading the resumes failed:\n" + "".join(tail))


def load(folder: Path) -> list[dict]:
    """Every resume in the folder as a record. Files that could not be read are included, with a reason."""
    folder, db, out = Path(folder).resolve(), connect(), []
    rows = {
        p: (sha, data)
        for p, sha, data in db.execute(
            "SELECT f.path, f.sha, d.data FROM files f JOIN docs d ON d.sha = f.sha AND d.version = ?", (VERSION,)
        )
    }
    db.close()
    for p in list_resumes(folder):
        sha, data = rows.get(str(p), ("", None))
        rec = json.loads(data) if data else {"status": "unreadable", "reason": "File could not be opened", "flags": []}
        rel = p.relative_to(folder)
        rec |= {
            "path": str(p),
            "file": p.name,
            "sha": sha,
            "pool": rel.parts[0] if len(rel.parts) > 1 else "(top level)",
            "id": "C-" + (sha or hashlib.sha256(str(p).encode()).hexdigest())[:6].upper(),
        }
        out.append(rec)
    return out


if __name__ == "__main__":
    ingest(Path(sys.argv[1]), lambda d, t: print("PROGRESS", d, t, flush=True))
