"""Manifest I/O and publication of complete slide-level outputs."""

import csv
import fcntl
import hashlib
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path, *, expected_sha256=None):
    raw = Path(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"JSON digest mismatch: {path}")
    return json.loads(raw)


def atomic_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as out:
        json.dump(value, out, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
        out.write("\n")
    Path(out.name).replace(path)


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Missing or duplicate columns in {path}")
        rows = list(reader)
        if not rows or any(None in row or None in row.values() for row in rows):
            raise ValueError(f"Empty or malformed manifest: {path}")
        return rows


def write_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, allow_nan=False)
                             if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})


@contextmanager
def locked(path, *, blocking=True):
    with Path(path).open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield


@contextmanager
def new_directory(destination):
    """Publish a complete result under a new name on the same filesystem."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        work = Path(staging) / "result"
        work.mkdir()
        yield work
        work.rename(destination)


@contextmanager
def slide_job(root, stage, identity):
    """Retain completed slides across interruptions. Serialize assembly of the roster."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    header = root / "job.json"
    with locked(root / ".job.lock"):
        expected = {"stage": stage, "inputs": identity}
        if header.exists():
            if read_json(header) != expected:
                raise ValueError(f"Different {stage} inputs or roster. Use a new output directory.")
        else:
            if any(p.name != ".job.lock" for p in root.iterdir()):
                raise ValueError(f"Existing directory lacks a {stage} input binding: {root}")
            atomic_json(header, expected)
        yield root


@contextmanager
def slide_unit(root, wsi, inputs):
    """Publish a WSI atomically. The caller has the slide_job lock."""
    path = root / wsi
    if path.exists():
        saved = read_json(path / "unit.json")
        if saved.get("inputs") != inputs:
            raise ValueError(f"Completed slide {wsi} has different inputs. Use a new output directory.")
        for name, checksum in saved["receipts"].items():
            if sha256_file(path / name) != checksum:
                raise ValueError(f"Changed published file for {wsi}: {name}")
        yield None
    else:
        with new_directory(path) as work:
            yield work
            receipts = {
                p.name: sha256_file(p)
                for p in work.iterdir()
                if p.name in ("window_binding.json", "bag.json", "mask.json", "forecasts.jsonl")
            }
            if not receipts:
                raise ValueError("Missing published slide receipt")
            atomic_json(work / "unit.json", {"inputs": inputs, "receipts": receipts})


def publish_table(path, rows):
    """The manifest becomes visible only after all slide records passed admission."""
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        write_table(pending, rows)
        pending.replace(path)
