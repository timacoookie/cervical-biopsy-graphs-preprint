"""Commit independent fits and slides, then publish a complete cohort."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from icaird_slide.io import locked
from .io import read_json, sha256, write_json


def require_files(root, files):
    for name, expected in files.items():
        if sha256(root / name) != expected:
            raise ValueError(f"Changed scientific output: {root / name}")


def require_unit(root, binding, names=None):
    proof = read_json(root / "complete.json")
    if proof["binding"] != binding:
        raise ValueError(f"Incompatible scientific inputs at {root}")
    files = proof["files"]
    if names is not None:
        files = {name: files[name] for name in names}
    require_files(root, files)


@contextmanager
def unit(destination, binding):
    """Expose a completed unit on reuse, or commit its checked files on success."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        require_unit(destination, binding)
        yield destination, True
        return
    generation_root = next((p for p in destination.parents if p.name.endswith(".partial")), None)
    scratch_parent = generation_root.parent if generation_root else destination.parent
    with TemporaryDirectory(dir=scratch_parent) as tmp:
        path = Path(tmp) / "unit"
        path.mkdir()
        yield path, False
        files = {str(p.relative_to(path)): sha256(p) for p in sorted(path.rglob("*")) if p.is_file()}
        write_json(path / "complete.json", {"binding": binding, "files": files})
        path.rename(destination)


@contextmanager
def generation(destination, binding):
    """Keep checked units across interruptions. The final name denotes a full cohort."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with locked(destination.parent / ("." + destination.name + ".lock")):
        if destination.exists():
            proof = read_json(destination / "generation.json")
            if proof["binding"] != binding:
                raise ValueError(f"Existing result has different scientific inputs: {destination}")
            require_files(destination, proof["files"])
            yield destination, True
            return
        pending = destination.with_name("." + destination.name + ".partial")
        pending.mkdir(exist_ok=True)
        identity = pending / "inputs.json"
        if identity.exists() and read_json(identity) != binding:
            raise ValueError(f"Interrupted stage has different inputs: {pending}")
        write_json(identity, binding)
        yield pending, False
        members = [p for p in pending.iterdir() if p.is_file() and p.name != "generation.json"]
        members.extend(pending.rglob("complete.json"))
        files = {str(p.relative_to(pending)): sha256(p) for p in sorted(set(members))}
        write_json(pending / "generation.json", {"binding": binding, "files": files})
        pending.rename(destination)
