import hashlib
from pathlib import Path
from typing import Any


def file_sha(path: Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(4 * 1024**2):
            hasher.update(block)
    return hasher.hexdigest()


def file_stat(path: Path) -> dict[str, Any]:
    path = Path(path).resolve(strict=True)
    st = path.stat()
    return {
        "path": str(path), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns,
        "device": st.st_dev, "inode": st.st_ino,
    }


def payload(path: Path) -> dict[str, Any]:
    """Identify file content and reject a replacement while reading it."""
    before = file_stat(path)
    sha = file_sha(path)
    if file_stat(path) != before:
        raise ValueError(f"File changed while hashing: {path}")
    return {"bytes": before["bytes"], "sha256": sha}
