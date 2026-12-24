"""Atomic JSON output and file checksums for cached paper data."""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def write_json(path, payload, *, durable=False):
    """Atomic writes keep resumable results intact if a job is interrupted."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False, suffix=".tmp") as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, ensure_ascii=False, indent=4)
        if durable:
            handle.flush()
            os.fsync(handle.fileno())
    temporary.replace(path)
    if durable:
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def file_digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()
