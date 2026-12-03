"""Append-only jsonl annotations and the single-run lock."""

import fcntl
import json
import logging
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO, cast

logger = logging.getLogger(__name__)

LOCK_NAME = ".shore.lock"
TAIL_CHUNK_BYTES = 1 << 16


def iter_records(path: Path) -> Iterator[dict[str, object]]:
    """Stream complete jsonl lines read-only; a torn tail may be a concurrent append."""
    if not path.exists():
        return
    with path.open("rb") as handle:
        for line in handle:
            if not line.endswith(b"\n"):
                return
            try:
                record = json.loads(line)
            except ValueError:
                logger.warning("Skipping broken line in %s", path.name)
                continue
            yield cast(dict[str, object], record)


def truncate_torn_tail(path: Path) -> None:
    """Drop a partial last line left by a hard kill; call only under `pipeline_lock`."""
    if not path.exists():
        return
    with path.open("r+b") as handle:
        end = handle.seek(0, os.SEEK_END)
        position = end
        keep = 0
        while position > 0:
            step = min(TAIL_CHUNK_BYTES, position)
            position -= step
            handle.seek(position)
            index = handle.read(step).rfind(b"\n")
            if index >= 0:
                keep = position + index + 1
                break
        if keep < end:
            logger.warning("Truncating torn tail in %s", path.name)
            handle.truncate(keep)


def append_record(handle: TextIO, record: Mapping[str, object]) -> None:
    """Write one durable line; a pause must never leave progress only in memory."""
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def annotation_path(tar_path: Path) -> Path:
    """The per-tar jsonl sitting beside the tar with a matching stem."""
    return tar_path.with_suffix(".jsonl")


def load_rows(path: Path) -> dict[str, dict[str, object]]:
    """Merge a tar's jsonl lines by member name into {name: {stage: result}}."""
    rows: dict[str, dict[str, object]] = {}
    for record in iter_records(path):
        name = cast(str, record.pop("name"))
        rows.setdefault(name, {}).update(record)
    return rows


@contextmanager
def pipeline_lock(root: Path) -> Iterator[None]:
    root.mkdir(parents=True, exist_ok=True)
    path = root / LOCK_NAME
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another pipeline holds the lock at {path}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
