"""Streaming read/write access to audio members inside tar datasets."""

import logging
import tarfile
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class AudioRecord:
    tar_name: str
    audio_id: str
    data: bytes
    # Decoded PCM handed between chained operators in one backend; never serialized.
    pcm: "np.ndarray | None" = field(default=None, compare=False, repr=False)
    pcm_rate: int = field(default=0, compare=False)

    @property
    def extension(self) -> str:
        return Path(self.audio_id).suffix.lower()


Operator = Callable[[AudioRecord], Iterable[AudioRecord]]


def iter_tars(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*.tar") if p.is_file())


def iter_audio(tar_path: Path, extensions: set[str]) -> Iterator[AudioRecord]:
    with tarfile.open(tar_path, "r") as tar:
        for member in tar:
            if (
                not member.isfile()
                or Path(member.name).suffix.lower() not in extensions
            ):
                continue
            handle = tar.extractfile(member)
            assert handle is not None
            yield AudioRecord(
                tar_name=tar_path.name, audio_id=member.name, data=handle.read()
            )


def transform_tar(
    src_path: Path,
    dst_path: Path,
    operator: Operator,
    extensions: set[str],
    workers: int = 1,
) -> int:
    """Stream `src_path` members through `operator`, publish `dst_path`, and remove `src_path`.

    Returns the number of audio members written.
    """
    assert workers >= 1
    assert src_path.resolve() != dst_path.resolve(), "src_path and dst_path must differ"
    if dst_path.exists():
        src_path.unlink()
        logger.info("Output %s already exists; removed %s", dst_path.name, src_path.name)
        return 0

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f".{dst_path.name}.rewrite")
    names: set[str] = set()
    count = 0
    try:
        with (
            tarfile.open(src_path, "r") as src,
            tarfile.open(tmp_path, "w") as dst,
            ThreadPoolExecutor(max_workers=workers) as pool,
        ):
            pending: deque[
                tuple[tarfile.TarInfo, Future[list[AudioRecord]] | None, bytes | None]
            ] = deque()
            running: set[Future[list[AudioRecord]]] = set()
            max_buffered = workers * 4

            def write_head() -> None:
                nonlocal count
                member, future, raw = pending.popleft()
                if future is None:
                    dst.addfile(member, BytesIO(raw) if raw is not None else None)
                    return
                running.discard(future)
                for output in future.result():
                    if output.audio_id in names:
                        raise ValueError(f"Duplicate tar member: {output.audio_id}")
                    names.add(output.audio_id)
                    info = tarfile.TarInfo(output.audio_id)
                    info.size = len(output.data)
                    info.mtime = member.mtime
                    info.mode = member.mode
                    dst.addfile(info, BytesIO(output.data))
                    count += 1

            def flush_ready() -> None:
                while pending and (pending[0][1] is None or pending[0][1].done()):
                    write_head()

            for member in src:
                if not member.isfile():
                    pending.append((member, None, None))
                else:
                    handle = src.extractfile(member)
                    assert handle is not None
                    data = handle.read()
                    if Path(member.name).suffix.lower() in extensions:
                        record = AudioRecord(
                            tar_name=src_path.name, audio_id=member.name, data=data
                        )
                        future = pool.submit(lambda r: list(operator(r)), record)
                        pending.append((member, future, None))
                        running.add(future)
                    else:
                        pending.append((member, None, data))
                flush_ready()
                while len(running) >= workers:
                    done, _ = wait(running, return_when=FIRST_COMPLETED)
                    running.difference_update(done)
                    flush_ready()
                while len(pending) >= max_buffered:
                    write_head()
                    flush_ready()
            while pending:
                write_head()

        tmp_path.replace(dst_path)
        src_path.unlink()
    finally:
        tmp_path.unlink(missing_ok=True)
    return count
