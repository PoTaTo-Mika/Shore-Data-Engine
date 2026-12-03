"""Streaming read/write access to audio members inside tar datasets."""

import logging
import tarfile
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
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
            members = list(src)
            for offset in range(0, len(members), workers):
                jobs: list[tuple[tarfile.TarInfo, AudioRecord | None, bytes | None]] = []
                for member in members[offset : offset + workers]:
                    if not member.isfile():
                        jobs.append((member, None, None))
                        continue
                    handle = src.extractfile(member)
                    assert handle is not None
                    data = handle.read()
                    if Path(member.name).suffix.lower() in extensions:
                        record = AudioRecord(
                            tar_name=src_path.name, audio_id=member.name, data=data
                        )
                        jobs.append((member, record, None))
                    else:
                        jobs.append((member, None, data))

                audio = [record for _, record, _ in jobs if record is not None]
                results = iter(pool.map(lambda record: list(operator(record)), audio))
                for member, record, raw in jobs:
                    if record is None:
                        dst.addfile(member, BytesIO(raw) if raw is not None else None)
                        continue
                    for output in next(results):
                        if output.audio_id in names:
                            raise ValueError(f"Duplicate tar member: {output.audio_id}")
                        names.add(output.audio_id)
                        info = tarfile.TarInfo(output.audio_id)
                        info.size = len(output.data)
                        info.mtime = member.mtime
                        info.mode = member.mode
                        dst.addfile(info, BytesIO(output.data))
                        count += 1

        tmp_path.replace(dst_path)
        src_path.unlink()
    finally:
        tmp_path.unlink(missing_ok=True)
    return count
