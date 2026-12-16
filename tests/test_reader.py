"""Tests for streaming tar I/O and jsonl annotations."""

import io
import json
import tarfile
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from threading import Event

from data_process.data_reader import (
    AudioRecord,
    iter_audio,
    iter_tars,
    transform_tar,
)
from data_process.state import append_record, load_rows, truncate_torn_tail


def make_tar(path: Path, members: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def read_tar(path: Path) -> dict[str, bytes]:
    with tarfile.open(path, "r") as tar:
        return {
            member.name: tar.extractfile(member).read()
            for member in tar
            if member.isfile()
        }


def staging_files(root: Path) -> list[str]:
    return [
        path.name
        for path in root.rglob("*")
        if path.name.endswith((".partial", ".rewrite"))
    ]


class TarReaderTests(unittest.TestCase):
    def test_iter_audio_streams_only_audio_members(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tar_path = root / "en_000.tar"
            make_tar(
                tar_path,
                {
                    "album/a.opus": b"audio",
                    "album/a.txt": b"text",
                    "notes.json": b"{}",
                },
            )
            records = list(iter_audio(tar_path, {".opus"}))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].tar_name, "en_000.tar")
            self.assertEqual(records[0].audio_id, "album/a.opus")
            self.assertEqual(records[0].data, b"audio")
            self.assertEqual(records[0].extension, ".opus")
            self.assertEqual(list(iter_tars(root)), [tar_path])
            self.assertEqual(list(iter_tars(root / "missing")), [])

    def test_transform_tar_fans_out_to_dst_and_removes_src(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_tar = root / "raw" / "en_000.tar"
            dst_tar = root / "stage1" / "en_000.tar"
            make_tar(src_tar, {"album/a.opus": b"audio", "album/a.txt": b"text"})

            def segment(record: AudioRecord) -> list[AudioRecord]:
                return [
                    replace(
                        record,
                        audio_id=f"album/a_{i:03d}.opus",
                        data=record.data + bytes([i]),
                    )
                    for i in range(2)
                ]

            self.assertEqual(transform_tar(src_tar, dst_tar, segment, {".opus"}), 2)
            self.assertFalse(src_tar.exists())
            content = read_tar(dst_tar)
            self.assertEqual(
                content,
                {
                    "album/a_000.opus": b"audio\x00",
                    "album/a_001.opus": b"audio\x01",
                    "album/a.txt": b"text",
                },
            )
            self.assertEqual(staging_files(root), [])

            # If a crash left src behind after dst was published, resume removes src only.
            make_tar(src_tar, {"album/a.opus": b"stale"})
            self.assertEqual(transform_tar(src_tar, dst_tar, segment, {".opus"}), 0)
            self.assertFalse(src_tar.exists())
            self.assertEqual(read_tar(dst_tar), content)

    def test_duplicate_member_is_rejected_without_touching_src(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_tar = root / "raw" / "en_000.tar"
            dst_tar = root / "stage1" / "en_000.tar"
            original = {"album/a.opus": b"audio"}
            make_tar(src_tar, original)

            def duplicate(record: AudioRecord) -> list[AudioRecord]:
                return [record, record]

            with self.assertRaises(ValueError):
                transform_tar(src_tar, dst_tar, duplicate, {".opus"})
            self.assertEqual(read_tar(src_tar), original)
            self.assertFalse(dst_tar.exists())
            self.assertEqual(staging_files(root), [])


class AnnotationTests(unittest.TestCase):
    def test_stages_share_one_jsonl_and_merge_by_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "en.jsonl"
            self.assertEqual(load_rows(path), {})
            with path.open("a", encoding="utf-8") as handle:
                append_record(handle, {"name": "a.opus", "stage2": {"text": "你好"}})
                append_record(handle, {"name": "b.opus", "stage2": {"text": "world"}})
                append_record(handle, {"name": "a.opus", "stage3": {"words": []}})
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 3)
            self.assertEqual(set(json.loads(lines[0])), {"name", "stage2"})
            self.assertEqual(
                load_rows(path),
                {
                    "a.opus": {"stage2": {"text": "你好"}, "stage3": {"words": []}},
                    "b.opus": {"stage2": {"text": "world"}},
                },
            )


class ParallelTarTests(unittest.TestCase):
    def test_parallel_batches_preserve_member_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_tar = root / "raw" / "en.tar"
            dst_tar = root / "stage1" / "en.tar"
            members = {
                **{f"album/{i:02d}.opus": b"audio" for i in range(8)},
                "album/notes.txt": b"text",
            }
            make_tar(src_tar, members)

            def segment(record: AudioRecord) -> list[AudioRecord]:
                stem = str(Path(record.audio_id).with_suffix(""))
                return [
                    replace(
                        record,
                        audio_id=f"{stem}_{index:03d}.opus",
                        data=record.data + bytes([index]),
                    )
                    for index in range(2)
                ]

            self.assertEqual(
                transform_tar(src_tar, dst_tar, segment, {".opus"}, workers=4),
                16,
            )
            self.assertFalse(src_tar.exists())
            with tarfile.open(dst_tar) as tar:
                ordered = [member.name for member in tar if member.isfile()]
            expected = [
                f"album/{i:02d}_{index:03d}.opus"
                for i in range(8)
                for index in range(2)
            ]
            self.assertEqual(ordered, [*expected, "album/notes.txt"])
            self.assertEqual(staging_files(root), [])

    def test_sliding_window_continues_past_straggler_while_preserving_order(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_tar = root / "raw" / "en.tar"
            dst_tar = root / "stage1" / "en.tar"
            make_tar(
                src_tar,
                {"0.opus": b"a", "1.opus": b"b", "2.opus": b"c"},
            )
            third_started = Event()

            def process(record: AudioRecord) -> list[AudioRecord]:
                if record.audio_id == "0.opus":
                    assert third_started.wait(timeout=5), "straggler blocked slot"
                elif record.audio_id == "2.opus":
                    third_started.set()
                return [record]

            self.assertEqual(
                transform_tar(src_tar, dst_tar, process, {".opus"}, workers=2), 3
            )
            with tarfile.open(dst_tar) as tar:
                ordered = [member.name for member in tar if member.isfile()]
            self.assertEqual(ordered, ["0.opus", "1.opus", "2.opus"])

    def test_interrupted_stage_keeps_src_and_cleans_staging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_tar = root / "raw" / "en.tar"
            dst_tar = root / "stage1" / "en.tar"
            original = {f"album/{i}.opus": b"audio" for i in range(4)}
            make_tar(src_tar, original)
            calls: list[str] = []

            def rename(record: AudioRecord) -> list[AudioRecord]:
                calls.append(record.audio_id)
                if record.audio_id == "album/2.opus":
                    raise RuntimeError("interrupted")
                return [
                    replace(
                        record, audio_id=record.audio_id.replace(".opus", "_000.opus")
                    )
                ]

            with self.assertRaises(RuntimeError):
                transform_tar(src_tar, dst_tar, rename, {".opus"}, workers=1)
            self.assertEqual(staging_files(root), [])
            self.assertEqual(read_tar(src_tar), original)
            self.assertFalse(dst_tar.exists())

            calls.clear()

            def healthy(record: AudioRecord) -> list[AudioRecord]:
                calls.append(record.audio_id)
                return [
                    replace(
                        record, audio_id=record.audio_id.replace(".opus", "_000.opus")
                    )
                ]

            self.assertEqual(
                transform_tar(src_tar, dst_tar, healthy, {".opus"}, workers=1),
                4,
            )
            self.assertEqual(calls, [f"album/{i}.opus" for i in range(4)])
            self.assertFalse(src_tar.exists())
            content = read_tar(dst_tar)
            self.assertEqual(
                set(content),
                {f"album/{i}_000.opus" for i in range(4)},
            )
            self.assertEqual(staging_files(root), [])


class ResumeTests(unittest.TestCase):
    def test_torn_jsonl_tail_is_truncated_without_extra_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "en.jsonl"
            torn = (
                '{"name": "a.opus", "stage2": {"text": "hi"}}\n'
                '{"name": "b.opus", "stage2": {"text": "yo"}}\n'
                '{"name": "c.opus", "stage2": {"te'
            )
            path.write_text(torn, encoding="utf-8")
            self.assertEqual(set(load_rows(path)), {"a.opus", "b.opus"})
            truncate_torn_tail(path)
            self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 2)
            self.assertFalse(Path(str(path) + ".bad").exists())
            with path.open("a", encoding="utf-8") as handle:
                append_record(handle, {"name": "c.opus", "stage2": {"text": "ok"}})
            self.assertEqual(set(load_rows(path)), {"a.opus", "b.opus", "c.opus"})
