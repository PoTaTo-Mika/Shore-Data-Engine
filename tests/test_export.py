"""Tests for exporting runtime Shore annotations to canonical v1.0 utterance jsonl."""

import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from data_process.codec import audio_duration_ms
from data_process.data_reader import AudioRecord
from data_process.state import annotation_path, append_record
from engine.backends import Config
from engine.export import (
    SCHEMA_VERSION,
    export_dataset,
    export_shard,
    normalize_language,
    parse_words,
)


def make_wav_bytes(duration_ms: int, sample_rate: int = 24000) -> bytes:
    samples = round(sample_rate * duration_ms / 1000)
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(samples, dtype=np.float32), sample_rate, format="WAV")
    return buffer.getvalue()


def write_tar(path: Path, members: dict[str, bytes]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


class ExportTests(unittest.TestCase):
    def test_audio_duration_ms_reads_wav(self) -> None:
        record = AudioRecord(
            tar_name="s.tar", audio_id="a.wav", data=make_wav_bytes(1600)
        )
        self.assertEqual(audio_duration_ms(record), 1600)

    def test_normalize_language(self) -> None:
        self.assertEqual(normalize_language("Chinese"), "zh")
        self.assertEqual(normalize_language("English"), "en")
        self.assertEqual(normalize_language("zh:yue"), "zh:yue")
        self.assertIsNone(normalize_language(""))
        self.assertIsNone(normalize_language(None))

    def test_parse_words_converts_seconds_and_clamps_monotonically(self) -> None:
        words = parse_words(
            [
                {"text": "你好", "start": -0.05, "end": 0.4, "conf": 0.96},
                {"text": "世界", "start": 0.35, "end": 1.2, "conf": 0.91},
            ],
            duration_ms=1000,
        )
        self.assertEqual(
            words,
            [
                {"text": "你好", "start_ms": 0, "end_ms": 400, "conf": 0.96},
                {"text": "世界", "start_ms": 350, "end_ms": 1000, "conf": 0.91},
            ],
        )

    def test_export_shard_merges_stages_and_links_tar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            out = Path(tmp) / "exported"
            tar_path = root / "zh_000.tar"
            write_tar(
                tar_path,
                {
                    "ep01_000.wav": make_wav_bytes(1600),
                    "ep01_001.wav": make_wav_bytes(800),
                    "ep01_002.wav": make_wav_bytes(800),
                },
            )
            with annotation_path(tar_path).open("a", encoding="utf-8") as handle:
                append_record(
                    handle,
                    {
                        "name": "ep01_000.wav",
                        "stage2": {"text": "你好，世界！", "speaker": "ep01#spk_0"},
                    },
                )
                append_record(
                    handle,
                    {
                        "name": "ep01_000.wav",
                        "stage3": {
                            "words": [
                                {
                                    "text": "你好",
                                    "start": 0.08,
                                    "end": 0.64,
                                    "conf": 0.97,
                                },
                                {
                                    "text": "世界",
                                    "start": 0.80,
                                    "end": 1.44,
                                    "conf": 0.92,
                                },
                            ],
                            "conf_mean": 0.945,
                            "conf_min": 0.92,
                            "repaired": 0,
                        },
                    },
                )
                append_record(
                    handle, {"name": "ep01_001.wav", "stage2": {"text": "   "}}
                )

            out_jsonl = out / "zh_000.jsonl"
            stats = export_shard(
                tar_path,
                out_jsonl,
                extensions={".wav"},
                asr_stage="stage2",
                align_stage="stage3",
                asr_model="Qwen/Qwen3-ASR-1.7B",
                align_model="Qwen/Qwen3-ForcedAligner-0.6B",
                default_language="zh",
                source="bilibili",
            )
            self.assertEqual(stats.exported, 1)
            self.assertEqual(stats.skipped_empty_text, 1)
            self.assertEqual(stats.skipped_missing_asr, 1)
            self.assertTrue((out / "zh_000.tar").is_symlink())
            self.assertEqual((out / "zh_000.tar").resolve(), tar_path.resolve())

            records = [
                json.loads(line)
                for line in out_jsonl.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(records), 1)
            record = records[0]
            self.assertEqual(record["version"], SCHEMA_VERSION)
            self.assertEqual(record["name"], "ep01_000.wav")
            self.assertEqual(record["duration_ms"], 1600)
            self.assertEqual(record["language"], "zh")
            self.assertEqual(record["text"], "你好，世界！")
            self.assertEqual(record["speaker"], "ep01#spk_0")
            self.assertEqual(
                record["words"],
                [
                    {"text": "你好", "start_ms": 80, "end_ms": 640, "conf": 0.97},
                    {"text": "世界", "start_ms": 800, "end_ms": 1440, "conf": 0.92},
                ],
            )
            self.assertEqual(
                record["align"],
                {
                    "model": "Qwen/Qwen3-ForcedAligner-0.6B",
                    "conf_mean": 0.945,
                    "conf_min": 0.92,
                    "repaired": 0,
                },
            )
            self.assertEqual(
                record["meta"],
                {"source": "bilibili", "asr_model": "Qwen/Qwen3-ASR-1.7B"},
            )

    def test_export_dataset_reads_pipeline_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            out = Path(tmp) / "out"
            write_tar(root / "raw" / "pending.tar", {"raw.wav": make_wav_bytes(1200)})
            tar_path = root / "stage1" / "sub" / "a.tar"
            write_tar(tar_path, {"clip.wav": make_wav_bytes(1200)})
            with annotation_path(tar_path).open("a", encoding="utf-8") as handle:
                append_record(
                    handle, {"name": "clip.wav", "stage2": {"text": "测试。"}}
                )

            cfg: Config = {
                "data_root": str(root),
                "audio_extensions": [".wav"],
                "services": {},
                "models": {
                    "clean": {"operators": [{"operator": "rms_vad"}]},
                    "asr": {
                        "model": "Qwen/Qwen3-ASR-1.7B",
                        "params": {"language": "Chinese", "response_format": "json"},
                    },
                    "align": {
                        "model": "Qwen/Qwen3-ForcedAligner-0.6B",
                        "endpoint": "/v1/audio/align",
                        "params": {"language": "Chinese"},
                    },
                },
                "stages": [
                    {"name": "stage1", "service": "preprocess", "model": "clean"},
                    {"name": "stage2", "service": "omni", "model": "asr"},
                    {
                        "name": "stage3",
                        "service": "aligner",
                        "model": "align",
                        "input": "stage2",
                    },
                ],
            }
            stats = export_dataset(cfg, out, source="unit")
            self.assertEqual(stats.shards, 1)
            self.assertEqual(stats.exported, 1)
            record = json.loads(
                (out / "sub" / "a.jsonl").read_text(encoding="utf-8").strip()
            )
            self.assertEqual(record["language"], "zh")
            self.assertIsNone(record["words"])
            self.assertIsNone(record["align"])
            exported_cfg = yaml.safe_load(
                (out / "config.yaml").read_text(encoding="utf-8")
            )
            self.assertEqual(exported_cfg["schema_version"], SCHEMA_VERSION)
            self.assertEqual(
                exported_cfg["observed_models"], {"asr": ["Qwen/Qwen3-ASR-1.7B"]}
            )
            self.assertEqual(exported_cfg["stats"]["exported"], 1)

    def test_export_prefers_runtime_recorded_models_over_config_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            out = Path(tmp) / "out"
            tar_path = root / "stage1" / "a.tar"
            write_tar(tar_path, {"clip.wav": make_wav_bytes(1000)})
            with annotation_path(tar_path).open("a", encoding="utf-8") as handle:
                append_record(
                    handle,
                    {
                        "name": "clip.wav",
                        "stage2": {
                            "text": "你好。",
                            "model": "openai/whisper-large-v3",
                        },
                        "stage3": {
                            "words": [
                                {"text": "你好", "start": 0.1, "end": 0.8, "conf": 0.95}
                            ],
                            "conf_mean": 0.95,
                            "conf_min": 0.95,
                            "repaired": 0,
                            "model": "custom/aligner-v2",
                        },
                    },
                )
            cfg: Config = {
                "data_root": str(root),
                "audio_extensions": [".wav"],
                "services": {},
                "models": {
                    "clean": {"operators": [{"operator": "rms_vad"}]},
                    "asr": {
                        "model": "Qwen/Qwen3-ASR-1.7B",
                        "params": {"language": "Chinese", "response_format": "json"},
                    },
                    "align": {
                        "model": "Qwen/Qwen3-ForcedAligner-0.6B",
                        "endpoint": "/v1/audio/align",
                        "params": {"language": "Chinese"},
                    },
                },
                "stages": [
                    {"name": "stage1", "service": "preprocess", "model": "clean"},
                    {"name": "stage2", "service": "omni", "model": "asr"},
                    {
                        "name": "stage3",
                        "service": "aligner",
                        "model": "align",
                        "input": "stage2",
                    },
                ],
            }
            export_dataset(cfg, out)
            record = json.loads((out / "a.jsonl").read_text(encoding="utf-8").strip())
            self.assertEqual(record["meta"]["asr_model"], "openai/whisper-large-v3")
            self.assertEqual(record["align"]["model"], "custom/aligner-v2")
            exported_cfg = yaml.safe_load(
                (out / "config.yaml").read_text(encoding="utf-8")
            )
            self.assertEqual(
                exported_cfg["observed_models"],
                {
                    "align": ["custom/aligner-v2"],
                    "asr": ["openai/whisper-large-v3"],
                },
            )
