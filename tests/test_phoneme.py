"""Tests for optional stage2 global IPA phoneme conversion and export passthrough."""

import io
import json
import tarfile
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import ClassVar, cast
from unittest.mock import patch

import httpx
import numpy as np
import soundfile as sf

from data_process.asr.phoneme import (
    PhonemeConfig,
    build_phonemizer,
    espeak_language,
    parse_phoneme_config,
    phonemize_text,
    split_segments,
)
from data_process.data_reader import AudioRecord
from data_process.dispatch import asr_annotator
from data_process.state import annotation_path, append_record, load_rows
from engine.backends import Config
from engine.export import export_shard
from engine.run import load_config, run_pipeline
from tests.test_run import (
    ASR_MODEL,
    RETRY,
    echo,
    fake_launch,
    make_audio_tar,
    pipeline_config,
    with_align,
)


class FakeSeparator:
    def __init__(self, phone: str = "", word: str = " ", syllable: str = "") -> None:
        self.phone = phone
        self.word = word
        self.syllable = syllable


class FakeEspeakBackend:
    created: ClassVar[list[dict[str, object]]] = []
    active_calls = 0
    max_concurrent = 0
    state_lock = threading.Lock()
    available = True

    @staticmethod
    def is_available() -> bool:
        return FakeEspeakBackend.available

    def __init__(
        self,
        language: str,
        preserve_punctuation: bool = False,
        with_stress: bool = False,
        tie: bool | str = False,
        language_switch: str = "keep-flags",
        words_mismatch: str = "ignore",
    ) -> None:
        self.language = language
        self.created.append(
            {
                "language": language,
                "preserve_punctuation": preserve_punctuation,
                "with_stress": with_stress,
                "tie": tie,
                "language_switch": language_switch,
                "words_mismatch": words_mismatch,
            }
        )

    def phonemize(
        self,
        text: list[str],
        separator: object = None,
        strip: bool = False,
        njobs: int = 1,
    ) -> list[str]:
        with self.state_lock:
            FakeEspeakBackend.active_calls += 1
            FakeEspeakBackend.max_concurrent = max(
                FakeEspeakBackend.max_concurrent, FakeEspeakBackend.active_calls
            )
        try:
            return [f"/{self.language}:{item}/" for item in text]
        finally:
            with self.state_lock:
                FakeEspeakBackend.active_calls -= 1


def stub_convert(chunk: str, lang: str) -> str:
    return f"<{lang}:{chunk}>"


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


class PhonemeUnitTests(unittest.TestCase):
    def test_parse_phoneme_config_forms(self) -> None:
        self.assertEqual(parse_phoneme_config(None), PhonemeConfig(enabled=False))
        self.assertEqual(parse_phoneme_config(False), PhonemeConfig(enabled=False))
        self.assertEqual(parse_phoneme_config(True), PhonemeConfig(enabled=True))
        self.assertEqual(
            parse_phoneme_config({"enabled": False, "with_stress": False}),
            PhonemeConfig(enabled=False, with_stress=False),
        )
        self.assertEqual(
            parse_phoneme_config(
                {
                    "default_language": "zh",
                    "latin_language": "en-gb",
                    "with_stress": False,
                    "tie": True,
                    "phone_separator": " ",
                    "word_separator": " | ",
                }
            ),
            PhonemeConfig(
                enabled=True,
                default_language="zh",
                latin_language="en-gb",
                with_stress=False,
                tie=True,
                phone_separator=" ",
                word_separator=" | ",
            ),
        )

    def test_parse_phoneme_config_rejects_invalid_values(self) -> None:
        for bad in (
            "yes",
            123,
            {"unknown": True},
            {"enabled": "yes"},
            {"with_stress": 1},
            {"default_language": 42},
            {"latin_language": ""},
            {"tie": 3},
            {"phone_separator": None},
            {"word_separator": 0},
        ):
            with self.subTest(bad=bad), self.assertRaises((TypeError, ValueError)):
                parse_phoneme_config(bad)

    def test_espeak_language_mapping(self) -> None:
        self.assertEqual(espeak_language("zh"), "cmn")
        self.assertEqual(espeak_language("Chinese"), "cmn")
        self.assertEqual(espeak_language("zh:yue"), "yue")
        self.assertEqual(espeak_language("Cantonese"), "yue")
        self.assertEqual(espeak_language("en"), "en-us")
        self.assertEqual(espeak_language("en_GB"), "en-gb")
        self.assertEqual(espeak_language("French"), "fr-fr")
        self.assertEqual(espeak_language("nl"), "nl")
        for ignored in (None, "", "  ", "auto", "unknown"):
            self.assertIsNone(espeak_language(ignored))

    def test_split_segments_chinese_english_code_switching(self) -> None:
        self.assertEqual(
            split_segments("你好，世界！", "zh"),
            [("cmn", "你好"), (None, "，"), ("cmn", "世界"), (None, "！")],
        )
        self.assertEqual(
            split_segments("今天去 Apple Store 买了 iPhone 15，太香了！", "zh"),
            [
                ("cmn", "今天去"),
                (None, " "),
                ("en-us", "Apple Store"),
                (None, " "),
                ("cmn", "买了"),
                (None, " "),
                ("en-us", "iPhone"),
                (None, " "),
                ("cmn", "15"),
                (None, "，"),
                ("cmn", "太香了"),
                (None, "！"),
            ],
        )
        self.assertEqual(
            split_segments("我用GPT-4o做测试", "zh"),
            [("cmn", "我用"), ("en-us", "GPT-4o"), ("cmn", "做测试")],
        )
        self.assertEqual(
            split_segments("价格是3.14元，涨了50%。", "zh"),
            [
                ("cmn", "价格是3.14元"),
                (None, "，"),
                ("cmn", "涨了50%"),
                (None, "。"),
            ],
        )

    def test_split_segments_preserves_contractions_and_languages(self) -> None:
        self.assertEqual(
            split_segments("Hello, world! Don't stop well-known.", "en"),
            [
                ("en-us", "Hello"),
                (None, ", "),
                ("en-us", "world"),
                (None, "! "),
                ("en-us", "Don't stop well-known"),
                (None, "."),
            ],
        )
        self.assertEqual(
            split_segments("Bonjour, c'est très bien.", "fr"),
            [
                ("fr-fr", "Bonjour"),
                (None, ", "),
                ("fr-fr", "c'est très bien"),
                (None, "."),
            ],
        )
        self.assertEqual(
            split_segments("今日はTokyoに行きます。", None),
            [
                ("ja", "今日は"),
                ("en-us", "Tokyo"),
                ("ja", "に行きます"),
                (None, "。"),
            ],
        )
        self.assertEqual(
            split_segments("唔该晒，check一下。", "zh:yue"),
            [
                ("yue", "唔该晒"),
                (None, "，"),
                ("en-us", "check"),
                ("yue", "一下"),
                (None, "。"),
            ],
        )

    def test_phonemize_text_joins_and_preserves_punctuation(self) -> None:
        self.assertEqual(
            phonemize_text("我用Python写代码，very good！", "zh", convert=stub_convert),
            "<cmn:我用> <en-us:Python> <cmn:写代码>，<en-us:very good>！",
        )
        self.assertEqual(
            phonemize_text("  hello  ", "en", convert=stub_convert),
            "<en-us:hello>",
        )
        self.assertEqual(phonemize_text("   ", "zh", convert=stub_convert), "")

    def test_build_phonemizer_disabled_and_missing_dependency(self) -> None:
        self.assertIsNone(build_phonemizer(None))
        self.assertIsNone(build_phonemizer(False))
        self.assertIsNone(build_phonemizer({"enabled": False}))
        with (
            patch("data_process.asr.phoneme.EspeakBackend", None),
            self.assertRaisesRegex(RuntimeError, "phonemizer is required"),
        ):
            build_phonemizer(True)
        with (
            patch("data_process.asr.phoneme.EspeakBackend", FakeEspeakBackend),
            patch("data_process.asr.phoneme.Separator", FakeSeparator),
            patch.object(FakeEspeakBackend, "available", False),
            self.assertRaisesRegex(RuntimeError, "espeak-ng is not available"),
        ):
            build_phonemizer(True)

    def test_build_phonemizer_caches_backends_and_serializes_threads(self) -> None:
        FakeEspeakBackend.created.clear()
        FakeEspeakBackend.active_calls = 0
        FakeEspeakBackend.max_concurrent = 0
        with (
            patch("data_process.asr.phoneme.EspeakBackend", FakeEspeakBackend),
            patch("data_process.asr.phoneme.Separator", FakeSeparator),
        ):
            phonemize = build_phonemizer(
                {"enabled": True, "with_stress": False, "tie": True},
                model_language="zh",
            )
            assert phonemize is not None
            self.assertEqual(
                phonemize("你好Python！", None),
                "/cmn:你好/ /en-us:Python/！",
            )
            # ASR response language takes precedence over model default.
            self.assertEqual(
                phonemize("唔该晒", "Cantonese"),
                "/yue:唔该晒/",
            )
            # Ignored ASR language falls back to model default.
            self.assertEqual(
                phonemize("测试", "auto"),
                "/cmn:测试/",
            )
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(
                    pool.map(lambda _: phonemize("你好world", None), range(16))
                )
            self.assertTrue(all(r == "/cmn:你好/ /en-us:world/" for r in results))

        self.assertEqual(FakeEspeakBackend.max_concurrent, 1)
        self.assertEqual(
            [entry["language"] for entry in FakeEspeakBackend.created],
            ["cmn", "en-us", "yue"],
        )
        self.assertEqual(
            FakeEspeakBackend.created[0],
            {
                "language": "cmn",
                "preserve_punctuation": False,
                "with_stress": False,
                "tie": True,
                "language_switch": "remove-flags",
                "words_mismatch": "ignore",
            },
        )


class PhonemeIntegrationTests(unittest.TestCase):
    def test_load_config_validates_stage_phoneme_option(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.yaml"
            cfg = with_align(pipeline_config(Path(tmp)))
            cast(list[Config], cfg["stages"])[1]["phoneme"] = {"with_stress": False}
            path.write_text(json.dumps(cfg), encoding="utf-8")
            load_config(path)

            # Non-ASR stages reject phoneme config.
            bad_align = with_align(pipeline_config(Path(tmp)))
            cast(list[Config], bad_align["stages"])[2]["phoneme"] = True
            path.write_text(json.dumps(bad_align), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)

            bad_rewrite = pipeline_config(Path(tmp))
            cast(list[Config], bad_rewrite["stages"])[0]["phoneme"] = True
            path.write_text(json.dumps(bad_rewrite), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)

    def test_asr_annotator_only_adds_phonemes_when_enabled(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, json={"text": "今天用Python，很好。", "language": "zh"}
            )

        record = AudioRecord(tar_name="s.tar", audio_id="a.opus", data=b"RIFF")
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            plain = asr_annotator(client, "http://svc", ASR_MODEL, RETRY, phoneme=False)
            self.assertEqual(
                plain(record, None),
                {"text": "今天用Python，很好。", "language": "zh"},
            )
            with (
                patch("data_process.asr.phoneme.EspeakBackend", FakeEspeakBackend),
                patch("data_process.asr.phoneme.Separator", FakeSeparator),
            ):
                enriched = asr_annotator(
                    client, "http://svc", ASR_MODEL, RETRY, phoneme=True
                )
                self.assertEqual(
                    enriched(record, None),
                    {
                        "text": "今天用Python，很好。",
                        "language": "zh",
                        "phonemes": "/cmn:今天用/ /en-us:Python/，/cmn:很好/。",
                    },
                )

    def test_pipeline_stage2_phoneme_preserves_model_override_and_downstream(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_audio_tar(root / "stage1" / "zh_000.tar", ("a.opus",))
            cfg = with_align(pipeline_config(root))
            cast(list[Config], cfg["stages"])[1]["phoneme"] = True
            cast(dict[str, Config], cfg["models"])["alt"] = {
                "model": "openai/whisper-large-v3",
                "params": {"response_format": "json"},
            }
            events: list[str] = []
            started: list[tuple[str, Config]] = []
            with (
                patch("data_process.asr.phoneme.EspeakBackend", FakeEspeakBackend),
                patch("data_process.asr.phoneme.Separator", FakeSeparator),
                patch("engine.run.launch", fake_launch(echo(events), started)),
            ):
                run_pipeline(cfg, None, 0, False, overrides=["alt"])

            rows = load_rows(root / "stage1" / "zh_000.jsonl")
            self.assertEqual(
                rows["a.opus"]["stage2"],
                {
                    "text": " hello ",
                    "phonemes": "/en-us:hello/",
                    "model": "openai/whisper-large-v3",
                },
            )
            self.assertEqual(
                rows["a.opus"]["stage3"],
                {
                    "text": "hello",
                    "language": "Chinese",
                    "model": "Qwen/Qwen3-ForcedAligner-0.6B",
                },
            )

    def test_missing_espeak_fails_before_launching_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_audio_tar(root / "stage1" / "zh_000.tar", ("a.opus",))
            cfg = pipeline_config(root)
            cast(list[Config], cfg["stages"])[1]["phoneme"] = True
            started: list[tuple[str, Config]] = []
            with (
                patch("data_process.asr.phoneme.EspeakBackend", FakeEspeakBackend),
                patch("data_process.asr.phoneme.Separator", FakeSeparator),
                patch.object(FakeEspeakBackend, "available", False),
                patch("engine.run.launch", fake_launch(echo([]), started)),
                self.assertRaisesRegex(RuntimeError, "espeak-ng is not available"),
            ):
                run_pipeline(cfg, "stage2", 0, False)
            self.assertEqual(started, [])

    def test_export_passes_phonemes_only_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            out = Path(tmp) / "exported"
            tar_path = root / "zh_000.tar"
            write_tar(
                tar_path,
                {
                    "with_ph.wav": make_wav_bytes(1000),
                    "without_ph.wav": make_wav_bytes(1000),
                },
            )
            with annotation_path(tar_path).open("a", encoding="utf-8") as handle:
                append_record(
                    handle,
                    {
                        "name": "with_ph.wav",
                        "stage2": {
                            "text": "你好，世界！",
                            "phonemes": " ni214 xɑʊ214，ʂɻ51 tɕjɛ51！ ",
                        },
                    },
                )
                append_record(
                    handle,
                    {
                        "name": "without_ph.wav",
                        "stage2": {"text": "测试。"},
                    },
                )

            out_jsonl = out / "zh_000.jsonl"
            stats = export_shard(
                tar_path,
                out_jsonl,
                extensions={".wav"},
                asr_stage="stage2",
                default_language="zh",
            )
            self.assertEqual(stats.exported, 2)
            records = {
                row["name"]: row
                for row in (
                    json.loads(line)
                    for line in out_jsonl.read_text(encoding="utf-8").splitlines()
                )
            }
            self.assertEqual(
                records["with_ph.wav"]["phonemes"],
                "ni214 xɑʊ214，ʂɻ51 tɕjɛ51！",
            )
            self.assertNotIn("phonemes", records["without_ph.wav"])
