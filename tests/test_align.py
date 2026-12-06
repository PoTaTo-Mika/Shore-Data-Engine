"""Tests for Qwen3-ForcedAligner word timestamps and slot confidence."""

import io
import json
import tempfile
import unittest
import urllib.request
from unittest.mock import Mock

import soundfile as sf
import torch

from data_process.align.qwen3 import (
    Aligner,
    Alignment,
    Word,
    build_aligner,
    encode_timestamp,
)
from data_process.align.server import align_route
from data_process.data_reader import AudioRecord

SAMPLE_URL = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-ASR-Repo/asr_zh.wav"
SAMPLE_TEXT = "甚至出现交易几乎停滞的情况。"
SAMPLE_SECONDS = 4.2
MATCHED_CONF = 0.9
MISMATCHED_CONF = 0.5
CONF_NOISE = 0.01  # bf16 batching shifts conf by under 1e-3


@unittest.skipUnless(torch.cuda.is_available(), "aligner needs a GPU")
class AlignerTests(unittest.TestCase):
    align: Aligner
    record: AudioRecord

    @classmethod
    def setUpClass(cls) -> None:
        with tempfile.NamedTemporaryFile(suffix=".wav") as sample:
            urllib.request.urlretrieve(SAMPLE_URL, sample.name)
            waveform, rate = sf.read(sample.name, dtype="float32")
        buffer = io.BytesIO()
        sf.write(buffer, waveform, rate, format="WAV")
        cls.record = AudioRecord(
            tar_name="en.tar", audio_id="a.wav", data=buffer.getvalue()
        )
        cls.align = staticmethod(build_aligner({}))

    def test_matched_text_is_ordered_and_confident(self) -> None:
        (result,) = self.align([self.record], [SAMPLE_TEXT], ["Chinese"])
        self.assertEqual("".join(w.text for w in result.words), SAMPLE_TEXT[:-1])
        times = [t for w in result.words for t in (w.start, w.end)]
        self.assertEqual(times, sorted(times))
        self.assertLessEqual(times[-1], SAMPLE_SECONDS)
        self.assertGreater(result.conf_min, MATCHED_CONF)
        self.assertEqual(result.repaired, 0)

    def test_mismatched_text_is_low_confidence(self) -> None:
        (result,) = self.align(
            [self.record], ["今天天气真不错我们出去玩吧"], ["Chinese"]
        )
        self.assertLess(result.conf_mean, MISMATCHED_CONF)

    def test_batch_matches_single_calls(self) -> None:
        batch = self.align([self.record] * 2, [SAMPLE_TEXT] * 2, ["Chinese"] * 2)
        (single,) = self.align([self.record], [SAMPLE_TEXT], ["Chinese"])
        for result in batch:
            for word, expected in zip(result.words, single.words, strict=True):
                self.assertEqual(
                    (word.text, word.start, word.end),
                    (expected.text, expected.start, expected.end),
                )
                self.assertAlmostEqual(word.conf, expected.conf, delta=CONF_NOISE)

    def test_text_without_words_returns_none(self) -> None:
        self.assertEqual(self.align([self.record], ["，。！"], ["Chinese"]), [None])


class AlignRouteTests(unittest.TestCase):
    def test_route_aligns_body_audio_to_query_text(self) -> None:
        calls: list[tuple[bytes, str, str]] = []

        def align(
            records: list[AudioRecord], texts: list[str], languages: list[str]
        ) -> list[Alignment | None]:
            calls.append((records[0].data, texts[0], languages[0]))
            words = [Word(text="你好", start=0.0, end=0.5, conf=0.95)]
            return [Alignment(words=words, conf_mean=0.95, conf_min=0.95, repaired=0)]

        payload, content_type = align_route(align)(
            {
                "tar_name": "en.tar",
                "audio_id": "a.opus",
                "text": "你好",
                "language": "Chinese",
            },
            b"audio",
        )
        self.assertEqual(content_type, "application/json")
        self.assertEqual(calls, [(b"audio", "你好", "Chinese")])
        self.assertEqual(
            json.loads(payload),
            {
                "words": [{"text": "你好", "start": 0.0, "end": 0.5, "conf": 0.95}],
                "conf_mean": 0.95,
                "conf_min": 0.95,
                "repaired": 0,
            },
        )

    def test_route_returns_null_when_alignment_is_none(self) -> None:
        def align(
            records: list[AudioRecord], texts: list[str], languages: list[str]
        ) -> list[Alignment | None]:
            return [None]

        payload, content_type = align_route(align)(
            {
                "tar_name": "en.tar",
                "audio_id": "a.opus",
                "text": "，。！",
                "language": "Chinese",
            },
            b"audio",
        )
        self.assertEqual(content_type, "application/json")
        self.assertIsNone(json.loads(payload))


class NativeAlignerPromptTests(unittest.TestCase):
    def test_prompt_places_two_timestamp_slots_per_word(self) -> None:
        processor = Mock()
        processor.split_words_for_alignment.return_value = ["你", "好"]
        words, prompt = encode_timestamp(processor, "你好", "Chinese")
        self.assertEqual(words, ["你", "好"])
        self.assertEqual(prompt.count("<timestamp>"), 4)
        self.assertTrue(prompt.startswith("<|audio_start|><|audio_pad|><|audio_end|>"))
        processor.split_words_for_alignment.assert_called_once_with("你好", "Chinese")
