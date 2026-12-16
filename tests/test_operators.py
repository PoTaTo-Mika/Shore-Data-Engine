"""Tests for the local audio operators and their shared codec."""

import unittest
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

import librosa
import numpy as np
import soundfile as sf
import torch
from demucs.apply import BagOfModels

from data_process.align.qwen3 import build_aligner
from data_process.codec import (
    SAMPLE_RATE,
    decode_audio,
    encode_opus,
    replace_audio,
    slice_record,
)
from data_process.data_reader import AudioRecord
from data_process.uvr.demucs import build_batch, build_operator, extract_submodels
from data_process.vad.fish_atd import (
    BG_SILENT,
    BG_SPEAK,
    BG_THIRD_PARTY,
    CHUNK_OVERHANG_SAMPLES,
    CHUNK_SAMPLES,
    EV_EAGER,
    EV_RESUMED,
    EV_TAKEN,
    EV_TURN_END,
    extract_atd_spans,
    plan_atd_segments,
    split_long_span,
)
from data_process.vad.fish_atd import build_operator as build_fish_atd
from data_process.vad.rms import Slicer, get_rms
from data_process.vad.silero import plan_segments
from data_process.vad.ten import find_speech


def tone(seconds: float, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def wav_record(waveform: np.ndarray, audio_id: str = "album/clip.wav") -> AudioRecord:
    buffer = BytesIO()
    sf.write(buffer, waveform, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return AudioRecord(tar_name="en.tar", audio_id=audio_id, data=buffer.getvalue())


class CodecTests(unittest.TestCase):
    def test_decode_resamples_and_mixes_channels(self) -> None:
        stereo = np.stack([tone(1.0), tone(1.0)], axis=1)
        decoded = decode_audio(wav_record(stereo), 16000, 1)
        self.assertEqual(decoded.shape[1], 1)
        self.assertAlmostEqual(decoded.shape[0] / 16000, 1.0, places=2)

    def test_replace_audio_keeps_wav_and_converts_others(self) -> None:
        waveform = tone(0.5)
        wav = replace_audio(wav_record(waveform), waveform, SAMPLE_RATE)
        self.assertEqual(wav.audio_id, "album/clip.wav")
        self.assertEqual(wav.data[:4], b"RIFF")
        other = replace_audio(
            wav_record(waveform, "album/clip.m4a"), waveform, SAMPLE_RATE
        )
        self.assertEqual(other.audio_id, "album/clip.opus")
        self.assertEqual(other.data[:4], b"OggS")

    def test_slice_record_names_segments_in_order(self) -> None:
        waveform = tone(2.0)
        records = slice_record(
            wav_record(waveform),
            waveform,
            SAMPLE_RATE,
            [(0, SAMPLE_RATE), (SAMPLE_RATE, 2 * SAMPLE_RATE)],
        )
        self.assertEqual(
            [r.audio_id for r in records],
            ["album/clip_000.opus", "album/clip_001.opus"],
        )
        self.assertTrue(all(r.data[:4] == b"OggS" for r in records))
        self.assertEqual(
            slice_record(wav_record(waveform), waveform, SAMPLE_RATE, []), []
        )

    def test_encode_opus_accepts_stereo(self) -> None:
        self.assertEqual(
            encode_opus(np.stack([tone(0.2)] * 2, axis=1), SAMPLE_RATE)[:4], b"OggS"
        )


class RmsSlicerTests(unittest.TestCase):
    def test_get_rms_matches_librosa(self) -> None:
        y = np.random.default_rng(0).standard_normal(10_000).astype(np.float32)
        expected = librosa.feature.rms(
            y=y, frame_length=2048, hop_length=512, center=True, pad_mode="constant"
        )[0]
        np.testing.assert_allclose(get_rms(y, 2048, 512), expected, rtol=1e-5)

    def test_splits_at_long_silence(self) -> None:
        waveform = np.concatenate(
            [tone(3.0), np.zeros(SAMPLE_RATE, np.float32), tone(3.0)]
        )
        slicer = Slicer(
            sr=SAMPLE_RATE,
            threshold=-30,
            min_length=2000,
            min_interval=300,
            hop_size=10,
            max_sil_kept=100,
        )
        ranges = slicer.slice(waveform)
        self.assertEqual(len(ranges), 2)
        self.assertLess(ranges[0][1], ranges[1][0])
        self.assertEqual(ranges[-1][1], len(waveform))

    def test_short_audio_is_kept_whole(self) -> None:
        slicer = Slicer(sr=SAMPLE_RATE)
        self.assertEqual(slicer.slice(tone(1.0)), [(0, SAMPLE_RATE)])
        self.assertEqual(slicer.slice(np.zeros(0, dtype=np.float32)), [])

    def test_max_length_splits_continuous_audio_at_quietest_frame(self) -> None:
        # Continuous audio above threshold with a quieter dip near 2.0s.
        waveform = np.concatenate([tone(1.8, 0.5), tone(0.4, 0.1), tone(2.8, 0.5)])
        slicer = Slicer(
            sr=SAMPLE_RATE,
            threshold=-40.0,
            min_length=1000,
            min_interval=300,
            hop_size=10,
            max_sil_kept=100,
            max_length=2500,
        )
        ranges = slicer.slice(waveform)
        self.assertGreaterEqual(len(ranges), 2)
        self.assertEqual(ranges[0][0], 0)
        self.assertEqual(ranges[-1][1], len(waveform))
        # First cut should land inside the 1.8s..2.2s dip.
        first_cut_s = ranges[0][1] / SAMPLE_RATE
        self.assertGreaterEqual(first_cut_s, 1.75)
        self.assertLessEqual(first_cut_s, 2.25)
        for start, end in ranges:
            self.assertLessEqual((end - start) / SAMPLE_RATE, 2.55)
        with self.assertRaises(ValueError):
            Slicer(sr=SAMPLE_RATE, min_length=5000, max_length=2000)


class SileroPlanTests(unittest.TestCase):
    def test_merges_splits_and_drops(self) -> None:
        plan = plan_segments(
            [(0.0, 4.0), (5.0, 9.0), (20.0, 21.0), (30.0, 75.0)],
            target_s=15.0,
            max_s=20.0,
            min_s=1.5,
            strict_gap_s=0.2,
            loose_gap_s=1.5,
        )
        self.assertEqual(plan[0], (0.0, 9.0))
        self.assertEqual(plan[1:], [(30.0, 45.0), (45.0, 60.0), (60.0, 75.0)])

    def test_long_span_only_bridges_strict_gaps(self) -> None:
        plan = plan_segments(
            [(0.0, 16.0), (17.0, 18.0), (18.1, 19.0)],
            target_s=15.0,
            max_s=20.0,
            min_s=0.5,
            strict_gap_s=0.2,
            loose_gap_s=1.5,
        )
        self.assertEqual(plan, [(0.0, 16.0), (17.0, 19.0)])


class TenSpanTests(unittest.TestCase):
    def test_groups_voiced_frames_with_hangover_and_padding(self) -> None:
        voiced = (
            [False] * 3
            + [True] * 5
            + [False]
            + [True] * 2
            + [False] * 4
            + [True]
            + [False] * 3
        )
        spans = find_speech(voiced, min_speech=3, min_silence=2, pad=1)
        self.assertEqual(spans, [(2, 12)])

    def test_open_span_runs_to_the_end(self) -> None:
        self.assertEqual(
            find_speech([False, True, True, True], min_speech=2, min_silence=2, pad=0),
            [(1, 4)],
        )


class StubDemucsSubmodel(torch.nn.Module):
    def __init__(self, scale: float, segment: float = 0.1) -> None:
        super().__init__()
        self.scale = scale
        self.segment = segment
        self.samplerate = SAMPLE_RATE
        self.audio_channels = 2
        self.sources = ["drums", "bass", "other", "vocals"]
        self.seen_batches: list[int] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen_batches.append(int(x.shape[0]))
        stems = torch.zeros(
            x.shape[0], len(self.sources), x.shape[1], x.shape[2], device=x.device
        )
        stems[:, 3] = x * self.scale
        return stems


class DemucsTests(unittest.TestCase):
    def test_build_batch_slices_and_center_pads(self) -> None:
        mix = torch.arange(12, dtype=torch.float32).reshape(2, 6)
        batch = build_batch(mix, [0, 4], segment_length=4, valid_length=4, target_batch=3)
        self.assertEqual(tuple(batch.shape), (3, 2, 4))
        self.assertTrue(torch.equal(batch[0], mix[:, :4]))
        self.assertTrue(torch.equal(batch[1], torch.tensor([[3.0, 4.0, 5.0, 0.0], [9.0, 10.0, 11.0, 0.0]])))
        self.assertTrue(torch.equal(batch[2], torch.zeros(2, 4)))

    def test_batched_bag_of_models_averages_vocals_and_validates_params(self) -> None:
        sub_a = StubDemucsSubmodel(scale=0.5, segment=0.1)
        sub_b = StubDemucsSubmodel(scale=1.5, segment=0.1)
        bag = BagOfModels(
            [sub_a, sub_b],
            weights=[[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 3.0]],
        )
        # Mock Separator so this runs fast and offline on CPU.
        fake_sep = SimpleNamespace(
            samplerate=SAMPLE_RATE,
            audio_channels=2,
            model=bag,
        )
        submodels, weights, seg_len, valid_len = extract_submodels(bag, 3)
        self.assertEqual(len(submodels), 2)
        self.assertEqual(weights, [1.0, 3.0])
        self.assertEqual(seg_len, valid_len)

        with (
            patch("data_process.uvr.demucs.torch.cuda.is_available", return_value=False),
            patch("data_process.uvr.demucs.demucs.api.Separator", return_value=fake_sep),
        ):
            op = build_operator({"batch_size": 2, "overlap": 0.25, "compile": False})
            with self.assertRaises(ValueError):
                build_operator({"batch_size": 0})
            with self.assertRaises(ValueError):
                build_operator({"dtype": "int8"})
            with self.assertRaises(ValueError):
                build_operator({"overlap": 1.0})
            with self.assertRaises(ValueError):
                build_operator({"stem": "piano"})

        stereo = np.stack([tone(0.35), tone(0.35, 0.25)], axis=1)
        rec = AudioRecord(tar_name="t.tar", audio_id="a.wav", data=b"", pcm=stereo, pcm_rate=SAMPLE_RATE)
        (out,) = op(rec)
        assert out.pcm is not None
        self.assertEqual(out.pcm.shape, stereo.shape)
        # Weighted average of scales 0.5 (weight 1) and 1.5 (weight 3) is 1.25.
        ref = stereo.mean(axis=1)
        expected = (stereo - ref.mean()) * 1.25 + ref.mean()
        self.assertLess(float(np.max(np.abs(out.pcm - expected))), 1e-4)
        self.assertTrue(any(bs == 2 for bs in sub_a.seen_batches))


class StubAtdEngine:
    turn_names = (
        BG_SILENT,
        BG_SPEAK,
        BG_THIRD_PARTY,
        EV_TAKEN,
        "<|user_backchannel|>",
        EV_EAGER,
        EV_RESUMED,
        EV_TURN_END,
    )

    def __init__(self, script: list[str], reset_at: int | None = None) -> None:
        self.script = script
        self.reset_at = reset_at
        self.warmed = False
        self.resets = 0
        self.step_lengths: list[int] = []
        self.cursor = 0
        self.total_steps = 0

    def warmup(self, n_chunks: int = 3) -> None:
        self.warmed = True

    def reset(self) -> None:
        self.resets += 1

    def step(self, pcm_new: np.ndarray, playing: bool = False) -> SimpleNamespace:
        self.step_lengths.append(len(pcm_new))
        tok = (
            self.script[self.cursor]
            if self.cursor < len(self.script)
            else BG_SILENT
        )
        reset_due = "quiet" if self.reset_at == self.total_steps else None
        self.cursor += 1
        self.total_steps += 1
        probs = tuple(1.0 if name == tok else 0.0 for name in self.turn_names)
        return SimpleNamespace(decoded_token=tok, probs=probs, reset_due=reset_due)


class FishAtdTests(unittest.TestCase):
    def test_extract_spans_preserves_onset_splits_eager_and_handles_timeout(
        self,
    ) -> None:
        tokens = [
            BG_SILENT,
            BG_SPEAK,  # chunk 1: onset before EV_TAKEN
            EV_TAKEN,  # chunk 2
            BG_SPEAK,  # chunk 3
            EV_EAGER,  # chunk 4: soft boundary -> closes (1, 4, False)
            EV_RESUMED,  # chunk 5
            BG_SPEAK,  # chunk 6
            BG_SILENT,  # chunk 7
            EV_TURN_END,  # chunk 8: hard boundary -> closes (5, 7, True)
            BG_THIRD_PARTY,  # chunk 9: ignored
            BG_SPEAK,  # chunk 10: orphan voice without EV_TAKEN
            BG_SILENT,
            BG_SILENT,
            BG_SILENT,  # chunk 13: k - last_voice == 3 -> closes (10, 11, True)
        ]
        spans = extract_atd_spans(tokens, split_on_eager=True, max_silence_chunks=3)
        self.assertEqual(spans, [(1, 4, False), (5, 7, True), (10, 11, True)])

        no_eager = extract_atd_spans(tokens, split_on_eager=False, max_silence_chunks=3)
        self.assertEqual(no_eager, [(1, 7, True), (10, 11, True)])

    def test_split_long_span_picks_strongest_boundary_score(self) -> None:
        scores = [0.05] * 30
        scores[14] = 0.95  # chunk 14 -> boundary at chunk 15
        pieces = split_long_span(
            0, 26, scores, target_chunks=12, max_chunks=20, min_chunks=5
        )
        self.assertEqual(pieces, [(0, 15), (15, 26)])

    def test_plan_segments_merges_splits_and_pads_without_overlap(self) -> None:
        # Two short spans separated by 0.64s merge; third span far away stays separate.
        spans = [(0, 10, False), (12, 20, True), (40, 50, True)]
        scores = [0.1] * 60
        planned = plan_atd_segments(
            spans,
            scores,
            duration_s=20.0,
            target_s=10.0,
            max_s=15.0,
            min_s=1.5,
            strict_gap_s=0.5,
            loose_gap_s=1.5,
            pad_s=0.2,
        )
        self.assertEqual(len(planned), 2)
        self.assertAlmostEqual(planned[0][0], 0.0, places=3)
        self.assertAlmostEqual(planned[0][1], 20 * 0.32 + 0.2, places=3)
        self.assertAlmostEqual(planned[1][0], 40 * 0.32 - 0.2, places=3)
        self.assertAlmostEqual(planned[1][1], 50 * 0.32 + 0.2, places=3)

        # Close non-merged spans (gap 0.32s) clamp pad at midpoint to avoid overlap.
        tight = plan_atd_segments(
            [(0, 10, True), (11, 21, True)],
            scores,
            duration_s=10.0,
            target_s=2.0,
            max_s=4.0,
            min_s=1.0,
            strict_gap_s=0.1,
            loose_gap_s=0.1,
            pad_s=0.5,
        )
        self.assertEqual(len(tight), 2)
        self.assertLessEqual(tight[0][1], tight[1][0] + 1e-6)

    def test_build_operator_streams_chunks_and_validates_params(self) -> None:
        script = (
            [BG_SILENT]
            + [BG_SPEAK] * 6
            + [EV_EAGER, EV_TURN_END]
            + [BG_SILENT] * 10
        )
        stub = StubAtdEngine(script, reset_at=4)
        with (
            patch("data_process.vad.fish_atd.torch.cuda.is_available", return_value=False),
            patch("data_process.vad.fish_atd.resolve_model_dir", return_value=SimpleNamespace()),
            patch(
                "data_process.vad.fish_atd.load_streaming_engine_class",
                return_value=lambda *args, **kwargs: stub,
            ),
        ):
            with self.assertRaises(ValueError):
                build_fish_atd({"target_s": 20.0, "max_s": 10.0})
            with self.assertRaises(ValueError):
                build_fish_atd({"max_silence_chunks": 0})
            op = build_fish_atd(
                {
                    "model_path": "unused",
                    "target_s": 10.0,
                    "max_s": 15.0,
                    "min_s": 1.0,
                    "tail_silence_s": 0.5,
                }
            )

        self.assertTrue(stub.warmed)
        stereo = np.stack([tone(3.0), tone(3.0)], axis=1)
        rec = AudioRecord(
            tar_name="t.tar", audio_id="clip.wav", data=b"", pcm=stereo, pcm_rate=SAMPLE_RATE
        )
        outputs = op(rec)
        # Initial reset + mid-stream reset triggered at chunk 4.
        self.assertEqual(stub.resets, 2)
        self.assertEqual(stub.step_lengths[0], CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES)
        self.assertEqual(stub.step_lengths[5], CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES)
        self.assertTrue(
            all(n == CHUNK_SAMPLES for i, n in enumerate(stub.step_lengths) if i not in (0, 5))
        )
        self.assertEqual([r.audio_id for r in outputs], ["clip_000.opus"])
        self.assertEqual(outputs[0].data[:4], b"OggS")
        # Short audio under min_s returns no segments without stepping the engine.
        short = np.stack([tone(0.2), tone(0.2)], axis=1)
        self.assertEqual(
            op(AudioRecord(tar_name="t.tar", audio_id="s.wav", data=b"", pcm=short, pcm_rate=SAMPLE_RATE)),
            [],
        )


class AlignerGuardTests(unittest.TestCase):
    def test_oversized_audio_is_skipped_before_model_forward(self) -> None:
        calls: list[int] = []

        class FakeModel:
            device = torch.device("cpu")
            dtype = torch.float32

            def __call__(self, **kwargs: object) -> object:
                calls.append(1)
                raise AssertionError("model should not be called for skipped audio")

        class FakeProcessor:
            def split_words_for_alignment(self, text: str, language: str) -> list[str]:
                return text.split()

        fake_cfg = SimpleNamespace(
            timestamp_token_id=1,
            timestamp_segment_time=80.0,
            num_labels=10,  # max alignable duration = 0.8s
            audio_config=SimpleNamespace(n_window=50),
        )
        with (
            patch(
                "data_process.align.qwen3.load_aligner_model",
                return_value=(FakeModel(), FakeProcessor(), fake_cfg),
            ),
            patch(
                "data_process.align.qwen3.decode_audio",
                return_value=np.zeros((16000 * 2, 1), dtype=np.float32),
            ),
        ):
            align = build_aligner({"model_path": "unused"})
            rec = AudioRecord(tar_name="t.tar", audio_id="long.opus", data=b"x")
            with self.assertLogs("data_process.align.qwen3", level="WARNING"):
                result = align([rec], ["hello world"], ["English"])
        self.assertEqual(result, [None])
        self.assertEqual(calls, [])
