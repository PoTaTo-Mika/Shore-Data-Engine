"""Fish Audio Realtime1-Mini-ATD semantic turn-detection VAD slicer."""

import hashlib
import importlib
import logging
import sys
import threading
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import torch
import torchaudio
from huggingface_hub import snapshot_download

from data_process.codec import SAMPLE_RATE, base_waveform, slice_record
from data_process.data_reader import AudioRecord, Operator

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "fishaudio/realtime1-mini-atd"
VAD_SAMPLE_RATE = 16000
CHUNK_SAMPLES = 5120  # 320 ms at 16 kHz
CHUNK_OVERHANG_SAMPLES = 240  # 15 ms STFT overhang required by streaming mel
CHUNK_DURATION_S = CHUNK_SAMPLES / VAD_SAMPLE_RATE

DEFAULT_ATTN_IMPL = "sdpa"
DEFAULT_PREROLL_CHUNKS = 4
DEFAULT_TAIL_SILENCE_S = 1.0
DEFAULT_TARGET_S = 15.0
DEFAULT_MAX_S = 25.0
DEFAULT_MIN_S = 1.5
DEFAULT_STRICT_GAP_S = 0.5
DEFAULT_LOOSE_GAP_S = 1.5
DEFAULT_PAD_S = 0.15
DEFAULT_MAX_SILENCE_CHUNKS = 6
DEFAULT_SPLIT_ON_EAGER = True

BG_SILENT = "<|background_user_silent|>"
BG_SPEAK = "<|background_user_speak|>"
BG_THIRD_PARTY = "<|background_third_party|>"
EV_TAKEN = "<|user_turn_taken|>"
EV_BACKCHANNEL = "<|user_backchannel|>"
EV_EAGER = "<|user_turn_end_eager|>"
EV_RESUMED = "<|user_turn_resumed|>"
EV_TURN_END = "<|user_turn_end|>"
VOICE_TOKENS = frozenset({BG_SPEAK, EV_TAKEN, EV_RESUMED, EV_BACKCHANNEL})


class AtdChunkResult(Protocol):
    decoded_token: str
    probs: tuple[float, ...]
    reset_due: object | None


class AtdEngine(Protocol):
    turn_names: tuple[str, ...]

    def warmup(self, n_chunks: int = 3) -> None: ...
    def reset(self) -> None: ...
    def step(self, pcm_new: np.ndarray, playing: bool = False) -> AtdChunkResult: ...


def resolve_model_dir(model_path: str) -> Path:
    """Return a local model directory, downloading from HuggingFace when needed."""
    local = Path(model_path)
    if local.is_dir():
        return local.resolve()
    return Path(snapshot_download(model_path)).resolve()


def load_streaming_engine_class(model_dir: Path) -> type[object]:
    """Import `AtdStreamingEngine` from `model_dir` without mutating `sys.path`."""
    digest = hashlib.sha256(str(model_dir).encode("utf-8")).hexdigest()[:12]
    pkg_name = f"fish_atd_pkg_{digest}"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(model_dir)]
        sys.modules[pkg_name] = pkg
    module = importlib.import_module(f"{pkg_name}.streaming_engine")
    return cast(type[object], module.AtdStreamingEngine)


def boundary_score_weights(turn_names: Sequence[str]) -> list[tuple[int, float]]:
    """Map turn vocabulary indices to weights used for fallback split scoring."""
    weights = {
        EV_TURN_END: 1.0,
        EV_EAGER: 1.0,
        BG_SILENT: 0.5,
        BG_THIRD_PARTY: 0.25,
    }
    return [(i, weights[name]) for i, name in enumerate(turn_names) if name in weights]


def extract_atd_spans(
    decoded_tokens: Sequence[str],
    *,
    split_on_eager: bool = DEFAULT_SPLIT_ON_EAGER,
    max_silence_chunks: int = DEFAULT_MAX_SILENCE_CHUNKS,
) -> list[tuple[int, int, bool]]:
    """Extract `(start_chunk, end_chunk, is_hard)` speech spans from decoded ATD tokens.

    Spans open on the first voice chunk (preserving speech onset before `user_turn_taken`)
    and close at the last voice chunk on `user_turn_end`, optionally on
    `user_turn_end_eager`, or after `max_silence_chunks` non-voice chunks.
    """
    spans: list[tuple[int, int, bool]] = []
    start: int | None = None
    last_voice = -1
    for k, token in enumerate(decoded_tokens):
        if token in VOICE_TOKENS:
            if start is None:
                start = k
            last_voice = k
            continue
        if token == EV_TURN_END:
            if start is not None:
                spans.append((start, last_voice + 1, True))
                start = None
            elif spans and not spans[-1][2]:
                prev_start, prev_end, _ = spans[-1]
                spans[-1] = (prev_start, prev_end, True)
            continue
        if token == EV_EAGER and split_on_eager:
            if start is not None:
                spans.append((start, last_voice + 1, False))
                start = None
            continue
        if start is not None and k - last_voice >= max_silence_chunks:
            spans.append((start, last_voice + 1, True))
            start = None
    if start is not None:
        spans.append((start, last_voice + 1, True))
    return spans


def split_long_span(
    start_chunk: int,
    end_chunk: int,
    boundary_scores: Sequence[float],
    *,
    target_chunks: int,
    max_chunks: int,
    min_chunks: int,
) -> list[tuple[int, int]]:
    """Split a chunk span exceeding `max_chunks` at the strongest semantic boundary."""
    spans: list[tuple[int, int]] = []
    cursor = start_chunk
    min_piece = min(max_chunks, max(1, min_chunks, target_chunks // 2))
    while end_chunk - cursor > max_chunks:
        lo = cursor + min_piece
        hi = min(end_chunk - 1, cursor + max_chunks)
        if hi < lo:
            split_at = cursor + max_chunks
        else:
            ideal = cursor + min(target_chunks, max_chunks)
            split_at = max(
                range(lo, hi + 1),
                key=lambda k: (
                    boundary_scores[k - 1]
                    if 0 <= k - 1 < len(boundary_scores)
                    else 0.0,
                    -abs(k - ideal),
                ),
            )
        spans.append((cursor, split_at))
        cursor = split_at
    if cursor < end_chunk:
        spans.append((cursor, end_chunk))
    return spans


def plan_atd_segments(
    spans: list[tuple[int, int, bool]],
    boundary_scores: Sequence[float],
    duration_s: float,
    *,
    target_s: float,
    max_s: float,
    min_s: float,
    strict_gap_s: float,
    loose_gap_s: float,
    pad_s: float,
) -> list[tuple[float, float]]:
    """Split oversized spans, merge short semantic spans toward `target_s`, and pad."""
    max_chunks = max(1, int(max_s / CHUNK_DURATION_S))
    target_chunks = max(1, round(target_s / CHUNK_DURATION_S))
    min_chunks = max(1, int(min_s / CHUNK_DURATION_S))

    units: list[tuple[float, float]] = []
    for start_chunk, end_chunk, _ in spans:
        pieces = (
            split_long_span(
                start_chunk,
                end_chunk,
                boundary_scores,
                target_chunks=target_chunks,
                max_chunks=max_chunks,
                min_chunks=min_chunks,
            )
            if end_chunk - start_chunk > max_chunks
            else [(start_chunk, end_chunk)]
        )
        for piece_start, piece_end in pieces:
            lo_s = min(duration_s, piece_start * CHUNK_DURATION_S)
            hi_s = min(duration_s, piece_end * CHUNK_DURATION_S)
            if hi_s > lo_s:
                units.append((lo_s, hi_s))

    merged: list[tuple[float, float]] = []
    for start, end in units:
        if merged:
            last_start, last_end = merged[-1]
            gap = start - last_end
            max_gap = loose_gap_s if last_end - last_start < target_s else strict_gap_s
            if end - last_start <= max_s and gap <= max_gap:
                merged[-1] = (last_start, end)
                continue
        merged.append((start, end))

    planned: list[tuple[float, float]] = []
    for i, (start, end) in enumerate(merged):
        left_bound = 0.0 if i == 0 else (merged[i - 1][1] + start) / 2.0
        right_bound = (
            duration_s if i + 1 == len(merged) else (end + merged[i + 1][0]) / 2.0
        )
        seg_start = max(left_bound, start - pad_s)
        seg_end = min(right_bound, end + pad_s)
        if seg_end - seg_start >= min_s:
            planned.append((seg_start, seg_end))
    return planned


def pad_pcm_for_streaming(pcm_16k: np.ndarray, tail_silence_s: float) -> np.ndarray:
    """Append trailing silence so the final partial chunk and turn-end flush cleanly."""
    min_chunks = (len(pcm_16k) + CHUNK_SAMPLES - 1) // CHUNK_SAMPLES
    min_total = min_chunks * CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES
    target_total = max(
        min_total,
        len(pcm_16k) + round(tail_silence_s * VAD_SAMPLE_RATE),
    )
    extra = target_total - len(pcm_16k)
    if extra <= 0:
        return np.ascontiguousarray(pcm_16k, dtype=np.float32)
    return np.concatenate([pcm_16k, np.zeros(extra, dtype=np.float32)])


def build_operator(params: dict[str, object]) -> Operator:
    """Split each member at Fish ATD semantic turn boundaries, one opus member per clip."""
    model_path = cast(str, params.get("model_path", DEFAULT_MODEL))
    attn_impl = cast(str, params.get("attn_implementation", DEFAULT_ATTN_IMPL))
    preroll_chunks = int(
        cast(str | int, params.get("preroll_chunks", DEFAULT_PREROLL_CHUNKS))
    )
    tail_silence_s = float(
        cast(str | float | int, params.get("tail_silence_s", DEFAULT_TAIL_SILENCE_S))
    )
    target_s = float(cast(str | float | int, params.get("target_s", DEFAULT_TARGET_S)))
    max_s = float(cast(str | float | int, params.get("max_s", DEFAULT_MAX_S)))
    min_s = float(cast(str | float | int, params.get("min_s", DEFAULT_MIN_S)))
    strict_gap_s = float(
        cast(str | float | int, params.get("strict_gap_s", DEFAULT_STRICT_GAP_S))
    )
    loose_gap_s = float(
        cast(str | float | int, params.get("loose_gap_s", DEFAULT_LOOSE_GAP_S))
    )
    pad_s = float(cast(str | float | int, params.get("pad_s", DEFAULT_PAD_S)))
    max_silence_chunks = int(
        cast(str | int, params.get("max_silence_chunks", DEFAULT_MAX_SILENCE_CHUNKS))
    )
    split_on_eager = bool(params.get("split_on_eager", DEFAULT_SPLIT_ON_EAGER))

    if target_s <= 0 or max_s < target_s:
        raise ValueError(f"Require 0 < target_s <= max_s, got {target_s}, {max_s}")
    if min_s < 0 or min_s > max_s:
        raise ValueError(f"Require 0 <= min_s <= max_s, got {min_s}, {max_s}")
    if pad_s < 0 or tail_silence_s < 0 or preroll_chunks < 0:
        raise ValueError("pad_s, tail_silence_s, and preroll_chunks must be >= 0")
    if max_silence_chunks < 1:
        raise ValueError(f"max_silence_chunks must be >= 1, got {max_silence_chunks}")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_dir = resolve_model_dir(model_path)
    engine_cls = load_streaming_engine_class(model_dir)
    logger.info(
        "Loading fish_atd from %s on %s (attn=%s, preroll=%d)",
        model_dir,
        device,
        attn_impl,
        preroll_chunks,
    )
    engine = cast(
        AtdEngine,
        engine_cls(
            model_dir,
            device=device,
            attn_implementation=attn_impl,
            preroll_chunks=preroll_chunks,
        ),
    )
    engine.warmup()
    score_weights = boundary_score_weights(engine.turn_names)
    # Streaming engine keeps per-session KV/GDN cache; serialize GPU calls across workers.
    lock = threading.Lock()

    def slice_audio(record: AudioRecord) -> list[AudioRecord]:
        waveform = base_waveform(record).mean(axis=1)
        duration_s = len(waveform) / SAMPLE_RATE
        if len(waveform) == 0 or duration_s < min_s:
            return []
        pcm_16k = (
            torchaudio.functional.resample(
                torch.from_numpy(waveform.copy()), SAMPLE_RATE, VAD_SAMPLE_RATE
            )
            .numpy()
            .astype(np.float32, copy=False)
        )
        padded = pad_pcm_for_streaming(pcm_16k, tail_silence_s)
        n_chunks = max(0, (len(padded) - CHUNK_OVERHANG_SAMPLES) // CHUNK_SAMPLES)
        if n_chunks == 0:
            return []

        decoded_tokens: list[str] = []
        boundary_scores: list[float] = []
        with lock:
            engine.reset()
            fed = 0
            for k in range(n_chunks):
                need = CHUNK_SAMPLES * (k + 1) + CHUNK_OVERHANG_SAMPLES
                res = engine.step(padded[fed:need], playing=False)
                fed = need
                decoded_tokens.append(res.decoded_token)
                boundary_scores.append(
                    sum(res.probs[idx] * weight for idx, weight in score_weights)
                )
                # Reset streaming mel buffer on context resets to keep multi-hour audio O(N).
                if getattr(res, "reset_due", None) is not None and k + 1 < n_chunks:
                    engine.reset()
                    fed = (k + 1) * CHUNK_SAMPLES

        spans = extract_atd_spans(
            decoded_tokens,
            split_on_eager=split_on_eager,
            max_silence_chunks=max_silence_chunks,
        )
        planned = plan_atd_segments(
            spans,
            boundary_scores,
            duration_s,
            target_s=target_s,
            max_s=max_s,
            min_s=min_s,
            strict_gap_s=strict_gap_s,
            loose_gap_s=loose_gap_s,
            pad_s=pad_s,
        )
        segments = [
            (
                max(0, round(start * SAMPLE_RATE)),
                min(len(waveform), round(end * SAMPLE_RATE)),
            )
            for start, end in planned
        ]
        segments = [(lo, hi) for lo, hi in segments if hi > lo]
        return slice_record(record, waveform, SAMPLE_RATE, segments)

    return slice_audio
