"""Fish Audio Realtime1-Mini-ATD semantic turn-detection VAD slicer."""

import hashlib
import importlib
import logging
import sys
import threading
import types
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

from data_process.codec import SAMPLE_RATE, base_waveform, slice_record
from data_process.data_reader import AudioRecord, Operator

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "fishaudio/realtime1-mini-atd"
VAD_SAMPLE_RATE = 16000
CHUNK_FRAMES = 32
CHUNK_SAMPLES = 5120  # 320 ms at 16 kHz
CHUNK_OVERHANG_SAMPLES = 240  # 15 ms STFT overhang required by streaming mel
CHUNK_DURATION_S = CHUNK_SAMPLES / VAD_SAMPLE_RATE
TOKENS_PER_CHUNK = 8
AUDIO_SLOTS_PER_CHUNK = 4

DEFAULT_ATTN_IMPL = "sdpa"
DEFAULT_PREROLL_CHUNKS = 4
DEFAULT_WINDOW_CHUNKS = 900  # ~4.8 min, within the model's 906-chunk soft reset limit
DEFAULT_OVERLAP_CHUNKS = 16  # ~5.1 s causal lookback context across window boundaries
DEFAULT_ENCODER_BATCH = 128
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
STATE_IDLE = "<|asst_idle|>"
TURN_SLOT_TOKEN = "<|turn_slot|>"
AUDIO_START_TOKEN = "<|audio_start|>"
AUDIO_END_TOKEN = "<|audio_end|>"
AUDIO_PAD_TOKEN = "<|audio_pad|>"
TURN_TOKEN_ORDER: tuple[str, ...] = (
    BG_SILENT,
    BG_SPEAK,
    BG_THIRD_PARTY,
    EV_TAKEN,
    EV_BACKCHANNEL,
    EV_EAGER,
    EV_RESUMED,
    EV_TURN_END,
)
VOICE_TOKENS = frozenset({BG_SPEAK, EV_TAKEN, EV_RESUMED, EV_BACKCHANNEL})

ChunkPredictor = Callable[[np.ndarray, int], tuple[list[str], list[float]]]


@dataclass(kw_only=True)
class AtdModules:
    audio_mel: types.ModuleType
    decode_chain: types.ModuleType
    streaming_engine: types.ModuleType


def resolve_model_dir(model_path: str) -> Path:
    """Return a local model directory, downloading from HuggingFace when needed."""
    local = Path(model_path)
    if local.is_dir():
        return local.resolve()
    return Path(snapshot_download(model_path)).resolve()


def load_atd_modules(model_dir: Path) -> AtdModules:
    """Import official helper modules from `model_dir` without mutating `sys.path`."""
    digest = hashlib.sha256(str(model_dir).encode("utf-8")).hexdigest()[:12]
    pkg_name = f"fish_atd_pkg_{digest}"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(model_dir)]
        sys.modules[pkg_name] = pkg
    return AtdModules(
        audio_mel=importlib.import_module(f"{pkg_name}.audio_mel"),
        decode_chain=importlib.import_module(f"{pkg_name}.decode_chain"),
        streaming_engine=importlib.import_module(f"{pkg_name}.streaming_engine"),
    )


def boundary_score_weights(turn_names: Sequence[str]) -> list[tuple[int, float]]:
    """Map turn vocabulary indices to weights used for fallback split scoring."""
    weights = {
        EV_TURN_END: 1.0,
        EV_EAGER: 1.0,
        BG_SILENT: 0.5,
        BG_THIRD_PARTY: 0.25,
    }
    return [(i, weights[name]) for i, name in enumerate(turn_names) if name in weights]


def iter_prefill_windows(
    n_chunks: int, window_chunks: int, overlap_chunks: int
) -> list[tuple[int, int, int]]:
    """Return `(win_start, win_end, keep_from)` chunk ranges covering `[0, n_chunks)`."""
    if n_chunks <= 0:
        return []
    windows: list[tuple[int, int, int]] = []
    keep_from = 0
    while keep_from < n_chunks:
        win_start = 0 if keep_from == 0 else max(0, keep_from - overlap_chunks)
        win_end = min(n_chunks, win_start + window_chunks)
        assert win_end > keep_from, "window_chunks must exceed overlap_chunks"
        windows.append((win_start, win_end, keep_from))
        keep_from = win_end
    return windows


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


def build_predictor(
    model_dir: Path,
    *,
    device_name: str,
    attn_impl: str,
    preroll_chunks: int,
    window_chunks: int,
    overlap_chunks: int,
    encoder_batch: int,
) -> ChunkPredictor:
    """Load Fish ATD and return a batched-prefill chunk predictor matching streaming parity."""
    mods = load_atd_modules(model_dir)
    mods.streaming_engine.pin_numerics()
    device = torch.device(device_name)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    logger.info(
        "Loading fish_atd from %s on %s (attn=%s, preroll=%d, window=%d, enc_bs=%d)",
        model_dir,
        device,
        attn_impl,
        preroll_chunks,
        window_chunks,
        encoder_batch,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    model = AutoModel.from_pretrained(
        str(model_dir),
        dtype=dtype,
        attn_implementation=attn_impl,
        trust_remote_code=True,
    )
    model = model.to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)

    td = dict(getattr(model.config, "turn_detection", None) or {})
    enc_frames = int(td.get("chunk_frames", 300))
    frame_lo, frame_hi = td.get("chunk_encoder_frames", [35, 39])
    enc_slice = (int(frame_lo), int(frame_hi))
    assert enc_slice[1] - enc_slice[0] == AUDIO_SLOTS_PER_CHUNK

    cal_path = model_dir / "mel_calibration.json"
    if cal_path.is_file():
        calibration = mods.audio_mel.MelCalibration.load(cal_path)
    elif "mel_calibration" in td:
        calibration = mods.audio_mel.MelCalibration.from_dict(td["mel_calibration"])
    else:
        calibration = mods.audio_mel.MelCalibration()
    mel_transform = mods.audio_mel.LogMelSpectrogram(calibration).to(device).eval()

    turn_names = tuple(cast(Sequence[str], td.get("turn_token_names", TURN_TOKEN_ORDER)))

    def token_id(token: str) -> int:
        tid = tokenizer.convert_tokens_to_ids(token)
        if tid is None or int(tid) < 0 or int(tid) == tokenizer.unk_token_id:
            raise ValueError(f"Tokenizer missing required token {token!r}")
        return int(tid)

    turn_ids = torch.tensor(
        [token_id(name) for name in turn_names], dtype=torch.long, device=device
    )
    turn_weight = model.lm_head.weight[turn_ids].detach()
    body_ids = [
        token_id(AUDIO_START_TOKEN),
        *[token_id(AUDIO_PAD_TOKEN)] * AUDIO_SLOTS_PER_CHUNK,
        token_id(AUDIO_END_TOKEN),
    ]
    idle_id = token_id(STATE_IDLE)
    first_row = torch.tensor(
        [token_id(BG_SILENT), *body_ids, idle_id], dtype=torch.long, device=device
    )
    other_row = torch.tensor(
        [token_id(TURN_SLOT_TOKEN), *body_ids, idle_id], dtype=torch.long, device=device
    )

    dd = dict(td.get("decode_defaults") or {})
    agg_params = mods.decode_chain.AggregatorParams(
        theta=float(dd.get("theta", 0.6)),
        theta_ev=float(dd.get("theta_ev", 0.2)),
        tol=int(dd.get("tol", 2)),
        voice_rearm=tuple(dd.get("voice_rearm", (EV_EAGER,))),
    )
    k_confirm = int(dd.get("k_confirm", 2))
    max_silent_chunks = int(dd.get("max_silent_chunks", 6))
    confirm_extra_chunks = int(dd.get("confirm_extra_chunks", 1))
    score_weights = boundary_score_weights(turn_names)
    preroll_zeros = np.zeros(preroll_chunks * CHUNK_SAMPLES, dtype=np.float32)
    # Serialize GPU forward passes across worker threads while keeping CPU prep concurrent.
    lock = threading.Lock()

    def prefill_window(window_pcm: np.ndarray, num_chunks: int) -> tuple[list[int], np.ndarray]:
        total_chunks = preroll_chunks + num_chunks
        full_pcm = (
            np.concatenate([preroll_zeros, window_pcm])
            if preroll_chunks > 0
            else window_pcm
        )
        wav_t = torch.from_numpy(full_pcm).to(device)
        with torch.inference_mode():
            norm_mel = mel_transform(wav_t)
            padded_mel = F.pad(norm_mel, (enc_frames - CHUNK_FRAMES, 0))
            windows = (
                padded_mel.unfold(1, enc_frames, CHUNK_FRAMES)[:, :total_chunks, :]
                .permute(1, 0, 2)
                .contiguous()
            )

            audio_parts: list[torch.Tensor] = []
            for start_idx in range(0, total_chunks, encoder_batch):
                batch_win = windows[start_idx : start_idx + encoder_batch].to(dtype)
                batch_size = batch_win.shape[0]
                packed = batch_win.permute(1, 0, 2).reshape(
                    batch_win.shape[1], batch_size * enc_frames
                )
                lens = torch.full(
                    (batch_size,), enc_frames, dtype=torch.long, device=device
                )
                enc_hidden = model.audio_encoder(packed, lens).hidden_states
                enc_hidden = enc_hidden.view(batch_size, -1, enc_hidden.shape[-1])[
                    :, enc_slice[0] : enc_slice[1], :
                ]
                audio_parts.append(enc_hidden)
            audio_embeds = torch.cat(audio_parts, dim=0)

            ids = other_row.unsqueeze(0).repeat(total_chunks, 1)
            ids[0] = first_row
            inputs_embeds = model.model.language_model.embed_tokens(ids.view(1, -1))
            inputs_embeds.view(1, total_chunks, TOKENS_PER_CHUNK, -1)[
                :, :, 2 : 2 + AUDIO_SLOTS_PER_CHUNK, :
            ] = audio_embeds.to(inputs_embeds.dtype).unsqueeze(0)

            # Causal backbone with fixed <|turn_slot|> feedback lets one prefill match streaming.
            hidden = model.model.language_model(
                inputs_embeds=inputs_embeds, use_cache=False
            ).last_hidden_state
            turn_hidden = hidden[0, TOKENS_PER_CHUNK - 1 :: TOKENS_PER_CHUNK, :]
            turn_logits = F.linear(turn_hidden, turn_weight).float()
            probs = torch.softmax(turn_logits, dim=-1).cpu().numpy()
            raw_indices = turn_logits.argmax(dim=-1).cpu().tolist()
        return raw_indices, probs

    # Warm up CUDA kernels with a minimal window.
    _ = prefill_window(
        np.zeros(CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES, dtype=np.float32), 1
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    def predict(padded_pcm: np.ndarray, n_chunks: int) -> tuple[list[str], list[float]]:
        raw_indices: list[int] = []
        probs_rows: list[np.ndarray] = []
        windows = iter_prefill_windows(n_chunks, window_chunks, overlap_chunks)
        with lock:
            for win_start, win_end, keep_from in windows:
                lo_sample = win_start * CHUNK_SAMPLES
                hi_sample = win_end * CHUNK_SAMPLES + CHUNK_OVERHANG_SAMPLES
                win_raw, win_probs = prefill_window(
                    padded_pcm[lo_sample:hi_sample], win_end - win_start
                )
                offset = preroll_chunks + (keep_from - win_start)
                raw_indices.extend(win_raw[offset:])
                probs_rows.append(win_probs[offset:])

        probs_all = (
            np.concatenate(probs_rows, axis=0)
            if probs_rows
            else np.empty((0, len(turn_names)), dtype=np.float32)
        )
        aggregator = mods.decode_chain.TwoChunkAggregator(turn_names, agg_params)
        state_machine = mods.decode_chain.TurnStateMachine(
            k_confirm, max_silent_chunks, confirm_extra_chunks
        )
        decoded_tokens: list[str] = []
        boundary_scores: list[float] = []
        for idx, row in zip(raw_indices, probs_all, strict=True):
            probs = tuple(round(float(v), 5) for v in row)
            agg_tok, _ = aggregator.step(turn_names[idx], probs)
            dec_tok, _ = state_machine.step(agg_tok)
            decoded_tokens.append(dec_tok)
            boundary_scores.append(
                sum(probs[slot] * weight for slot, weight in score_weights)
            )
        return decoded_tokens, boundary_scores

    return predict


def build_operator(params: dict[str, object]) -> Operator:
    """Split each member at Fish ATD semantic turn boundaries, one opus member per clip."""
    model_path = cast(str, params.get("model_path", DEFAULT_MODEL))
    attn_impl = cast(str, params.get("attn_implementation", DEFAULT_ATTN_IMPL))
    preroll_chunks = int(
        cast(str | int, params.get("preroll_chunks", DEFAULT_PREROLL_CHUNKS))
    )
    window_chunks = int(
        cast(str | int, params.get("window_chunks", DEFAULT_WINDOW_CHUNKS))
    )
    overlap_chunks = int(
        cast(str | int, params.get("overlap_chunks", DEFAULT_OVERLAP_CHUNKS))
    )
    encoder_batch = int(
        cast(str | int, params.get("encoder_batch", DEFAULT_ENCODER_BATCH))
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
    if window_chunks < 1 or overlap_chunks < 0 or overlap_chunks >= window_chunks:
        raise ValueError(
            f"Require 0 <= overlap_chunks < window_chunks, got {overlap_chunks}, {window_chunks}"
        )
    if encoder_batch < 1:
        raise ValueError(f"encoder_batch must be >= 1, got {encoder_batch}")

    device_name = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_dir = resolve_model_dir(model_path)
    predict = build_predictor(
        model_dir,
        device_name=device_name,
        attn_impl=attn_impl,
        preroll_chunks=preroll_chunks,
        window_chunks=window_chunks,
        overlap_chunks=overlap_chunks,
        encoder_batch=encoder_batch,
    )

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

        decoded_tokens, boundary_scores = predict(padded, n_chunks)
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
