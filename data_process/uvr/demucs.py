"""Demucs vocal isolation operator with batched mixed-precision and torch.compile."""

import logging
import threading
from collections.abc import Callable
from contextlib import nullcontext
from typing import Literal, cast

import demucs.api
import torch
import torch.nn.functional as F
from demucs.apply import BagOfModels, center_trim

from data_process.codec import SAMPLE_RATE, base_waveform, carry_pcm
from data_process.data_reader import AudioRecord, Operator

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "htdemucs"
DEFAULT_STEM = "vocals"
DEFAULT_BATCH_SIZE = 64
DEFAULT_OVERLAP = 0.25
DEFAULT_DTYPE = "fp16"

DtypeName = Literal["fp16", "bf16", "fp32"]
AMP_DTYPES: dict[str, torch.dtype | None] = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": None,
}
COMPLEX_METHODS = ("_spec", "_ispec", "_mask", "_magnitude")


def extract_submodels(
    model: torch.nn.Module, stem_index: int
) -> tuple[list[torch.nn.Module], list[float], int, int]:
    """Return `(submodels, stem_weights, segment_samples, valid_samples)`."""
    if isinstance(model, BagOfModels):
        submodels = list(model.models)
        weights = [float(row[stem_index]) for row in model.weights]
    else:
        submodels = [model]
        weights = [1.0]
    segment_s = min(
        float(cast(float, getattr(sub, "segment", 7.8))) for sub in submodels
    )
    segment_length = int(segment_s * SAMPLE_RATE)
    valid_length = max(
        int(sub.valid_length(segment_length))
        if hasattr(sub, "valid_length")
        else segment_length
        for sub in submodels
    )
    return submodels, weights, segment_length, valid_length


def prepare_submodel(
    submodel: torch.nn.Module,
    device: torch.device,
    *,
    compile_model: bool,
    amp_dtype: torch.dtype | None,
    batch_size: int,
    channels: int,
    segment_length: int,
) -> tuple[Callable[[torch.Tensor], torch.Tensor], Callable[[torch.Tensor], torch.Tensor]]:
    """Move a submodel to `device` and optionally build a compiled static-batch callable."""
    submodel = submodel.to(device).eval()
    eager: Callable[[torch.Tensor], torch.Tensor] = submodel
    if not compile_model or device.type != "cuda":
        return eager, eager
    # Keep complex STFT/iSTFT ops eager so TorchInductor only fuses real-valued layers.
    for attr in COMPLEX_METHODS:
        fn = getattr(submodel, attr, None)
        if callable(fn):
            setattr(submodel, attr, torch.compiler.disable(fn))
    compiled = cast(Callable[[torch.Tensor], torch.Tensor], torch.compile(submodel))
    dummy = torch.zeros(batch_size, channels, segment_length, device=device)
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=amp_dtype)
        if amp_dtype is not None
        else nullcontext()
    )
    with torch.inference_mode(), amp_ctx:
        _ = compiled(dummy)
    torch.cuda.synchronize(device)
    return eager, compiled


def build_batch(
    mix: torch.Tensor,
    offsets: list[int],
    segment_length: int,
    valid_length: int,
    target_batch: int,
) -> torch.Tensor:
    """Slice and center-pad `offsets` from `(channels, length)` into `(target_batch, channels, valid_length)`."""
    channels, total_length = mix.shape
    batch = torch.zeros(target_batch, channels, valid_length, dtype=mix.dtype)
    for i, offset in enumerate(offsets):
        chunk_len = min(segment_length, total_length - offset)
        delta = valid_length - chunk_len
        start = offset - delta // 2
        end = start + valid_length
        src_start = max(0, start)
        src_end = min(total_length, end)
        pad_left = src_start - start
        pad_right = end - src_end
        window = mix[:, src_start:src_end]
        if pad_left or pad_right:
            window = F.pad(window, (pad_left, pad_right))
        batch[i] = window
    return batch


def build_operator(params: dict[str, object]) -> Operator:
    """Isolate vocals in batched chunks, passing PCM on so a following slicer skips re-decode."""
    model_name = cast(str, params.get("model", DEFAULT_MODEL))
    stem = cast(str, params.get("stem", DEFAULT_STEM))
    batch_size = int(cast(str | int, params.get("batch_size", DEFAULT_BATCH_SIZE)))
    overlap = float(cast(str | float | int, params.get("overlap", DEFAULT_OVERLAP)))
    dtype_name = cast(str, params.get("dtype", DEFAULT_DTYPE)).lower()
    if batch_size < 1:
        raise ValueError(f"demucs batch_size must be >= 1, got {batch_size}")
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"demucs overlap must be in [0, 1), got {overlap}")
    if dtype_name not in AMP_DTYPES:
        raise ValueError(
            f"Unsupported demucs dtype {dtype_name!r}; expected fp16, bf16, or fp32"
        )

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    amp_dtype = AMP_DTYPES[dtype_name] if use_cuda else None
    use_compile = bool(params.get("compile", use_cuda)) and use_cuda
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Avoid per-HTTP-thread OpenMP pool explosion when many worker threads run on CPU prep.
        torch.set_num_threads(1)

    separator = demucs.api.Separator(model=model_name, device=str(device))
    assert separator.samplerate == SAMPLE_RATE, "demucs model must run at SAMPLE_RATE"
    sources = list(separator.model.sources)
    if stem not in sources:
        raise ValueError(f"Unknown demucs stem {stem!r}; available: {sources}")
    stem_index = sources.index(stem)
    channels = int(separator.audio_channels)
    submodels, weights, segment_length, valid_length = extract_submodels(
        separator.model, stem_index
    )
    total_weight = sum(weights)
    assert total_weight > 0.0
    stride = max(1, int((1.0 - overlap) * segment_length))

    logger.info(
        "Preparing demucs model=%s (%d submodel(s), device=%s, bs=%d, dtype=%s, compile=%s)",
        model_name,
        len(submodels),
        device,
        batch_size,
        dtype_name if use_cuda else "fp32",
        use_compile,
    )
    runners = [
        (
            *prepare_submodel(
                submodel,
                device,
                compile_model=use_compile,
                amp_dtype=amp_dtype,
                batch_size=batch_size,
                channels=channels,
                segment_length=valid_length,
            ),
            weight,
        )
        for submodel, weight in zip(submodels, weights)
    ]

    half = segment_length // 2
    weight_window = torch.cat(
        [
            torch.arange(1, half + 1, dtype=torch.float32),
            torch.arange(segment_length - half, 0, -1, dtype=torch.float32),
        ]
    )
    weight_window.div_(weight_window.max())
    # Serialize GPU forward passes across worker threads while keeping CPU prep concurrent.
    lock = threading.Lock()

    def separate(record: AudioRecord) -> list[AudioRecord]:
        waveform = base_waveform(record)
        length = waveform.shape[0]
        if length == 0:
            return [carry_pcm(record, waveform)]

        mix = torch.from_numpy(waveform.T.copy())
        ref = mix.mean(dim=0)
        ref_mean = float(ref.mean())
        ref_std = float(ref.std()) + 1e-8
        mix.sub_(ref_mean).div_(ref_std)

        offsets = list(range(0, length, stride))
        vocals = torch.zeros(channels, length, dtype=torch.float32)
        sum_weight = torch.zeros(length, dtype=torch.float32)
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=amp_dtype)
            if amp_dtype is not None
            else nullcontext()
        )

        for start_idx in range(0, len(offsets), batch_size):
            batch_offsets = offsets[start_idx : start_idx + batch_size]
            active = len(batch_offsets)
            use_static = use_compile and active * 2 >= batch_size
            target_batch = batch_size if use_static else active
            batch_cpu = build_batch(
                mix, batch_offsets, segment_length, valid_length, target_batch
            )

            with lock, torch.inference_mode():
                batch_dev = batch_cpu.to(device, non_blocking=True)
                acc: torch.Tensor | None = None
                with amp_ctx:
                    for eager_fn, compiled_fn, weight in runners:
                        fn = compiled_fn if use_static else eager_fn
                        pred_stem = fn(batch_dev)[:, stem_index].float()
                        if acc is None:
                            acc = pred_stem * weight
                        else:
                            acc.add_(pred_stem, alpha=weight)
                assert acc is not None
                if total_weight != 1.0:
                    acc.div_(total_weight)
                pred_cpu = acc[:active].cpu()

            for i, offset in enumerate(batch_offsets):
                chunk_len = min(segment_length, length - offset)
                trimmed = center_trim(pred_cpu[i], chunk_len)
                w = weight_window[:chunk_len]
                vocals[:, offset : offset + chunk_len].add_(trimmed * w)
                sum_weight[offset : offset + chunk_len].add_(w)

        vocals.div_(sum_weight).mul_(ref_std).add_(ref_mean)
        return [carry_pcm(record, vocals.numpy().T)]

    return separate
