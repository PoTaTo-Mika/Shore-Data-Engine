"""ffmpeg-backed decoding and encoding shared by the local audio operators."""

import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import cast

try:
    import av
except ImportError:
    av = None

try:
    import soxr
except ImportError:
    soxr = None

import numpy as np
import soundfile as sf

from data_process.data_reader import AudioRecord

SAMPLE_RATE = 44100
OPUS_SAMPLE_RATE = 48000
OPUS_BITRATE = "128k"
OPUS_BITRATE_BPS = 128000
ENCODE_WORKERS = 8
FFMPEG_THREADS = 2
ENCODE_POOL = ThreadPoolExecutor(max_workers=ENCODE_WORKERS)


def run_ffmpeg(arguments: list[str], data: bytes | None = None) -> bytes:
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        str(FFMPEG_THREADS),
        "-y",
        *arguments,
    ]
    return subprocess.run(command, input=data, capture_output=True, check=True).stdout


def audio_duration_ms(record: AudioRecord) -> int:
    """Return audio duration in milliseconds via libsndfile, falling back to ffprobe."""
    try:
        info = sf.info(BytesIO(record.data))
        if info.samplerate > 0 and info.frames > 0:
            return round(info.frames * 1000 / info.samplerate)
    except sf.LibsndfileError:
        pass
    with tempfile.NamedTemporaryFile(suffix=record.extension) as source:
        source.write(record.data)
        source.flush()
        output = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                source.name,
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    duration_ms = round(float(output) * 1000)
    if duration_ms <= 0:
        raise ValueError(f"Non-positive duration for {record.audio_id}: {duration_ms}")
    return duration_ms


def decode_audio(record: AudioRecord, sample_rate: int, channels: int) -> np.ndarray:
    """Decode a member to float32 PCM shaped (samples, channels)."""
    # Containers such as m4a may need seeking, so ffmpeg reads a file instead of a pipe.
    with tempfile.NamedTemporaryFile(suffix=record.extension) as source:
        source.write(record.data)
        source.flush()
        pcm = run_ffmpeg(
            [
                "-i",
                source.name,
                "-ac",
                str(channels),
                "-ar",
                str(sample_rate),
                "-f",
                "f32le",
                "pipe:1",
            ]
        )
    return np.frombuffer(pcm, dtype=np.float32).reshape(-1, channels)


def base_waveform(record: AudioRecord) -> np.ndarray:
    """Stereo float32 PCM at SAMPLE_RATE, reusing a chain's decoded cache when present.

    Chained operators pass PCM through `record.pcm`, so an isolation step feeds the
    following slicer directly instead of encoding and decoding the whole audio again.
    """
    if record.pcm is not None:
        return record.pcm
    return decode_audio(record, SAMPLE_RATE, 2)


def carry_pcm(record: AudioRecord, waveform: np.ndarray) -> AudioRecord:
    """Pass decoded audio to the next operator unencoded; see `ensure_encoded`."""
    return replace(record, data=b"", pcm=waveform, pcm_rate=SAMPLE_RATE)


def ensure_encoded(record: AudioRecord) -> AudioRecord:
    """Encode a record a terminal isolation step left as PCM; pass encoded ones through."""
    if record.data:
        return record
    assert record.pcm is not None
    return replace_audio(record, record.pcm, record.pcm_rate)


def encode_opus(waveform: np.ndarray, sample_rate: int) -> bytes:
    """Encode float PCM shaped (samples,) or (samples, channels) as ogg/opus."""
    channels = 1 if waveform.ndim == 1 else waveform.shape[1]
    can_pyav = (
        av is not None
        and channels in (1, 2)
        and waveform.size > 0
        and (sample_rate == OPUS_SAMPLE_RATE or soxr is not None)
    )
    if can_pyav:
        assert av is not None
        layout = "mono" if channels == 1 else "stereo"
        pcm = np.ascontiguousarray(waveform, dtype=np.float32)
        if sample_rate != OPUS_SAMPLE_RATE:
            assert soxr is not None
            pcm = np.ascontiguousarray(
                soxr.resample(pcm, sample_rate, OPUS_SAMPLE_RATE), dtype=np.float32
            )
        packed = pcm.reshape(1, -1)
        buffer = BytesIO()
        with av.open(buffer, mode="w", format="ogg") as container:
            stream = cast(
                av.AudioStream,
                container.add_stream(
                    "libopus", rate=OPUS_SAMPLE_RATE, layout=layout
                ),
            )
            stream.codec_context.thread_count = 1
            stream.codec_context.bit_rate = OPUS_BITRATE_BPS
            frame = av.AudioFrame.from_ndarray(packed, format="flt", layout=layout)
            frame.sample_rate = OPUS_SAMPLE_RATE
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode(None):
                container.mux(packet)
        return buffer.getvalue()
    return run_ffmpeg(
        [
            "-f",
            "f32le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            "-i",
            "pipe:0",
            "-c:a",
            "libopus",
            "-b:a",
            OPUS_BITRATE,
            "-f",
            "ogg",
            "pipe:1",
        ],
        np.ascontiguousarray(waveform, dtype=np.float32).tobytes(),
    )


def replace_audio(
    record: AudioRecord, waveform: np.ndarray, sample_rate: int
) -> AudioRecord:
    """Re-encode a member; wav stays 16-bit wav, every other format becomes opus."""
    if record.extension == ".wav":
        buffer = BytesIO()
        sf.write(buffer, waveform, sample_rate, format="WAV", subtype="PCM_16")
        return replace(record, data=buffer.getvalue(), pcm=None, pcm_rate=0)
    audio_id = str(Path(record.audio_id).with_suffix(".opus"))
    return replace(
        record,
        audio_id=audio_id,
        data=encode_opus(waveform, sample_rate),
        pcm=None,
        pcm_rate=0,
    )


def slice_record(
    record: AudioRecord,
    waveform: np.ndarray,
    sample_rate: int,
    segments: list[tuple[int, int]],
) -> list[AudioRecord]:
    """Encode each (start, end) sample range as a `<stem>_<index>.opus` member."""
    stem = str(Path(record.audio_id).with_suffix(""))
    encoded = list(
        ENCODE_POOL.map(
            lambda segment: encode_opus(waveform[segment[0] : segment[1]], sample_rate),
            segments,
        )
    )
    return [
        replace(
            record,
            audio_id=f"{stem}_{index:03d}.opus",
            data=data,
            pcm=None,
            pcm_rate=0,
        )
        for index, data in enumerate(encoded)
    ]
