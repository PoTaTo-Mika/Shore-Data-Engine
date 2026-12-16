"""Qwen3-ForcedAligner word timestamps on the sglang-omni Transformers runtime."""

import json
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import (
    AutoProcessor,
    Qwen3ASRConfig,
    Qwen3ASREncoderConfig,
    Qwen3ASRForTokenClassification,
    Qwen3Config,
)

from data_process.codec import decode_audio
from data_process.data_reader import AudioRecord

logger = logging.getLogger(__name__)

MODEL_ID = "Qwen/Qwen3-ForcedAligner-0.6B"
SAMPLE_RATE = 16000
MS_PER_SECOND = 1000
AUDIO_PROMPT = "<|audio_start|><|audio_pad|><|audio_end|>"
TIMESTAMP_SLOT = "<timestamp><timestamp>"


@dataclass(kw_only=True)
class Word:
    text: str
    start: float
    end: float
    conf: float


@dataclass(kw_only=True)
class Alignment:
    words: list[Word]
    conf_mean: float
    conf_min: float
    repaired: int


Aligner = Callable[[list[AudioRecord], list[str], list[str]], list[Alignment | None]]


def load_aligner_model(
    model_path: str,
) -> tuple[Qwen3ASRForTokenClassification, Any, Qwen3ASRConfig]:
    """Load the official 4.57.6 checkpoint into the 5.19.0 native model."""
    path = Path(model_path)
    if (path / "config.json").is_file():
        config_path = path / "config.json"
        weights_path = path / "model.safetensors"
    else:
        config_path = Path(hf_hub_download(model_path, "config.json"))
        weights_path = Path(hf_hub_download(model_path, "model.safetensors"))

    raw = json.loads(config_path.read_text(encoding="utf-8"))
    thinker = cast(dict[str, Any], raw["thinker_config"])
    audio_fields = Qwen3ASREncoderConfig.__dataclass_fields__
    text_fields = Qwen3Config.__dataclass_fields__
    audio = {
        key: value
        for key, value in cast(dict[str, Any], thinker["audio_config"]).items()
        if key in audio_fields
    }
    text = {
        key: value
        for key, value in cast(dict[str, Any], thinker["text_config"]).items()
        if key in text_fields
    }
    audio["model_type"] = "qwen3_asr_encoder"
    text["model_type"] = "qwen3"
    text["rope_parameters"] = {
        "rope_type": "default",
        "rope_theta": float(cast(float, thinker["text_config"]["rope_theta"])),
    }
    config = Qwen3ASRConfig(
        audio_config=audio,
        text_config=text,
        timestamp_token_id=int(raw["timestamp_token_id"]),
        token_classification_bias=False,
    )
    config.num_labels = int(thinker["classify_num"])
    config.timestamp_segment_time = float(raw["timestamp_segment_time"])

    model = Qwen3ASRForTokenClassification(config)
    mapped: dict[str, torch.Tensor] = {}
    for key, value in load_file(str(weights_path)).items():
        if key.startswith("thinker.audio_tower.proj1."):
            key = key.replace(
                "thinker.audio_tower.proj1.",
                "model.multi_modal_projector.linear_1.",
                1,
            )
        elif key.startswith("thinker.audio_tower.proj2."):
            key = key.replace(
                "thinker.audio_tower.proj2.",
                "model.multi_modal_projector.linear_2.",
                1,
            )
        elif key.startswith("thinker.audio_tower."):
            key = key.replace("thinker.audio_tower.", "model.audio_tower.", 1)
        elif key.startswith("thinker.lm_head."):
            key = key.replace("thinker.lm_head.", "score.", 1)
        elif key.startswith("thinker.model."):
            key = key.replace("thinker.model.", "model.language_model.", 1)
        mapped[key] = value
    model.load_state_dict(mapped, strict=True)
    model = model.to(
        device="cuda:0" if torch.cuda.is_available() else "cpu",
        dtype=torch.bfloat16,
    )
    model.eval()

    processor = AutoProcessor.from_pretrained(model_path)
    processor.timestamp_segment_time = config.timestamp_segment_time
    return model, processor, config


def encode_timestamp(processor: Any, text: str, language: str) -> tuple[list[str], str]:
    words = cast(list[str], processor.split_words_for_alignment(text, language))
    if not words:
        return [], ""
    prompt = AUDIO_PROMPT + TIMESTAMP_SLOT.join(words) + TIMESTAMP_SLOT
    return words, prompt


def build_aligner(params: dict[str, object]) -> Aligner:
    """Align transcripts to audio; `conf` is the probability mass within one frame of the
    predicted time slot, and `repaired` counts slots the monotonic fix had to rewrite.
    """
    model, processor, config = load_aligner_model(
        str(params.get("model_path", MODEL_ID))
    )
    timestamp_token_id = int(config.timestamp_token_id)
    timestamp_segment_time = float(config.timestamp_segment_time)
    max_align_samples = int(
        config.num_labels * timestamp_segment_time / MS_PER_SECOND * SAMPLE_RATE
    )
    frame_multiple = 2 * int(config.audio_config.n_window)
    # One model serves all stage workers; only inference holds the lock.
    lock = threading.Lock()

    def align(
        records: list[AudioRecord], texts: list[str], languages: list[str]
    ) -> list[Alignment | None]:
        assert len(records) == len(texts) == len(languages)
        encoded = [
            encode_timestamp(processor, text, language)
            for text, language in zip(texts, languages)
        ]
        active = [index for index, (words, _) in enumerate(encoded) if words]
        results: list[Alignment | None] = [None] * len(records)
        if not active:
            return results

        kept_indices: list[int] = []
        waveforms: list[np.ndarray] = []
        for index in active:
            wav = decode_audio(records[index], SAMPLE_RATE, 1)[:, 0]
            if len(wav) == 0 or len(wav) > max_align_samples:
                logger.warning(
                    "Skipping alignment for %s: %.1fs outside (0, %.1fs]",
                    records[index].audio_id,
                    len(wav) / SAMPLE_RATE,
                    max_align_samples / SAMPLE_RATE,
                )
                continue
            kept_indices.append(index)
            waveforms.append(wav)
        if not kept_indices:
            return results
        active = kept_indices
        word_lists = [encoded[i][0] for i in active]
        prompts = [encoded[i][1] for i in active]
        inputs = processor(
            text=prompts,
            audio=waveforms,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
        )
        inputs = inputs.to(model.device)
        pad = -inputs["input_features"].shape[-1] % frame_multiple
        if pad:
            inputs["input_features"] = F.pad(inputs["input_features"], (0, pad))
            inputs["input_features_mask"] = F.pad(
                inputs["input_features_mask"], (0, pad)
            )
        inputs["input_features"] = inputs["input_features"].to(model.dtype)
        with lock, torch.inference_mode():
            logits = model(**inputs).logits

        is_slot = inputs["input_ids"] == timestamp_token_id
        slots = logits[is_slot].float()
        probs = slots.softmax(dim=-1)
        # Mass within one frame of the argmax: the slot is sure to about +-80 ms.
        near = F.pad(probs, (1, 1))
        near = near[:, :-2] + near[:, 1:-1] + near[:, 2:]
        classes = slots.argmax(dim=-1)
        conf = near.gather(1, classes[:, None])[:, 0]

        counts = is_slot.sum(dim=1).tolist()
        decoded = processor.decode_forced_alignment(
            logits,
            inputs["input_ids"],
            word_lists,
            timestamp_token_id,
            timestamp_segment_time,
        )
        for index, cls, slot_conf, items in zip(
            active, classes.split(counts), conf.split(counts), decoded
        ):
            if not items:
                continue
            raw_ms = [
                round(value * timestamp_segment_time) for value in cls.cpu().tolist()
            ]
            fixed_ms = [
                value
                for item in items
                for value in (
                    round(float(cast(float, item["start_time"])) * MS_PER_SECOND),
                    round(float(cast(float, item["end_time"])) * MS_PER_SECOND),
                )
            ]
            word_conf = slot_conf.view(-1, 2).min(dim=1).values.cpu().tolist()
            results[index] = Alignment(
                words=[
                    Word(
                        text=cast(str, item["text"]),
                        start=float(cast(float, item["start_time"])),
                        end=float(cast(float, item["end_time"])),
                        conf=word_conf[i],
                    )
                    for i, item in enumerate(items)
                ],
                conf_mean=sum(word_conf) / len(word_conf),
                conf_min=min(word_conf),
                repaired=sum(a != b for a, b in zip(fixed_ms, raw_ms)),
            )
        return results

    return align
