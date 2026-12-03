"""Qwen3-ForcedAligner word timestamps with slot-level confidence."""

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
from qwen_asr import Qwen3ForcedAligner

from data_process.codec import decode_audio
from data_process.data_reader import AudioRecord

MODEL_ID = "Qwen/Qwen3-ForcedAligner-0.6B"
SAMPLE_RATE = 16000
MS_PER_SECOND = 1000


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


Aligner = Callable[[list[AudioRecord], list[str], list[str]], list[Alignment]]


def build_aligner(params: dict[str, object]) -> Aligner:
    """Align transcripts to audio; `conf` is the probability mass within one frame of the
    predicted time slot, and `repaired` counts slots the monotonic fix had to rewrite.
    """
    aligner = Qwen3ForcedAligner.from_pretrained(
        cast(str, params.get("model_path", MODEL_ID)),
        dtype=torch.bfloat16,
        device_map="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    thinker = aligner.model.thinker
    text_processor = aligner.aligner_processor
    # One model serves all stage workers; only inference holds the lock.
    lock = threading.Lock()

    def align(
        records: list[AudioRecord], texts: list[str], languages: list[str]
    ) -> list[Alignment]:
        assert len(records) == len(texts) == len(languages)
        waveforms = [decode_audio(r, SAMPLE_RATE, 1)[:, 0] for r in records]
        word_lists, prompts = zip(
            *(text_processor.encode_timestamp(t, lang) for t, lang in zip(texts, languages))
        )
        if not all(word_lists):
            raise ValueError(f"Text has no alignable words: {texts}")
        inputs = aligner.processor(
            text=list(prompts), audio=waveforms, return_tensors="pt", padding=True
        )
        inputs = inputs.to(thinker.device).to(thinker.dtype)
        with lock, torch.inference_mode():
            logits = thinker(**inputs).logits

        is_slot = inputs["input_ids"] == aligner.timestamp_token_id
        slots = logits[is_slot].float()
        probs = slots.softmax(dim=-1)
        # Mass within one frame of the argmax: the slot is sure to about +-80 ms.
        near = F.pad(probs, (1, 1))
        near = near[:, :-2] + near[:, 1:-1] + near[:, 2:]
        classes = slots.argmax(dim=-1)
        conf = near.gather(1, classes[:, None])[:, 0]

        counts = is_slot.sum(dim=1).tolist()
        results = []
        for words, cls, slot_conf in zip(
            word_lists, classes.split(counts), conf.split(counts)
        ):
            raw_ms = (cls * aligner.timestamp_segment_time).cpu()
            fixed_ms = text_processor.fix_timestamp(raw_ms)
            word_conf = slot_conf.view(-1, 2).min(dim=1).values.tolist()
            results.append(
                Alignment(
                    words=[
                        Word(
                            text=word,
                            start=fixed_ms[2 * i] / MS_PER_SECOND,
                            end=fixed_ms[2 * i + 1] / MS_PER_SECOND,
                            conf=word_conf[i],
                        )
                        for i, word in enumerate(words)
                    ],
                    conf_mean=sum(word_conf) / len(word_conf),
                    conf_min=min(word_conf),
                    repaired=sum(a != b for a, b in zip(fixed_ms, raw_ms.tolist())),
                )
            )
        return results

    return align
