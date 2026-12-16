"""Operator catalog and the clients for the preprocess and ASR backends."""

import json
import mimetypes
import sys
import tarfile
import unicodedata
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

import httpx

from data_process.asr.phoneme import build_phonemizer
from data_process.data_reader import AudioRecord, Operator
from data_process.protocol import post
from data_process.rich_asr.qwen3_omni import RICH_ASR_ENDPOINT, qwen3_annotator

BACKEND_MODULE = "data_process.backend"
OPERATOR_ENDPOINT = "/v1/audio/process"

# Operators compose in a chain: vocal isolation then slicing, so one tar rewrite
# both cleans and segments each member.
OPERATORS: dict[str, str] = {
    "demucs": "data_process.uvr.demucs",
    "mdx_net": "data_process.uvr.mdx",
    "rms_vad": "data_process.vad.rms",
    "silero_vad": "data_process.vad.silero",
    "ten_vad": "data_process.vad.ten",
    "fish_atd": "data_process.vad.fish_atd",
}


def preprocess_command(model: dict[str, object], base_url: str) -> list[str]:
    """Command that serves the model's operator chain at `base_url`."""
    url = urlsplit(base_url)
    assert url.hostname and url.port, f"base_url needs host and port: {base_url}"
    return [
        sys.executable,
        "-m",
        BACKEND_MODULE,
        "--steps",
        json.dumps(model["operators"]),
        "--host",
        url.hostname,
        "--port",
        str(url.port),
    ]


def preprocess_operator(
    client: httpx.Client, base_url: str, retry: dict[str, object]
) -> Operator:
    """Send one tar member per request; the response is a tar of output members."""
    url = base_url + OPERATOR_ENDPOINT

    def request(record: AudioRecord) -> list[AudioRecord]:
        response = post(
            client,
            client.build_request(
                "POST",
                url,
                params={"tar_name": record.tar_name, "audio_id": record.audio_id},
                content=record.data,
            ),
            retry,
        )
        outputs = []
        with tarfile.open(fileobj=BytesIO(response.content)) as tar:
            for member in tar:
                handle = tar.extractfile(member)
                assert handle is not None
                outputs.append(
                    AudioRecord(
                        tar_name=record.tar_name,
                        audio_id=member.name,
                        data=handle.read(),
                    )
                )
        return outputs

    return request


ASR_ENDPOINT = "/v1/audio/transcriptions"
ASR_FIELDS = frozenset({"language", "prompt", "response_format"})
ALIGN_ENDPOINT = "/v1/audio/align"

# Annotates a member given the upstream stage's result (None when the stage has no input).
Annotator = Callable[[AudioRecord, object], object]


def asr_request(
    client: httpx.Client, base_url: str, model: dict[str, object], record: AudioRecord
) -> httpx.Request:
    """Build a multipart transcription request from the model's declared params."""
    endpoint = endpoint_of(model)
    if endpoint != ASR_ENDPOINT:
        raise ValueError(f"ASR only supports {ASR_ENDPOINT}, got {endpoint}")
    transport = cast(str, model.get("transport", "multipart"))
    if transport != "multipart":
        raise ValueError(f"ASR only supports multipart transport, got {transport}")

    raw = cast(dict[str, object], model.get("params", {}))
    params = {key: value for key, value in raw.items() if value is not None}
    unknown = set(params) - ASR_FIELDS
    if unknown:
        raise ValueError(f"Unmapped ASR fields: {sorted(unknown)}")
    if params.get("response_format", "json") != "json":
        raise ValueError("ASR only accepts response_format=json")

    payload = {"model": cast(str, model["model"]), **params}
    filename = Path(record.audio_id).name
    mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    return client.build_request(
        "POST",
        base_url + ASR_ENDPOINT,
        data={key: str(value) for key, value in payload.items()},
        files={"file": (filename, record.data, mime)},
    )


def asr_annotator(
    client: httpx.Client,
    base_url: str,
    model: dict[str, object],
    retry: dict[str, object],
    phoneme: object = None,
) -> Annotator:
    """Return the backend's JSON response, optionally enriched with global IPA phonemes."""
    raw_params = model.get("params")
    model_language = (
        cast(str | None, raw_params.get("language"))
        if isinstance(raw_params, dict)
        else None
    )
    phonemizer = build_phonemizer(phoneme, model_language=model_language)

    def annotate(record: AudioRecord, upstream: object) -> object:
        result = post(
            client, asr_request(client, base_url, model, record), retry
        ).json()
        if phonemizer is not None and isinstance(result, dict):
            text = result.get("text")
            if isinstance(text, str):
                language = result.get("language")
                result = {
                    **result,
                    "phonemes": phonemizer(
                        text,
                        language if isinstance(language, str) else None,
                    ),
                }
        return result

    return annotate


def align_annotator(
    client: httpx.Client,
    base_url: str,
    model: dict[str, object],
    retry: dict[str, object],
) -> Annotator:
    """Align the upstream stage's transcript to the member's audio."""
    params = cast(dict[str, object], model.get("params", {}))
    language = cast(str, params["language"])

    def annotate(record: AudioRecord, upstream: object) -> object:
        raw_text = upstream.get("text") if isinstance(upstream, dict) else None
        text = raw_text.strip() if isinstance(raw_text, str) else ""
        if not any(unicodedata.category(ch)[0] in ("L", "N") for ch in text):
            return None
        request = client.build_request(
            "POST",
            base_url + ALIGN_ENDPOINT,
            params={
                "tar_name": record.tar_name,
                "audio_id": record.audio_id,
                "text": text,
                "language": language,
            },
            content=record.data,
        )
        return post(client, request, retry).json()

    return annotate


def endpoint_of(model: dict[str, object]) -> str:
    """The route an annotate model is served at; ASR when it names none."""
    return cast(str, model.get("endpoint", ASR_ENDPOINT))


def annotator(
    client: httpx.Client,
    base_url: str,
    model: dict[str, object],
    retry: dict[str, object],
    *,
    phoneme: object = None,
) -> Annotator:
    if endpoint_of(model) == ALIGN_ENDPOINT:
        return align_annotator(client, base_url, model, retry)
    if endpoint_of(model) == RICH_ASR_ENDPOINT:
        if model.get("adapter") != "qwen3_omni":
            raise ValueError(f"Unsupported rich ASR adapter: {model.get('adapter')}")
        return qwen3_annotator(client, base_url, model, retry)
    return asr_annotator(client, base_url, model, retry, phoneme=phoneme)
