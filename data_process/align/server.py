"""Serve Qwen3-ForcedAligner word timestamps at /v1/audio/align."""

import argparse
import json
import logging
from dataclasses import asdict

from data_process.align.qwen3 import MODEL_ID, Aligner, build_aligner
from data_process.data_reader import AudioRecord
from data_process.dispatch import ALIGN_ENDPOINT
from data_process.http_server import Route, serve


def align_route(align: Aligner) -> Route:
    """Align the `text` query parameter to the request body audio."""

    def handle(query: dict[str, str], body: bytes) -> tuple[bytes, str]:
        record = AudioRecord(
            tar_name=query["tar_name"], audio_id=query["audio_id"], data=body
        )
        (result,) = align([record], [query["text"]], [query["language"]])
        payload = None if result is None else asdict(result)
        return json.dumps(payload, ensure_ascii=False).encode(), "application/json"

    return handle


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Serve {ALIGN_ENDPOINT}.")
    parser.add_argument("--model-path", default=MODEL_ID)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    align = build_aligner({"model_path": args.model_path})
    serve(args.host, args.port, {ALIGN_ENDPOINT: align_route(align)})


if __name__ == "__main__":
    main()
