"""Operator-chain backend: decode once, run the chain, encode the final members.

Chained operators pass decoded PCM to one another, so an isolation step feeds the
following slicer directly; only terminal members are encoded, by `ensure_encoded`.
"""

import argparse
import importlib
import json
import logging
import tarfile
from io import BytesIO
from typing import cast

from data_process.codec import ensure_encoded
from data_process.data_reader import AudioRecord, Operator
from data_process.dispatch import OPERATOR_ENDPOINT, OPERATORS
from data_process.http_server import serve


def build_chain(steps: list[dict[str, object]]) -> list[Operator]:
    operators: list[Operator] = []
    for step in steps:
        name = cast(str, step["operator"])
        if name not in OPERATORS:
            raise ValueError(f"Unknown operator: {name}")
        module = importlib.import_module(OPERATORS[name])
        params = cast(dict[str, object], step.get("params", {}))
        operators.append(cast(Operator, module.build_operator(params)))
    return operators


def run_chain(operators: list[Operator], record: AudioRecord) -> list[AudioRecord]:
    records = [record]
    for operator in operators:
        records = [out for r in records for out in operator(r)]
    return [ensure_encoded(r) for r in records]


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Serve {OPERATOR_ENDPOINT}.")
    parser.add_argument(
        "--steps", required=True, help="JSON list of {operator, params}"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    operators = build_chain(cast(list[dict[str, object]], json.loads(args.steps)))

    def process(query: dict[str, str], body: bytes) -> tuple[bytes, str]:
        record = AudioRecord(
            tar_name=query["tar_name"], audio_id=query["audio_id"], data=body
        )
        buffer = BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as tar:
            for output in run_chain(operators, record):
                info = tarfile.TarInfo(output.audio_id)
                info.size = len(output.data)
                tar.addfile(info, BytesIO(output.data))
        return buffer.getvalue(), "application/x-tar"

    serve(args.host, args.port, {OPERATOR_ENDPOINT: process})


if __name__ == "__main__":
    main()
