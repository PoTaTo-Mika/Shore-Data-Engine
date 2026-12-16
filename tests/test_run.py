"""Tests for the config-driven pipeline and its stage backends."""

import io
import json
import os
import socket
import sys
import tarfile
import tempfile
import time
import unittest
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Barrier, Event
from typing import cast
from unittest.mock import patch

import httpx
import numpy as np
import soundfile as sf

from data_process.data_reader import AudioRecord
from data_process.dispatch import OPERATORS, asr_request, preprocess_operator
from data_process.protocol import post
from data_process.state import (
    annotation_path,
    append_record,
    load_rows,
    pipeline_lock,
)
from engine.backends import (
    Config,
    Service,
    backend_env,
    gpu_groups,
    has_port_flag,
    launch,
    parse_gpus,
    replace_port,
)
from engine.run import (
    LOG_DIR_NAME,
    expand_env,
    is_rewrite,
    load_config,
    run_pipeline,
    runtime_command,
    service_config,
    show_status,
)

REPO_CONFIG = Path(__file__).resolve().parents[1] / "engine" / "configs" / "run.yaml"
ASR_MODEL: Config = {
    "model": "Qwen/Qwen3-ASR-1.7B",
    "params": {"language": "zh", "response_format": "json"},
}
RETRY: Config = {"max_attempts": 3, "backoff_s": 0.0, "status_codes": [503]}


def service(base_url: str) -> Config:
    return {
        "base_url": base_url,
        "health_path": "/health",
        "timeout_s": 5.0,
        "startup_timeout_s": 10.0,
        "retry": RETRY,
    }


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return cast(int, sock.getsockname()[1])


def make_audio_tar(path: Path, names: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as tar:
        for name in names:
            info = tarfile.TarInfo(name)
            info.size = 4
            tar.addfile(info, io.BytesIO(b"RIFF"))


def health_server(port: int) -> str:
    return (
        "import http.server as h\n"
        "class H(h.BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        self.send_response(200); self.end_headers()\n"
        f"h.HTTPServer(('127.0.0.1', {port}), H).serve_forever()\n"
    )


def pipeline_config(root: Path) -> Config:
    return {
        "data_root": str(root),
        "audio_extensions": [".opus"],
        "stage_workers": 3,
        "services": {
            "preprocess": service("http://preprocess:1"),
            "omni": service("http://omni:3"),
        },
        "models": {
            "clean": {"operators": [{"operator": "demucs"}, {"operator": "rms_vad"}]},
            "alt_clean": {
                "operators": [
                    {"operator": "mdx_net", "params": {"stem": "vocals"}},
                    {"operator": "silero_vad"},
                ]
            },
            "asr": {
                **ASR_MODEL,
                "command": ["sgl-omni", "serve", "--model-path", "Qwen/Qwen3-ASR-1.7B"],
            },
        },
        "stages": [
            {"name": "stage1", "service": "preprocess", "model": "clean"},
            {"name": "stage2", "service": "omni", "model": "asr"},
        ],
    }


def with_align(cfg: Config) -> Config:
    """Append an aligner service and a stage3 that aligns stage2's transcript."""
    cast(dict[str, Config], cfg["services"])["aligner"] = service("http://aligner:5")
    cast(dict[str, Config], cfg["models"])["align"] = {
        "model": "Qwen/Qwen3-ForcedAligner-0.6B",
        "endpoint": "/v1/audio/align",
        "params": {"language": "Chinese"},
    }
    cast(list[Config], cfg["stages"]).append(
        {"name": "stage3", "service": "aligner", "model": "align", "input": "stage2"}
    )
    return cfg


def tar_body(records: list[tuple[str, bytes]]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, data in records:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


Handler = Callable[[str, httpx.Request], httpx.Response]


def echo(events: list[str]) -> Handler:
    """Backend stub: operators echo the member, ASR returns `hello`, align echoes text."""

    def handle(name: str, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/audio/transcriptions":
            events.append(f"{name}:asr")
            return httpx.Response(200, json={"text": " hello "})
        if request.url.path == "/v1/audio/align":
            events.append(f"{name}:align")
            params = request.url.params
            return httpx.Response(
                200, json={"text": params["text"], "language": params["language"]}
            )
        audio_id = request.url.params["audio_id"]
        events.append(f"{name}:{request.url.params['tar_name']}:{audio_id}")
        return httpx.Response(200, content=tar_body([(audio_id, request.content)]))

    return handle


def gpu_echo_server() -> str:
    return (
        "import argparse, http.server as h, json, os, time\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--port', type=int, required=True)\n"
        "p.add_argument('--fail-gpu', default='')\n"
        "a = p.parse_args()\n"
        "gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')\n"
        "if a.fail_gpu and gpu == a.fail_gpu:\n"
        "    raise SystemExit(7)\n"
        "class H(h.BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        body = json.dumps({'gpu': gpu, 'port': a.port}).encode()\n"
        "        self.send_response(200)\n"
        "        self.send_header('Content-Type', 'application/json')\n"
        "        self.send_header('Content-Length', str(len(body)))\n"
        "        self.end_headers()\n"
        "        self.wfile.write(body)\n"
        "    def do_POST(self):\n"
        "        _ = self.rfile.read(int(self.headers.get('Content-Length', '0')))\n"
        "        time.sleep(0.05)\n"
        "        self.do_GET()\n"
        "    def log_message(self, *args): pass\n"
        "h.ThreadingHTTPServer(('127.0.0.1', a.port), H).serve_forever()\n"
    )


def fake_launch(
    handler: Handler, started: list[tuple[str, Config]], *, replicas: int = 1
) -> Callable[[str, Config, Path], Iterator[Service]]:
    @contextmanager
    def launch_stub(name: str, config: Config, log_path: Path) -> Iterator[Service]:
        assert log_path.parent.name == LOG_DIR_NAME
        started.append((name, config))
        transport = httpx.MockTransport(lambda request: handler(name, request))
        with httpx.Client(transport=transport) as client:
            yield Service(
                name=name,
                base_url=cast(str, config["base_url"]),
                client=client,
                retry=RETRY,
                replicas=replicas,
            )
        started.append((f"stop:{name}", config))

    return launch_stub


class ConfigTests(unittest.TestCase):
    def test_expands_env_with_default(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                expand_env("${SHORE_TEST_URL:-http://localhost:9}"),
                "http://localhost:9",
            )
        with patch.dict(os.environ, {"SHORE_TEST_URL": "http://example:1"}):
            self.assertEqual(
                expand_env("${SHORE_TEST_URL:-http://localhost:9}"),
                "http://example:1",
            )

    def test_repository_config_binds_every_stage_to_a_service(self) -> None:
        cfg = load_config(REPO_CONFIG)
        stages = cast(list[Config], cfg["stages"])
        self.assertEqual(
            [s["name"] for s in stages], ["stage1", "stage2", "stage3", "stage4"]
        )
        self.assertEqual(
            [s["service"] for s in stages],
            ["preprocess", "omni", "aligner", "rich_asr"],
        )
        self.assertEqual([s["input"] for s in stages[2:]], ["stage2", "stage2"])

    def test_repository_config_chains_clean_then_slice(self) -> None:
        models = cast(dict[str, Config], load_config(REPO_CONFIG)["models"])
        chains = {
            key: [
                cast(str, step["operator"])
                for step in cast(list[Config], entry["operators"])
            ]
            for key, entry in models.items()
            if "operators" in entry
        }
        self.assertEqual(chains["demucs_rms"], ["demucs", "rms_vad"])
        self.assertEqual(chains["demucs_fish_atd"], ["demucs", "fish_atd"])
        for key, operators in chains.items():
            with self.subTest(model=key):
                self.assertTrue(is_rewrite(models[key]))
                self.assertTrue(set(operators) <= set(OPERATORS))
                self.assertIn(operators[0], {"demucs", "mdx_net"})
                self.assertIn(
                    operators[-1], {"rms_vad", "silero_vad", "ten_vad", "fish_atd"}
                )

    def test_repository_config_declares_all_asr_models(self) -> None:
        models = cast(dict[str, Config], load_config(REPO_CONFIG)["models"])
        asr = {
            key: entry
            for key, entry in models.items()
            if "model" in entry and "endpoint" not in entry
        }
        self.assertEqual(
            set(asr),
            {
                "qwen3_asr",
                "fun_asr_nano",
                "ark_asr",
                "nemotron_3_5_asr",
                "nemotron_transcribe",
                "ming3_asr",
                "whisper_large_v3",
                "moss_td",
            },
        )
        for key, entry in asr.items():
            with self.subTest(model=key):
                self.assertIn("--model-path", cast(list[str], entry["command"]))
                self.assertEqual(
                    cast(dict[str, object], entry["params"])["response_format"],
                    "json",
                )

    def test_malformed_model_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.yaml"
            cfg = pipeline_config(Path(tmp))
            # Neither operators nor model: not a valid rewrite or annotate model.
            cast(dict[str, Config], cfg["models"])["clean"] = {"params": {}}
            path.write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)

    def test_unknown_stage_service_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.yaml"
            cfg = pipeline_config(Path(tmp))
            cast(list[Config], cfg["stages"])[1]["service"] = "missing"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)

    def test_stage_input_must_match_the_model_and_an_earlier_stage(self) -> None:
        def stages_of(cfg: Config) -> list[Config]:
            return cast(list[Config], cfg["stages"])

        def break_config(edit: Callable[[Config], None]) -> Config:
            cfg = with_align(pipeline_config(Path("/unused")))
            edit(cfg)
            return cfg

        cases = {
            "align without input": lambda cfg: stages_of(cfg)[2].pop("input"),
            "unknown input": lambda cfg: stages_of(cfg)[2].update(input="missing"),
            "later stage": lambda cfg: stages_of(cfg)[2].update(input="stage3"),
            "input on a non-align stage": lambda cfg: stages_of(cfg)[1].update(
                input="stage1"
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.yaml"
            path.write_text(
                json.dumps(with_align(pipeline_config(Path(tmp)))), encoding="utf-8"
            )
            load_config(path)  # The well-formed baseline loads.
            for label, edit in cases.items():
                with self.subTest(label):
                    path.write_text(json.dumps(break_config(edit)), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_config(path)

    def test_operator_service_command_runs_stage_dispatch(self) -> None:
        model: Config = {
            "operators": [
                {"operator": "mdx_net", "params": {"stem": "vocals"}},
                {"operator": "rms_vad"},
            ]
        }
        config = service_config(service("http://127.0.0.1:8001"), model)
        command = cast(list[str], config["command"])
        self.assertEqual(command[1:3], ["-m", "data_process.backend"])
        self.assertEqual(
            json.loads(command[command.index("--steps") + 1]), model["operators"]
        )
        self.assertEqual(command[command.index("--port") + 1], "8001")

    def test_asr_service_command_comes_from_model(self) -> None:
        config = service_config(
            service("http://omni:3"), {**ASR_MODEL, "command": ["x"]}
        )
        self.assertEqual(config["command"], ["x"])
        self.assertNotIn("command", service_config(service("http://omni:3"), ASR_MODEL))

    def test_service_commands_use_current_runtime(self) -> None:
        omni = service_config(
            service("http://omni:3"),
            {**ASR_MODEL, "command": ["sgl-omni", "serve"]},
        )
        align: Config = {
            "model": "Qwen/Qwen3-ForcedAligner-0.6B",
            "endpoint": "/v1/audio/align",
            "command": ["python", "-m", "data_process.align.server"],
        }
        self.assertEqual(
            cast(list[str], omni["command"])[0],
            str(Path(sys.executable).with_name("sgl-omni")),
        )
        self.assertEqual(
            cast(
                list[str], service_config(service("http://align:3"), align)["command"]
            )[0],
            sys.executable,
        )

    def test_backend_env_includes_runtime_bin(self) -> None:
        self.assertEqual(
            backend_env()["PATH"].split(os.pathsep)[0],
            str(Path(sys.executable).parent),
        )

    def test_gpu_parsing_grouping_and_port_rewriting(self) -> None:
        self.assertEqual(parse_gpus("0, 2,5"), ["0", "2", "5"])
        self.assertEqual(parse_gpus([1, 3]), ["1", "3"])
        self.assertEqual(parse_gpus("none"), [])
        self.assertEqual(parse_gpus("-1"), [])
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "4,6"}):
            self.assertEqual(parse_gpus(""), ["4", "6"])
            self.assertEqual(parse_gpus(None), ["4", "6"])
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            self.assertEqual(parse_gpus(""), [])
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("engine.backends.detect_gpus", return_value=["0", "1"]),
        ):
            self.assertEqual(parse_gpus("auto"), ["0", "1"])
        with self.assertRaises(ValueError):
            parse_gpus(123)

        self.assertEqual(gpu_groups(["0", "1", "2", "3"], 1), [["0"], ["1"], ["2"], ["3"]])
        self.assertEqual(gpu_groups(["0", "1", "2", "3"], 2), [["0", "1"], ["2", "3"]])
        with self.assertLogs("engine.backends", level="WARNING"):
            self.assertEqual(gpu_groups(["0", "1", "2"], 2), [["0", "1"]])
        with self.assertRaises(ValueError):
            gpu_groups(["0"], 2)
        with self.assertRaises(ValueError):
            gpu_groups(["0"], 0)

        self.assertTrue(has_port_flag(["cmd", "--port", "8000"]))
        self.assertTrue(has_port_flag(["cmd", "--port=8000"]))
        self.assertFalse(has_port_flag(["cmd", "--host", "127.0.0.1"]))
        self.assertEqual(
            replace_port(["cmd", "--port", "8000"], 9001), ["cmd", "--port", "9001"]
        )
        self.assertEqual(
            replace_port(["cmd", "--port=8000"], 9001), ["cmd", "--port=9001"]
        )
        with patch.dict(os.environ, {}, clear=True):
            env = backend_env(["2", "3"], replicas=4)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2,3")
            self.assertIn("OMP_NUM_THREADS", env)
        with patch.dict(os.environ, {"OMP_NUM_THREADS": "7"}, clear=True):
            self.assertEqual(backend_env(["0"], replicas=4)["OMP_NUM_THREADS"], "7")


class RequestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = httpx.Client()
        self.record = AudioRecord(
            tar_name="en.tar", audio_id="album/clip.opus", data=b"RIFF"
        )

    def tearDown(self) -> None:
        self.client.close()

    def test_transcription_payload_uses_bytes(self) -> None:
        request = asr_request(self.client, "http://svc", ASR_MODEL, self.record)
        self.assertEqual(str(request.url), "http://svc/v1/audio/transcriptions")
        body = request.read()
        self.assertIn(b'name="language"\r\n\r\nzh', body)
        self.assertIn(b'filename="clip.opus"', body)
        self.assertIn(b"RIFF", body)

    def test_unmapped_field_is_rejected(self) -> None:
        model = {**ASR_MODEL, "params": {"language": "zh", "temperature": 0}}
        with self.assertRaises(ValueError):
            asr_request(self.client, "http://svc", model, self.record)

    def test_non_asr_endpoint_is_rejected(self) -> None:
        model: Config = {**ASR_MODEL, "endpoint": "/v1/chat/completions"}
        with self.assertRaises(ValueError):
            asr_request(self.client, "http://svc", model, self.record)

    def test_non_text_response_format_is_rejected(self) -> None:
        model: Config = {**ASR_MODEL, "params": {"response_format": "verbose_json"}}
        with self.assertRaises(ValueError):
            asr_request(self.client, "http://svc", model, self.record)

    def test_retries_service_unavailable(self) -> None:
        calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.url.path)
            if len(calls) < 3:
                return httpx.Response(503)
            return httpx.Response(200, json={"text": "done"})

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            response = post(client, client.build_request("POST", "http://svc/x"), RETRY)
        self.assertEqual(response.json(), {"text": "done"})
        self.assertEqual(len(calls), 3)

    def test_backend_error_body_is_reported(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="Traceback: boom")

        with (
            httpx.Client(transport=httpx.MockTransport(handler)) as client,
            self.assertRaisesRegex(httpx.HTTPStatusError, "boom"),
        ):
            post(client, client.build_request("POST", "http://svc/x"), RETRY)


class BackendTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.log_path = Path(self.tmp.name) / "logs" / "service.log"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def assert_port_closes(self, port: int) -> None:
        deadline = time.monotonic() + 5
        while True:
            try:
                httpx.get(f"http://127.0.0.1:{port}/health")
            except httpx.ConnectError:
                return
            self.assertLess(time.monotonic(), deadline, "backend outlived the stage")
            time.sleep(0.1)

    def test_launch_waits_for_health_and_stops_process(self) -> None:
        port = free_port()
        config = {
            **service(f"http://127.0.0.1:{port}"),
            "command": [sys.executable, "-c", health_server(port)],
        }
        with launch("stub", config, self.log_path) as svc:
            self.assertEqual(svc.client.get(svc.base_url + "/health").status_code, 200)
        self.assert_port_closes(port)

    def test_launch_stops_backend_children(self) -> None:
        port = free_port()
        parent = (
            "import subprocess, sys\n"
            f"subprocess.Popen([sys.executable, '-c', {health_server(port)!r}]).wait()\n"
        )
        config = {
            **service(f"http://127.0.0.1:{port}"),
            "command": [sys.executable, "-c", parent],
        }
        with launch("stub", config, self.log_path) as svc:
            self.assertEqual(svc.client.get(svc.base_url + "/health").status_code, 200)
        self.assert_port_closes(port)

    def test_launch_fails_fast_and_keeps_backend_log(self) -> None:
        script = "import sys; sys.stderr.write('cuda oom\\n'); raise SystemExit(3)"
        config = {
            **service(f"http://127.0.0.1:{free_port()}"),
            "command": [sys.executable, "-c", script],
        }
        with (
            self.assertRaisesRegex(RuntimeError, "exited with code 3"),
            launch("dead", config, self.log_path),
        ):
            pass
        self.assertIn("cuda oom", self.log_path.read_text(encoding="utf-8"))

    def two_tone_wav(self) -> bytes:
        tone = np.sin(2 * np.pi * 440 * np.arange(3 * 44100) / 44100) * 0.5
        buffer = io.BytesIO()
        sf.write(
            buffer, np.concatenate([tone, np.zeros(44100), tone]), 44100, format="WAV"
        )
        return buffer.getvalue()

    def test_operator_backend_roundtrip_over_http(self) -> None:
        port = free_port()
        model: Config = {
            "operators": [{"operator": "rms_vad", "params": {"min_length": 1000}}]
        }
        config = service_config(service(f"http://127.0.0.1:{port}"), model)
        record = AudioRecord(
            tar_name="en.tar", audio_id="a/b.wav", data=self.two_tone_wav()
        )
        with launch("preprocess", config, self.log_path) as svc:
            operator = preprocess_operator(svc.client, svc.base_url, svc.retry)
            outputs = operator(record)
            with self.assertRaises(httpx.HTTPStatusError):
                operator(replace(record, data=b"not audio"))
        self.assertEqual(
            [r.audio_id for r in outputs], ["a/b_000.opus", "a/b_001.opus"]
        )
        self.assertTrue(
            all(r.tar_name == "en.tar" and r.data[:4] == b"OggS" for r in outputs)
        )

    def test_operator_chain_runs_steps_in_order(self) -> None:
        port = free_port()
        model: Config = {
            "operators": [
                {"operator": "rms_vad", "params": {"min_length": 1000}},
                {"operator": "rms_vad", "params": {"min_length": 1000}},
            ]
        }
        config = service_config(service(f"http://127.0.0.1:{port}"), model)
        record = AudioRecord(
            tar_name="en.tar", audio_id="a/b.wav", data=self.two_tone_wav()
        )
        with launch("preprocess", config, self.log_path) as svc:
            outputs = preprocess_operator(svc.client, svc.base_url, svc.retry)(record)
        # First slicer splits into two clips; the second slices each clip again.
        self.assertEqual(
            [r.audio_id for r in outputs],
            ["a/b_000_000.opus", "a/b_001_000.opus"],
        )
        self.assertTrue(all(r.data[:4] == b"OggS" for r in outputs))

    def test_launch_spawns_one_replica_per_gpu_and_balances_requests(self) -> None:
        port = free_port()
        config: Config = {
            **service(f"http://127.0.0.1:{port}"),
            "gpus": ["2", "5"],
            "command": [sys.executable, "-c", gpu_echo_server(), "--port", str(port)],
        }
        seen_ports: set[int] = set()
        seen_gpus: set[str] = set()
        with launch("multi", config, self.log_path) as svc:
            self.assertEqual(svc.replicas, 2)
            with ThreadPoolExecutor(max_workers=4) as pool:
                responses = list(
                    pool.map(
                        lambda _: svc.client.post(svc.base_url + "/work").json(),
                        range(8),
                    )
                )
            for payload in responses:
                seen_gpus.add(payload["gpu"])
                seen_ports.add(payload["port"])
        self.assertEqual(seen_gpus, {"2", "5"})
        self.assertEqual(len(seen_ports), 2)
        self.assertTrue((self.log_path.parent / "service.gpu2.log").exists())
        self.assertTrue((self.log_path.parent / "service.gpu5.log").exists())
        for used_port in seen_ports:
            self.assert_port_closes(used_port)

    def test_launch_groups_multiple_gpus_per_replica(self) -> None:
        port = free_port()
        config: Config = {
            **service(f"http://127.0.0.1:{port}"),
            "gpus": ["0", "1", "2", "3"],
            "gpus_per_replica": 2,
            "command": [sys.executable, "-c", gpu_echo_server(), "--port", str(port)],
        }
        with launch("tp2", config, self.log_path) as svc:
            self.assertEqual(svc.replicas, 2)
            with ThreadPoolExecutor(max_workers=4) as pool:
                gpus = {
                    payload["gpu"]
                    for payload in pool.map(
                        lambda _: svc.client.post(svc.base_url + "/work").json(),
                        range(6),
                    )
                }
            self.assertEqual(gpus, {"0,1", "2,3"})

    def test_launch_cleans_up_all_replicas_when_one_crashes(self) -> None:
        port = free_port()
        config: Config = {
            **service(f"http://127.0.0.1:{port}"),
            "gpus": ["0", "1"],
            "command": [
                sys.executable,
                "-c",
                gpu_echo_server(),
                "--port",
                str(port),
                "--fail-gpu",
                "1",
            ],
        }
        with (
            self.assertRaisesRegex(RuntimeError, "exited with code 7"),
            launch("partial", config, self.log_path),
        ):
            pass
        self.assert_port_closes(port)

    def test_launch_external_service_stays_single_replica(self) -> None:
        port = free_port()
        healthy_config: Config = {
            **service(f"http://127.0.0.1:{port}"),
            "gpus": ["0"],
            "command": [sys.executable, "-c", health_server(port)],
        }
        external_config: Config = {
            **service(f"http://127.0.0.1:{port}"),
            "gpus": ["0", "1"],
        }
        with (
            launch("host", healthy_config, self.log_path),
            launch("ext", external_config, self.log_path) as svc,
        ):
            self.assertEqual(svc.replicas, 1)


class PipelineTests(unittest.TestCase):
    def run_with_backends(
        self,
        cfg: Config,
        handler: Handler,
        *,
        only: str | None = None,
        limit: int = 0,
        overrides: list[str] | None = None,
    ) -> list[tuple[str, Config]]:
        started: list[tuple[str, Config]] = []
        with patch("engine.run.launch", fake_launch(handler, started)):
            run_pipeline(cfg, only, limit, False, overrides)
        return started

    def test_each_stage_runs_its_backend_and_covers_all_tars(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_audio_tar(root / "raw" / "en_000.tar", ("a.opus",))
            make_audio_tar(root / "raw" / "en_001.tar", ("b.opus",))
            events: list[str] = []
            started = self.run_with_backends(pipeline_config(root), echo(events))

            self.assertEqual(
                [name for name, _ in started],
                ["preprocess", "stop:preprocess", "omni", "stop:omni"],
            )
            self.assertEqual(
                events,
                [
                    "preprocess:en_000.tar:a.opus",
                    "preprocess:en_001.tar:b.opus",
                    "omni:asr",
                    "omni:asr",
                ],
            )
            self.assertEqual(list((root / "raw").rglob("*.tar")), [])
            self.assertEqual(
                sorted(p.name for p in (root / "stage1").glob("*.tar")),
                ["en_000.tar", "en_001.tar"],
            )
            with tarfile.open(root / "stage1" / "en_000.tar") as tar:
                self.assertEqual([m.name for m in tar], ["a.opus"])
            clean_command = cast(list[str], started[0][1]["command"])
            self.assertIn("data_process.backend", clean_command)
            self.assertEqual(
                json.loads(clean_command[clean_command.index("--steps") + 1]),
                [{"operator": "demucs"}, {"operator": "rms_vad"}],
            )
            self.assertEqual(
                started[2][1]["command"],
                runtime_command(
                    ["sgl-omni", "serve", "--model-path", "Qwen/Qwen3-ASR-1.7B"]
                ),
            )

    def test_stages_resume_without_restarting_backends(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_audio_tar(
                root / "raw" / "en_000.tar", ("album/a.opus", "album/b.opus")
            )
            cfg = pipeline_config(root)
            events: list[str] = []
            self.run_with_backends(cfg, echo(events))

            self.assertFalse((root / "raw" / "en_000.tar").exists())
            output = root / "stage1" / "en_000.jsonl"
            records = [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                {r["name"] for r in records}, {"album/a.opus", "album/b.opus"}
            )
            # The stage's response is stored under its own name with the resolved model id.
            self.assertTrue(
                all(
                    r["stage2"] == {"text": " hello ", "model": "Qwen/Qwen3-ASR-1.7B"}
                    for r in records
                )
            )
            self.assertEqual(list(root.rglob(".*.rewrite")), [])

            events.clear()
            self.assertEqual(self.run_with_backends(cfg, echo(events)), [])
            self.assertEqual(events, [])

    def test_stage1_resumes_from_remaining_raw_tars_and_cleans_duplicate_raw(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # en_000 already published in stage1, but raw copy remained after hard kill.
            make_audio_tar(root / "raw" / "en_000.tar", ("stale.opus",))
            make_audio_tar(root / "stage1" / "en_000.tar", ("a.opus",))
            # en_001 not processed yet.
            make_audio_tar(root / "raw" / "en_001.tar", ("b.opus",))
            events: list[str] = []
            self.run_with_backends(pipeline_config(root), echo(events), only="stage1")
            self.assertEqual(events, ["preprocess:en_001.tar:b.opus"])
            self.assertEqual(list((root / "raw").rglob("*.tar")), [])
            with tarfile.open(root / "stage1" / "en_000.tar") as tar:
                self.assertEqual([m.name for m in tar], ["a.opus"])
            with tarfile.open(root / "stage1" / "en_001.tar") as tar:
                self.assertEqual([m.name for m in tar], ["b.opus"])

    def test_annotate_stages_write_under_their_own_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_audio_tar(root / "stage1" / "en_000.tar", ("a.opus",))
            cfg = pipeline_config(root)
            cast(dict[str, Config], cfg["models"])["asr2"] = {
                **ASR_MODEL,
                "model": "other/asr",
            }
            cast(list[Config], cfg["stages"]).append(
                {"name": "stage3", "service": "omni", "model": "asr2"}
            )
            events: list[str] = []
            self.run_with_backends(cfg, echo(events))

            records = [
                json.loads(line)
                for line in (root / "stage1" / "en_000.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(
                records,
                [
                    {
                        "name": "a.opus",
                        "stage2": {"text": " hello ", "model": "Qwen/Qwen3-ASR-1.7B"},
                    },
                    {
                        "name": "a.opus",
                        "stage3": {"text": " hello ", "model": "other/asr"},
                    },
                ],
            )

            # Each stage resumes from its own key, so a rerun does nothing.
            events.clear()
            self.run_with_backends(cfg, echo(events))
            self.assertEqual(events, [])

    def test_align_stage_reads_the_input_stage_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_audio_tar(root / "stage1" / "en_000.tar", ("a.opus", "b.opus"))
            cfg = with_align(pipeline_config(root))
            events: list[str] = []
            started = self.run_with_backends(cfg, echo(events))

            self.assertEqual(
                [name for name, _ in started],
                ["omni", "stop:omni", "aligner", "stop:aligner"],
            )
            self.assertEqual(events, ["omni:asr"] * 2 + ["aligner:align"] * 2)
            rows = load_rows(root / "stage1" / "en_000.jsonl")
            for row in rows.values():
                self.assertEqual(
                    row["stage2"],
                    {"text": " hello ", "model": "Qwen/Qwen3-ASR-1.7B"},
                )
                # The aligner receives the transcript stripped, in its own language names.
                self.assertEqual(
                    row["stage3"],
                    {
                        "text": "hello",
                        "language": "Chinese",
                        "model": "Qwen/Qwen3-ForcedAligner-0.6B",
                    },
                )

            events.clear()
            self.assertEqual(self.run_with_backends(cfg, echo(events)), [])
            self.assertEqual(events, [])

    def test_align_waits_for_members_without_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_audio_tar(root / "stage1" / "en_000.tar", ("a.opus", "b.opus"))
            cfg = with_align(pipeline_config(root))
            with annotation_path(root / "stage1" / "en_000.tar").open(
                "a", encoding="utf-8"
            ) as f:
                append_record(f, {"name": "a.opus", "stage2": {"text": "hi"}})
            events: list[str] = []
            with self.assertLogs("engine.run", level="WARNING") as logs:
                self.run_with_backends(cfg, echo(events), only="stage3")
            self.assertEqual(events, ["aligner:align"])
            self.assertTrue(any("1 members" in line for line in logs.output))
            rows = load_rows(root / "stage1" / "en_000.jsonl")
            self.assertEqual(set(rows["a.opus"]), {"stage2", "stage3"})
            self.assertNotIn("b.opus", rows)

    def test_concurrent_annotations_are_written_in_tar_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard = root / "stage1" / "batch.tar"
            make_audio_tar(shard, ("a.opus", "b.opus", "c.opus"))
            cfg = pipeline_config(root)
            cfg["stage_workers"] = 2
            barrier = Barrier(2, timeout=5)

            def handler(name: str, request: httpx.Request) -> httpx.Response:
                barrier.wait()
                return httpx.Response(200, json={"text": "ok"})

            self.run_with_backends(cfg, handler, only="stage2", limit=2)
            self.assertEqual(
                list(load_rows(annotation_path(shard))), ["a.opus", "b.opus"]
            )
            self.run_with_backends(cfg, echo([]), only="stage2")
            self.assertEqual(
                list(load_rows(annotation_path(shard))), ["a.opus", "b.opus", "c.opus"]
            )

    def test_limit_applies_to_each_annotate_stage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_audio_tar(root / "stage1" / "en_000.tar", ("a.opus", "b.opus"))
            events: list[str] = []
            self.run_with_backends(
                with_align(pipeline_config(root)), echo(events), limit=1
            )
            self.assertEqual(events, ["omni:asr", "aligner:align"])

    def test_model_override_leaves_other_routes_alone(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_audio_tar(root / "stage1" / "en_000.tar", ("a.opus",))
            cfg = with_align(pipeline_config(root))
            cast(dict[str, Config], cfg["models"])["alt"] = {
                **ASR_MODEL,
                "model": "openai/whisper-large-v3",
            }
            bodies: list[bytes] = []
            handle = echo([])

            def handler(name: str, request: httpx.Request) -> httpx.Response:
                bodies.append(request.read())
                return handle(name, request)

            self.run_with_backends(cfg, handler, overrides=["alt"])
            self.assertIn(b"openai/whisper-large-v3", bodies[0])
            self.assertEqual(
                load_rows(root / "stage1" / "en_000.jsonl")["a.opus"]["stage2"],
                {"text": " hello ", "model": "openai/whisper-large-v3"},
            )
            self.assertEqual(
                load_rows(root / "stage1" / "en_000.jsonl")["a.opus"]["stage3"],
                {
                    "text": "hello",
                    "language": "Chinese",
                    "model": "Qwen/Qwen3-ForcedAligner-0.6B",
                },
            )
            snapshot = (root / LOG_DIR_NAME / "run.yaml").read_text(encoding="utf-8")
            self.assertIn("model: alt", snapshot)

    def test_stage_filter_and_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_audio_tar(root / "stage1" / "en_000.tar", ("a.opus", "b.opus"))
            events: list[str] = []
            started = self.run_with_backends(
                pipeline_config(root), echo(events), only="stage2", limit=1
            )
            self.assertEqual([name for name, _ in started], ["omni", "stop:omni"])
            lines = (
                (root / "stage1" / "en_000.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            )
            self.assertEqual(len(lines), 1)

    def test_dry_run_starts_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_audio_tar(root / "raw" / "en_000.tar", ("a.opus",))
            with patch("engine.run.launch") as start:
                run_pipeline(pipeline_config(root), None, 0, True)
            start.assert_not_called()
            self.assertFalse((root / "stage1").exists())

    def test_overrides_select_backend_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_audio_tar(root / "raw" / "en_000.tar", ("a.opus",))
            cfg = pipeline_config(root)
            alt: Config = {
                **ASR_MODEL,
                "model": "openai/whisper-large-v3",
                "command": [
                    "sgl-omni",
                    "serve",
                    "--model-path",
                    "checkpoints/whisper-large-v3",
                ],
            }
            cast(dict[str, Config], cfg["models"])["alt"] = alt
            bodies: list[bytes] = []
            handle = echo([])

            def handler(name: str, request: httpx.Request) -> httpx.Response:
                bodies.append(request.read())
                return handle(name, request)

            started = self.run_with_backends(
                cfg, handler, overrides=["alt_clean", "alt"]
            )
            clean_command = cast(list[str], started[0][1]["command"])
            steps = json.loads(clean_command[clean_command.index("--steps") + 1])
            self.assertEqual(steps[0]["operator"], "mdx_net")
            self.assertEqual(
                started[2][1]["command"],
                runtime_command(list(cast(list[str], alt["command"]))),
            )
            self.assertIn(b"openai/whisper-large-v3", bodies[-1])

    def test_unknown_model_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            run_pipeline(pipeline_config(Path(tmp)), None, 0, True, ["missing"])

    def test_override_without_matching_stage_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            run_pipeline(pipeline_config(Path(tmp)), "stage2", 0, True, ["clean"])

    def test_stage_without_pending_work_starts_no_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(
                self.run_with_backends(pipeline_config(Path(tmp)), echo([])), []
            )

    def test_stage_workers_are_forwarded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_audio_tar(root / "raw" / "en_000.tar", ("a.opus",))
            started: list[tuple[str, Config]] = []
            with (
                patch("engine.run.launch", fake_launch(echo([]), started)),
                patch("engine.run.transform_tar", return_value=1) as transform,
            ):
                run_pipeline(pipeline_config(root), "stage1", 0, False)
            self.assertEqual(transform.call_args.kwargs["workers"], 3)

    def test_stage_workers_scale_with_replicas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_audio_tar(root / "raw" / "en_000.tar", ("a.opus",))
            started: list[tuple[str, Config]] = []
            cfg = pipeline_config(root)
            cfg["stage_workers"] = 2
            with (
                patch("engine.run.launch", fake_launch(echo([]), started, replicas=3)),
                patch("engine.run.transform_tar", return_value=1) as transform,
            ):
                run_pipeline(cfg, "stage1", 0, False)
            self.assertEqual(transform.call_args.kwargs["workers"], 6)

            shard = root / "stage1" / "batch.tar"
            make_audio_tar(shard, tuple(f"{i}.opus" for i in range(6)))
            barrier = Barrier(6, timeout=5)

            def handler(name: str, request: httpx.Request) -> httpx.Response:
                barrier.wait()
                return httpx.Response(200, json={"text": "ok"})

            with patch("engine.run.launch", fake_launch(handler, started, replicas=3)):
                run_pipeline(cfg, "stage2", 0, False)
            self.assertEqual(
                list(load_rows(annotation_path(shard))),
                [f"{i}.opus" for i in range(6)],
            )

    def test_annotate_continues_past_straggler_while_preserving_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard = root / "stage1" / "batch.tar"
            make_audio_tar(shard, ("0.opus", "1.opus", "2.opus"))
            cfg = pipeline_config(root)
            cfg["stage_workers"] = 2
            third_started = Event()

            def handler(name: str, request: httpx.Request) -> httpx.Response:
                body = request.read()
                if b'filename="0.opus"' in body:
                    assert third_started.wait(timeout=5), "straggler blocked slot"
                elif b'filename="2.opus"' in body:
                    third_started.set()
                return httpx.Response(200, json={"text": "ok"})

            self.run_with_backends(cfg, handler, only="stage2")
            self.assertEqual(
                list(load_rows(annotation_path(shard))),
                ["0.opus", "1.opus", "2.opus"],
            )

    def test_rewrite_processes_multiple_tars_concurrently_across_replicas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_audio_tar(root / "raw" / "a.tar", ("a.opus",))
            make_audio_tar(root / "raw" / "b.tar", ("b.opus",))
            cfg = pipeline_config(root)
            cfg["stage_workers"] = 2
            barrier = Barrier(2, timeout=5)
            started: list[tuple[str, Config]] = []

            def handler(name: str, request: httpx.Request) -> httpx.Response:
                barrier.wait()
                audio_id = request.url.params["audio_id"]
                return httpx.Response(200, content=tar_body([(audio_id, request.content)]))

            with patch("engine.run.launch", fake_launch(handler, started, replicas=2)):
                run_pipeline(cfg, "stage1", 0, False)
            self.assertTrue((root / "stage1" / "a.tar").exists())
            self.assertTrue((root / "stage1" / "b.tar").exists())

    def test_asr_only_processes_tars_published_in_stage1(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_audio_tar(root / "raw" / "en_000.tar", ("a.opus",))
            make_audio_tar(root / "stage1" / "en_001.tar", ("b.opus",))
            events: list[str] = []
            self.run_with_backends(pipeline_config(root), echo(events), only="stage2")
            self.assertFalse((root / "raw" / "en_000.jsonl").exists())
            self.assertFalse((root / "stage1" / "en_000.jsonl").exists())
            self.assertEqual(
                set(load_rows(root / "stage1" / "en_001.jsonl")), {"b.opus"}
            )

    def test_asr_progress_is_streamed_to_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_audio_tar(root / "stage1" / "en_000.tar", ("a.opus", "b.opus"))
            cfg = pipeline_config(root)
            output = root / "stage1" / "en_000.jsonl"
            transcribed: list[str] = []

            def paused(name: str, request: httpx.Request) -> httpx.Response:
                transcribed.append(name)
                if len(transcribed) > 1:
                    return httpx.Response(400, text="paused")
                return httpx.Response(200, json={"text": "hello"})

            with self.assertRaises(httpx.HTTPStatusError):
                self.run_with_backends(cfg, paused, only="stage2")
            lines = output.read_text(encoding="utf-8").splitlines()
            self.assertEqual([json.loads(line)["name"] for line in lines], ["a.opus"])

            events: list[str] = []
            self.run_with_backends(cfg, echo(events), only="stage2")
            self.assertEqual(len(load_rows(output)), 2)
            self.assertEqual(events, ["omni:asr"])

    def test_status_reports_completed_stages_and_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_audio_tar(root / "raw" / "pending.tar", ("p.opus",))
            make_audio_tar(root / "stage1" / "en.tar", ("a.opus",))
            with annotation_path(root / "stage1" / "en.tar").open(
                "a", encoding="utf-8"
            ) as handle:
                append_record(handle, {"name": "a.opus", "stage2": {"text": "hi"}})
            with self.assertLogs("engine.run", level="INFO") as logs:
                show_status(pipeline_config(root))
            self.assertTrue(
                any(
                    "Stage stage1 done: 1 tars (pending in raw: 1)" in line
                    for line in logs.output
                )
            )
            self.assertTrue(any("Annotations: 1" in line for line in logs.output))
            self.assertTrue(any("('en.tar', 'a.opus')" in line for line in logs.output))

    def test_status_leaves_in_flight_append_intact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            make_audio_tar(root / "stage1" / "en.tar", ("a.opus",))
            output = annotation_path(root / "stage1" / "en.tar")
            content = '{"name": "a.opus", "stage2": {"text": "hi"}}\n{"name": "b.op'
            output.write_text(content, encoding="utf-8")
            with self.assertLogs("engine.run", level="INFO") as logs:
                show_status(pipeline_config(root))
            self.assertTrue(any("Annotations: 1" in line for line in logs.output))
            self.assertEqual(output.read_text(encoding="utf-8"), content)

    def test_hard_kill_leftover_is_removed_on_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stale = root / "stage1" / ".en_000.tar.rewrite"
            stale.parent.mkdir(parents=True, exist_ok=True)
            stale.write_bytes(b"partial tar bytes")
            self.run_with_backends(pipeline_config(root), echo([]), only="stage1")
            self.assertFalse(stale.exists())

    def test_second_pipeline_instance_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with pipeline_lock(root), self.assertRaises(RuntimeError):
                run_pipeline(pipeline_config(root), "stage1", 0, False)

    def test_catalog_covers_chainable_operators(self) -> None:
        self.assertEqual(
            set(OPERATORS),
            {"demucs", "mdx_net", "rms_vad", "silero_vad", "ten_vad", "fish_atd"},
        )

    def test_max_audio_s_validates_and_skips_oversized_members(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = pipeline_config(root)
            cast(list[Config], cfg["stages"])[1]["max_audio_s"] = 0
            cfg_path = root / "run.yaml"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(cfg_path)

            cast(list[Config], cfg["stages"])[1]["max_audio_s"] = 2.0
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            load_config(cfg_path)

            tar_path = root / "stage1" / "en_000.tar"
            tar_path.parent.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar_path, "w") as tar:
                for name, seconds in (("short.opus", 1.0), ("long.opus", 3.0)):
                    buf = io.BytesIO()
                    sf.write(
                        buf,
                        np.zeros(int(seconds * 16000), dtype=np.float32),
                        16000,
                        format="WAV",
                        subtype="PCM_16",
                    )
                    payload = buf.getvalue()
                    info = tarfile.TarInfo(name)
                    info.size = len(payload)
                    tar.addfile(info, io.BytesIO(payload))

            events: list[str] = []
            with self.assertLogs("engine.run", level="WARNING"):
                self.run_with_backends(cfg, echo(events), only="stage2")
            self.assertEqual(events, ["omni:asr"])
            rows = load_rows(root / "stage1" / "en_000.jsonl")
            self.assertEqual(
                rows["short.opus"]["stage2"],
                {"text": " hello ", "model": "Qwen/Qwen3-ASR-1.7B"},
            )
            self.assertIsNone(rows["long.opus"]["stage2"])

            # Resume skips both annotated and previously skipped members without launching.
            events.clear()
            self.assertEqual(
                self.run_with_backends(cfg, echo(events), only="stage2"), []
            )
            self.assertEqual(events, [])
