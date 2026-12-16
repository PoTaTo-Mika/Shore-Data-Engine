"""Stage backend process lifecycle."""

import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

Config = dict[str, object]

HEALTH_TIMEOUT_S = 5.0
STOP_TIMEOUT_S = 30.0
GPU_DETECT_TIMEOUT_S = 10.0


def detect_gpus() -> list[str]:
    """Query local NVIDIA GPU indices via nvidia-smi; empty when unavailable."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=GPU_DETECT_TIMEOUT_S,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def parse_gpu_tokens(raw: str) -> list[str]:
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    if not tokens or tokens == ["-1"] or raw.strip().lower() in ("none", "nodevfiles"):
        return []
    return tokens


def parse_gpus(spec: object) -> list[str]:
    """Resolve GPU ids from config spec, CUDA_VISIBLE_DEVICES, or local hardware."""
    if spec is None or (
        isinstance(spec, str) and spec.strip().lower() in ("", "auto", "all")
    ):
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None:
            return parse_gpu_tokens(visible)
        return detect_gpus()
    if isinstance(spec, str):
        return parse_gpu_tokens(spec)
    if isinstance(spec, list):
        return [str(item).strip() for item in spec if str(item).strip()]
    raise ValueError(f"Invalid gpus specification: {spec!r}")


def gpu_groups(gpus: list[str], gpus_per_replica: int) -> list[list[str]]:
    """Partition GPU ids into fixed-size replica groups."""
    if gpus_per_replica < 1:
        raise ValueError(f"gpus_per_replica must be >= 1, got {gpus_per_replica}")
    if not gpus:
        return []
    if len(gpus) < gpus_per_replica:
        raise ValueError(
            f"Need at least {gpus_per_replica} GPUs per replica, got {len(gpus)}"
        )
    usable = len(gpus) - len(gpus) % gpus_per_replica
    if usable < len(gpus):
        logger.warning(
            "Ignoring %d trailing GPU(s) not divisible by gpus_per_replica=%d",
            len(gpus) - usable,
            gpus_per_replica,
        )
    return [gpus[i : i + gpus_per_replica] for i in range(0, usable, gpus_per_replica)]


def has_port_flag(command: list[str]) -> bool:
    for i, arg in enumerate(command):
        if arg == "--port" and i + 1 < len(command):
            return True
        if arg.startswith("--port="):
            return True
    return False


def replace_port(command: list[str], port: int) -> list[str]:
    """Return a copy of `command` with its `--port` value set to `port`."""
    updated = list(command)
    for i, arg in enumerate(updated):
        if arg == "--port" and i + 1 < len(updated):
            updated[i + 1] = str(port)
            return updated
        if arg.startswith("--port="):
            updated[i] = f"--port={port}"
            return updated
    raise ValueError(f"Command has no --port flag: {command}")


def reserve_ports(host: str, start_port: int, count: int) -> list[int]:
    """Find `count` distinct free TCP ports starting near `start_port`."""
    bind_host = "0.0.0.0" if host in ("127.0.0.1", "localhost", "0.0.0.0") else host
    sockets: list[socket.socket] = []
    ports: list[int] = []
    candidate = start_port
    try:
        while len(ports) < count and candidate <= 65535:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                sock.bind((bind_host, candidate))
            except OSError:
                sock.close()
            else:
                sockets.append(sock)
                ports.append(candidate)
            candidate += 1
        while len(ports) < count:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind((bind_host, 0))
            sockets.append(sock)
            ports.append(cast(int, sock.getsockname()[1]))
    finally:
        for sock in sockets:
            sock.close()
    return ports


def backend_env(
    gpu_group: list[str] | None = None, replicas: int = 1
) -> dict[str, str]:
    """Expose the pipeline interpreter's console scripts and GPU pinning to backend children."""
    env = dict(os.environ)
    runtime_bin = str(Path(sys.executable).parent)
    env["PATH"] = runtime_bin + os.pathsep + env.get("PATH", "")
    if gpu_group:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_group)
    if replicas > 1:
        threads = str(min(4, max(1, (os.cpu_count() or 1) // replicas)))
        env.setdefault("OMP_NUM_THREADS", threads)
        env.setdefault("MKL_NUM_THREADS", threads)
        env.setdefault("OPENBLAS_NUM_THREADS", threads)
        env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", threads)
    return env


class TrackingStream(httpx.SyncByteStream):
    """Release a replica slot once the response body stream finishes or closes."""

    def __init__(
        self, stream: httpx.SyncByteStream, release: Callable[[], None]
    ) -> None:
        self.stream = stream
        self.release = release
        self.released = False

    def __iter__(self) -> Iterator[bytes]:
        yield from self.stream

    def close(self) -> None:
        try:
            self.stream.close()
        finally:
            if not self.released:
                self.released = True
                self.release()


class ReplicaTransport(httpx.BaseTransport):
    """Route each request to the replica with the fewest in-flight requests."""

    def __init__(self, base_urls: list[str]) -> None:
        assert base_urls, "ReplicaTransport requires at least one base_url"
        self.targets = [httpx.URL(url) for url in base_urls]
        self.transports = [httpx.HTTPTransport() for _ in base_urls]
        self.in_flight = [0] * len(base_urls)
        self.cursor = 0
        self.lock = threading.Lock()

    def pick(self) -> int:
        with self.lock:
            count = len(self.targets)
            offset = min(
                range(count),
                key=lambda i: self.in_flight[(self.cursor + i) % count],
            )
            index = (self.cursor + offset) % count
            self.in_flight[index] += 1
            self.cursor = (index + 1) % count
            return index

    def release(self, index: int) -> None:
        with self.lock:
            self.in_flight[index] -= 1

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        index = self.pick()
        target = self.targets[index]
        routed_url = request.url.copy_with(
            scheme=target.scheme,
            host=target.host,
            port=target.port,
        )
        headers = request.headers.copy()
        if "host" in headers:
            headers["host"] = routed_url.netloc.decode("ascii")
        routed = httpx.Request(
            method=request.method,
            url=routed_url,
            headers=headers,
            stream=request.stream,
            extensions=request.extensions,
        )
        try:
            response = self.transports[index].handle_request(routed)
        except BaseException:
            self.release(index)
            raise
        assert isinstance(response.stream, httpx.SyncByteStream)
        response.stream = TrackingStream(response.stream, lambda: self.release(index))
        return response

    def close(self) -> None:
        for transport in self.transports:
            transport.close()


def stop_processes(name: str, processes: list[subprocess.Popen[bytes]]) -> None:
    """Terminate all replica process groups in parallel, then SIGKILL survivors."""
    if not processes:
        return
    for process in processes:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
    deadline = time.monotonic() + STOP_TIMEOUT_S
    for process in processes:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            logger.warning("Service %s ignored SIGTERM; killing it", name)
            break
    # Sweep every process group so backend workers never outlive the stage.
    for process in processes:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    logger.info("Stopped service %s (%d replica(s))", name, len(processes))


@dataclass(frozen=True, kw_only=True)
class Service:
    name: str
    base_url: str
    client: httpx.Client
    retry: Config
    replicas: int = 1


@contextmanager
def launch(name: str, config: Config, log_path: Path) -> Iterator[Service]:
    """Start one backend replica per GPU group, wait until all are healthy, and stop on exit.

    Each replica runs in its own process group with `CUDA_VISIBLE_DEVICES` isolation.
    """
    base_url = cast(str, config["base_url"]).rstrip("/")
    command = cast(list[str] | None, config.get("command"))
    gpus_per_replica = int(cast(str | int, config.get("gpus_per_replica", 1)))

    # Each spec holds (replica_url, replica_command, gpu_group, replica_log_path).
    specs: list[tuple[str, list[str] | None, list[str] | None, Path]]
    if command is None:
        specs = [(base_url, None, None, log_path)]
    else:
        groups = gpu_groups(parse_gpus(config.get("gpus")), gpus_per_replica)
        if len(groups) > 1 and has_port_flag(command):
            parsed = urlsplit(base_url)
            assert parsed.hostname and parsed.port, (
                f"base_url needs host and port: {base_url}"
            )
            ports = reserve_ports(parsed.hostname, parsed.port, len(groups))
            specs = [
                (
                    str(httpx.URL(base_url).copy_with(port=port)).rstrip("/"),
                    replace_port(command, port),
                    group,
                    log_path.with_name(
                        f"{log_path.stem}.gpu{'-'.join(group)}{log_path.suffix}"
                    ),
                )
                for port, group in zip(ports, groups)
            ]
        else:
            if len(groups) > 1:
                logger.warning(
                    "Service %s command has no --port flag; launching 1 replica on GPU %s",
                    name,
                    ",".join(groups[0]),
                )
            specs = [(base_url, command, groups[0] if groups else None, log_path)]

    processes: list[subprocess.Popen[bytes]] = []
    replicas: list[tuple[str, subprocess.Popen[bytes] | None, Path]] = []
    key_env = cast(str, config.get("api_key_env", ""))
    api_key = os.environ.get(key_env) if key_env else None
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    health_path = cast(str, config["health_path"])
    try:
        for replica_url, replica_cmd, group, replica_log in specs:
            process: subprocess.Popen[bytes] | None = None
            if replica_cmd is not None:
                gpu_label = f" (GPU {','.join(group)})" if group else ""
                logger.info(
                    "Starting service %s%s: %s",
                    name,
                    gpu_label,
                    " ".join(replica_cmd),
                )
                replica_log.parent.mkdir(parents=True, exist_ok=True)
                with replica_log.open("ab") as log:
                    process = subprocess.Popen(
                        replica_cmd,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        env=backend_env(group, replicas=len(specs)),
                    )
                processes.append(process)
            replicas.append((replica_url, process, replica_log))

        with httpx.Client(timeout=HEALTH_TIMEOUT_S, headers=headers) as probe:
            pending = list(replicas)
            deadline = time.monotonic() + cast(float, config["startup_timeout_s"])
            while pending:
                remaining: list[tuple[str, subprocess.Popen[bytes] | None, Path]] = []
                for replica_url, process, replica_log in pending:
                    health_url = replica_url + health_path
                    try:
                        response = probe.get(health_url)
                        if response.status_code == 200:
                            continue
                    except httpx.TransportError:
                        pass  # Server is still booting; keep polling until the deadline.
                    if process is not None and process.poll() is not None:
                        raise RuntimeError(
                            f"Service {name} exited with code {process.returncode}; "
                            f"see {replica_log}"
                        )
                    remaining.append((replica_url, process, replica_log))
                if not remaining:
                    break
                if time.monotonic() >= deadline:
                    health_url = remaining[0][0] + health_path
                    raise RuntimeError(f"Service {name} not healthy at {health_url}")
                pending = remaining
                time.sleep(1)

        replica_urls = [url for url, _, _ in replicas]
        transport = ReplicaTransport(replica_urls) if len(replica_urls) > 1 else None
        with httpx.Client(
            timeout=cast(float, config["timeout_s"]),
            headers=headers,
            transport=transport,
        ) as client:
            logger.info("Service %s is ready (%d replica(s))", name, len(replica_urls))
            yield Service(
                name=name,
                base_url=replica_urls[0],
                client=client,
                retry=cast(Config, config["retry"]),
                replicas=len(replica_urls),
            )
    finally:
        stop_processes(name, processes)
