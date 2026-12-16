"""Config-driven serial pipeline; each stage launches its backend and sends requests."""

import argparse
import logging
import os
import re
import sys
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from pathlib import Path
from typing import TextIO, cast

import yaml

from data_process.asr.phoneme import build_phonemizer, parse_phoneme_config
from data_process.codec import audio_duration_ms
from data_process.data_reader import (
    Operator,
    iter_audio,
    iter_tars,
    transform_tar,
)
from data_process.dispatch import (
    ALIGN_ENDPOINT,
    ASR_ENDPOINT,
    RICH_ASR_ENDPOINT,
    annotator,
    endpoint_of,
    preprocess_command,
    preprocess_operator,
)
from data_process.state import (
    annotation_path,
    append_record,
    iter_records,
    load_rows,
    pipeline_lock,
    truncate_torn_tail,
)
from engine.backends import (
    Config,
    Service,
    gpu_groups,
    has_port_flag,
    launch,
    parse_gpus,
)

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "run.yaml"
DEFAULT_STAGE_WORKERS = 4
MAX_REWRITE_TARS = 4
RAW_DIR_NAME = "raw"
LOG_DIR_NAME = "logs"
ENV_PATTERN = re.compile(r"\$\{([A-Z_][A-Z0-9_]*)(?::-([^}]*))?\}")
REQUIRED_KEYS = (
    "data_root",
    "audio_extensions",
    "services",
    "models",
    "stages",
)


def expand_env(value: object) -> object:
    if isinstance(value, str):
        return ENV_PATTERN.sub(lambda m: os.environ.get(m[1], m[2] or ""), value)
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    return value


def is_rewrite(model: Config) -> bool:
    """A rewrite model runs an operator chain; an annotate model names a served model.

    The two shapes are exclusive, so the presence of `operators` fully decides the kind.
    """
    has_operators = "operators" in model
    has_model = "model" in model
    if has_operators == has_model:
        raise ValueError(f"Model must have exactly one of operators/model: {model}")
    return has_operators


def stage_dirs(cfg: Config) -> dict[str, tuple[Path, Path]]:
    """Map each stage name to its `(input_dir, output_dir)` under `data_root`."""
    root = Path(cast(str, cfg["data_root"]))
    models = cast(dict[str, Config], cfg["models"])
    current = root / RAW_DIR_NAME
    dirs: dict[str, tuple[Path, Path]] = {}
    for stage in cast(list[Config], cfg["stages"]):
        name = cast(str, stage["name"])
        if is_rewrite(models[cast(str, stage["model"])]):
            output = root / name
            dirs[name] = (current, output)
            current = output
        else:
            dirs[name] = (current, current)
    return dirs


def load_config(path: Path) -> Config:
    with path.open(encoding="utf-8") as handle:
        cfg = cast(Config, expand_env(yaml.safe_load(handle)))
    for key in REQUIRED_KEYS:
        if key not in cfg:
            raise ValueError(f"Missing config key: {key}")
    models = cast(dict[str, Config], cfg["models"])
    services = cast(dict[str, Config], cfg["services"])
    if "gpus" in cfg and cfg["gpus"] is not None and not isinstance(
        cfg["gpus"], (str, list)
    ):
        raise ValueError(f"Invalid gpus config: {cfg['gpus']!r}")
    for model in models.values():
        is_rewrite(model)  # Validate every model is well-formed.
        if (
            "gpus_per_replica" in model
            and int(cast(str | int, model["gpus_per_replica"])) < 1
        ):
            raise ValueError(
                f"gpus_per_replica must be >= 1: {model['gpus_per_replica']!r}"
            )
    earlier: list[str] = []
    for stage in cast(list[Config], cfg["stages"]):
        if stage["model"] not in models:
            raise ValueError(
                f"Stage {stage['name']} uses unknown model {stage['model']}"
            )
        if stage["service"] not in services:
            raise ValueError(f"Unknown service: {stage['service']}")
        if (
            "gpus_per_replica" in stage
            and int(cast(str | int, stage["gpus_per_replica"])) < 1
        ):
            raise ValueError(f"Stage {stage['name']}: gpus_per_replica must be >= 1")
        if (
            "max_audio_s" in stage
            and stage["max_audio_s"] is not None
            and float(cast(str | float | int, stage["max_audio_s"])) <= 0
        ):
            raise ValueError(f"Stage {stage['name']}: max_audio_s must be > 0")
        model = models[cast(str, stage["model"])]
        if is_rewrite(model) and stage["name"] == RAW_DIR_NAME:
            raise ValueError(f"Rewrite stage cannot be named {RAW_DIR_NAME!r}")
        endpoint = route(model)
        if endpoint == ALIGN_ENDPOINT and "input" not in stage:
            raise ValueError(f"Stage {stage['name']}: align requires an input stage")
        if "input" in stage and endpoint not in (ALIGN_ENDPOINT, RICH_ASR_ENDPOINT):
            raise ValueError(
                f"Stage {stage['name']}: {endpoint} does not take an input"
            )
        if "input" in stage and stage["input"] not in earlier:
            raise ValueError(
                f"Stage {stage['name']}: input {stage['input']} is not an earlier stage"
            )
        if "phoneme" in stage:
            if endpoint != ASR_ENDPOINT:
                raise ValueError(
                    f"Stage {stage['name']}: phoneme is only supported on ASR stages"
                )
            parse_phoneme_config(stage["phoneme"])
        earlier.append(cast(str, stage["name"]))
    return cfg


def show_status(cfg: Config) -> None:
    dirs = stage_dirs(cfg)
    for name, (src_dir, dst_dir) in dirs.items():
        if src_dir != dst_dir:
            done = len(iter_tars(dst_dir))
            pending = len(iter_tars(src_dir))
            logger.info(
                "Stage %s done: %d tars (pending in %s: %d)",
                name,
                done,
                src_dir.name,
                pending,
            )
    final_dir = (
        list(dirs.values())[-1][1]
        if dirs
        else Path(cast(str, cfg["data_root"])) / RAW_DIR_NAME
    )
    annotated_tars = 0
    annotations = 0
    last: tuple[str, str] | None = None
    for tar_path in iter_tars(final_dir):
        names = 0
        for record in iter_records(annotation_path(tar_path)):
            last = (tar_path.name, cast(str, record["name"]))
            annotations += 1
            names += 1
        if names:
            annotated_tars += 1
    logger.info("Annotated tars: %d", annotated_tars)
    logger.info("Last annotation: %s", last)
    logger.info("Annotations: %d", annotations)


def runtime_command(command: list[str]) -> list[str]:
    """Bind Python and console scripts to the interpreter running the pipeline."""
    executable = Path(sys.executable)
    if command[0] == "python":
        command[0] = str(executable)
    elif "/" not in command[0]:
        sibling = executable.with_name(command[0])
        if sibling.is_file():
            command[0] = str(sibling)
    return command


def service_config(
    service: Config,
    model: Config,
    cfg: Config | None = None,
    stage: Config | None = None,
) -> Config:
    """Service settings with the backend command and GPU policy for the selected model."""
    config = dict(service)
    if is_rewrite(model):
        config["command"] = preprocess_command(model, cast(str, config["base_url"]))
    elif "command" in model:
        config["command"] = runtime_command(list(cast(list[str], model["command"])))
    for key in ("gpus", "gpus_per_replica"):
        for source in (stage, model, service, cfg):
            if source is not None and key in source and source[key] is not None:
                config[key] = source[key]
                break
    return config


def route(model: Config) -> str:
    """Models interchange within a route: `rewrite`, or the annotate endpoint served."""
    return "rewrite" if is_rewrite(model) else endpoint_of(model)


def append_result(
    handle: TextIO,
    stage: str,
    job: tuple[str, Future[object]],
    model_id: str | None = None,
) -> None:
    audio_id, result = job
    value = result.result()
    if model_id is not None and isinstance(value, dict) and "model" not in value:
        value = {**value, "model": model_id}
    append_record(handle, {"name": audio_id, stage: value})


def run_pipeline(
    cfg: Config,
    only: str | None,
    limit: int,
    dry_run: bool,
    overrides: list[str] | None = None,
) -> None:
    """Run stages in order; `overrides` swaps models into stages on the same route."""
    root = Path(cast(str, cfg["data_root"]))
    extensions = set(cast(list[str], cfg["audio_extensions"]))
    services = cast(dict[str, Config], cfg["services"])
    models = cast(dict[str, Config], cfg["models"])
    workers = int(cast(str | int, cfg.get("stage_workers", DEFAULT_STAGE_WORKERS)))
    if workers < 1:
        raise ValueError(f"stage_workers must be >= 1, got {workers}")
    dirs = stage_dirs(cfg)
    stages = [
        dict(stage)
        for stage in cast(list[Config], cfg["stages"])
        if not only or stage["name"] == only
    ]

    for override in overrides or []:
        if override not in models:
            raise ValueError(
                f"Unknown model: {override}; available: {', '.join(sorted(models))}"
            )
        wanted = route(models[override])
        matched = [
            stage
            for stage in stages
            if route(models[cast(str, stage["model"])]) == wanted
        ]
        if not matched:
            raise ValueError(f"No selected {wanted} stage for model {override}")
        for stage in matched:
            stage["model"] = override

    if dry_run:
        gpus = parse_gpus(cfg.get("gpus"))
        for stage in stages:
            src_dir, dst_dir = dirs[cast(str, stage["name"])]
            model = models[cast(str, stage["model"])]
            svc_cfg = service_config(
                services[cast(str, stage["service"])], model, cfg=cfg, stage=stage
            )
            stage_gpus = parse_gpus(svc_cfg.get("gpus"))
            per_replica = int(cast(str | int, svc_cfg.get("gpus_per_replica", 1)))
            replicas = (
                max(1, len(gpu_groups(stage_gpus, per_replica)))
                if "command" in svc_cfg
                and has_port_flag(cast(list[str], svc_cfg["command"]))
                else 1
            )
            logger.info(
                "Stage %s service=%s model=%s replicas=%d (%s -> %s, %d tars)",
                stage["name"],
                stage["service"],
                stage["model"],
                replicas,
                src_dir,
                dst_dir,
                len(iter_tars(src_dir)),
            )
        for wanted in sorted({route(entry) for entry in models.values()}):
            keys = sorted(
                key for key, entry in models.items() if route(entry) == wanted
            )
            logger.info("Models for %s: %s", wanted, ", ".join(keys))
        logger.info(
            "Dry run: %d workers/replica, gpus=%s",
            workers,
            ",".join(gpus) if gpus else "cpu",
        )
        return

    with pipeline_lock(root):
        # Record the resolved config (including --model overrides) for debugging.
        overridden = {cast(str, stage["name"]): stage["model"] for stage in stages}
        effective_cfg = {
            **cfg,
            "stages": [
                {
                    **stage,
                    "model": overridden.get(cast(str, stage["name"]), stage["model"]),
                }
                for stage in cast(list[Config], cfg["stages"])
            ],
        }
        snapshot_path = root / LOG_DIR_NAME / "run.yaml"
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_path.write_text(
            yaml.safe_dump(effective_cfg, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        # A hard kill can leave a transient tar target behind; no staging data is kept.
        for stale in root.rglob(".*.rewrite"):
            stale.unlink(missing_ok=True)
        for stage in stages:
            annotated = 0
            name = cast(str, stage["name"])
            model = models[cast(str, stage["model"])]
            config = service_config(
                services[cast(str, stage["service"])], model, cfg=cfg, stage=stage
            )
            log_path = root / LOG_DIR_NAME / f"{name}.log"
            src_dir, dst_dir = dirs[name]
            tars = iter_tars(src_dir)
            logger.info("Stage %s processing %d tars in %s", name, len(tars), src_dir)
            # The backend starts on first pending work and stops when the stage ends.
            with ExitStack() as stack:
                service: Service | None = None

                if is_rewrite(model):
                    pending_tars: list[tuple[Path, Path]] = []
                    for src_tar in tars:
                        dst_tar = dst_dir / src_tar.relative_to(src_dir)
                        if dst_tar.exists():
                            src_tar.unlink()
                            logger.info(
                                "Stage %s already done for %s; removed %s",
                                name,
                                dst_tar.name,
                                src_tar,
                            )
                            continue
                        pending_tars.append((src_tar, dst_tar))
                    if not pending_tars:
                        continue
                    service = stack.enter_context(
                        launch(cast(str, stage["service"]), config, log_path)
                    )
                    stage_workers = workers * service.replicas
                    operator = preprocess_operator(
                        service.client, service.base_url, service.retry
                    )
                    tar_concurrency = min(
                        len(pending_tars), service.replicas, MAX_REWRITE_TARS
                    )
                    per_tar_workers = max(
                        1, (stage_workers + tar_concurrency - 1) // tar_concurrency
                    )

                    def rewrite_one(
                        pair: tuple[Path, Path],
                        op: Operator = operator,
                        tar_workers: int = per_tar_workers,
                        stage_name: str = name,
                    ) -> None:
                        src_tar, dst_tar = pair
                        members = transform_tar(
                            src_tar, dst_tar, op, extensions, workers=tar_workers
                        )
                        logger.info(
                            "Stage %s wrote %s with %d audio members",
                            stage_name,
                            dst_tar.name,
                            members,
                        )

                    if tar_concurrency == 1:
                        for pair in pending_tars:
                            rewrite_one(pair)
                    else:
                        with ThreadPoolExecutor(max_workers=tar_concurrency) as pool:
                            for future in [
                                pool.submit(rewrite_one, pair) for pair in pending_tars
                            ]:
                                future.result()
                    continue

                endpoint = endpoint_of(model)
                model_id = cast(str, model["model"])
                raw_max_audio_s = stage.get("max_audio_s")
                max_audio_ms = (
                    round(float(cast(str | float | int, raw_max_audio_s)) * 1000)
                    if raw_max_audio_s is not None
                    else None
                )
                raw_params = model.get("params")
                model_language = (
                    cast(str | None, raw_params.get("language"))
                    if isinstance(raw_params, dict)
                    else None
                )
                pool: ThreadPoolExecutor | None = None
                max_in_flight = workers
                for tar_path in tars:
                    if limit and annotated >= limit:
                        break
                    # Each tar's annotations live in a sibling jsonl of the same stem;
                    # every annotate stage writes its response under its own name.
                    jsonl = annotation_path(tar_path)
                    truncate_torn_tail(jsonl)
                    rows = load_rows(jsonl)
                    input_stage = cast(str | None, stage.get("input"))
                    waiting = 0
                    jobs: deque[tuple[str, Future[object]]] = deque()
                    running: set[Future[object]] = set()
                    with jsonl.open("a", encoding="utf-8") as handle:
                        for record in iter_audio(tar_path, extensions):
                            row = rows.setdefault(record.audio_id, {})
                            if name in row:
                                continue
                            if (
                                input_stage
                                and input_stage not in row
                                and endpoint == ALIGN_ENDPOINT
                            ):
                                waiting += 1
                                continue
                            if limit and annotated >= limit:
                                break
                            if max_audio_ms is not None:
                                duration_ms = audio_duration_ms(record)
                                if duration_ms > max_audio_ms:
                                    logger.warning(
                                        "Stage %s: skipping %s in %s (%.1fs > %.1fs)",
                                        name,
                                        record.audio_id,
                                        tar_path.name,
                                        duration_ms / 1000.0,
                                        max_audio_ms / 1000.0,
                                    )
                                    append_record(
                                        handle, {"name": record.audio_id, name: None}
                                    )
                                    row[name] = None
                                    continue
                            if service is None:
                                stage_phonemizer = (
                                    build_phonemizer(
                                        stage.get("phoneme"),
                                        model_language=model_language,
                                    )
                                    if endpoint == ASR_ENDPOINT
                                    else None
                                )
                                service = stack.enter_context(
                                    launch(
                                        cast(str, stage["service"]), config, log_path
                                    )
                                )
                                max_in_flight = workers * service.replicas
                                pool = stack.enter_context(
                                    ThreadPoolExecutor(max_in_flight)
                                )
                                annotate = annotator(
                                    service.client,
                                    service.base_url,
                                    model,
                                    service.retry,
                                    phoneme=stage_phonemizer,
                                )
                            assert pool is not None
                            upstream = row.get(input_stage) if input_stage else None
                            future = pool.submit(annotate, record, upstream)
                            jobs.append((record.audio_id, future))
                            running.add(future)
                            # Reserve the member while its request is in flight.
                            row[name] = None
                            annotated += 1
                            while len(running) >= max_in_flight:
                                done, _ = wait(running, return_when=FIRST_COMPLETED)
                                running.difference_update(done)
                                while jobs and jobs[0][1].done():
                                    append_result(handle, name, jobs.popleft(), model_id)
                        while jobs:
                            append_result(handle, name, jobs.popleft(), model_id)
                    if waiting:
                        logger.warning(
                            "Stage %s: %d members of %s have no %s result yet",
                            name,
                            waiting,
                            tar_path.name,
                            input_stage,
                        )
                    logger.info("Stage %s annotated %s", name, tar_path.name)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the serial tar-based annotation pipeline."
    )
    parser.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", help="Run a single stage by name")
    parser.add_argument(
        "--model",
        action="append",
        help="Use this models key for the stage of its task; repeatable",
    )
    parser.add_argument(
        "--gpus",
        help="Comma-separated GPU ids for multi-replica stages (e.g. 0,1,2,3)",
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="Max annotations, 0 means all"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true", help="Show progress and exit")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    # httpx logs every request at INFO, which floods per-member stage logs.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    cfg = load_config(args.config)
    if args.gpus is not None:
        cfg["gpus"] = args.gpus
    if args.status:
        show_status(cfg)
        return
    run_pipeline(cfg, args.stage, args.limit, args.dry_run, args.model)


if __name__ == "__main__":
    main()
