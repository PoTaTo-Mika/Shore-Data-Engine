"""Export runtime tar + append-only jsonl shards into canonical v1.0 utterance jsonl."""

import argparse
import json
import logging
import os
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import yaml

from data_process.codec import audio_duration_ms
from data_process.data_reader import AudioRecord, iter_audio, iter_tars
from data_process.dispatch import (
    ALIGN_ENDPOINT,
    ASR_ENDPOINT,
    RICH_ASR_ENDPOINT,
    endpoint_of,
)
from data_process.rich_asr.utils.insert import TAG
from data_process.state import annotation_path, load_rows
from engine.backends import Config
from engine.run import DEFAULT_CONFIG, RAW_DIR_NAME, is_rewrite, load_config, stage_dirs

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0"
LANGUAGE_TAGS: dict[str, str] = {
    "chinese": "zh",
    "mandarin": "zh",
    "cantonese": "zh:yue",
    "tianjinese": "zh:tianjin",
    "sichuanese": "zh:sichuan",
    "english": "en",
    "german": "de",
    "spanish": "es",
    "french": "fr",
    "italian": "it",
    "portuguese": "pt",
    "russian": "ru",
    "korean": "ko",
    "japanese": "ja",
    "arabic": "ar",
    "bulgarian": "bg",
    "czech": "cs",
    "indonesian": "id",
    "malay": "ms",
    "polish": "pl",
    "tagalog": "tl",
    "thai": "th",
    "turkish": "tr",
    "vietnamese": "vi",
}


@dataclass(kw_only=True)
class ExportStats:
    shards: int = 0
    exported: int = 0
    skipped_missing_asr: int = 0
    skipped_empty_text: int = 0
    skipped_invalid: int = 0


def normalize_language(raw: str | None) -> str | None:
    """Map aligner/ASR language names to canonical short tags (e.g. 'Chinese' -> 'zh')."""
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    return LANGUAGE_TAGS.get(cleaned.lower(), cleaned.lower())


def parse_words(
    raw_words: list[dict[str, object]], duration_ms: int
) -> list[dict[str, object]]:
    """Convert raw aligner word dicts into clamped, monotonic integer-ms word dicts."""
    words: list[dict[str, object]] = []
    prev_start = 0
    for item in raw_words:
        word_text = str(item["text"]).strip()
        if not word_text:
            continue
        start_ms = (
            int(cast(int, item["start_ms"]))
            if "start_ms" in item
            else round(float(cast(float, item["start"])) * 1000)
        )
        end_ms = (
            int(cast(int, item["end_ms"]))
            if "end_ms" in item
            else round(float(cast(float, item["end"])) * 1000)
        )
        start_ms = max(prev_start, min(start_ms, duration_ms))
        end_ms = max(start_ms, min(end_ms, duration_ms))
        prev_start = start_ms
        words.append(
            {
                "text": unicodedata.normalize("NFC", word_text),
                "start_ms": start_ms,
                "end_ms": end_ms,
                "conf": round(float(cast(float, item.get("conf", 1.0))), 6),
            }
        )
    return words


def export_record(
    record: AudioRecord,
    row: dict[str, object],
    *,
    asr_stage: str,
    align_stage: str | None = None,
    rich_asr_stage: str | None = None,
    asr_model: str | None = None,
    align_model: str | None = None,
    rich_asr_model: str | None = None,
    default_language: str | None = None,
    source: str | None = None,
) -> dict[str, object] | None:
    """Build one v1.0 utterance record from a tar audio member and its merged stage row."""
    raw_asr = row.get(asr_stage)
    asr_raw = cast(dict[str, object], raw_asr) if isinstance(raw_asr, dict) else None
    text = (
        unicodedata.normalize("NFC", str(asr_raw.get("text", "")).strip())
        if asr_raw is not None
        else ""
    )
    raw_rich = row.get(rich_asr_stage) if rich_asr_stage else None
    rich = cast(dict[str, object], raw_rich) if isinstance(raw_rich, dict) else None

    fallback_rich_text: str | None = None
    if (
        not text
        and rich is not None
        and rich.get("mode") == "audio_only"
        and rich.get("preserved") is True
        and isinstance(rich.get("rich_text"), str)
    ):
        value = unicodedata.normalize("NFC", rich["rich_text"].strip())
        recovered = TAG.sub("", value).strip()
        if recovered:
            text = recovered
            fallback_rich_text = value

    if not text:
        return None

    duration_ms = audio_duration_ms(record)
    language = normalize_language(
        (cast(str | None, asr_raw.get("language")) if asr_raw is not None else None)
        or default_language
    )
    speaker = cast(
        str | None,
        (asr_raw.get("speaker") if asr_raw is not None else None) or row.get("speaker"),
    )

    words: list[dict[str, object]] | None = None
    align_info: dict[str, object] | None = None
    if align_stage and isinstance(row.get(align_stage), dict):
        align_raw = cast(dict[str, object], row[align_stage])
        raw_words = cast(list[dict[str, object]] | None, align_raw.get("words"))
        if raw_words:
            parsed = parse_words(raw_words, duration_ms)
            if parsed:
                words = parsed
                actual_align_model = (
                    cast(str | None, align_raw.get("model")) or align_model
                )
                align_info = {
                    "model": actual_align_model,
                    "conf_mean": round(float(cast(float, align_raw["conf_mean"])), 6),
                    "conf_min": round(float(cast(float, align_raw["conf_min"])), 6),
                    "repaired": int(cast(int, align_raw.get("repaired", 0))),
                }

    meta: dict[str, object] = {}
    if source:
        meta["source"] = source
    actual_asr_model = (
        (
            cast(str | None, rich.get("model"))
            if fallback_rich_text is not None and rich is not None
            else (
                cast(str | None, asr_raw.get("model")) if asr_raw is not None else None
            )
        )
        or (rich_asr_model if fallback_rich_text is not None else None)
        or asr_model
    )
    if actual_asr_model:
        meta["asr_model"] = actual_asr_model
    for key in ("multi_spk", "sing", "quality", "instruct", "voice_desc", "rich_text"):
        if key in row and row[key] is not None:
            meta[key] = row[key]

    if rich_asr_stage:
        meta.pop("rich_text", None)
        if fallback_rich_text is not None:
            meta["rich_text"] = fallback_rich_text
        elif rich is not None and rich.get("preserved") is True:
            value = rich.get("rich_text")
            if isinstance(value, str):
                value = unicodedata.normalize("NFC", value.strip())
                if TAG.sub("", value) == text:
                    meta["rich_text"] = value
        if "rich_text" in meta and rich is not None:
            actual_rich_model = cast(str | None, rich.get("model")) or rich_asr_model
            if actual_rich_model:
                meta["rich_asr_model"] = actual_rich_model

    exported: dict[str, object] = {
        "version": SCHEMA_VERSION,
        "name": record.audio_id,
        "duration_ms": duration_ms,
        "language": language,
        "text": text,
        "speaker": speaker,
        "words": words,
        "align": align_info,
        "meta": meta,
    }
    phonemes = asr_raw.get("phonemes") if asr_raw is not None else None
    if isinstance(phonemes, str):
        cleaned_phonemes = unicodedata.normalize("NFC", phonemes.strip())
        if cleaned_phonemes:
            exported["phonemes"] = cleaned_phonemes
    return exported


def export_shard(
    tar_path: Path,
    output_jsonl: Path,
    *,
    extensions: set[str],
    asr_stage: str,
    align_stage: str | None = None,
    rich_asr_stage: str | None = None,
    asr_model: str | None = None,
    align_model: str | None = None,
    rich_asr_model: str | None = None,
    default_language: str | None = None,
    source: str | None = None,
    link_tar: bool = True,
    observed_models: dict[str, set[str]] | None = None,
) -> ExportStats:
    """Export one `<shard>.tar` + runtime `<shard>.jsonl` into canonical v1.0 `<shard>.jsonl`."""
    stats = ExportStats()
    runtime_jsonl = annotation_path(tar_path)
    if not runtime_jsonl.exists():
        logger.warning(
            "Skipping %s: no runtime jsonl at %s", tar_path.name, runtime_jsonl
        )
        return stats

    rows = load_rows(runtime_jsonl)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    staged = output_jsonl.with_suffix(".jsonl.tmp")
    try:
        with staged.open("w", encoding="utf-8") as handle:
            for record in iter_audio(tar_path, extensions):
                row = rows.get(record.audio_id)
                has_text_source = row is not None and (
                    asr_stage in row
                    or (rich_asr_stage is not None and rich_asr_stage in row)
                )
                if not has_text_source or row is None:
                    stats.skipped_missing_asr += 1
                    continue
                try:
                    exported = export_record(
                        record,
                        row,
                        asr_stage=asr_stage,
                        align_stage=align_stage,
                        rich_asr_stage=rich_asr_stage,
                        asr_model=asr_model,
                        align_model=align_model,
                        rich_asr_model=rich_asr_model,
                        default_language=default_language,
                        source=source,
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    logger.warning(
                        "Skipping invalid member %s: %s", record.audio_id, exc
                    )
                    stats.skipped_invalid += 1
                    continue
                if exported is None:
                    stats.skipped_empty_text += 1
                    continue
                if observed_models is not None:
                    meta = cast(dict[str, object], exported["meta"])
                    if isinstance(meta.get("asr_model"), str):
                        observed_models.setdefault("asr", set()).add(
                            cast(str, meta["asr_model"])
                        )
                    if isinstance(meta.get("rich_asr_model"), str):
                        observed_models.setdefault("rich_asr", set()).add(
                            cast(str, meta["rich_asr_model"])
                        )
                    align = exported.get("align")
                    if isinstance(align, dict) and isinstance(align.get("model"), str):
                        observed_models.setdefault("align", set()).add(
                            cast(str, align["model"])
                        )
                handle.write(json.dumps(exported, ensure_ascii=False) + "\n")
                stats.exported += 1
        staged.replace(output_jsonl)
    finally:
        staged.unlink(missing_ok=True)

    target_tar = output_jsonl.with_suffix(".tar")
    if link_tar and target_tar.resolve() != tar_path.resolve():
        target_tar.unlink(missing_ok=True)
        target_tar.symlink_to(
            os.path.relpath(tar_path.resolve(), target_tar.parent.resolve())
        )

    stats.shards = 1
    logger.info(
        "Exported %s: %d records (missing_asr=%d, empty=%d, invalid=%d)",
        output_jsonl.name,
        stats.exported,
        stats.skipped_missing_asr,
        stats.skipped_empty_text,
        stats.skipped_invalid,
    )
    return stats


def resolve_stages(
    cfg: Config,
    asr_stage: str | None,
    align_stage: str | None,
    rich_asr_stage: str | None = None,
) -> tuple[str, str | None, str | None, str | None, str | None, str | None, str | None]:
    """Infer stage names, model IDs and default language from the configured routes."""
    models = cast(dict[str, Config], cfg["models"])
    stages = cast(list[Config], cfg["stages"])
    asr_entry: Config | None = None
    align_entry: Config | None = None
    rich_entry: Config | None = None
    for stage in stages:
        model = models[cast(str, stage["model"])]
        if is_rewrite(model):
            continue
        endpoint = endpoint_of(model)
        if endpoint == ALIGN_ENDPOINT and (
            align_stage is None or stage["name"] == align_stage
        ):
            align_entry = stage
        elif endpoint == ASR_ENDPOINT and (
            asr_stage is None or stage["name"] == asr_stage
        ):
            asr_entry = stage
        elif endpoint == RICH_ASR_ENDPOINT and (
            rich_asr_stage is None or stage["name"] == rich_asr_stage
        ):
            rich_entry = stage

    if asr_stage is None:
        if asr_entry is None:
            raise ValueError(
                "No ASR stage found in config; pass --asr-stage explicitly"
            )
        asr_stage = cast(str, asr_entry["name"])
    if align_stage is None and align_entry is not None:
        align_stage = cast(str, align_entry["name"])
    if rich_asr_stage is None and rich_entry is not None:
        rich_asr_stage = cast(str, rich_entry["name"])

    asr_model_cfg = models[cast(str, asr_entry["model"])] if asr_entry else None
    align_model_cfg = models[cast(str, align_entry["model"])] if align_entry else None
    rich_model_cfg = models[cast(str, rich_entry["model"])] if rich_entry else None
    asr_model = cast(str | None, asr_model_cfg["model"]) if asr_model_cfg else None
    align_model = (
        cast(str | None, align_model_cfg["model"]) if align_model_cfg else None
    )
    rich_asr_model = (
        cast(str | None, rich_model_cfg["model"]) if rich_model_cfg else None
    )

    default_language: str | None = None
    for entry in (asr_model_cfg, align_model_cfg):
        if entry and isinstance(entry.get("params"), dict):
            lang = cast(dict[str, object], entry["params"]).get("language")
            if isinstance(lang, str):
                default_language = normalize_language(lang)
                break
    return (
        asr_stage,
        align_stage,
        rich_asr_stage,
        asr_model,
        align_model,
        rich_asr_model,
        default_language,
    )


def export_dataset(
    cfg: Config,
    output_dir: Path,
    *,
    asr_stage: str | None = None,
    align_stage: str | None = None,
    rich_asr_stage: str | None = None,
    language: str | None = None,
    source: str | None = None,
    link_tar: bool = True,
) -> ExportStats:
    """Export every tar shard under the final stage directory into `output_dir`, mirroring paths."""
    dirs = stage_dirs(cfg)
    root = (
        list(dirs.values())[-1][1]
        if dirs
        else Path(cast(str, cfg["data_root"])) / RAW_DIR_NAME
    ).resolve()
    extensions = set(cast(list[str], cfg["audio_extensions"]))
    (
        asr_stage,
        align_stage,
        rich_asr_stage,
        asr_model,
        align_model,
        rich_asr_model,
        inferred_lang,
    ) = resolve_stages(cfg, asr_stage, align_stage, rich_asr_stage)
    default_language = normalize_language(language) or inferred_lang

    total = ExportStats()
    observed_models: dict[str, set[str]] = {}
    for tar_path in iter_tars(root):
        rel = tar_path.resolve().relative_to(root)
        output_jsonl = (output_dir / rel).with_suffix(".jsonl")
        shard_stats = export_shard(
            tar_path,
            output_jsonl,
            extensions=extensions,
            asr_stage=asr_stage,
            align_stage=align_stage,
            rich_asr_stage=rich_asr_stage,
            asr_model=asr_model,
            align_model=align_model,
            rich_asr_model=rich_asr_model,
            default_language=default_language,
            source=source,
            link_tar=link_tar,
            observed_models=observed_models,
        )
        total.shards += shard_stats.shards
        total.exported += shard_stats.exported
        total.skipped_missing_asr += shard_stats.skipped_missing_asr
        total.skipped_empty_text += shard_stats.skipped_empty_text
        total.skipped_invalid += shard_stats.skipped_invalid

    output_dir.mkdir(parents=True, exist_ok=True)
    export_config = {
        "schema_version": SCHEMA_VERSION,
        "stages": {
            "asr": asr_stage,
            "align": align_stage,
            "rich_asr": rich_asr_stage,
        },
        "observed_models": {
            role: sorted(names) for role, names in sorted(observed_models.items())
        },
        "default_language": default_language,
        "source": source,
        "stats": asdict(total),
        "pipeline_config": cfg,
    }
    (output_dir / "config.yaml").write_text(
        yaml.safe_dump(export_config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return total


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Shore runtime annotations to canonical v1.0 utterance jsonl."
    )
    parser.add_argument("-c", "--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--asr-stage", default=None)
    parser.add_argument("--align-stage", default=None)
    parser.add_argument("--rich-asr-stage", default=None)
    parser.add_argument("--language", default=None)
    parser.add_argument("--source", default=None)
    parser.add_argument("--no-link-tar", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    cfg = load_config(args.config)
    stats = export_dataset(
        cfg,
        args.output,
        asr_stage=args.asr_stage,
        align_stage=args.align_stage,
        rich_asr_stage=args.rich_asr_stage,
        language=args.language,
        source=args.source,
        link_tar=not args.no_link_tar,
    )
    logger.info(
        "Done: %d shards, %d records exported (missing_asr=%d, empty=%d, invalid=%d)",
        stats.shards,
        stats.exported,
        stats.skipped_missing_asr,
        stats.skipped_empty_text,
        stats.skipped_invalid,
    )


if __name__ == "__main__":
    main()
