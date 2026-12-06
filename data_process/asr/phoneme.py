"""Multilingual text-to-IPA global phoneme conversion backed by phonemizer and espeak-ng."""

import threading
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

try:
    from phonemizer.backend import EspeakBackend
    from phonemizer.separator import Separator
except ImportError:
    EspeakBackend = None
    Separator = None

DEFAULT_LATIN_LANGUAGE = "en-us"
IGNORED_LANGUAGES = frozenset({"auto", "unknown", "none", "und"})
HAN_LANGUAGES = frozenset({"cmn", "yue", "ja", "zh"})
LATIN_PREFIXES = frozenset(
    {
        "ca",
        "cs",
        "da",
        "de",
        "en",
        "es",
        "fi",
        "fr",
        "hr",
        "hu",
        "id",
        "it",
        "ms",
        "nl",
        "no",
        "pl",
        "pt",
        "ro",
        "sk",
        "sv",
        "tl",
        "tr",
        "vi",
    }
)
CYRILLIC_PREFIXES = frozenset({"be", "bg", "mk", "ru", "sr", "uk"})

ESPEAK_LANGUAGES: dict[str, str] = {
    "zh": "cmn",
    "zh-cn": "cmn",
    "zh-tw": "cmn",
    "zh-sg": "cmn",
    "zh-hans": "cmn",
    "zh-hant": "cmn",
    "chinese": "cmn",
    "mandarin": "cmn",
    "cmn": "cmn",
    "zh:sichuan": "cmn",
    "sichuanese": "cmn",
    "zh:tianjin": "cmn",
    "tianjinese": "cmn",
    "zh:yue": "yue",
    "zh-hk": "yue",
    "yue": "yue",
    "cantonese": "yue",
    "en": "en-us",
    "en-us": "en-us",
    "english": "en-us",
    "en-gb": "en-gb",
    "en-uk": "en-gb",
    "de": "de",
    "german": "de",
    "es": "es",
    "spanish": "es",
    "fr": "fr-fr",
    "fr-fr": "fr-fr",
    "french": "fr-fr",
    "it": "it",
    "italian": "it",
    "pt": "pt",
    "portuguese": "pt",
    "pt-br": "pt-br",
    "ru": "ru",
    "russian": "ru",
    "ko": "ko",
    "korean": "ko",
    "ja": "ja",
    "japanese": "ja",
    "ar": "ar",
    "arabic": "ar",
    "bg": "bg",
    "bulgarian": "bg",
    "cs": "cs",
    "czech": "cs",
    "id": "id",
    "indonesian": "id",
    "ms": "ms",
    "malay": "ms",
    "pl": "pl",
    "polish": "pl",
    "tl": "tl",
    "tagalog": "tl",
    "th": "th",
    "thai": "th",
    "tr": "tr",
    "turkish": "tr",
    "vi": "vi",
    "vietnamese": "vi",
}

PHONEME_CONFIG_KEYS = frozenset(
    {
        "enabled",
        "default_language",
        "latin_language",
        "with_stress",
        "tie",
        "phone_separator",
        "word_separator",
    }
)

Phonemizer = Callable[[str, str | None], str]


@dataclass(frozen=True, kw_only=True)
class PhonemeConfig:
    enabled: bool = False
    default_language: str | None = None
    latin_language: str = DEFAULT_LATIN_LANGUAGE
    with_stress: bool = True
    tie: bool | str = False
    phone_separator: str = ""
    word_separator: str = " "


def parse_phoneme_config(raw: object) -> PhonemeConfig:
    """Validate and normalize a stage's optional `phoneme` setting."""
    if raw is None:
        return PhonemeConfig(enabled=False)
    if isinstance(raw, bool):
        return PhonemeConfig(enabled=raw)
    if not isinstance(raw, dict):
        raise TypeError(f"phoneme config must be a bool or mapping, got {raw!r}")
    unknown = set(raw) - PHONEME_CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown phoneme config keys: {sorted(unknown)}")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise TypeError("phoneme.enabled must be a bool")
    default_language = raw.get("default_language")
    if default_language is not None and not isinstance(default_language, str):
        raise TypeError("phoneme.default_language must be a string or null")
    latin_language = raw.get("latin_language", DEFAULT_LATIN_LANGUAGE)
    if not isinstance(latin_language, str):
        raise TypeError("phoneme.latin_language must be a string")
    if not latin_language.strip():
        raise ValueError("phoneme.latin_language must be a non-empty string")
    with_stress = raw.get("with_stress", True)
    if not isinstance(with_stress, bool):
        raise TypeError("phoneme.with_stress must be a bool")
    tie = raw.get("tie", False)
    if not isinstance(tie, (bool, str)):
        raise TypeError("phoneme.tie must be a bool or string")
    phone_separator = raw.get("phone_separator", "")
    if not isinstance(phone_separator, str):
        raise TypeError("phoneme.phone_separator must be a string")
    word_separator = raw.get("word_separator", " ")
    if not isinstance(word_separator, str):
        raise TypeError("phoneme.word_separator must be a string")
    return PhonemeConfig(
        enabled=enabled,
        default_language=default_language,
        latin_language=latin_language,
        with_stress=with_stress,
        tie=tie,
        phone_separator=phone_separator,
        word_separator=word_separator,
    )


def espeak_language(raw: str | None) -> str | None:
    """Map ASR/config language tags or names to espeak-ng voice codes."""
    if raw is None:
        return None
    cleaned = raw.strip().lower().replace("_", "-")
    if not cleaned or cleaned in IGNORED_LANGUAGES:
        return None
    return ESPEAK_LANGUAGES.get(cleaned, cleaned)


def char_script(ch: str) -> str | None:
    """Classify a character into its writing script, or None for delimiters/punctuation."""
    if (
        "\u4e00" <= ch <= "\u9fff"
        or "\u3400" <= ch <= "\u4dbf"
        or "\uf900" <= ch <= "\ufaff"
    ):
        return "han"
    if "\u3040" <= ch <= "\u30ff" or "\u31f0" <= ch <= "\u31ff":
        return "kana"
    if (
        "\uac00" <= ch <= "\ud7af"
        or "\u1100" <= ch <= "\u11ff"
        or "\u3130" <= ch <= "\u318f"
    ):
        return "hangul"
    if (
        "a" <= ch.lower() <= "z"
        or "\u00c0" <= ch <= "\u024f"
        or "\u1e00" <= ch <= "\u1eff"
    ):
        return "latin"
    if "\u0400" <= ch <= "\u04ff":
        return "cyrillic"
    if "\u0600" <= ch <= "\u06ff":
        return "arabic"
    if "\u0e00" <= ch <= "\u0e7f":
        return "thai"
    if ch.isdigit():
        return "digit"
    if unicodedata.category(ch).startswith("L"):
        return "other"
    return None


def split_segments(
    text: str,
    base_language: str | None,
    latin_language: str = DEFAULT_LATIN_LANGUAGE,
) -> list[tuple[str | None, str]]:
    """Split text into `(espeak_lang, speech)` chunks and `(None, punctuation)` spans."""
    normalized = unicodedata.normalize("NFC", text)
    base = espeak_language(base_language)
    latin_default = espeak_language(latin_language) or DEFAULT_LATIN_LANGUAGE
    has_kana = any(char_script(ch) == "kana" for ch in normalized)
    length = len(normalized)

    tokens: list[tuple[str | None, str]] = []
    for i, ch in enumerate(normalized):
        script = char_script(ch)
        if script is None:
            keep_in_word = False
            if tokens and tokens[-1][0] is not None:
                prev_script = char_script(normalized[i - 1]) if i > 0 else None
                next_script = char_script(normalized[i + 1]) if i + 1 < length else None
                keep_in_word = (
                    (
                        ch in ("'", "’", "-")
                        and (
                            (
                                prev_script == "latin"
                                and next_script in ("latin", "digit")
                            )
                            or (
                                ch == "-"
                                and prev_script == "digit"
                                and next_script == "latin"
                            )
                        )
                    )
                    or (
                        ch in (".", ",")
                        and prev_script == "digit"
                        and next_script == "digit"
                    )
                    or (ch == "%" and prev_script == "digit")
                )
            if keep_in_word:
                prev_lang, prev_chunk = tokens[-1]
                tokens[-1] = (prev_lang, prev_chunk + ch)
            elif tokens and tokens[-1][0] is None:
                tokens[-1] = (None, tokens[-1][1] + ch)
            else:
                tokens.append((None, ch))
            continue

        if script == "digit":
            lang = (
                tokens[-1][0]
                if tokens and tokens[-1][0] is not None
                else (base or latin_default)
            )
        elif script == "han":
            lang = base if base in HAN_LANGUAGES else ("ja" if has_kana else "cmn")
        elif script == "kana":
            lang = "ja"
        elif script == "hangul":
            lang = "ko"
        elif script == "latin":
            lang = (
                base if base and base.split("-")[0] in LATIN_PREFIXES else latin_default
            )
        elif script == "cyrillic":
            lang = base if base and base.split("-")[0] in CYRILLIC_PREFIXES else "ru"
        elif script == "arabic":
            lang = "ar"
        elif script == "thai":
            lang = "th"
        else:
            lang = base or latin_default

        if tokens and tokens[-1][0] == lang:
            tokens[-1] = (lang, tokens[-1][1] + ch)
        else:
            tokens.append((lang, ch))

    merged: list[tuple[str | None, str]] = []
    for lang, chunk in tokens:
        if (
            lang is not None
            and len(merged) >= 2
            and merged[-1][0] is None
            and merged[-1][1].isspace()
            and merged[-2][0] == lang
        ):
            space = merged.pop()[1]
            prev_lang, prev_chunk = merged.pop()
            merged.append((prev_lang, prev_chunk + space + chunk))
        elif lang is not None and merged and merged[-1][0] == lang:
            prev_lang, prev_chunk = merged.pop()
            merged.append((prev_lang, prev_chunk + chunk))
        else:
            merged.append((lang, chunk))
    return merged


def phonemize_text(
    text: str,
    base_language: str | None,
    *,
    convert: Callable[[str, str], str],
    latin_language: str = DEFAULT_LATIN_LANGUAGE,
) -> str:
    """Convert text to a global IPA string while preserving punctuation and code-switching."""
    if not text.strip():
        return ""
    parts: list[str] = []
    prev_is_speech = False
    for lang, chunk in split_segments(text, base_language, latin_language):
        if lang is None:
            parts.append(chunk)
            prev_is_speech = False
            continue
        phonemes = convert(chunk, lang).strip()
        if not phonemes:
            continue
        if prev_is_speech:
            parts.append(" ")
        parts.append(phonemes)
        prev_is_speech = True
    return "".join(parts).strip()


def build_phonemizer(
    raw_config: object,
    *,
    model_language: str | None = None,
) -> Phonemizer | None:
    """Build a thread-safe espeak-ng phonemizer from stage config, or None when disabled."""
    if callable(raw_config):
        return cast(Phonemizer, raw_config)
    config = parse_phoneme_config(raw_config)
    if not config.enabled:
        return None
    if EspeakBackend is None or Separator is None:
        raise RuntimeError(
            "phonemizer is required when stage phoneme conversion is enabled; "
            "install phonemizer and espeak-ng"
        )
    if not EspeakBackend.is_available():
        raise RuntimeError(
            "espeak-ng is not available on this system; "
            "install espeak-ng before enabling phoneme conversion"
        )

    fallback_language = espeak_language(config.default_language) or espeak_language(
        model_language
    )
    separator = Separator(
        phone=config.phone_separator,
        word=config.word_separator,
        syllable="",
    )
    backends: dict[str, object] = {}
    # libespeak-ng holds process-global C state, so backend creation and calls must serialize.
    lock = threading.Lock()

    def convert(chunk: str, lang: str) -> str:
        with lock:
            backend = backends.get(lang)
            if backend is None:
                backend = EspeakBackend(
                    language=lang,
                    preserve_punctuation=False,
                    with_stress=config.with_stress,
                    tie=config.tie,
                    language_switch="remove-flags",
                    words_mismatch="ignore",
                )
                backends[lang] = backend
            result = cast(
                list[str],
                backend.phonemize([chunk], separator=separator, strip=True, njobs=1),  # type: ignore[attr-defined]
            )
        return result[0] if result else ""

    def phonemize(text: str, language: str | None = None) -> str:
        return phonemize_text(
            text,
            espeak_language(language) or fallback_language,
            convert=convert,
            latin_language=config.latin_language,
        )

    return phonemize
