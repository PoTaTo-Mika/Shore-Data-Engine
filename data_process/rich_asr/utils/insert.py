"""Validate open-vocabulary inline cues and anchor them to the ASR transcript."""

import re
from difflib import SequenceMatcher

BRACKETS = str.maketrans({"【": "[", "】": "]"})
TAG = re.compile(r"\[([^\[\]\r\n]+)\]")
UNIT = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*|\s+|.", re.DOTALL)
PREFIX_LIMIT = 150
LOCAL_LIMIT = 60
PLACEHOLDER_TAGS = frozenset(
    {
        "声音或表演描述",
        "情绪或副语言表现",
        "原文片段",
        "后续原文",
    }
)
TRAILING_PUNCTUATION = "，。！？；：、,.!?;:…"


def insert_regex(text: str) -> str:
    def slot(limit: int) -> str:
        return rf"(\[[^\[\]\r\n]{{1,{limit}}}\])?"

    units = list(UNIT.finditer(text))
    return slot(PREFIX_LIMIT) + "".join(
        re.escape(unit[0]) + (slot(LOCAL_LIMIT) if index < len(units) - 1 else "")
        for index, unit in enumerate(units)
    )


def anchor_tags(output: str, text: str, max_drift: float) -> dict[str, object]:
    """Return the model output on rejection, or an insert-only reconstruction on success."""
    rejected = {"rich_text": output, "preserved": False, "drift": None}
    if not text.strip() or any(c in text for c in "[]【】"):
        return rejected
    normalized = output.translate(BRACKETS)
    plain = TAG.sub("", normalized)
    tags = list(TAG.finditer(normalized))
    if (
        not tags
        or tags[0].start() != 0
        or any(c in plain for c in "[]")
        or any(tag[1].strip() in PLACEHOLDER_TAGS for tag in tags)
    ):
        return rejected

    matcher = SequenceMatcher(None, plain, text, autojunk=False)
    drift = 1.0 - matcher.ratio()
    if drift > max_drift:
        return {**rejected, "drift": drift}

    # Map only boundaries adjacent to matching text (plus the two sentence ends).
    anchors = {}
    for a, b, size in matcher.get_matching_blocks():
        anchors.update((a + i, b + i) for i in range(size + 1))
    anchors.update({0: 0, len(plain): len(text)})
    boundaries = {0, *(m.end() for m in UNIT.finditer(text))}
    parts: list[str] = []
    last = removed = 0
    for tag in tags:
        pos = anchors.get(tag.start() - removed)
        if pos == len(text):
            if text[-1] not in TRAILING_PUNCTUATION:
                return {**rejected, "drift": drift}
            pos -= 1
        limit = PREFIX_LIMIT if pos == 0 else LOCAL_LIMIT
        if pos is None or not tag[1].strip() or len(tag[1]) > limit:
            return {**rejected, "drift": drift}
        if pos not in boundaries or (parts and pos <= last):
            return {**rejected, "drift": drift}
        parts.extend((text[last:pos], tag[0]))
        last = pos
        removed += len(tag[0])
    return {
        "rich_text": "".join(parts) + text[last:],
        "preserved": True,
        "drift": drift,
    }
