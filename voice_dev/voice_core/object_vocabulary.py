"""Shared spoken names for object-recognition class codes."""

import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import yaml

_PATH = Path(__file__).resolve().parents[1] / "config" / "object_vocabulary.yaml"
# Limit automatic variants to one change within a common sound group.
_SIMILAR = ("ᄀᄁᄏ", "ᄃᄄᄐ", "ᄇᄈᄑ", "ᄉᄊ", "ᄌᄍᄎ", "ᅢᅦ", "ᅤᅨ")


def _name_key(name: str) -> str:
    return "".join(unicodedata.normalize("NFC", name).split())


def _near_names(name: str):
    if len(name) < 2:
        return
    decomposed = unicodedata.normalize("NFD", name)
    for index, unit in enumerate(decomposed):
        for group in _SIMILAR:
            if unit in group:
                for alternative in group:
                    if alternative != unit:
                        yield unicodedata.normalize(
                            "NFC", decomposed[:index] + alternative + decomposed[index + 1:],
                        )


def build_object_vocabulary(entries):
    if not entries:
        raise ValueError("At least one object class is required")
    names = {}
    exact = {}
    candidates = defaultdict(set)
    for code, entry in entries.items():
        if not re.fullmatch(r"[A-Z][A-Z0-9]{0,15}", code):
            raise ValueError(f"Invalid object class code: {code}")
        names[code] = entry["name"]
        for name in (entry["name"], *entry.get("aliases", ())):
            key = _name_key(name)
            if not re.fullmatch(r"[가-힣A-Za-z]+", key):
                raise ValueError(f"Invalid spoken object name: {name}")
            if exact.setdefault(key, code) != code:
                raise ValueError(f"Spoken object name is assigned to multiple classes: {name}")
            for variant in _near_names(key):
                candidates[variant].add(code)
    variants = {name: next(iter(codes)) for name, codes in candidates.items() if len(codes) == 1}
    return names, variants | exact


OBJECT_NAMES, _OBJECT_CODES = build_object_vocabulary(yaml.safe_load(_PATH.read_text(encoding="utf-8")))
OBJECT_KIND_PATTERN = "|".join(
    r"\s*".join(map(re.escape, name)) for name in sorted(_OBJECT_CODES, key=lambda name: (-len(name), name))
)
OBJECT_NAME_HINTS = ", ".join(
    example for name in OBJECT_NAMES.values() for example in (name, f"1번 {name}", f"2번 {name}")
)
OBJECT_CLASS_HINTS = ", ".join(f"{name}={code}" for code, name in OBJECT_NAMES.items())


def spoken_object_code(name: str) -> str:
    return _OBJECT_CODES[_name_key(name)]
