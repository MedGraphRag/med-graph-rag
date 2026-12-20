"""Read explicit abbreviations from the prepared pages of each guideline version."""

import json
import re
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path

from src.graph.disease_name_to_icd10 import normalize_disease


_ABBREVIATION = r"[А-ЯЁ][А-Яа-яЁё]{1,7}"
_WORD = r"[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*"
_GLOSSARY = re.compile(r"(?:список|перечень|таблица)\s+(?:используемых\s+)?сокращений", re.I)
_ENTRY = re.compile(rf"^\s*({_ABBREVIATION})(?:\s*[-‐‑–—:]\s*|\s+)({_WORD}(?:\s+{_WORD})*)[.;]?\s*$")
_PARENTHETICAL = re.compile(rf"((?:{_WORD}\s+){{1,8}})\(({_ABBREVIATION})\)")


def abbreviation_key(name: str) -> str | None:
    name = name.strip()
    if re.fullmatch(_ABBREVIATION, name) and sum(letter.isupper() for letter in name) >= 2:
        return normalize_disease(name)
    return None


def _definitions(text: str, section_title: str) -> Iterator[tuple[str, str]]:
    glossary = _GLOSSARY.search(section_title) or _GLOSSARY.search(text)
    for line in text.splitlines():
        if entry := _ENTRY.fullmatch(line):
            abbreviation, expansion = entry.groups()
            separator = line.lstrip()[len(abbreviation):]
            if glossary or re.match(r"\s*[-‐‑–—:]", separator):
                yield abbreviation, expansion
    for match in _PARENTHETICAL.finditer(" ".join(text.split())):
        preceding, abbreviation = match.groups()
        words = preceding.split()
        capitals = sum(letter.isupper() for letter in abbreviation)
        if 2 <= capitals <= len(words):
            yield abbreviation, " ".join(words[-capitals:])


def read_guideline_abbreviations(
    directory: Path, requested: dict[str, set[str]],
) -> dict[str, dict[str, dict[str, int]]]:
    result: dict[str, dict[str, dict[str, int]]] = {}
    if not requested:
        return result
    by_prefix = {sha256(document_id.encode()).hexdigest(): document_id for document_id in requested}
    for path in directory.glob("*.json"):
        document_id = by_prefix.get(path.name.partition("_")[0])
        if document_id is None:
            continue
        page = json.loads(path.read_bytes())["page"]
        if page["code_version"] != document_id:
            raise ValueError(f"Guideline checkpoint {path} belongs to another document")
        for abbreviation, expansion in _definitions(page.get("text") or "", page.get("section_title") or ""):
            key = abbreviation_key(abbreviation)
            if key not in requested[document_id]:
                continue
            name = normalize_disease(expansion)
            initials = "".join(word[0] for word in name.split())
            capitals = normalize_disease("".join(letter for letter in abbreviation if letter.isupper()))
            if initials != capitals:
                continue
            variants = result.setdefault(document_id, {}).setdefault(key, {})
            variants[name] = min(variants.get(name, page["page_number"]), page["page_number"])
    return result
