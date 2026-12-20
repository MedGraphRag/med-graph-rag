"""Read explicit diagnosis-code pairs from guideline coding sections."""

import json
import re
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path

from src.graph.disease_name_to_icd10 import _inflection_key, disease_key, normalize_icd10_code


_SECTION = re.compile(r"(?im)^[ \t]*(?:1\.\d+\.?\s+)?(?:особенности\s+)?кодировани[ея]\s+(?:заболевани|по\s+международн)\w*")
_NEXT_SECTION = re.compile(r"(?m)^[ \t]*\d+(?:\.\d+){0,3}\.[ \t]*[А-ЯЁ]|^[ \t]*\d+(?:\.\d+){1,3}[ \t]+[А-ЯЁ]")
_CODE = r"[A-ZАВСЕНКМОРТХУ][ \t]*[0-9]{2}(?:\.[0-9]{1,2})?"
_CODE_FIRST = re.compile(rf"^(?:[•·]\s*)?({_CODE})(?:\s*[-–—:]\s*|\s+)([А-ЯЁа-яё].*)$", re.I)
_CODE_LAST = re.compile(rf"^(?:[•·]\s*)?([А-ЯЁа-яё].*?)\s+\(({_CODE})\)[.;]?$", re.I)
_DOT_LEADERS = re.compile(r"\.{4,}")
_COVER = re.compile(
    r"(?ims)^[ \t]*клинические рекомендации[ \t]*\n(?P<title>.*?)"
    r"^[ \t]*(?:кодирование\s+по\s+международной.*?со\s+здоровьем|мкб[ -]?10)\s*:\s*"
    r"(?P<codes>.*?)^[ \t]*(?:возрастная группа|год утверждения|разработчик)\b",
)
_COVER_CODES = re.compile(rf"{_CODE}(?:(?:\s*[,;/]\s*|\s+){_CODE})*", re.I)
_TITLE_ABBREVIATION = re.compile(r"(.+?)\s+\(([А-ЯЁ]{2,8})\)$")


def _section_text(text: str, section_title: str) -> tuple[str, bool]:
    heading = _SECTION.search(text)
    if heading:
        heading_end = text.find("\n", heading.end())
        if heading_end < 0 or _DOT_LEADERS.search(text[heading.start():heading_end]):
            return "", False
        text = text[heading_end + 1:]
    elif not _SECTION.match(section_title):
        return "", False
    next_section = _NEXT_SECTION.search(text)
    return (text[:next_section.start()], True) if next_section else (text, False)


def _entries(text: str) -> Iterator[tuple[str, str]]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for offset, line in enumerate(lines):
        if match := _CODE_FIRST.fullmatch(line):
            code, name = match.groups()
            # A broken line may carry a disease modifier. Compare the whole entry.
            for continuation in lines[offset + 1:offset + 3]:
                if not re.match(r"^[а-яё]", continuation) or _CODE_FIRST.fullmatch(continuation):
                    break
                name = (name.rstrip("\u00ad") if name.endswith("\u00ad") else name + " ") + continuation
            yield disease_key(name), normalize_icd10_code(code)
        elif match := _CODE_LAST.fullmatch(line):
            name, code = match.groups()
            yield disease_key(name), normalize_icd10_code(code)


def _cover_entries(text: str, valid_codes: set[str]) -> Iterator[tuple[str, str]]:
    match = _COVER.search(text)
    if not match or not _COVER_CODES.fullmatch(match["codes"].strip()):
        return
    title = " ".join(match["title"].split())
    if not title or len(title) > 160:
        return
    codes = {normalize_icd10_code(code) for code in re.findall(_CODE, match["codes"], re.I)}
    if not codes <= valid_codes:
        return
    names = {disease_key(title)}
    if abbreviation := _TITLE_ABBREVIATION.fullmatch(title):
        expanded, short = abbreviation.groups()
        if "".join(word[0] for word in disease_key(expanded).split()) == short.casefold():
            names.update({disease_key(expanded), short.casefold()})
    for name in sorted(names):
        for code in sorted(codes):
            yield name, code


class GuidelineCoding:
    def __init__(self, directory: Path, document_ids: set[str], valid_codes: set[str]):
        self.entries: dict[str, dict[str, dict[str, int]]] = {}
        self.by_inflection: dict[str, dict[tuple[str, ...], dict[str, int]]] = {}
        if not document_ids:
            return
        prefixes = {sha256(document_id.encode()).hexdigest(): document_id for document_id in document_ids}
        paths = []
        for path in directory.glob("*.json"):
            prefix, _, page = path.stem.partition("_")
            if prefix in prefixes and page.isdecimal():
                paths.append((prefix, int(page), path))
        completed: set[str] = set()
        for prefix, number, path in sorted(paths):
            document_id = prefixes[prefix]
            if document_id in completed:
                continue
            page = json.loads(path.read_bytes())["page"]
            if page["code_version"] != document_id or page["page_number"] != number:
                raise ValueError(f"Guideline checkpoint {path} does not match its document and page")
            raw_text = page.get("text") or ""
            text, ended = _section_text(raw_text, page.get("section_title") or "")
            entries = list(_entries(text))
            if number <= 2:
                entries.extend(_cover_entries(raw_text, valid_codes))
            for name, code in entries:
                if not name or code not in valid_codes:
                    continue
                self.entries.setdefault(document_id, {}).setdefault(name, {}).setdefault(code, number)
                if key := _inflection_key(name):
                    self.by_inflection.setdefault(document_id, {}).setdefault(key, {}).setdefault(code, number)
            if ended and document_id in self.entries:
                completed.add(document_id)

    def get(self, document_id: str, name: str, definitions: dict[str, int] | None = None) -> dict[str, int]:
        exact = self.entries.get(document_id, {})
        inflected = self.by_inflection.get(document_id, {})
        key = disease_key(name)
        if codes := exact.get(key) or inflected.get(_inflection_key(key)):
            return codes
        # A document may define an abbreviation in different ways. Require a code for each definition.
        if not definitions:
            return {}
        options = [exact.get(key) or inflected.get(_inflection_key(key)) for key in definitions]
        if not all(options):
            return {}
        combined: dict[str, int] = {}
        for codes in options:
            for code, page in codes.items():
                combined[code] = min(combined.get(code, page), page)
        return combined
