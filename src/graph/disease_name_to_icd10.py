"""Resolve extracted disease names against the project's ICD-10 edition."""

import gzip
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from functools import cache, lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pymorphy3 import MorphAnalyzer


DEFAULT_ICD10 = Path("data/processed/icd10.json")
DEFAULT_ALIASES = Path(__file__).resolve().parents[2] / "data/reference/disease_name_to_icd10_aliases.tsv"

ICD10MappingMethod = Literal[
    "exact_name", "curated_alias", "contextual_alias", "explicit_quote", "inflected_name", "guideline_abbreviation",
    "guideline_coding", "alphabetical_index", "manual_review",
]

_DASHES = str.maketrans("‐‑‒–—−", "------")
_CODE_LETTERS = str.maketrans("авсенкмортху", "abcehkmoptxy")
_CODE = r"[a-zавсенкмортху][0-9]{2}(?:\.[0-9a-zавсенкмортху]{1,4})?"
_ITEM = rf"{_CODE}(?:\s*-\s*{_CODE})?"
_LIST = rf"{_ITEM}(?:(?:\s*[,;/]\s*|\s+(?:и|или)\s+){_ITEM})*"
_MARKER = r"(?:код(?:ы)?\s+)?(?:по\s+)?(?:мкб|icd)[ -]?10\s*[:=]?\s*"
_ANNOTATION = re.compile(
    rf"\(\s*(?P<marker>{_MARKER})?(?P<parenthesized>{_LIST})\s*\)"
    rf"|(?:\s*[-:]\s*)?{_MARKER}(?P<inline>{_LIST})(?!\w|\.\w|\s*-\s*\w)"
)
_CODE_ITEM = re.compile(_ITEM)
_MENTION_START = re.compile(
    r"(?:^|[.,;:(!?•«\"-]|\b(?:при|с|со|без|для|диагнозом|диагнозе|диагноз))\s*$"
)
_PATIENT_PREFIX = re.compile(r"^(?:пациент(?:а|ам|ами|ах|ов|ы)?|больн(?:ым|ых|ыми|ые)|лиц(?:ам|ами|ах)?)\s+с\s+")
_WORD_FORM_TOKEN = r"[a-zа-я0-9]+(?:\.[0-9]+)?"
_AGE_LIMIT = (r"(?:до|от|старше|младше)\s+\d+(?:[.,]\d+)?\s*"
              r"(?:лет|год\w*|мес\.?|месяц\w*|недел\w*|дн\w*|сут\w*)(?:\s+жизни)?")
_CONDITION_ONLY = re.compile(
    r"(?:(?:в\s+)?возраст\w*|детск\w*\s+возраст\w*|дет(?:и|ей|ям|ях)|"
    rf"(?:новорожденн|младенц)\w*)(?:\s+(?:в\s+возрасте\s+)?{_AGE_LIMIT})?"
    rf"|(?:пациент\w*\s+(?:в\s+возрасте\s+)?)?{_AGE_LIMIT}"
    r"|(?:при\s+)?(?:р?скф|клкр|клиренс\s+креатинин\w*|фв\s+лж|ад|qtс?)\s*"
    r"(?:[<>≤≥=]=?|выше|ниже|менее|более|от|до)\s*\d+(?:[.,]\d+)?"
    r"(?:\s*(?:%|мс|мл/мин(?:/1[.,]73\s*м[2²])?|мм\s*рт\.?\s*ст\.?))?"
    r"|(?:при\s+)?(?:беременн\w*|период\s+грудного\s+вскармливания|грудн\w*\s+вскармливани\w*|лактаци\w*)"
    r"|(?:в\s+форме\s+)?(?:таблетк\w*|капсул\w*|раствор\w*)\s+"
    r"(?:для\s+(?:инъекци\w*|ингаляци\w*|приема\s+внутрь)|\d+(?:[.,]\d+)?\s*мг)"
)
_OTHER_CONDITION = re.compile(
    r"(?:дет(?:и|ей|ям|ях)\s+и\s+подростк\w*\s+|детск\w*\s+и\s+подростков\w*\s+возраст\w*\s+)?"
    r"(?:\(?\s*(?:до|от|с|старше|младше|[<>≤≥])\s*)?\d+(?:\s*[-–]\s*\d+)?\s*(?:лет|год\w*)\s*\)?"
    r"|(?:период\w*\s+)?(?:новорожденност\w*|планировани\w*\s+беременности)"
    r"|(?:в\s+)?период\w*\s+(?:кормлени\w*\s+грудью|грудного\s+вскармливания)"
    r"|(?:[ivx]+|\d+)[-й ]*\s+триместр\w*\s+беременности"
    r"|(?:р?скф|клкр|клиренс\w*\s+креатинин\w*|скорост\w*\s+клубочков\w*\s+фильтраци\w*)"
    r"|(?:соматическ\w*\s+)?статус\s+ecog\s*[<>≤≥=]*\s*\d+"
)
_LIMIT_UNIT = r"(?:лет|год\w*|мес\.?|месяц\w*|нед\.?|недел\w*|дн\w*|сут\w*|дневн\w*\s+возраст\w*|кг)"
_LIMIT_NUMBER = r"\d+(?:[.,]\d+)?(?:-?[хx])?"
_PATIENT_LIMIT = re.compile(
    r"(?:пациент\w*\s+)?(?:(?:в\s+)?детск\w*\s+возраст\w*|"
    r"(?:(?:не)?доношенн\w*\s+)?(?:дет(?:и|ей|ям|ях)|новорожденн\w*))\s+"
    r"(?:в\s+возрасте\s+)?\(?\s*(?:до|от|с|по|старше|младше|моложе|[<>≤≥]=?)\s*"
    rf"{_LIMIT_NUMBER}(?:\s+до\s+{_LIMIT_NUMBER})?\s*{_LIMIT_UNIT}(?:\s+включительно)?\s*\)?"
    r"|(?:дет(?:и|ей|ям|ях)\s+)?(?:с\s+)?масс(?:а|е|ой|ы)\s+тела\s*"
    rf"(?:до|от|менее|более|[<>≤≥]=?)\s*{_LIMIT_NUMBER}\s*кг"
    r"|кормящ\w*\s+грудью(?:\s+(?:пациент|женщин)\w*)?"
)


def normalize_disease(name: str) -> str:
    text = unicodedata.normalize("NFKC", name).translate(_DASHES).casefold().replace("ё", "е")
    text = re.sub(r"(?<=\w)-[^\S\n]*\n\s*(?=\w)", "-", text)
    return " ".join(text.split())


def disease_key(name: str) -> str:
    """Discard typography around a name while retaining its clinical qualifiers."""
    return normalize_disease(name).strip(' "«»“”*.,;:')


def normalize_icd10_code(code: str) -> str:
    return re.sub(r"\s+", "", code.casefold()).translate(_CODE_LETTERS).upper()


@cache
def _morphology() -> MorphAnalyzer:
    return MorphAnalyzer(lang="ru", probability_estimator_cls=None)


@lru_cache(maxsize=16384)
def _inflected_word(word: str) -> str:
    if len(word) < 3 or not re.fullmatch(r"[а-я]+", word):
        return word
    morph = _morphology()
    if not morph.word_is_known(word):
        return word
    forms = {(normalize_disease(form.normal_form), form.tag.POS) for form in morph.parse(word)}
    if len(forms) == 1:
        lemma, pos = next(iter(forms))
        if pos in {"NOUN", "ADJF"}:
            return f"{pos}:{lemma}"
    return word


def _inflection_key(name: str) -> tuple[str, ...]:
    if not re.fullmatch(rf"{_WORD_FORM_TOKEN}(?:(?: |-){_WORD_FORM_TOKEN})*", name):
        return ()
    return tuple(_inflected_word(word) for word in re.split(r"([ -])", name))


def _adjective_noun_key(name: str) -> tuple[str, ...]:
    name = re.sub(r",\s*", " ", name, count=1)
    if name.count(" ") != 1:
        return ()
    key = _inflection_key(name)
    if len(key) == 3 and key[1] == " ":
        parts = tuple(sorted((key[0], key[2])))
        if parts[0].startswith("ADJF:") and parts[1].startswith("NOUN:"):
            return parts
    return ()


@dataclass(frozen=True)
class ICD10Resolution:
    method: str
    codes: tuple[str, ...] = ()
    candidates: tuple[str, ...] = ()
    quoted_codes: tuple[str, ...] = ()
    expanded_names: tuple[str, ...] = ()
    definition_page: int | None = None
    coding_page: int | None = None
    index_entries: tuple[str, ...] = ()


class AlphabeticalIndex:
    def __init__(self, path: Path | None, known_codes: set[str]):
        self.sha256: str | None = None
        self.version: int | None = None
        self.by_name: dict[str, set[tuple[str, str]]] = defaultdict(set)
        self.by_inflection: dict[tuple[str, ...], set[tuple[str, str]]] = defaultdict(set)
        self.by_adjective_noun: dict[tuple[str, ...], set[tuple[str, str]]] = defaultdict(set)
        self.known_codes = known_codes
        if path is None:
            return
        payload = gzip.decompress(path.read_bytes())
        data = json.loads(payload)
        self.sha256 = sha256(payload).hexdigest()
        self.version = data["version"]
        for record_id, name, raw_code in data["entries"]:
            code = normalize_icd10_code(raw_code or "")
            key = disease_key(name or "")
            if not key or not code:
                continue
            hit = (code, record_id)
            self.by_name[key].add(hit)
            if inflected := _inflection_key(key):
                self.by_inflection[inflected].add(hit)
            if reordered := _adjective_noun_key(key):
                self.by_adjective_noun[reordered].add(hit)

    def resolve(self, key: str) -> ICD10Resolution:
        if not self.by_name:
            return ICD10Resolution("unmapped")
        hits = self.by_name.get(key) or self.by_inflection.get(_inflection_key(key))
        if not hits:
            hits = self.by_adjective_noun.get(_adjective_noun_key(key))
        if not hits:
            return ICD10Resolution("unmapped")
        entries = tuple(sorted({record_id for _, record_id in hits}))
        codes = {code for code, _ in hits}
        known = tuple(sorted(codes & self.known_codes))
        if len(codes) == 1 and known:
            return ICD10Resolution("alphabetical_index", known, index_entries=entries)
        return ICD10Resolution("ambiguous_alphabetical_index" if known else "index_code_not_in_catalogue",
                               candidates=known, index_entries=entries)


class ICD10Index:
    def __init__(self, path: Path, aliases_path: Path, alphabetical_path: Path | None = None):
        catalogue = path.read_bytes()
        alias_rules = aliases_path.read_bytes()
        self.catalogue_sha256 = sha256(catalogue).hexdigest()
        self.aliases_sha256 = sha256(alias_rules).hexdigest()
        data = json.loads(catalogue)
        self.names = {node["code"]: node["name"] for node in data["nodes"]}
        self.alphabetical = AlphabeticalIndex(alphabetical_path, set(self.names))
        self.codes_by_name: dict[str, set[str]] = defaultdict(set)
        for code, name in self.names.items():
            self.codes_by_name[normalize_disease(name)].add(code)

        self.aliases: dict[str, tuple[str, ...]] = {}
        self.document_aliases: dict[str, dict[str, tuple[str, ...]]] = defaultdict(dict)
        self.review_aliases: dict[tuple[str, str | None], tuple[str, ...]] = {}
        for number, line in enumerate(alias_rules.decode("utf-8").splitlines(), 1):
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            codes = tuple(fields[0].split())
            review = len(fields) == 4 and fields[3] == "review"
            if (len(fields) not in (2, 3) and not review) or not codes or len(set(codes)) != len(codes) or any(
                code not in self.names for code in codes
            ):
                raise ValueError(f"Invalid ICD-10 alias codes at {aliases_path}:{number}: {fields[0]}")
            document_id = (fields[2].strip() or None) if review else (fields[2].strip() if len(fields) == 3 else None)
            if document_id is not None and not re.fullmatch(r"\S+", document_id):
                raise ValueError(f"Invalid ICD-10 alias document ID at {aliases_path}:{number}")
            for name in fields[1].split("|"):
                key = disease_key(name)
                if review:
                    entry = (key, document_id)
                    if not key or entry in self.review_aliases:
                        raise ValueError(f"Empty or duplicate review alias at {aliases_path}:{number}: {name}")
                    self.review_aliases[entry] = codes
                    continue
                scoped = self.document_aliases.get(key, {})
                if not key or key in self.aliases or document_id in scoped or (document_id is None and scoped):
                    raise ValueError(f"Empty, duplicate or overlapping ICD-10 alias at {aliases_path}:{number}: {name}")
                if document_id is None:
                    self.aliases[key] = codes
                else:
                    self.document_aliases[key][document_id] = codes

        self.codes_by_inflection: dict[tuple[str, ...], set[tuple[str, ...]]] = defaultdict(set)
        for name, codes in self.codes_by_name.items():
            if key := _inflection_key(name):
                self.codes_by_inflection[key].update((code,) for code in codes)
        for name, codes in self.aliases.items():
            if key := _inflection_key(name):
                self.codes_by_inflection[key].add(tuple(sorted(codes)))

    def resolve(self, name: str) -> tuple[str, tuple[str, ...]]:
        match = self.resolve_disease(name)
        return match.method, match.codes

    def _resolve_name(self, key: str, document_id: str | None) -> ICD10Resolution:
        if scoped := self.document_aliases.get(key):
            if document_id in scoped:
                return ICD10Resolution("contextual_alias", scoped[document_id])
            return ICD10Resolution("context_required", candidates=tuple(sorted({
                code for codes in scoped.values() for code in codes
            })))
        if key in self.aliases:
            return ICD10Resolution("curated_alias", self.aliases[key])
        exact = tuple(sorted(self.codes_by_name.get(key, ())))
        if len(exact) == 1:
            return ICD10Resolution("exact_name", exact)
        if exact:
            return ICD10Resolution("ambiguous_name", candidates=exact)
        inflected = self.codes_by_inflection.get(_inflection_key(key), ())
        if len(inflected) == 1:
            return ICD10Resolution("inflected_name", next(iter(inflected)))
        if inflected:
            candidates = tuple(sorted({code for codes in inflected for code in codes}))
            return ICD10Resolution("ambiguous_inflection", candidates=candidates)
        return ICD10Resolution("unmapped")

    def _resolve_abbreviation(self, definitions: dict[str, int], document_id: str | None) -> ICD10Resolution:
        expanded = tuple(sorted(definitions))
        resolved = set()
        for name in expanded:
            result = self._resolve_name(name, document_id)
            resolved.add(self.alphabetical.resolve(name) if result.method == "unmapped" else result)
        choices = {result.codes for result in resolved}
        index_entries = tuple(sorted({entry for result in resolved for entry in result.index_entries}))
        if len(choices) == 1 and (codes := next(iter(choices))):
            return ICD10Resolution("guideline_abbreviation", codes, expanded_names=expanded,
                                   definition_page=min(definitions.values()), index_entries=index_entries)
        candidates = tuple(sorted({code for result in resolved for code in result.codes + result.candidates}))
        method = "ambiguous_abbreviation" if len(expanded) > 1 or candidates else "unmapped_abbreviation"
        return ICD10Resolution(method, candidates=candidates, expanded_names=expanded, index_entries=index_entries)

    def resolve_disease(self, name: str, *, quote: str = "", document_id: str | None = None,
                        definitions: dict[str, int] | None = None,
                        guideline_codes: dict[str, int] | None = None) -> ICD10Resolution:
        key = disease_key(name)
        deferred = self.review_aliases.get((key, document_id)) or self.review_aliases.get((key, None))
        if deferred:
            return ICD10Resolution("reviewed_candidate", candidates=deferred)
        named = self._resolve_name(key, document_id)
        # A code extracted into the name field still needs evidence from the source quote.
        if named.method == "unmapped":
            annotation = next((match for match in _ANNOTATION.finditer(key) if match.end() == len(key)), None)
            if annotation and annotation.start() > 0:
                key = key[:annotation.start()].rstrip()
                named = self._resolve_name(key, document_id)
        if not named.codes and any(pattern.fullmatch(key) for pattern in (_CONDITION_ONLY, _OTHER_CONDITION, _PATIENT_LIMIT)):
            return ICD10Resolution("condition_only")
        if definitions and named.method in {"unmapped", "context_required"}:
            expanded = self._resolve_abbreviation(definitions, document_id)
            if expanded.codes or not named.candidates:
                named = expanded
        if guideline_codes and not named.codes:
            proposed = set(guideline_codes) & self.names.keys()
            candidates = tuple(sorted(proposed | set(named.candidates)))
            if len(proposed) > 1:
                named = ICD10Resolution("ambiguous_guideline_coding", candidates=candidates,
                                        expanded_names=named.expanded_names)
            elif proposed and named.candidates and not proposed <= set(named.candidates):
                named = ICD10Resolution("conflicting_guideline_coding", candidates=candidates,
                                        expanded_names=named.expanded_names)
            elif proposed:
                code = next(iter(proposed))
                named = ICD10Resolution("guideline_coding", (code,), expanded_names=named.expanded_names,
                                        definition_page=named.definition_page, coding_page=guideline_codes[code])
        if named.method == "unmapped":
            target = _PATIENT_PREFIX.sub("", key)
            if target != key:
                named = self._resolve_name(target, document_id)
            alphabetical = self.alphabetical.resolve(target) if named.method == "unmapped" else named
            compact = name.strip()
            if alphabetical.codes and compact.isalpha() and compact.isupper() and len(compact) <= 6:
                alphabetical = ICD10Resolution("abbreviation_needs_definition", candidates=alphabetical.codes,
                                               index_entries=alphabetical.index_entries)
            named = alphabetical
        if not key or not quote:
            return named

        text = normalize_disease(quote)
        marked_codes: set[str] = set()
        unmarked_codes: set[str] = set()
        for mention in re.finditer(rf"(?<![\w-]){re.escape(key)}(?![\w-])", text):
            if not _MENTION_START.search(text[:mention.start()]):
                continue
            suffix = text[mention.end():].lstrip(" »”\"")
            if annotation := _ANNOTATION.match(suffix):
                values = annotation["parenthesized"] or annotation["inline"]
                codes = marked_codes if annotation["marker"] or annotation["inline"] else unmarked_codes
                codes.update(normalize_icd10_code(item) for item in _CODE_ITEM.findall(values))

        if not marked_codes:
            if named.codes or named.candidates or not unmarked_codes:
                return named
            candidates = tuple(sorted(unmarked_codes & self.names.keys()))
            if not candidates:
                return named
            return ICD10Resolution("unverified_quote_code", candidates=candidates,
                                   quoted_codes=tuple(sorted(unmarked_codes)))

        quoted = tuple(sorted(marked_codes))
        known = marked_codes & self.names.keys()
        candidates = tuple(sorted(known | set(named.codes) | set(named.candidates)))
        if known != marked_codes:
            return ICD10Resolution("unknown_quote_code", candidates=candidates, quoted_codes=quoted,
                                   expanded_names=named.expanded_names, index_entries=named.index_entries)
        if len(known) > 1:
            return ICD10Resolution("ambiguous_quote_code", candidates=candidates, quoted_codes=quoted,
                                   expanded_names=named.expanded_names, index_entries=named.index_entries)
        expected = set(named.codes or named.candidates)
        if expected and not known <= expected:
            return ICD10Resolution("conflicting_quote_code", candidates=candidates, quoted_codes=quoted,
                                   expanded_names=named.expanded_names, index_entries=named.index_entries)
        return ICD10Resolution("explicit_quote", codes=quoted, quoted_codes=quoted)
