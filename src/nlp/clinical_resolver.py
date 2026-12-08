"""Сопоставление участников клинических утверждений с лекарствами ГРЛС."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import re
from typing import Literal

import polars as pl
from pydantic import Field

from src.nlp.clinical_names import (
    DOCUMENT_DRUG_CLASSES,
    DOCUMENT_NON_DRUG_NAMES,
    DRUG_CLASS_BY_NAME,
    INN_BY_FORM,
    NON_DRUG_NAMES,
    case_forms,
    lookup_tokens,
    name_key,
)
from src.nlp.clinical_relations import (
    ClinicalRelation,
    ExtractionModel,
    NonBlankText,
)
from src.nlp.grls_resolver import DrugMatch, DrugResolver, DrugSearchResult


class DrugResolution(ExtractionModel):
    """Результат поиска с сохранением всех вариантов названия."""

    search: DrugSearchResult
    status: Literal[
        "resolved", "not_found", "ambiguous", "missing_inn", "drug_class", "not_a_drug"
    ]
    inn: NonBlankText | None = None
    atx_codes: list[str] = Field(default_factory=list)
    lookup_name: NonBlankText | None = None
    class_name: NonBlankText | None = None
    registration_numbers: list[str] | None = None


class ResolvedClinicalRelation(ExtractionModel):
    """Исходное утверждение и отдельно найденные сведения о лекарствах."""

    relation: ClinicalRelation
    subject_drug: DrugResolution
    object_drug: DrugResolution | None = None


def registration_path(dictionary: Path) -> Path | None:
    """Регистрационный файл сопоставляется с основным файлом того же каталога."""
    path = dictionary.with_name("grls_normalized_records.parquet")
    return path if dictionary.name == "grls_normalized.parquet" and path.is_file() else None


def _registration_key(name: str) -> str:
    # В ГРЛС встречаются круглые и квадратные скобки вокруг одного изотопа йода.
    return re.sub(r"\((\d{2,3}i)\)$", r"[\1]", name_key(name))


_IODINE = re.compile(r"(?<!\d)(\d{2,3})\s*[-‐‑–]?\s*i(?!\w)", re.IGNORECASE)


class RegistrationIndex:
    """Точный поиск по названиям и МНН в регистрационных записях ГРЛС."""

    def __init__(self, path: Path):
        data = pl.read_parquet(path, columns=[
            "commercial_name", "commercial_name_raw", "mnn_name", "mnn_name_raw",
            "atx_codes", "ru_number",
        ]).unique()
        self.names = defaultdict(dict)
        self.inns = defaultdict(dict)
        for trade, raw_trade, inn, raw_inn, codes, number in data.iter_rows():
            normalized_inn = _registration_key(inn) if inn and inn.strip() not in ("", "~") else None
            inn_isotopes = set(_IODINE.findall(normalized_inn or ""))
            trade_isotopes = set(_IODINE.findall(trade or raw_trade or ""))
            if inn_isotopes and trade_isotopes and inn_isotopes != trade_isotopes:
                continue
            match = (trade or raw_trade or normalized_inn or "", normalized_inn, tuple(sorted(set(codes or []))))
            inn_keys = {_registration_key(value) for value in (inn, raw_inn) if value and value.strip() not in ("", "~")}
            trade_keys = {_registration_key(value) for value in (trade, raw_trade) if value and value.strip() not in ("", "~")}
            for index, keys in ((self.names, inn_keys | trade_keys), (self.inns, inn_keys)):
                for key in keys - {""}:
                    numbers = index[key].setdefault(match, set())
                    if number:
                        numbers.add(number)

    def search(self, query: str, *, inn_only=False) -> DrugResolution:
        index = self.inns if inn_only else self.names
        hits = index.get(_registration_key(query), {})
        matches = [
            DrugMatch(trade_name=trade, inn=inn, atx_codes=list(codes))
            for trade, inn, codes in sorted(hits, key=lambda match: (match[0], match[1] or "", match[2]))
        ]
        result = resolve_matches(DrugSearchResult(
            query=query,
            matches=matches,
            ambiguous=len({(match.trade_name, match.inn) for match in matches}) > 1,
        ))
        if hits:
            result.registration_numbers = sorted({number for values in hits.values() for number in values})
        return result


def resolve_explicit_iodine(name: str, registrations: RegistrationIndex | None) -> DrugResolution | None:
    if registrations is None or not re.search(r"\[\d{2,3}i\]$", _registration_key(name)):
        return None
    result = registrations.search(name, inn_only=True)
    if result.status == "resolved" and result.inn == _registration_key(name):
        return result
    return None


def resolve_matches(search: DrugSearchResult) -> DrugResolution:
    """Определяет однозначность сопоставления по МНН, а не по торговой записи."""
    if not search.matches:
        return DrugResolution(search=search, status="not_found")
    if any(not match.inn or not match.inn.strip() for match in search.matches):
        status = "ambiguous" if search.ambiguous else "missing_inn"
        return DrugResolution(search=search, status=status)

    inns = {" ".join(match.inn.split()).casefold() for match in search.matches}
    if len(inns) != 1:
        return DrugResolution(search=search, status="ambiguous")

    codes = sorted({code for match in search.matches for code in match.atx_codes})
    return DrugResolution(
        search=search, status="resolved", inn=inns.pop(), atx_codes=codes,
    )


def _resolve_name(
    name: str, resolver: DrugResolver, *,
    registrations: RegistrationIndex | None = None, document_id: str | None = None,
) -> DrugResolution:
    search = resolver.search(name)
    result = resolve_matches(search)
    if result.status == "ambiguous":
        return resolve_explicit_iodine(name, registrations) or result
    if result.status != "not_found":
        return result

    key = name_key(name)
    if key in NON_DRUG_NAMES or key in DOCUMENT_NON_DRUG_NAMES.get(document_id, ()):
        return DrugResolution(search=search, status="not_a_drug")
    class_name = DOCUMENT_DRUG_CLASSES.get(document_id, {}).get(key) or DRUG_CLASS_BY_NAME.get(key)
    if class_name:
        return DrugResolution(search=search, status="drug_class", class_name=class_name)
    lookup_name = INN_BY_FORM.get(key)
    if lookup_name:
        candidate = resolve_matches(resolver.search(lookup_name))
        if candidate.status == "not_found" and registrations is not None:
            candidate = registrations.search(lookup_name, inn_only=True)
        # Предложенную форму подтверждает сам справочник.
        if candidate.status == "resolved" and candidate.inn == name_key(lookup_name):
            candidate.lookup_name = lookup_name
            candidate.search.query = name
            return candidate
    if registrations is not None:
        return registrations.search(name)
    return result


@lru_cache(maxsize=4)
def _lookup_index(resolver: DrugResolver, registrations: RegistrationIndex | None) -> dict:
    inns = {name_key(name) for name in resolver.df["inn_norm"].unique() if name}
    if registrations is not None:
        inns.update(registrations.inns)
    names = {(name, name) for name in inns}
    names.update(INN_BY_FORM.items())
    names.update(DRUG_CLASS_BY_NAME.items())
    index = defaultdict(set)
    for written, canonical in names:
        tokens = lookup_tokens(written)
        if tokens:
            index[len(tokens), tokens[0]].add((tokens, canonical))
    return index


def _resolve_with_variants(
    name: str, resolver: DrugResolver, *,
    registrations: RegistrationIndex | None, document_id: str | None,
) -> DrugResolution:
    direct = _resolve_name(name, resolver, registrations=registrations, document_id=document_id)
    if direct.status != "not_found":
        return direct

    index = _lookup_index(resolver, registrations)
    candidates = set()
    for tokens in {lookup_tokens(name), lookup_tokens(name, strip_form=True)} - {()}:
        forms = [case_forms(token) for token in tokens]
        candidates.update(
            canonical
            for first in forms[0]
            for written, canonical in index.get((len(tokens), first), ())
            if all(word in variants for word, variants in zip(written, forms))
        )
    if len({lookup_tokens(canonical) for canonical in candidates}) != 1:
        return direct

    for canonical in sorted(candidates, key=lambda item: ("+" not in item, item)):
        result = _resolve_name(canonical, resolver, registrations=registrations, document_id=document_id)
        if result.status == "resolved" and lookup_tokens(result.inn) == lookup_tokens(canonical):
            result.lookup_name = canonical
        elif result.status != "drug_class" or result.class_name != canonical:
            continue
        result.search.query = name
        return result
    return direct


_ATX_LOOKALIKES = str.maketrans("АВСЕНКМОРТХУ", "ABCEHKMOPTXY")
_ATX_CODE = re.compile(r"[ABCDGHJLMNPRSV](?:[0-9]{2}(?:[A-Z](?:[A-Z](?:[0-9]{2})?)?)?)?")
_ATX_SUFFIX = re.compile(r"\(\s*([A-Za-zА-Яа-я0-9]{1,7})\s*\)\s*[#*†‡®™]*\s*$")


def resolve_drug(
    name: str, resolver: DrugResolver, *,
    registrations: RegistrationIndex | None = None, document_id: str | None = None,
) -> DrugResolution:
    suffix = _ATX_SUFFIX.search(name)
    code = suffix[1].upper().translate(_ATX_LOOKALIKES) if suffix else ""
    if not _ATX_CODE.fullmatch(code):
        return _resolve_with_variants(name, resolver, registrations=registrations, document_id=document_id)

    lookup = name[:suffix.start()].strip()
    candidate = _resolve_with_variants(lookup, resolver, registrations=registrations, document_id=document_id)
    if candidate.status in ("ambiguous", "missing_inn"):
        candidate.search.query = name
        return candidate
    if candidate.status != "resolved" or not any(
        registered.upper().translate(_ATX_LOOKALIKES).startswith(code)
        for registered in candidate.atx_codes
    ):
        return DrugResolution(search=DrugSearchResult(query=name), status="not_found")
    candidate.search.query = name
    candidate.lookup_name = candidate.lookup_name or name_key(lookup)
    return candidate


def update_resolution_status(result: ResolvedClinicalRelation) -> None:
    """Обновляет статус, сохраняя независимые выводы проверки источника."""
    relation = result.relation
    statuses = {drug.status for drug in (result.subject_drug, result.object_drug) if drug is not None}
    if relation.status == "rejected" or "not_a_drug" in statuses:
        relation.status = "rejected"
    elif relation.status == "disputed" or relation.polarity == "uncertain":
        relation.status = "disputed"
    elif statuses == {"resolved"}:
        relation.status = "auto_checked"
    elif "drug_class" in statuses and statuses <= {"resolved", "drug_class"}:
        relation.status = "class_level"
    else:
        relation.status = "unresolved"


def resolve_relation_drugs(
    relation: ClinicalRelation,
    resolver: DrugResolver,
    *,
    registrations: RegistrationIndex | None = None,
) -> ResolvedClinicalRelation:
    """Сопоставляет только лекарства, не создавая клинических связей из ГРЛС.

    Утверждение копируется: исходные названия, цитата, отрицание и условия
    не меняются. Заболевания не сопоставляются через лекарственный реестр.
    """
    relation = relation.model_copy(deep=True)
    document_id = relation.source.document_id
    subject = resolve_drug(
        relation.subject.name, resolver, registrations=registrations, document_id=document_id,
    )
    target = None
    if relation.object.kind == "drug":
        target = resolve_drug(
            relation.object.name, resolver, registrations=registrations, document_id=document_id,
        )

    result = ResolvedClinicalRelation(
        relation=relation, subject_drug=subject, object_drug=target,
    )
    update_resolution_status(result)
    return result
