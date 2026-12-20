import gzip
import json

import pytest

from src.graph.disease_name_to_icd10 import ICD10Index, ICD10Resolution


@pytest.fixture
def index(tmp_path):
    catalogue = tmp_path / "icd10.json"
    catalogue.write_text(json.dumps({"nodes": [
        {"code": "C88.0", "name": "Макроглобулинемия Вальденстрема"},
        {"code": "E84", "name": "Кистозный фиброз"},
        {"code": "I10", "name": "Диагноз А"},
        {"code": "I11", "name": "Диагноз Б"},
        {"code": "I12.0", "name": "Другой диагноз"},
        {"code": "J45", "name": "Бронхиальная астма"},
        {"code": "X01", "name": "Синтетическое расстройство"},
        {"code": "X02", "name": "Синтетические расстройства"},
    ]}), encoding="utf-8")
    aliases = tmp_path / "aliases.tsv"
    aliases.write_text("E84\tМВ\t372_3\nC88.0\tМВ\t827_1\nI10\tДиагнозом А\n", encoding="utf-8")
    return ICD10Index(catalogue, aliases)


def test_same_alias_can_resolve_differently_in_two_guideline_versions(index):
    assert index.resolve_disease("МВ", document_id="372_3") == ICD10Resolution("contextual_alias", ("E84",))
    assert index.resolve_disease("мв", document_id="827_1") == ICD10Resolution("contextual_alias", ("C88.0",))
    assert index.resolve_disease("МВ", document_id="827_2") == ICD10Resolution(
        "context_required", candidates=("C88.0", "E84"),
    )
    assert index.resolve_disease("МВ", document_id="827_2", definitions={"макроглобулинемия вальденстрема": 4}) == (
        ICD10Resolution("guideline_abbreviation", ("C88.0",),
                        expanded_names=("макроглобулинемия вальденстрема",), definition_page=4)
    )


def test_alias_cannot_be_both_global_and_document_scoped(tmp_path):
    catalogue = tmp_path / "icd10.json"
    catalogue.write_text('{"nodes":[{"code":"E84","name":"Кистозный фиброз"}]}', encoding="utf-8")
    aliases = tmp_path / "aliases.tsv"
    aliases.write_text("E84\tМВ\t372_3\nE84\tМВ\n", encoding="utf-8")

    with pytest.raises(ValueError, match="overlapping ICD-10 alias"):
        ICD10Index(catalogue, aliases)


def test_inflected_matching_preserves_qualifiers_and_reports_collisions(index):
    assert index.resolve_disease("бронхиальной астмой") == ICD10Resolution("inflected_name", ("J45",))
    assert index.resolve_disease("тяжёлой бронхиальной астмой").codes == ()
    assert index.resolve_disease("синтетических расстройств") == ICD10Resolution(
        "ambiguous_inflection", candidates=("X01", "X02"),
    )


def test_conflicting_guideline_definitions_are_not_automatically_linked(index):
    match = index.resolve_disease("БА", definitions={"бронхиальная астма": 2, "другой диагноз": 7})
    assert match.method == "ambiguous_abbreviation"
    assert match.codes == ()
    assert match.candidates == ("I12.0", "J45")


@pytest.mark.parametrize("name,quote,code", [
    ("диагнозом А", "Противопоказан пациентам с диагнозом А (код МКБ‑10: I10).", "I10"),
    ("болезнь Б", "Болезнь Б — МКБ-10: С88.0.", "C88.0"),
    ("болезнь В (МКБ-10 I12.0)", "Болезнь В — код по МКБ-10: I12.0.", "I12.0"),
])
def test_explicit_code_is_attached_to_the_target_mention(index, name, quote, code):
    assert index.resolve_disease(name, quote=quote) == ICD10Resolution(
        "explicit_quote", codes=(code,), quoted_codes=(code,),
    )


@pytest.mark.parametrize("quote", [
    "Диагноз В. Другой диагноз (МКБ-10 I12.0).",
    "При тяжёлом диагнозе В (МКБ-10 I12.0).",
    "МКБ-10 I12.0. Противопоказание при диагнозе В.",
    "Диагноз В (код АТХ: I10).",
])
def test_nearby_or_unrelated_code_does_not_create_mapping(index, quote):
    assert index.resolve_disease("диагнозе В" if "диагнозе" in quote else "Диагноз В", quote=quote).codes == ()


@pytest.mark.parametrize("name,quote,method,candidates,quoted_codes", [
    ("Диагноз В", "Диагноз В (I10)", "unverified_quote_code", ("I10",), ("I10",)),
    ("Диагноз В", "Диагноз В (МКБ-10: I11, I10)", "ambiguous_quote_code", ("I10", "I11"), ("I10", "I11")),
    ("Диагноз В", "Диагноз В — МКБ-10: I11 или I12.0.", "ambiguous_quote_code", ("I11", "I12.0"), ("I11", "I12.0")),
    ("Диагноз А", "Диагноз А (МКБ-10: I11)", "conflicting_quote_code", ("I10", "I11"), ("I11",)),
    ("Диагноз А", "Диагноз А (МКБ-10: Z99.9)", "unknown_quote_code", ("I10",), ("Z99.9",)),
])
def test_ambiguous_evidence_is_reported_without_graph_codes(index, name, quote, method, candidates, quoted_codes):
    assert index.resolve_disease(name, quote=quote) == ICD10Resolution(
        method, candidates=candidates, quoted_codes=quoted_codes,
    )


@pytest.mark.parametrize("name", ["детям до 3 лет", "рСКФ < 30 мл/мин/1,73 м2", "в форме капсул 100 мг"])
def test_condition_is_not_treated_as_its_own_disease(index, name):
    assert index.resolve_disease(name, quote=f"{name} (МКБ-10: I10)") == ICD10Resolution("condition_only")


def test_official_index_matches_full_terms_and_preserves_ambiguity(tmp_path):
    catalogue = tmp_path / "icd10.json"
    catalogue.write_text(json.dumps({"nodes": [
        {"code": "A00", "name": "Точное название из рубрикатора"},
        {"code": "A01", "name": "Другое название"},
    ]}), encoding="utf-8")
    aliases = tmp_path / "aliases.tsv"
    aliases.write_text("A00 A01\tболезнь в анамнезе\t\treview\n", encoding="utf-8")
    alphabetical = tmp_path / "index.json.gz"
    alphabetical.write_bytes(gzip.compress(json.dumps({"version": 503, "entries": [
        ["1", "Гастрит, острый", "A00"],
        ["2", "Неоднозначная болезнь", "A00"],
        ["3", "Неоднозначная болезнь", "A01"],
        ["4", "Болезнь в анамнезе", "A01"],
        ["5", "Отсутствующее в каталоге состояние", "Z00"],
    ]}).encode()))
    lookup = ICD10Index(catalogue, aliases, alphabetical)

    assert lookup.resolve_disease("острым гастритом") == ICD10Resolution(
        "alphabetical_index", ("A00",), index_entries=("1",),
    )
    assert lookup.resolve_disease("острым гастритом с кровотечением").codes == ()
    assert lookup.resolve_disease("Пациентам с острым гастритом").codes == ("A00",)
    assert lookup.resolve_disease("Пациентам без острого гастрита").codes == ()
    assert lookup.resolve_disease("Неоднозначная болезнь").candidates == ("A00", "A01")
    assert lookup.resolve_disease("Болезнь в анамнезе").codes == ()
    assert lookup.resolve_disease("Болезнь в анамнезе").candidates == ("A00", "A01")
    assert lookup.resolve_disease("Отсутствующее в каталоге состояние").method == "index_code_not_in_catalogue"
