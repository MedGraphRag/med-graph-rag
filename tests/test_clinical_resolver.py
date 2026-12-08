"""Сопоставление на небольшом вымышленном справочнике ГРЛС."""

import polars as pl
import pytest

from src.nlp.clinical_relations import ClinicalRelation
from src.nlp.clinical_resolver import (
    RegistrationIndex,
    resolve_drug,
    resolve_explicit_iodine,
    resolve_relation_drugs,
)
from src.nlp.grls_resolver import DrugResolver


@pytest.fixture
def resolver(tmp_path):
    data = pl.DataFrame({
        "trade_name_norm": [
            "препарат а", "препарат а", "препарат б", "общее название",
            "общее название", "без мнн", "комбинация а", "другой бренд", "верапамил",
            "винпоцетин", "декстроза", "ивакафтор + лумакафтор",
        ],
        "inn_norm": [
            "вещество а", "вещество а", "вещество б", "вещество в",
            "вещество г", "", "вещество а + вещество б", "вещество а", "верапамил",
            "винпоцетин", "декстроза", "ивакафтор + лумакафтор",
        ],
        "atx_code": [["TEST01"], ["TEST02"], ["TEST03"], ["TEST04"],
                     ["TEST05"], [], ["TEST06"], ["TEST07"], ["TEST08"], ["N06BX18"], [], ["R07AX30"]],
    })
    path = tmp_path / "drugs.parquet"
    data.write_parquet(path)
    return DrugResolver(path)


@pytest.fixture
def relation():
    return ClinicalRelation.model_validate({
        "subject": {"name": "Препарат А", "kind": "drug"},
        "object": {"name": "заболевании Б", "kind": "disease"},
        "relation_type": "CONTRAINDICATED_FOR",
        "polarity": "negated",
        "conditions": ["при условии В"],
        "description": "Вымышленное утверждение для теста",
        "source": {
            "document_id": "synthetic-example",
            "location": "Страница 2, учебный раздел",
            "page_number": 2,
            "quote": "Препарат А не противопоказан при заболевании Б при условии В.",
        },
        "status": "unresolved",
    })


def test_resolves_name_and_preserves_all_atx_codes(resolver):
    result = resolve_drug("Препарат А", resolver)

    assert result.status == "resolved"
    assert result.inn == "вещество а"
    assert result.atx_codes == ["TEST01", "TEST02"]
    assert len(result.search.matches) == 2


def test_resolves_different_brands_sharing_a_single_inn(resolver):
    result = resolve_drug("вещество а", resolver)

    assert result.search.ambiguous
    assert result.status == "resolved"
    assert result.atx_codes == ["TEST01", "TEST02", "TEST07"]


def test_resolves_reviewed_inflection_without_changing_query(resolver):
    result = resolve_drug("верапамила**", resolver)

    assert result.status == "resolved"
    assert result.search.query == "верапамила**"
    assert result.lookup_name == result.inn == "верапамил"


@pytest.mark.parametrize("code", ["N", "N06", "N06B", "N06BX", "n06bx18", "N06ВХ18"])
def test_checks_atx_suffix_after_resolving_the_inflected_name(resolver, code):
    query = f"винпоцетина** ({code})"
    result = resolve_drug(query, resolver)

    assert result.status == "resolved"
    assert result.search.query == query
    assert result.lookup_name == result.inn == "винпоцетин"
    assert result.atx_codes == ["N06BX18"]


@pytest.mark.parametrize("code", ["B", "В01АВ", "B01AF01"])
def test_rejects_an_atx_suffix_that_conflicts_with_the_found_inn(resolver, code):
    assert resolve_drug(f"винпоцетина** ({code})", resolver).status == "not_found"


def test_recognizes_class_with_spaces_around_hyphen(resolver, relation):
    raw_name = "Бета - адреноблокаторы"
    relation.subject.name = raw_name
    result = resolve_relation_drugs(relation, resolver)

    assert result.relation.subject.name == raw_name
    assert result.subject_drug.class_name == "бета-адреноблокаторы"
    assert result.relation.status == "class_level"


@pytest.mark.parametrize(("query", "inn"), [
    ("растворами декстрозы**", "декстроза"),
    ("препаратами винпоцетина** (N06BX)", "винпоцетин"),
    ("препарата декстроза", "декстроза"),
    ("декстрозы (раствора)", "декстроза"),
    ("ивакафтора и лумакафтора**", "ивакафтор + лумакафтор"),
    ("ивакафтора+лумакафтора", "ивакафтор + лумакафтор"),
])
def test_resolves_form_and_composition_by_existing_inn(resolver, query, inn):
    result = resolve_drug(query, resolver)
    assert result.search.query == query
    assert result.status == "resolved"
    assert result.lookup_name == result.inn == inn


@pytest.mark.parametrize("query", [
    "ивакафтора или лумакафтора",
    "ивакафтора и винпоцетина",
    "ивакафтора и лумакафтора и декстрозы",
])
def test_recognizes_only_the_complete_registered_composition(resolver, query):
    assert resolve_drug(query, resolver).status == "not_found"


@pytest.mark.parametrize(("query", "canonical"), [
    ("аминогликозидами", "аминогликозиды"),
    ("инсулинов", "инсулины"),
    ("органическими нитратами", "органические нитраты"),
])
def test_recognizes_inflected_classes(resolver, query, canonical):
    result = resolve_drug(query, resolver)
    assert (result.status, result.class_name, result.inn) == ("drug_class", canonical, None)


def test_recognizes_a_class_without_expanding_it_to_drugs(resolver, relation):
    relation.subject.name = "иАПФ"
    result = resolve_relation_drugs(relation, resolver)

    assert result.subject_drug.status == "drug_class"
    assert result.subject_drug.class_name == "ингибиторы АПФ"
    assert result.subject_drug.inn is None
    assert result.relation.status == "class_level"


@pytest.mark.parametrize(("subject_status", "partner", "expected"), [
    ("unresolved", "Препарат Б", "class_level"),
    ("unresolved", "Неизвестный препарат", "unresolved"),
    ("disputed", "Препарат Б", "disputed"),
])
def test_class_status_requires_the_other_participant_and_checked_evidence(
    resolver, relation, subject_status, partner, expected,
):
    relation.subject.name = "статины"
    relation.object.kind = "drug"
    relation.object.name = partner
    relation.relation_type = "INTERACTS_WITH"
    relation.status = subject_status

    assert resolve_relation_drugs(relation, resolver).relation.status == expected


def test_abbreviations_apply_only_to_their_verified_document(resolver):
    assert resolve_drug("ББ", resolver).status == "not_found"
    assert resolve_drug("ББ", resolver, document_id="62_3").class_name == "бета-адреноблокаторы"
    assert resolve_drug("ИТТ", resolver, document_id="524_3").status == "not_a_drug"


@pytest.fixture
def registrations(tmp_path):
    rows = [
        ("Пример регистрации", "новое вещество", [], "ТЕСТ-01"),
        ("Запись без МНН", "~", [], "ТЕСТ-02"),
        ("натрия йодид, 131-I", "натрия йодид (131I)", ["TEST03"], "ТЕСТ-03"),
        ("натрия йодид", "натрия йодид [131I]", ["TEST04"], "ТЕСТ-04"),
        ("натрия йодид, 125I", "натрия йодид (131I)", ["TEST05"], "ТЕСТ-05"),
    ]
    path = tmp_path / "registrations.parquet"
    data = pl.DataFrame(rows, orient="row", schema={
        "commercial_name": pl.String,
        "mnn_name": pl.String,
        "atx_codes": pl.List(pl.String),
        "ru_number": pl.String,
    }).with_columns(
        pl.col("commercial_name").alias("commercial_name_raw"),
        pl.col("mnn_name").alias("mnn_name_raw"),
    )
    data.write_parquet(path)
    return RegistrationIndex(path)


def test_registration_fallback_preserves_source_and_requires_inn(resolver, registrations):
    result = resolve_drug("Пример регистрации**", resolver, registrations=registrations)
    assert result.status == "resolved"
    assert result.search.query == "Пример регистрации**"
    assert result.inn == "новое вещество"
    assert result.registration_numbers == ["ТЕСТ-01"]
    assert result.atx_codes == []
    assert resolve_drug("Запись без МНН", resolver, registrations=registrations).status == "missing_inn"


def test_explicit_isotope_uses_consistent_registrations_only(registrations):
    result = resolve_explicit_iodine("натрия йодид [131I]", registrations)
    assert result.status == "resolved"
    assert result.inn == "натрия йодид [131i]"
    assert result.atx_codes == ["TEST03", "TEST04"]
    assert result.registration_numbers == ["ТЕСТ-03", "ТЕСТ-04"]
    assert resolve_explicit_iodine("натрия йодид", registrations) is None


def test_rejects_a_non_drug_participant(resolver, relation):
    relation.subject.name = "физических тренировок"
    result = resolve_relation_drugs(relation, resolver)

    assert result.subject_drug.status == "not_a_drug"
    assert result.relation.status == "rejected"


@pytest.mark.parametrize("name, status", [
    ("неизвестный препарат", "not_found"),
    ("общее название", "ambiguous"),
    ("без мнн", "missing_inn"),
])
def test_does_not_choose_an_unresolved_name(resolver, name, status):
    result = resolve_drug(name, resolver)

    assert result.status == status
    assert result.inn is None
    assert result.atx_codes == []
    if status == "ambiguous":
        assert len(result.search.matches) == 2


def test_keeps_combination_as_one_inn(resolver):
    result = resolve_drug("комбинация а", resolver)

    assert result.inn == "вещество а + вещество б"


def test_preserves_clinical_statement_and_does_not_change_input(resolver, relation):
    original = relation.model_dump()
    result = resolve_relation_drugs(relation, resolver)

    assert relation.model_dump() == original
    assert result.relation.status == "auto_checked"
    assert result.relation.model_dump(exclude={"status"}) == relation.model_dump(
        exclude={"status"},
    )
    assert result.subject_drug.inn == "вещество а"
    assert result.object_drug is None  # Заболевание не ищется в ГРЛС.


@pytest.mark.parametrize("second_name, expected_status", [
    ("Препарат Б", "auto_checked"),
    ("общее название", "unresolved"),
    ("неизвестный препарат", "unresolved"),
])
def test_resolves_both_drugs_in_interaction(resolver, relation, second_name, expected_status):
    relation.relation_type = "INTERACTS_WITH"
    relation.object.kind = "drug"
    relation.object.name = second_name

    result = resolve_relation_drugs(relation, resolver)

    assert result.relation.status == expected_status
    assert result.object_drug.search.query == second_name
    if expected_status == "auto_checked":
        assert result.object_drug.inn == "вещество б"
    else:
        assert result.object_drug.inn is None


@pytest.mark.parametrize("status", ["disputed", "rejected"])
def test_resolution_does_not_promote_disputed_or_rejected_statement(resolver, relation, status):
    relation.status = status

    result = resolve_relation_drugs(relation, resolver)

    assert result.subject_drug.status == "resolved"
    assert result.relation.status == status


def test_unresolved_first_drug_keeps_relation_unresolved(resolver, relation):
    relation.subject.name = "общее название"

    result = resolve_relation_drugs(relation, resolver)

    assert result.relation.status == "unresolved"
    assert result.subject_drug.status == "ambiguous"


def test_uncertain_statement_stays_disputed_after_name_resolution(resolver, relation):
    relation.polarity = "uncertain"

    result = resolve_relation_drugs(relation, resolver)

    assert result.relation.status == "disputed"
