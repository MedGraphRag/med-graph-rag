import json
from copy import deepcopy
from hashlib import sha256

import pytest

from src.graph.disease_name_to_icd10 import ICD10Index
from src.graph.import_auto_checked_relations_to_neo4j import prepare_import
from src.graph.manual_icd10_mappings import FIELDS, ManualMappings


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return path


def test_prepare_import_keeps_direct_diagnosis_and_guideline_context_distinct(tmp_path):
    icd10 = write_json(tmp_path / "icd10.json", {"nodes": [
        {"code": "A00", "name": "Точный диагноз"},
        {"code": "A01", "name": "Диагноз документа"},
        {"code": "A02", "name": "Неоднозначное название"},
        {"code": "A03", "name": "Неоднозначное название"},
    ]})
    aliases = tmp_path / "aliases.tsv"
    aliases.write_text("A00\tСиноним диагноза|синдрома\n", encoding="utf-8")
    manifest = write_json(tmp_path / "manifest.json", {"items": [{
        "CodeVersion": "test_1", "Name": "Синтетическая КР", "Mkbs": [{"MkbCode": "A01"}],
    }]})
    source = {"document_id": "test_1", "location": "с. 1", "page_number": 1,
              "quote": "Препарат А противопоказан при синониме диагноза."}
    drug = {"status": "resolved", "inn": "состав+[компонент]", "search": {"query": "Препарат А"}}
    base = {
        "subject_drug": drug,
        "object_drug": None,
        "relation": {
            "subject": {"name": "Препарат А", "kind": "drug"},
            "object": {"name": "Синоним диагноза", "kind": "disease"},
            "source": source, "status": "auto_checked", "polarity": "affirmed",
            "relation_type": "CONTRAINDICATED_FOR", "description": "Ограничение.", "conditions": [],
        },
    }
    unresolved = deepcopy(base)
    unresolved["relation"]["object"]["name"] = "Неоднозначное название"
    unresolved["relation"]["polarity"] = "negated"
    interaction = deepcopy(base)
    interaction["object_drug"] = {**drug, "inn": "вещество б"}
    interaction["relation"].update(
        relation_type="INTERACTS_WITH", object={"name": "Препарат Б", "kind": "drug"},
        description="Меняет действие.",
    )
    record = {"source": source, "polarity": "affirmed", "subject_inn": drug["inn"],
              "object_inn": "вещество б", "description": "Меняет действие.", "conditions": [],
              "result": "supported"}
    altered = deepcopy(interaction)
    altered["relation"]["conditions"] = ["Другое условие"]
    review = write_json(tmp_path / "review.json", {"findings": [record]})
    export = write_json(tmp_path / "assertions.json", [base, unresolved, interaction, altered])

    sources, rows, report = prepare_import(export, ICD10Index(icd10, aliases), manifest, review)

    assert sources[0]["codes"] == ["A01"]
    assert [row["codes"] for row in rows] == [["A00"], [], [], []]
    assert [row["id"] for row in rows] == [f"{report['snapshot']}:{i}" for i in range(1, 5)]
    assert rows[0]["subject_key"] == "name:состав+[компонент]"
    assert rows[0]["properties"]["evidence_review"] == "restriction_wording"
    assert rows[1]["properties"]["polarity"] == "negated"
    assert rows[1]["properties"]["icd10_mapping"] == "ambiguous_name"
    assert rows[2]["properties"]["evidence_review"] == "supported"
    assert rows[3]["properties"]["evidence_review"] == "unreviewed"
    assert report["directly_linked_assertions"] == 1
    assert report["assertions_with_guideline_codes"] == 4
    assert report["unmapped_diseases"] == {"Неоднозначное название": [2]}
    assert report["icd10_mapping_review"] == [{
        "row_number": 2, "name": "Неоднозначное название", "document_id": "test_1", "page_number": 1,
        "method": "ambiguous_name", "candidate_codes": ["A02", "A03"], "quoted_codes": [],
    }]

    explicit = deepcopy(base)
    explicit["relation"]["source"]["quote"] = "Препарат А противопоказан при синониме диагноза (МКБ-10: A00) при тяжёлом течении."
    explicit["relation"]["object"]["name"] = "синониме диагноза"
    explicit["relation"]["conditions"] = ["при тяжёлом течении"]
    explicit_export = write_json(tmp_path / "explicit.json", [explicit])
    _, explicit_rows, explicit_report = prepare_import(explicit_export, ICD10Index(icd10, aliases), manifest, None)

    assert explicit_rows[0]["codes"] == ["A00"]
    assert explicit_rows[0]["properties"]["icd10_mapping"] == "explicit_quote"
    assert explicit_rows[0]["properties"]["conditions"] == ["при тяжёлом течении"]
    assert explicit_report["icd10_mapping_inputs"] == report["icd10_mapping_inputs"]

    abbreviation = deepcopy(base)
    abbreviation["relation"]["source"]["quote"] = "Препарат А противопоказан при ТД."
    abbreviation["relation"]["object"]["name"] = "ТД"
    second_document = deepcopy(abbreviation)
    second_document["relation"]["source"]["document_id"] = "test_2"
    abbreviation_export = write_json(tmp_path / "abbreviations.json", [abbreviation, second_document])
    pages = tmp_path / "pages"
    pages.mkdir()
    prefix = sha256(b"test_1").hexdigest()
    write_json(pages / f"{prefix}_2.json", {"page": {
        "code_version": "test_1", "page_number": 2,
        "text": "Список сокращений\nТД Точный диагноз\nЛС Лекарственное средство",
    }})
    _, abbreviation_rows, abbreviation_report = prepare_import(
        abbreviation_export, ICD10Index(icd10, aliases), manifest, None,
    )

    assert [row["codes"] for row in abbreviation_rows] == [["A00"], []]
    assert abbreviation_rows[0]["properties"]["icd10_mapping"] == "guideline_abbreviation"
    assert abbreviation_rows[0]["properties"]["icd10_expanded_names"] == ["точный диагноз"]
    assert abbreviation_rows[0]["properties"]["icd10_definition_page"] == 2
    assert abbreviation_report["icd10_mapping_inputs"] != report["icd10_mapping_inputs"]

    coded = deepcopy(base)
    coded["relation"]["object"]["name"] = "Диагноз из раздела кодирования"
    coded["relation"]["source"]["quote"] = "Противопоказан при диагнозе из раздела кодирования."
    untouched = deepcopy(coded)
    untouched["relation"]["object"]["name"] = "Диагноз из следующего раздела"
    age = deepcopy(base)
    age["relation"]["source"]["quote"] = "Противопоказанием для назначения при синониме диагноза является детский возраст до 18 лет."
    outcome = deepcopy(base)
    outcome["relation"]["object"]["name"] = "синдрома"
    outcome["relation"]["source"]["quote"] = "Препарат А не рекомендуется из-за риска развития синдрома."
    also_a_target = deepcopy(outcome)
    also_a_target["relation"]["source"]["quote"] += " Препарат противопоказан при наличии синдрома."
    coding_export = write_json(tmp_path / "coding.json", [coded, untouched, age, outcome, also_a_target])
    write_json(pages / f"{prefix}_3.json", {"page": {
        "code_version": "test_1", "page_number": 3,
        "text": "1.4 Особенности кодирования заболевания\nA02 — Диагноз из раздела кодирования\n"
                "1.5 Классификация\nA03 — Диагноз из следующего раздела",
    }})
    _, coding_rows, _ = prepare_import(coding_export, ICD10Index(icd10, aliases), manifest, None)

    assert [row["codes"] for row in coding_rows] == [["A02"], [], [], [], ["A00"]]
    assert coding_rows[0]["properties"]["icd10_mapping"] == "guideline_coding"
    assert coding_rows[0]["properties"]["icd10_coding_page"] == 3
    assert coding_rows[2]["properties"]["evidence_review"] == "condition_in_quote"
    assert coding_rows[2]["properties"]["icd10_candidates"] == ["A00"]
    assert coding_rows[3]["properties"]["icd10_mapping"] == "outcome_in_quote"
    assert coding_rows[3]["properties"]["icd10_candidates"] == ["A00"]

    manual = tmp_path / "manual.tsv"
    manual.write_text("\t".join(FIELDS) + "\n"
                      "first\ttest_1\tТД\tA02\tОбоснование A02\tКР, стр. 2\t1\tfalse\n"
                      "second\ttest_1\tТД\tA03\tОбоснование A03\tКР, стр. 3\t1\ttrue\n", encoding="utf-8")
    index = ICD10Index(icd10, aliases)
    _, manual_rows, manual_report = prepare_import(
        abbreviation_export, index, manifest, None, manual_mappings=ManualMappings(manual, set(index.names)),
    )
    assert manual_rows[0]["properties"]["icd10_mapping"] == "manual_review"
    assert manual_rows[0]["targets"] == [
        {"code": "A02", "properties": {"method": "manual_review", "rule_id": "first",
                                       "mapping_reason": "Обоснование A02", "evidence_ref": "КР, стр. 2",
                                       "requires_context": False}},
        {"code": "A03", "properties": {"method": "manual_review", "rule_id": "second",
                                       "mapping_reason": "Обоснование A03", "evidence_ref": "КР, стр. 3",
                                       "requires_context": True}},
    ]
    assert manual_rows[1]["targets"] == []
    assert manual_report["manual_icd10_links"] == 2


def test_icd10_aliases_reject_codes_missing_from_loaded_edition(tmp_path):
    icd10 = write_json(tmp_path / "icd10.json", {"nodes": [{"code": "A00", "name": "Диагноз"}]})
    aliases = tmp_path / "aliases.tsv"
    aliases.write_text("A01\tСиноним\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid ICD-10 alias codes"):
        ICD10Index(icd10, aliases)
