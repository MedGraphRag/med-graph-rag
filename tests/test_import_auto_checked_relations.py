import json
from copy import deepcopy

import pytest

from src.graph.disease_name_to_icd10 import ICD10Index
from src.graph.import_auto_checked_relations_to_neo4j import prepare_import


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
    aliases.write_text("A00\tСиноним диагноза\n", encoding="utf-8")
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


def test_icd10_aliases_reject_codes_missing_from_loaded_edition(tmp_path):
    icd10 = write_json(tmp_path / "icd10.json", {"nodes": [{"code": "A00", "name": "Диагноз"}]})
    aliases = tmp_path / "aliases.tsv"
    aliases.write_text("A01\tСиноним\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid ICD-10 alias codes"):
        ICD10Index(icd10, aliases)
