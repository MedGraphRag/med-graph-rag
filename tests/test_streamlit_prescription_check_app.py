"""Test the Streamlit prescription form with a mocked Neo4j checker."""

from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import Mock, call

import httpx
import polars as pl
import pytest
import streamlit as st
from neo4j.exceptions import ClientError, ServiceUnavailable
from pydantic import SecretStr, ValidationError
from streamlit.testing.v1 import AppTest

from src.agents import combined_verdict, prescription_workflow, verdict
from src.graph import grls_dictionary
from src.graph.prescription_checker import (
    AutoCheckedContraindication,
    AutoCheckedInteraction,
    ConfirmedContraindication,
    DrugDiseaseNameCheckResult,
    DrugDrugNameCheckResult,
)
from src.nlp.grls_resolver import DrugMatch, DrugSearchResult


APP_PATH = Path(__file__).resolve().parents[1] / "src/ui/app.py"


@pytest.fixture
def form(monkeypatch, tmp_path):
    """Create a test app with fake graph data and a small drug dictionary."""
    from src.config import settings

    monkeypatch.setattr(settings, "openrouter_api_key", None)
    st.cache_data.clear()
    dictionary = tmp_path / "grls.parquet"
    pl.DataFrame({
        "trade_name_norm": ["Торговый А", "Торговый Б", "Без связей"],
        "inn_norm": ["test-a", "test-b", "test-unlinked"],
        "atx_code": [["A01"], ["B01"], ["C01"]],
    }).write_parquet(dictionary)
    monkeypatch.setattr(grls_dictionary, "DEFAULT_DICTIONARY", dictionary)

    checker = Mock()
    checker.checkable_links.return_value = [
        {"inn": "test-a", "other_inn": None, "icd10_code": "Z99.8", "icd10_name": "Диагноз А"},
        {"inn": "test-b", "other_inn": None, "icd10_code": "Z99.9", "icd10_name": "Диагноз Б"},
        {"inn": "test-a", "other_inn": "test-b", "icd10_code": None, "icd10_name": None},
        {"inn": "test-c", "other_inn": "test-d", "icd10_code": None, "icd10_name": None},
    ]
    checker.check_drug_drug.return_value = DrugDrugNameCheckResult(
        first_drug_search=DrugSearchResult(query="test-a"),
        second_drug_search=DrugSearchResult(query="test-b"),
    )
    monkeypatch.setattr(
        prescription_workflow, "local_prescription_checker",
        lambda: nullcontext(checker),
    )
    app = AppTest.from_file(str(APP_PATH)).run()
    assert not app.exception
    assert not app.radio
    assert {widget.key for widget in app.multiselect} == {"medications", "diagnoses"}
    checker.checkable_links.assert_called_once_with()
    checker.check_drug_disease.assert_not_called()
    checker.check_drug_drug.assert_not_called()
    return app, checker


def submit(app, drug_name="Препарат А", code="Z99.9"):
    """Fill in the form and submit a prescription check."""
    app.multiselect(key="medications").set_value([drug_name] if drug_name else [])
    app.multiselect(key="diagnoses").set_value([code] if code else [])
    app.button[0].click().run()
    assert not app.exception


def test_suggestions_follow_links_in_neo4j_without_resetting_selected_values(form):
    """Filter suggestions by graph relations without losing selected options."""
    app, checker = form
    medications = app.multiselect(key="medications")
    assert "Без связей (МНН: test-unlinked)" not in medications.options
    assert "test-c" in medications.options
    assert app.multiselect(key="diagnoses").options == ["Z99.8 — Диагноз А", "Z99.9 — Диагноз Б"]

    medications.set_value(["Торговый А (МНН: test-a)"]).run()
    assert not app.exception
    assert app.multiselect(key="diagnoses").options == ["Z99.8 — Диагноз А"]
    medications = app.multiselect(key="medications")
    assert medications.value == ["Торговый А (МНН: test-a)"]
    assert medications.options == [
        "test-b", "Торговый А (МНН: test-a)", "Торговый Б (МНН: test-b)",
    ]

    medications.set_value([]).run()
    app.multiselect(key="diagnoses").set_value(["Z99.9 — Диагноз Б"]).run()
    assert app.multiselect(key="medications").options == ["test-b", "Торговый Б (МНН: test-b)"]
    checker.check_drug_disease.assert_not_called()
    checker.check_drug_drug.assert_not_called()


def test_form_shows_both_evidence_statuses_and_original_citations(form):
    """Display confirmed and auto-checked relations with their original citations."""
    app, checker = form
    confirmed = ConfirmedContraindication(
        drug_inn="test-a", icd10_code="Z99.9",
        source={"document_id": "test-1", "location": "Страница 7", "quote": "Первая цитата."},
    )
    auto_checked = AutoCheckedContraindication(
        drug_inn="test-a", icd10_code="Z99.9",
        source={
            "document_id": "test-2", "location": "Страница 12, раздел 3",
            "quote": "Вторая #цитата**.\nПродолжение цитаты.",
        },
        conditions=("Тестовое условие.",), assertion_id="test-export:1",
        disease_name="Тестовый диагноз", mapping_method="curated_alias",
        description="Тестовое описание.",
    )
    checker.check_drug_disease.return_value = DrugDiseaseNameCheckResult(
        drug_search=DrugSearchResult(query="Препарат А"),
        matches=(confirmed,), auto_checked_matches=(auto_checked,),
    )

    submit(app, drug_name="  Препарат А  ", code=" z99.9 ")

    checker.check_drug_disease.assert_called_once_with("Препарат А", "Z99.9")
    checker.check_drug_drug.assert_not_called()
    labels = [element.value for element in app.markdown]
    assert "**Подтверждённая связь**" in labels
    assert "**Автоматически проверенное утверждение**" in labels
    texts = [element.value for element in app.text]
    assert "Документ test-1 · Страница 7" in texts
    assert "Документ test-2 · Страница 12, раздел 3" in texts
    assert confirmed.source.quote in texts
    assert auto_checked.source.quote in texts
    assert "Вторая цитата. Продолжение цитаты." in texts
    assert "**Цитата**" in labels
    assert "**Цитата (для чтения)**" not in labels
    assert not any("Справочные обозначения КР скрыты" in item.value for item in app.caption)
    assert len(app.get("expander")) >= 2
    assert "Тестовое условие." in texts


def test_form_checks_each_selected_medication_and_diagnosis(form):
    """Check every combination of selected medications and diagnoses."""
    app, checker = form
    checker.check_drug_disease.return_value = DrugDiseaseNameCheckResult(
        drug_search=DrugSearchResult(query="test-a"),
    )
    app.multiselect(key="medications").set_value(["Торговый А (МНН: test-a)", "Торговый Б (МНН: test-b)"])
    app.multiselect(key="diagnoses").set_value(["Z99.8 — Диагноз А", "Z99.9 — Диагноз Б"])
    app.button[0].click().run()

    assert not app.exception
    assert checker.check_drug_disease.call_args_list == [
        call("test-a", "Z99.8"), call("test-a", "Z99.9"),
        call("test-b", "Z99.8"), call("test-b", "Z99.9"),
    ]
    checker.check_drug_drug.assert_called_once_with("test-a", "test-b")
    assert len(app.info) == 1
    assert any("Пар без данных — 5." in item.value for item in app.caption)
    assert not app.text
    assert not {"**Связи с диагнозами**", "**Взаимодействия препаратов**"} & {m.value for m in app.markdown}


def test_existing_form_checks_interactions_without_diagnoses(form):
    """Allow drug interaction checks without selecting a diagnosis."""
    app, checker = form
    assert [heading.value for heading in app.subheader] == ["Клинический ввод", "Результаты проверки"]
    assert not app.sidebar.markdown
    interaction = AutoCheckedInteraction(
        first_drug_inn="test-a", second_drug_inn="test-b",
        description="Тестовое описание взаимодействия.",
        source={"document_id": "test-3", "location": "Страница 19", "quote": "Цитата о взаимодействии."},
        conditions=("Тестовое условие взаимодействия.",), assertion_id="test-export:2",
    )
    checker.check_drug_drug.return_value.auto_checked_matches = (interaction,)
    app.multiselect(key="medications").set_value(["Торговый А (МНН: test-a)", "Торговый Б (МНН: test-b)"])
    app.button[0].click().run()

    assert not app.exception
    assert not app.code
    assert "**Разбор DrugResolver:**" not in [item.value for item in app.markdown]
    checker.check_drug_drug.assert_called_once_with("test-a", "test-b")
    checker.check_drug_disease.assert_not_called()
    assert "**Взаимодействия препаратов**" in [item.value for item in app.markdown]
    texts = [item.value for item in app.text]
    assert "МНН: test-a + test-b" in texts
    assert "Документ test-3 · Страница 19" in texts
    assert interaction.description in texts
    assert interaction.source.quote in texts
    assert interaction.conditions[0] in texts


def test_form_checks_each_unordered_drug_pair_once(form):
    """Check each drug pair once, regardless of its order."""
    app, checker = form
    app.multiselect(key="medications").set_value([
        "Торговый А (МНН: test-a)", "Торговый Б (МНН: test-b)", "Препарат В",
    ])
    app.button[0].click().run()

    assert not app.exception
    assert checker.check_drug_drug.call_args_list == [
        call("test-a", "test-b"), call("test-a", "Препарат В"), call("test-b", "Препарат В"),
    ]
    checker.check_drug_disease.assert_not_called()


def test_form_names_ambiguous_second_drug(form):
    """Show alternatives when the second drug name is ambiguous."""
    app, checker = form
    checker.check_drug_drug.return_value = DrugDrugNameCheckResult(
        first_drug_search=DrugSearchResult(query="test-a"),
        second_drug_search=DrugSearchResult(
            query="Препарат Б", ambiguous=True,
            matches=[DrugMatch(trade_name="Вариант Б", inn="test-b")],
        ),
    )
    app.multiselect(key="medications").set_value(["Торговый А (МНН: test-a)", "Препарат Б"])
    app.button[0].click().run()

    assert not app.exception
    assert any("Уточните препарат" in item.value for item in app.warning)
    assert "Варианты для Препарат Б" in [item.value for item in app.text]
    assert "Вариант Б · МНН test-b" in [item.value for item in app.text]


def test_form_offers_distinct_alternatives_for_ambiguous_drug(form):
    """Remove duplicate suggestions for an ambiguous drug name."""
    app, checker = form
    first = DrugMatch(trade_name="Вариант А", inn="test-a")
    checker.check_drug_disease.return_value = DrugDiseaseNameCheckResult(
        drug_search=DrugSearchResult(
            query="Препарат А", ambiguous=True, matches=[
                first, first, DrugMatch(trade_name="Вариант Б", inn="test-b"),
            ],
        ),
    )

    submit(app)

    assert any("Уточните препарат" in item.value for item in app.warning)
    assert not app.info
    assert [element.value for element in app.text] == [
        "Варианты для Препарат А", "Вариант А · МНН test-a", "Вариант Б · МНН test-b",
    ]


def test_form_distinguishes_empty_result_from_connection_failure(form):
    """Show different messages for missing relations and database errors."""
    app, checker = form
    checker.check_drug_disease.return_value = DrugDiseaseNameCheckResult(
        drug_search=DrugSearchResult(query="Препарат А"),
    )
    submit(app)
    assert len(app.info) == 1 and "связи для проверенных пар не найдены" in app.info[0].value
    assert not app.error

    checker.check_drug_disease.side_effect = ServiceUnavailable("internal-db-address")
    submit(app)
    assert app.error[0].value.startswith("Проверку выполнить не удалось.")
    assert "internal-db-address" not in app.error[0].value
    assert not app.info


def test_form_opens_even_when_catalog_cannot_be_loaded(form):
    app, checker = form
    st.cache_data.clear()
    checker.checkable_links.side_effect = ServiceUnavailable("internal-db-address")

    app.run()

    assert not app.exception
    assert app.title[0].value == "Система верификации клинических данных"
    assert any("Подсказки Neo4j недоступны" in item.value for item in app.warning)
    assert app.multiselect(key="medications").options == []
    assert app.multiselect(key="diagnoses").options == []
    assert all("internal-db-address" not in item.value for item in app.warning)


def test_form_reports_validation_error_without_exposing_raw_values(form):
    app, checker = form
    with pytest.raises(ValidationError) as error:
        ConfirmedContraindication.model_validate({
            "drug_inn": "test-a", "icd10_code": "Z99.9",
            "source": {"document_id": "test-1", "location": "internal-db-address", "quote": None},
        })
    checker.check_drug_disease.side_effect = error.value

    submit(app)

    assert "Данные не прошли проверку формата" in app.error[0].value
    assert "ConfirmedContraindication" in app.error[0].value
    assert "source.quote (string_type)" in app.error[0].value
    assert "internal-db-address" not in app.error[0].value
    assert not app.info


def test_form_reports_neo4j_query_error_separately(form):
    app, checker = form
    checker.check_drug_disease.side_effect = ClientError("internal-db-address")

    submit(app)

    assert "Neo4j вернул ошибку запроса" in app.error[0].value
    assert "internal-db-address" not in app.error[0].value


@pytest.mark.parametrize(
    ("drug_name", "warning"),
    [("  ", "Выберите хотя бы один препарат."), ("Препарат А", "Добавьте второй препарат или укажите код МКБ‑10.")],
)
def test_form_requires_a_checkable_pair(form, drug_name, warning):
    """Do not query Neo4j until the user supplies a valid pair."""
    app, checker = form

    submit(app, drug_name=drug_name, code="")

    assert any(item.value == warning for item in app.warning)
    checker.check_drug_disease.assert_not_called()
    checker.check_drug_drug.assert_not_called()


def test_openrouter_only_receives_matches_and_preserves_sources_on_error(form, monkeypatch):
    """Send only matched evidence to models and keep graph sources on API errors."""
    from src.config import settings

    app, checker = form
    monkeypatch.setattr(settings, "openrouter_api_key", SecretStr("fake"))
    request = Mock(side_effect=lambda entries, model, key, **kwargs: verdict.Run(
        model=model, seconds=0.1, error="OpenRouter HTTP 429",
    ))
    monkeypatch.setattr(combined_verdict, "request_combined_verdict", request)
    checker.check_drug_disease.return_value = DrugDiseaseNameCheckResult(
        drug_search=DrugSearchResult(query="Произвольный ввод"),
    )
    submit(app, drug_name="Произвольный ввод")
    request.assert_not_called()
    checker.check_drug_disease.return_value.matches = (ConfirmedContraindication(
        drug_inn="test-a", icd10_code="Z99.9", conditions=("Условие",),
        source={"document_id": "test", "location": "Страница 7", "quote": "Оригинал цитаты."},
    ),)
    submit(app, drug_name="Произвольный ввод")
    assert request.call_count == 3
    first, second, third = request.call_args_list
    assert first.args[0] == second.args[0] == third.args[0]
    source, = first.args[0]
    assert source.status == "confirmed" and source.conditions == ["Условие"]
    assert "Произвольный ввод" not in source.model_dump_json()
    assert not app.warning
    assert any("Составлен по источникам графа" in item.value for item in app.caption)
    assert source.quote in [item.value for item in app.text]


def test_incomplete_openrouter_response_keeps_all_graph_sources(form, monkeypatch):
    from src.config import settings

    app, checker = form
    monkeypatch.setattr(settings, "openrouter_api_key", SecretStr("fake"))
    first = ConfirmedContraindication(
        drug_inn="test-a", icd10_code="Z99.9",
        source={"document_id": "test-1", "location": "Страница 7", "quote": "Первая тестовая цитата."},
    )
    second = first.model_copy(update={"source": first.source.model_copy(update={
        "document_id": "test-2", "quote": "Вторая тестовая цитата.",
    })})
    checker.check_drug_disease.return_value = DrugDiseaseNameCheckResult(
        drug_search=DrugSearchResult(query="test-a"), matches=(first, second),
    )
    content = json.dumps(structured([1], "Тестовое объяснение."))
    response = httpx.Response(200, request=httpx.Request("POST", verdict.ENDPOINT), json={
        "choices": [{"message": {"content": content}}],
    })
    post = Mock(return_value=response)
    monkeypatch.setattr(verdict.httpx, "post", post)

    submit(app)

    assert post.call_count == 6
    assert not app.warning
    assert first.source.quote in [item.value for item in app.text]
    assert second.source.quote in [item.value for item in app.text]
    assert "Тестовое объяснение." not in [item.value for item in app.text]
    assert [item.value for item in app.markdown].count("**Общий вывод по найденным связям**") == 1
    assert any(first.source.quote in item.value and second.source.quote in item.value for item in app.text)


def test_same_inn_deduplicates_and_shows_one_judged_overview(form, monkeypatch):
    from src.config import settings

    app, checker = form
    monkeypatch.setattr(settings, "openrouter_api_key", SecretStr("fake"))
    first = ConfirmedContraindication(
        drug_inn="test-a", icd10_code="Z99.8",
        source={"document_id": "test-1", "location": "Страница 7", "quote": "Первая,тестовая цитата."},
    )
    second = first.model_copy(update={"source": first.source.model_copy(update={
        "document_id": "test-2", "quote": "Вторая тестовая цитата.",
    })})
    checker.check_drug_disease.return_value = DrugDiseaseNameCheckResult(
        drug_search=DrugSearchResult(query="test-a"), matches=(first, second),
    )
    post = Mock(side_effect=[
        completion(structured([1, 2], "Обзор найденных связей.")),
        completion({"supported": True, "checks": [{"id": 1, "result": "ok"}, {"id": 2, "result": "ok"}]}),
    ])
    monkeypatch.setattr(verdict.httpx, "post", post)
    app.multiselect(key="medications").set_value(["Торговый А (МНН: test-a)", "test-a"])
    app.multiselect(key="diagnoses").set_value(["Z99.8 — Диагноз А"])
    app.button[0].click().run()

    assert not app.exception and post.call_count == 2
    draft, judge = [call.kwargs["json"] for call in post.call_args_list]
    assert draft["model"] != judge["model"]
    sources = json.loads(draft["messages"][1]["content"])
    assert len(sources) == 2 and sources[0]["quote"] == first.source.quote
    assert json.loads(judge["messages"][1]["content"])["sources"] == sources
    assert any("Повторяющихся записей в вердикте объединено: 2" in item.value for item in app.caption)
    texts = [item.value for item in app.text]
    assert texts.count("Обзор найденных связей.") == 1
    assert any("Торговый А (МНН: test-a) · Z99.8 — Ограничение" in t for t in texts)
    assert "• Возраст [1, 2]" not in texts
    assert "Торговый А" not in json.dumps([draft, judge], ensure_ascii=False)
    headings = [m.value for m in app.markdown]
    assert "**Ограничения и предостережения**" in headings
    assert "**Противопоказания по источникам**" not in headings
    assert "**Что нужно уточнить**" not in headings and "**Итог**" not in headings
    assert "Первая, тестовая цитата." in texts
    assert first.source.quote in texts and second.source.quote in texts
    assert "**Общий вывод по найденным связям**" in [item.value for item in app.markdown]


def structured(ids, summary):
    return {"summary": summary,
            "findings": [{"id": i, "category": "precaution", "explanation": "Ограничение при условии."} for i in ids]}


def completion(payload):
    return httpx.Response(200, request=httpx.Request("POST", verdict.ENDPOINT), json={
        "choices": [{"message": {"content": json.dumps(payload)}}],
    })


def test_rejected_text_show_only_original_graph_evidence(form, monkeypatch):
    from src.config import settings

    app, checker = form
    monkeypatch.setattr(settings, "openrouter_api_key", SecretStr("fake"))
    relation = AutoCheckedContraindication(
        drug_inn="test-a", icd10_code="Z99.9", assertion_id="test:1",
        disease_name="Тестовый диагноз", mapping_method="curated_alias",
        description="Тестовое описание.", conditions=("Тестовое условие.",),
        source={"document_id": "test", "location": "Страница 7",
                "quote": "Тестовая #цитата**.\n  Продолжение цитаты."},
    )
    checker.check_drug_disease.return_value = DrugDiseaseNameCheckResult(
        drug_search=DrugSearchResult(query="test-a"), auto_checked_matches=(relation,),
    )
    rejected = "Тестовое объяснение с отсутствующим в источнике числом 9999."
    content = json.dumps(structured([1], rejected))
    post = Mock(return_value=httpx.Response(200, request=httpx.Request("POST", verdict.ENDPOINT), json={
        "choices": [{"message": {"content": content}}],
    }))
    monkeypatch.setattr(verdict.httpx, "post", post)

    submit(app)

    assert post.call_count == 6
    assert not app.warning
    assert [item.value for item in app.markdown].count("**Общий вывод по найденным связям**") == 1
    texts = [item.value for item in app.text]
    assert "Тестовая цитата. Продолжение цитаты." in texts
    assert relation.source.quote in texts
    assert relation.conditions[0] in texts
    assert rejected not in texts
    assert all(json.loads(call.kwargs["json"]["messages"][1]["content"])[0]["quote"] == relation.source.quote
               for call in post.call_args_list)


def test_ui_displays_corrected_model_verdict_after_text_failure(form, monkeypatch):
    from src.config import settings

    app, checker = form
    monkeypatch.setattr(settings, "openrouter_api_key", SecretStr("fake"))
    relation = ConfirmedContraindication(
        drug_inn="test-a", icd10_code="Z99.9",
        source={"document_id": "test", "location": "Страница 7",
                "quote": "Тестовая #цитата**.\n  Продолжение цитаты."},
    )
    checker.check_drug_disease.return_value = DrugDiseaseNameCheckResult(
        drug_search=DrugSearchResult(query="test-a"), matches=(relation,),
    )
    corrected = structured([1], "Проверенный обзор.")
    corrected["findings"][0]["explanation"] = "В КР приведена #тестовая**  формулировка.\nПродолжение."
    post = Mock(side_effect=[
        completion(structured([1], "В КР указано 999.")),
        completion(corrected),
        completion({"supported": True, "checks": [{"id": 1, "result": "ok"}]}),
    ])
    monkeypatch.setattr(verdict.httpx, "post", post)

    submit(app)

    assert post.call_count == 3
    labels = [entry.value for entry in app.markdown]
    assert "**Общий вывод по найденным связям**" in labels
    assert "**Сводка по графу (без объяснения модели)**" not in labels
    assert not any("Общий вывод не показан" in entry.value for entry in app.warning)
    assert any("В КР приведена тестовая формулировка. Продолжение." in entry.value for entry in app.text)
    assert "В КР указано 999." not in [entry.value for entry in app.text]


@pytest.mark.parametrize("repaired", [True, False])
def test_global_judge_refusal_keeps_one_visible_result(form, monkeypatch, repaired):
    from src.config import settings

    app, checker = form
    monkeypatch.setattr(settings, "openrouter_api_key", SecretStr("fake"))
    checker.check_drug_disease.return_value = DrugDiseaseNameCheckResult(
        drug_search=DrugSearchResult(query="test-a"),
        matches=tuple(ConfirmedContraindication(
            drug_inn="test-a", icd10_code="Z99.9",
            source={"document_id": name, "location": "Страница 7", "quote": name},
        ) for name in ("Первое условие.", "Второе условие.")),
    )
    draft = structured([1, 2], "Отклонённое обобщение.")
    review = {"supported": False, "checks": [{"id": 1, "result": "ok"}, {"id": 2, "result": "ok"}]}
    fixed = structured([1, 2], "Исправленный вывод по обеим связям.")
    post = Mock(side_effect=[completion(draft), completion(review), completion(fixed),
                             completion(review | {"supported": repaired})] + ([] if repaired else [completion(draft)] * 4))
    monkeypatch.setattr(verdict.httpx, "post", post)
    submit(app)
    assert post.call_count == (4 if repaired else 8)
    messages = post.call_args_list[2].kwargs["json"]["messages"]
    assert json.loads(messages[2]["content"]) == draft
    assert "общий текст" in messages[3]["content"]
    assert [m.value for m in app.markdown].count("**Общий вывод по найденным связям**") == 1
    texts = [t.value for t in app.text]
    assert draft["summary"] not in texts
    assert (fixed["summary"] in texts) == repaired
    if not repaired:
        assert any("Первое условие." in t and "Второе условие." in t for t in texts)
        assert any("Составлен по источникам графа" in c.value for c in app.caption)


def test_automatic_verdict_switches_author_and_missing_key_skips_api(form, monkeypatch):
    from src.config import settings

    app, checker = form
    monkeypatch.setattr(settings, "openrouter_api_key", SecretStr("fake"))
    checker.check_drug_disease.return_value = DrugDiseaseNameCheckResult(
        drug_search=DrugSearchResult(query="test-a"),
        matches=(ConfirmedContraindication(
            drug_inn="test-a", icd10_code="Z99.9",
            source={"document_id": "test", "location": "Страница 7", "quote": "Тестовая цитата."},
        ),),
    )
    post = Mock(side_effect=[
        httpx.Response(429, request=httpx.Request("POST", verdict.ENDPOINT)),
        completion(structured([1], "Вывод резервной модели.")),
        completion({"supported": True, "checks": [{"id": 1, "result": "ok"}]}),
    ])
    monkeypatch.setattr(verdict.httpx, "post", post)
    submit(app)
    assert [c.kwargs["json"]["model"] for c in post.call_args_list] == [
        verdict.MODELS[0], verdict.MODELS[2], verdict.MODELS[1]]
    assert any(t.value == "Вывод резервной модели." for t in app.text)
    assert any("Использована резервная модель" in c.value for c in app.caption)
    monkeypatch.setattr(settings, "openrouter_api_key", None)
    submit(app)
    assert post.call_count == 3
    assert any("Составлен по источникам графа" in c.value for c in app.caption)
    assert not any(t.value == "Вывод резервной модели." for t in app.text)


def test_mixed_results_show_only_matches_and_group_ambiguous_names(form):
    app, checker = form
    match = ConfirmedContraindication(
        drug_inn="test-a", icd10_code="Z99.8",
        source={"document_id": "test", "location": "Страница 7", "quote": "Найденная связь."},
    )
    ambiguous = DrugDiseaseNameCheckResult(drug_search=DrugSearchResult(
        query="Препарат Б", ambiguous=True, matches=[DrugMatch(trade_name="Вариант Б", inn="test-b")],
    ))
    checker.check_drug_disease.side_effect = [
        DrugDiseaseNameCheckResult(drug_search=DrugSearchResult(query="test-a"), matches=(match,)),
        DrugDiseaseNameCheckResult(drug_search=DrugSearchResult(query="test-a")),
        ambiguous, ambiguous,
    ]
    checker.check_drug_drug.return_value = DrugDrugNameCheckResult(
        first_drug_search=DrugSearchResult(query="test-a"), second_drug_search=ambiguous.drug_search,
    )
    app.multiselect(key="medications").set_value(["test-a", "Препарат Б"])
    app.multiselect(key="diagnoses").set_value(["Z99.8 — Диагноз А", "Z99.9 — Диагноз Б"])
    app.button[0].click().run()
    assert not app.exception and not app.info
    texts = [t.value for t in app.text]
    assert "test-a · Z99.8" in texts and "test-a · Z99.9" not in texts
    assert texts.count("Варианты для Препарат Б") == 1
    assert any("Пар без данных — 1." in c.value for c in app.caption)
    assert "**Взаимодействия препаратов**" not in [m.value for m in app.markdown]
