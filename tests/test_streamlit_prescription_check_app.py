"""Test the Streamlit prescription form with a mocked Neo4j checker."""

from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, call

import polars as pl
import pytest
import streamlit as st
from neo4j.exceptions import ServiceUnavailable
from pydantic import SecretStr
from streamlit.testing.v1 import AppTest

from src.agents import prescription_workflow, verdict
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
            "quote": "Вторая цитата.\nПродолжение цитаты.",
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
    assert len([item for item in app.info if "связь не найдена" in item.value]) == 5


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
    assert [element.value for element in app.text][1:] == [
        "Варианты для Препарат А", "Вариант А · МНН test-a", "Вариант Б · МНН test-b",
    ]


def test_form_distinguishes_empty_result_from_connection_failure(form):
    """Show different messages for missing relations and database errors."""
    app, checker = form
    checker.check_drug_disease.return_value = DrugDiseaseNameCheckResult(
        drug_search=DrugSearchResult(query="Препарат А"),
    )
    submit(app)
    assert any(item.value == "В доступных источниках связь не найдена." for item in app.info)
    assert not app.error

    checker.check_drug_disease.side_effect = ServiceUnavailable("internal-db-address")
    submit(app)
    assert app.error[0].value.startswith("Проверку выполнить не удалось.")
    assert "internal-db-address" not in app.error[0].value
    assert all("связь не найдена" not in item.value for item in app.info)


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
    request = Mock(side_effect=lambda entries, model, key: verdict.Run(
        model=model, seconds=0.1, error="OpenRouter HTTP 429",
    ))
    monkeypatch.setattr(verdict, "request_verdict", request)
    checker.check_drug_disease.return_value = DrugDiseaseNameCheckResult(
        drug_search=DrugSearchResult(query="Произвольный ввод"),
    )
    app.multiselect(key="verdict_models").set_value(list(verdict.MODELS[:2]))
    submit(app, drug_name="Произвольный ввод")
    request.assert_not_called()
    checker.check_drug_disease.return_value.matches = (ConfirmedContraindication(
        drug_inn="test-a", icd10_code="Z99.9", conditions=("Условие",),
        source={"document_id": "test", "location": "Страница 7", "quote": "Оригинал цитаты."},
    ),)
    submit(app, drug_name="Произвольный ввод")
    assert request.call_count == 2
    first, second = request.call_args_list
    assert first.args[0] == second.args[0]
    source, = first.args[0]
    assert source.status == "confirmed" and source.conditions == ["Условие"]
    assert "Произвольный ввод" not in source.model_dump_json()
    assert any("429" in w.value for w in app.warning)
    assert source.quote in [item.value for item in app.text]
