"""Streamlit interface for prescription checks and model verdicts."""

from datetime import datetime, timezone
from itertools import combinations
import logging
from pathlib import Path
import traceback

import streamlit as st
from neo4j.exceptions import DriverError, Neo4jError
from pydantic import ValidationError

from src.agents.prescription_workflow import (
    PrescriptionFinding,
    PrescriptionState,
    build_prescription_workflow,
    local_prescription_checker,
)
from src.agents.combined_verdict import judge_for, request_automatic_verdict
from src.agents.verdict import SECTION_LABELS, Evidence, Run, source_recommendation, validation_diagnostics
from src.agents.verdict_benchmark import Case, export_json, report as make_report, slide
from src.graph.grls_dictionary import DEFAULT_DICTIONARY
from src.graph.prescription_checker import ConfirmedInteraction
from src.graph.prescription_graph import CheckableLink
from src.nlp.grls_resolver import DrugResolver
from src.ui.components.clinical_text import format_clinical_text, show_clinical_quote


logger = logging.getLogger(__name__)

LEGAL_DISCLAIMER = (
    "Внимание! Данная система носит исключительно справочно-поисковый характер "
    "и не является медицинским изделием или системой поддержки принятия врачебных решений (СППВР). "
    "Все назначения должны проверяться квалифицированным специалистом."
)


def show_finding(finding: PrescriptionFinding) -> None:
    """Display one graph relation, its status, conditions and original citation."""
    relation = finding["relation"]
    with st.container(border=True):
        if finding["status"] == "confirmed":
            st.markdown("**Подтверждённая связь**")
        else:
            st.markdown("**Автоматически проверенное утверждение**")
        if isinstance(relation, ConfirmedInteraction):
            st.text(f"МНН: {relation.first_drug_inn} + {relation.second_drug_inn}")
            st.text(format_clinical_text(relation.description))
        else:
            st.text(f"МНН: {relation.drug_inn} · МКБ-10: {relation.icd10_code}")
        st.text(f"Документ {relation.source.document_id} · {format_clinical_text(relation.source.location)}")
        show_clinical_quote(relation.source.quote)
        if relation.conditions:
            st.markdown("**Условия применимости**")
            for condition in relation.conditions:
                st.text(format_clinical_text(condition))


def graph_conclusion(evidence: list[Evidence]) -> str:
    """Keep one source-based result visible even when the draft failed review."""
    lines = []
    for entry in evidence:
        text = source_recommendation(entry)
        if not text:
            # Prefer the complete source over a model paraphrase or an extracted
            # description that could omit a condition. Mark an incomplete excerpt.
            text = format_clinical_text(entry.quote, hide_reference_marks=True)
            if text.endswith(","):
                text = text[:-1] + "…"
            name = entry.pair.partition(" · ")[0]
            text = f"{name.capitalize() if name.islower() else name} — «{text}»"
        else:
            text = format_clinical_text(text, hide_reference_marks=True)
        if entry.conditions:
            extra = [format_clinical_text(c, hide_reference_marks=True) for c in entry.conditions]
            missing = [c for c in extra if c.casefold() not in text.casefold()]
            if missing:
                text += " Условия — " + ", ".join(missing) + "."
        lines.append(text)
    return "\n\n".join(lines)


def show_reviewed_verdict(run: Run, evidence: list[Evidence], medications: list[tuple[str, str]]) -> None:
    """Resolve labels locally. Never send the user's input to the author or judge."""
    names: dict[str, list[str]] = {}
    for label, inn in medications:
        if label.endswith(f" (МНН: {inn})"):
            names.setdefault(inn.casefold(), []).append(label)

    def drug_label(inn: str) -> str:
        return " / ".join(dict.fromkeys(names.get(inn.casefold(), [inn])))

    st.text(format_clinical_text(run.overview))
    for category, heading in SECTION_LABELS.items():
        rows = [item for item in run.findings if item.category == category]
        if not rows:
            continue
        st.markdown(f"**{heading}**")
        for item in rows:
            src = evidence[item.id - 1]
            inn, _, diagnosis = src.pair.partition(" · МКБ-10 ")
            if src.kind == "interaction":
                # Split only on a known drug boundary, not inside a combination INN.
                label = src.pair
                for _, first in medications:
                    if label.casefold().startswith(first.casefold() + " + "):
                        second = label[len(first) + 3:]
                        if any(second.casefold() == other.casefold() for _, other in medications):
                            label = f"{drug_label(first)} + {drug_label(second)}"
                            break
            else:
                label = drug_label(inn)
                if diagnosis:
                    label += " · " + diagnosis.split(" (")[0]
            text = format_clinical_text(item.explanation, hide_reference_marks=True)
            st.text(f"{label} — {text}")
            st.caption(f"[{item.id}] КР {src.document_id} · {format_clinical_text(src.location)}")


def show_verdict(reports: list[PrescriptionState], medications: list[tuple[str, str]]) -> None:
    """Show the first reviewed conclusion or the source-based fallback."""
    all_evidence = [entry for result in reports for entry in result["evidence"]]
    # Different trade names for the same INN may lead to exactly the same evidence.
    # Keep the original pair reports, but send each identical record to a model once.
    evidence = list({entry.model_dump_json(): entry for entry in all_evidence}.values())
    missing = sum(result["result"].status == "insufficient_data" for result in reports)
    ambiguous = sum(result["result"].status == "ambiguous" for result in reports)
    st.markdown("**Вердикт агента**")
    if ambiguous:
        st.caption(f"Пар с неоднозначным названием — {ambiguous}. Уточните препарат.")
    if missing:
        st.caption(f"Пар без данных — {missing}. Отсутствие связи не доказывает безопасность.")
    if not evidence:
        if missing:
            st.info("В доступных источниках связи для проверенных пар не найдены.")
        return
    if len(all_evidence) > len(evidence):
        st.caption(f"Повторяющихся записей в вердикте объединено: {len(all_evidence) - len(evidence)}. "
                   "Исходные результаты по парам сохранены ниже.")
    interactions = sum(entry.kind == "interaction" for entry in evidence)
    auto = sum(entry.status == "auto_checked" for entry in evidence)
    st.markdown(
        f"Связей с диагнозами — **{len(evidence) - interactions}**, "
        f"между препаратами — **{interactions}**. Только автоматическую проверку прошли **{auto}**. "
        "Применимость к конкретному случаю должен оценить врач."
    )
    from src.config import settings

    key = settings.openrouter_api_key
    case = Case(evidence=evidence, runs=[])
    timestamp = datetime.now(timezone.utc).isoformat()
    if key and key.get_secret_value().strip():
        status = st.empty()
        try:
            with st.spinner("Готовим и проверяем общий вывод…"):
                case.runs = request_automatic_verdict(evidence, key, progress=status.caption)
        finally:
            status.empty()

    primary = next((run for run in case.runs if run.accepted and run.overview and run.findings), None)
    st.markdown("**Общий вывод по найденным связям**")
    if primary:
        show_reviewed_verdict(primary, evidence, medications)
        elapsed = sum(run.seconds for run in case.runs)
        st.caption(f"Автор — {primary.model} · Проверка — {primary.judge['model']} · {elapsed:.2f} с")
        if len(case.runs) > 1 or primary.judge["model"] != judge_for(primary.model):
            st.caption("Использована резервная модель.")
        st.caption("Смысл сверила вторая модель. Это не врачебная проверка.")
    else:
        if any(run.daily_limit or run.judge.get("daily_limit") for run in case.runs):
            st.caption("Составлен по источникам графа. Исчерпан дневной лимит бесплатных запросов OpenRouter.")
        else:
            st.caption("Составлен по источникам графа.")
        st.text(graph_conclusion(evidence))
        with st.expander("Почему показан вывод по графу"):
            if not case.runs:
                st.caption("OpenRouter не вызывался. Не задан OPENROUTER_API_KEY.")
            for run in case.runs:
                reason = validation_diagnostics(run)
                if not run.error:
                    reason = f"Не пройдены проверки — {reason}"
                st.text(f"{run.model} · {run.seconds:.2f} с · {reason}")
    if not case.runs:
        return
    st.download_button("Скачать таблицу для слайда", slide([case], timestamp),
                       "comparison.svg", "image/svg+xml", on_click="ignore")
    st.download_button("Скачать сравнение с объяснениями", make_report([case], timestamp),
                       "comparison.md", "text/markdown", on_click="ignore")
    st.download_button("Скачать исходные ответы и цитаты", export_json([case], timestamp),
                       "responses.json", "application/json", on_click="ignore")


def show_prescription_checks(
    medications: list[tuple[str, str]], codes: list[str],
) -> None:
    """Check every selected drug-disease pair and each unique drug-drug pair."""
    if not medications:
        st.warning("Выберите хотя бы один препарат.")
        return
    if len(medications) == 1 and not codes:
        st.warning("Добавьте второй препарат или укажите код МКБ‑10.")
        return

    try:
        with st.spinner("Проверяем связи в Neo4j…"), local_prescription_checker() as checker:
            workflow = build_prescription_workflow(checker)
            contraindications = [
                (f"{label} · {code}", workflow.invoke({"drug_name": name, "icd10_code": code}))
                for label, name in medications for code in codes
            ]
            interactions = [
                (f"{first_label} + {second_label}", workflow.invoke({
                    "drug_name": first_name, "second_drug_name": second_name,
                }))
                for (first_label, first_name), (second_label, second_name) in combinations(medications, 2)
            ]
    except ValidationError as error:
        # Report model/field names, not values from clinical data or user input.
        details = "; ".join(
            f"{'.'.join(map(str, item['loc'])) or 'model'} ({item['type']})"
            for item in error.errors(include_input=False, include_context=False, include_url=False)
        )
        st.error("Проверку выполнить не удалось. Данные не прошли проверку формата "
                 f"({error.title}): {details}.")
        logger.warning("Prescription validation failed: %s: %s", error.title, details)
        return
    except DriverError as error:
        st.error("Проверку выполнить не удалось. Проверьте подключение к Neo4j и настройки .env. "
                 f"({type(error).__name__})")
        logger.warning("Prescription driver error: %s", type(error).__name__)
        return
    except Neo4jError as error:
        st.error("Проверку выполнить не удалось. Neo4j вернул ошибку запроса: "
                 f"{error.code or type(error).__name__}.")
        logger.warning("Prescription query failed: %s\n%s", error.code,
                       "".join(traceback.format_tb(error.__traceback__)))
        return
    except ValueError as error:
        st.error("Проверку выполнить не удалось. Ошибка обработки данных "
                 f"({type(error).__name__}). Подробности в терминале Streamlit.")
        logger.warning("Prescription processing failed: %s\n%s", type(error).__name__,
                       "".join(traceback.format_tb(error.__traceback__)))
        return

    all_reports = [report for _, report in contraindications + interactions]
    verdict = st.container()
    alternatives = {}
    for report in all_reports:
        alternatives.update(report["alternatives"])
    if alternatives:
        st.warning("Название неоднозначно. Уточните препарат по одному из вариантов.")
        for query, options in alternatives.items():
            st.text(f"Варианты для {query}")
            for option in options:
                st.text(option)

    for heading, reports in (
        ("Связи с диагнозами", contraindications),
        ("Взаимодействия препаратов", interactions),
    ):
        matches = [(label, report) for label, report in reports if report["findings"]]
        if matches:
            st.markdown(f"**{heading}**")
            for label, report in matches:
                st.text(label)
                for finding in report["findings"]:
                    show_finding(finding)
    with verdict:
        show_verdict(all_reports, medications)


st.set_page_config(
    page_title="Medical Assistant | Clinical Verification",
    layout="wide"
)

# Render the page header before accessing the database or reading local data.
st.title("Система верификации клинических данных")
st.caption("Модуль ввода диагнозов, связывания с ГРЛС и графового анализа.")
with st.container(border=True):
    st.markdown(f"**Юридическое уведомление:** {LEGAL_DISCLAIMER}")


@st.cache_data(ttl=30, show_spinner="Загружаем доступные связи из Neo4j…")
def load_checkable_links() -> list[CheckableLink]:
    """Load graph relations used for input suggestions."""
    with local_prescription_checker() as checker:
        return checker.checkable_links()


def available_options(
    links: list[CheckableLink], selected_inns: set[str], selected_codes: set[str],
) -> tuple[set[str], set[str]]:
    """Filter drug and diagnosis suggestions by the current selections."""
    inns = set()
    codes = set()
    unfiltered = not selected_inns and not selected_codes
    for link in links:
        inn, partner, code = link["inn"], link["other_inn"], link["icd10_code"]
        if code:
            if not selected_inns or inn in selected_inns:
                codes.add(code)
            if unfiltered or code in selected_codes:
                inns.add(inn)
        if partner:
            if unfiltered or partner in selected_inns:
                inns.add(inn)
            if unfiltered or inn in selected_inns:
                inns.add(partner)
    return inns, codes


@st.cache_resource(show_spinner="Загружаем справочник ГРЛС…")
def load_drug_resolver(parquet_path: Path) -> DrugResolver | None:
    """Load the drug dictionary if the Parquet file is available."""
    if not parquet_path.exists():
        print(f"GRLS parquet not found at: {parquet_path.resolve()}")
        return None
    try:
        return DrugResolver(parquet_path)
    except Exception as e:
        print(f"DrugResolver init error: {e}")
        return None


# Load graph and dictionary data for the input form.
try:
    checkable_links = load_checkable_links()
    catalog_available = True
except (DriverError, Neo4jError, ValueError):
    checkable_links = []
    catalog_available = False

icd10_codes = {
    f"{code} — {link['icd10_name']}" if link["icd10_name"] else code: code
    for link in checkable_links if (code := link["icd10_code"])
}
drug_resolver = load_drug_resolver(DEFAULT_DICTIONARY)

# Combine trade names and active ingredients in the drug options.
drug_names = {}
if drug_resolver and hasattr(drug_resolver, "df"):
    try:
        unique_drugs = drug_resolver.df.unique(subset=["trade_name_norm", "inn_norm"])
        for row in unique_drugs.iter_rows(named=True):
            trade = row.get("trade_name_norm", "")
            inn = row.get("inn_norm", "")
            if trade:
                if inn and inn != trade:
                    drug_names[f"{trade} (МНН: {inn})"] = inn
                else:
                    drug_names[trade] = trade
    except Exception as e:
        print(f"Drug options extraction error: {e}")

for link in checkable_links:
    for inn in (link["inn"], link["other_inn"]):
        if inn:
            drug_names.setdefault(inn, inn)

current_medications = st.session_state.get("medications", [])
current_diagnoses = st.session_state.get("diagnoses", [])
selected_inns = {drug_names.get(item, item).strip().lower() for item in current_medications if item.strip()}
selected_codes = {icd10_codes.get(item, item).strip().upper() for item in current_diagnoses if item.strip()}
available_inns, available_codes = available_options(checkable_links, selected_inns, selected_codes)
drug_options = sorted(
    {label for label, inn in drug_names.items() if inn in available_inns} | set(current_medications)
)
icd10_options = sorted(
    {label for label, code in icd10_codes.items() if code in available_codes} | set(current_diagnoses)
)

# Keep long PDF fragments inside the results column.
st.markdown("""
    <style>
    .st-key-prescription_results [data-testid="stText"],
    .st-key-prescription_results [data-testid="stText"] pre {
        max-width: 100%;
        min-width: 0;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
    }
    .stButton button {
        background-color: #0071e3;
        color: #ffffff;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: 500;
        width: 100%;
    }
    .stButton button:hover {
        background-color: #0077ed;
        color: #ffffff;
    }
    </style>
""", unsafe_allow_html=True)

col_form, col_results = st.columns([1, 1.2], gap="large")

with col_form:
    with st.container(border=True):
        st.subheader("Клинический ввод")
        st.caption("Ввод параметров пациента для проверки.")

        # Update suggestions on selection and run checks only on submit.
        with st.container(border=True):
            selected_diagnoses = st.multiselect(
                "Диагнозы (МКБ-10)",
                options=icd10_options,
                placeholder="Введите код или название нозологии",
                help="Коды с доступными связями в Neo4j. Другой код можно добавить клавишей Enter.",
                key="diagnoses",
                accept_new_options=True,
            )

            selected_medications = st.multiselect(
                "Лекарственные препараты (ГРЛС)",
                options=drug_options,
                placeholder="Выберите или начните ввод препарата",
                help="Подсказки по связям Neo4j. Другой препарат можно добавить клавишей Enter.",
                key="medications",
                accept_new_options=True,
            )

            if not catalog_available:
                st.warning("Подсказки Neo4j недоступны. Проверьте запуск Neo4j и настройки .env. "
                           "Препарат и код можно ввести вручную.")
            st.caption("Для проверки взаимодействий выберите два или более препаратов. Диагнозы можно оставить пустыми.")
            st.caption("В OpenRouter передаются найденные пары, условия и цитаты из КР, "
                       "а для проверки также общий вывод. Используйте учебные примеры.")
            submitted = st.button("Проверить назначения")

with col_results:
    with st.container(border=True, key="prescription_results"):
        st.subheader("Результаты проверки")

        if submitted:
            medications = [
                (item.strip(), drug_names.get(item, item).strip())
                for item in selected_medications if item.strip()
            ]
            codes = list(dict.fromkeys(
                icd10_codes.get(item, item).strip().upper()
                for item in selected_diagnoses if item.strip()
            ))
            show_prescription_checks(medications, codes)
        else:
            st.markdown(
                "> **Статус:** Ожидание входных данных.\n\n"
                "* После подтверждения формы здесь появятся результаты проверки."
            )
