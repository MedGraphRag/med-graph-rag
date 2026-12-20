"""Streamlit interface for prescription checks and model verdicts."""

from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import streamlit as st
from neo4j.exceptions import DriverError, Neo4jError

from src.agents.prescription_workflow import (
    PrescriptionFinding,
    PrescriptionState,
    build_prescription_workflow,
    local_prescription_checker,
)
from src.agents.verdict import MODELS, request_verdict
from src.agents.verdict_benchmark import Case, export_json, report as make_report, slide, summary
from src.graph.grls_dictionary import DEFAULT_DICTIONARY
from src.graph.prescription_checker import ConfirmedInteraction
from src.graph.prescription_graph import CheckableLink
from src.nlp.grls_resolver import DrugResolver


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
            st.text(relation.description)
        else:
            st.text(f"МНН: {relation.drug_inn} · МКБ-10: {relation.icd10_code}")
        st.text(f"Документ {relation.source.document_id} · {relation.source.location}")
        st.markdown("**Цитата**")
        st.text(relation.source.quote)
        if relation.conditions:
            st.markdown("**Условия применимости**")
            for condition in relation.conditions:
                st.text(condition)


def show_report(report: PrescriptionState) -> None:
    """Display the graph results or ask the user to clarify an ambiguous drug."""
    if report["result"].status == "ambiguous":
        st.warning("Название неоднозначно. Уточните препарат по одному из вариантов.")
        for query, options in report["alternatives"].items():
            st.text(f"Варианты для {query}")
            for option in options:
                st.text(option)
    elif report["findings"]:
        for finding in report["findings"]:
            show_finding(finding)
    else:
        st.info("В доступных источниках связь не найдена.")


def show_verdict(reports: list[PrescriptionState], models: list[str]) -> None:
    """Request explanations from selected models and show or export their results."""
    evidence = [entry for result in reports for entry in result["evidence"]]
    missing = sum(result["result"].status == "insufficient_data" for result in reports)
    ambiguous = sum(result["result"].status == "ambiguous" for result in reports)
    st.markdown("**Вердикт агента**")
    if ambiguous:
        st.caption(f"Пар с неоднозначным названием — {ambiguous}. Уточните препарат.")
    if missing:
        st.caption(f"Пар без данных — {missing}. Отсутствие связи не доказывает безопасность.")
    if not evidence:
        return
    interactions = sum(entry.kind == "interaction" for entry in evidence)
    auto = sum(entry.status == "auto_checked" for entry in evidence)
    st.markdown(
        f"В КР найдено указаний на противопоказания — **{len(evidence) - interactions}**, "
        f"на взаимодействия — **{interactions}**. Только автоматическую проверку прошли **{auto}**. "
        "Применимость к конкретному случаю должен оценить врач."
    )
    if not models:
        st.caption("Сводка по графу. Модель не вызывалась.")
        return
    from src.config import settings

    key = settings.openrouter_api_key
    if not key or not key.get_secret_value().strip():
        st.warning("Для вердикта модели добавьте OPENROUTER_API_KEY в .env и перезапустите Streamlit.")
        return
    case = Case(evidence=evidence, runs=[])
    timestamp = datetime.now(timezone.utc).isoformat()
    for model in models:
        with st.spinner(f"Готовим объяснение · {model}"):
            run = request_verdict(evidence, model, key)
        case.runs.append(run)
        st.caption(f"{model} · {run.seconds} с")
        if not run.accepted:
            failed = ", ".join(name for name, ok in run.checks.items() if not ok)
            st.warning(run.error or f"Объяснение отклонено. Не пройдены проверки — {failed}.")
            continue
        for item, entry in zip(run.items, evidence, strict=True):
            label = "автопроверка" if entry.status == "auto_checked" else "подтверждено в графе"
            st.text(f"{entry.pair} · {label}")
            st.text(item.explanation)
            if entry.conditions:
                st.text("Условия — " + ", ".join(entry.conditions))
            st.caption(f"КР {entry.document_id} · {entry.location}")
            st.text(f"«{item.excerpt}»")
    if len(models) > 1:
        st.dataframe(summary([case]), hide_index=True)
        st.caption("1 — проверка пройдена по всем связям, 0 — не пройдена или нет ответа. "
                   "Проверки не оценивают медицинскую точность.")
    st.download_button("Скачать таблицу для слайда", slide([case], timestamp),
                       "comparison.svg", "image/svg+xml", on_click="ignore")
    st.download_button("Скачать сравнение с объяснениями", make_report([case], timestamp),
                       "comparison.md", "text/markdown", on_click="ignore")
    st.download_button("Скачать исходные ответы и цитаты", export_json([case], timestamp),
                       "responses.json", "application/json", on_click="ignore")


def show_prescription_checks(
    medications: list[tuple[str, str]], codes: list[str], models: list[str],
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
    except (DriverError, Neo4jError, ValueError):
        st.error("Проверку выполнить не удалось. Проверьте подключение к Neo4j и настройки .env.")
        return

    verdict = st.container()
    for heading, reports in (
        ("Связи с диагнозами", contraindications),
        ("Взаимодействия препаратов", interactions),
    ):
        if reports:
            st.markdown(f"**{heading}**")
            for label, report in reports:
                st.text(label)
                show_report(report)
    with verdict:
        show_verdict([result for _, result in contraindications + interactions], models)


st.set_page_config(
    page_title="Medical Assistant | Clinical Verification",
    layout="wide"
)


@st.cache_data(ttl=30, show_spinner=False)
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


@st.cache_resource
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

# Button styling.
st.markdown("""
    <style>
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

# Page layout.
st.title("Система верификации клинических данных")
st.caption("Модуль ввода диагнозов, связывания с ГРЛС и графового анализа.")

with st.container(border=True):
    st.markdown(f"**Юридическое уведомление:** {LEGAL_DISCLAIMER}")

st.markdown("")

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
                st.caption("Подсказки Neo4j недоступны. Препарат и код можно ввести вручную.")
            st.caption("Для проверки взаимодействий выберите два или более препаратов. Диагнозы можно оставить пустыми.")
            models = st.multiselect(
                "Модели OpenRouter для вердикта", options=MODELS, key="verdict_models",
                placeholder="Без модели · только сводка по графу",
                help="Выберите несколько моделей для сравнения на одних и тех же данных.",
            )
            if models:
                st.caption("При проверке в OpenRouter уйдут найденные пары, условия, описания и "
                           "цитаты из КР. Для демонстрации используйте учебные примеры.")
            submitted = st.button("Проверить назначения")

with col_results:
    with st.container(border=True):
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
            show_prescription_checks(medications, codes, models)
        else:
            st.markdown(
                "> **Статус:** Ожидание входных данных.\n\n"
                "* После подтверждения формы здесь появятся результаты проверки."
            )
