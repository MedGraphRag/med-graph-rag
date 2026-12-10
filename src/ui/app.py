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


def show_prescription_checks(medications: list[tuple[str, str]], codes: list[str]) -> None:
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

    for heading, reports in (
        ("Связи с диагнозами", contraindications),
        ("Взаимодействия препаратов", interactions),
    ):
        if reports:
            st.markdown(f"**{heading}**")
            for label, report in reports:
                st.text(label)
                show_report(report)


st.set_page_config(
    page_title="Medical Assistant | Clinical Verification",
    layout="wide"
)


@st.cache_data(ttl=30, show_spinner=False)
def load_checkable_links() -> list[CheckableLink]:
    with local_prescription_checker() as checker:
        return checker.checkable_links()


def available_options(
    links: list[CheckableLink], selected_inns: set[str], selected_codes: set[str],
) -> tuple[set[str], set[str]]:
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


# Инициализация DrugResolver с обработкой ошибок доступа к файлу
@st.cache_resource
def load_drug_resolver(parquet_path: Path) -> DrugResolver | None:
    if not parquet_path.exists():
        print(f"GRLS parquet not found at: {parquet_path.resolve()}")
        return None
    try:
        return DrugResolver(parquet_path)
    except Exception as e:
        print(f"DrugResolver init error: {e}")
        return None


# Инициализация справочных данных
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

# Генерация опций для селекта: объединяем торговое название и МНН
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

# UI стилизация кнопок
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

# Основной макет страницы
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

        # Подсказки обновляются сразу при выборе, проверка запускается кнопкой.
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
            show_prescription_checks(medications, codes)
        else:
            st.markdown(
                "> **Статус:** Ожидание входных данных.\n\n"
                "* После подтверждения формы здесь появятся результаты проверки."
            )
