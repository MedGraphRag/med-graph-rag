"""Чтение подтверждённых клинических связей из Neo4j."""

from neo4j import Driver, unit_of_work
from typing_extensions import TypedDict

from src.graph.prescription_checker import (
    AutoCheckedContraindication,
    AutoCheckedInteraction,
    ConfirmedContraindication,
    ConfirmedInteraction,
    DrugDiseaseNameCheckResult,
    DrugDrugNameCheckResult,
    DrugNameResolver,
    check_drug_disease,
    check_drug_drug,
)

CONTRAINDICATION_QUERY = """
MATCH (inn:INN {key: $inn_key})-[r:CONTRAINDICATED_FOR]->
      (disease:ICD10 {code: $icd10_code})
WHERE r.status = 'confirmed'
RETURN r.status AS status, {
    drug_inn: inn.name_norm,
    icd10_code: disease.code,
    conditions: r.conditions,
    source: {
        document_id: r.document_id, location: r.location, quote: r.quote
    }
} AS relation
"""

INTERACTION_QUERY = """
MATCH (first:INN)-[r:INTERACTS_WITH]->(second:INN)
WHERE r.status = 'confirmed'
  AND ((first.key = $first_key AND second.key = $second_key)
       OR (first.key = $second_key AND second.key = $first_key))
RETURN r.status AS status, {
    first_drug_inn: first.name_norm,
    second_drug_inn: second.name_norm,
    description: r.description,
    conditions: r.conditions,
    source: {
        document_id: r.document_id, location: r.location, quote: r.quote
    }
} AS relation
"""

AUTO_CHECKED_CONTRAINDICATION_FILTER = """
a.relation_type = 'CONTRAINDICATED_FOR'
  AND a.status = 'auto_checked' AND a.polarity = 'affirmed'
  AND a.evidence_review = 'restriction_wording'
  AND NOT coalesce(binding.requires_context, false)
"""

AUTO_CHECKED_INTERACTION_FILTER = """
a.relation_type = 'INTERACTS_WITH'
  AND a.status = 'auto_checked' AND a.polarity = 'affirmed'
  AND a.evidence_review = 'supported'
"""

AUTO_CHECKED_CONTRAINDICATION_QUERY = f"""
MATCH (inn:INN {{key: $inn_key}})<-[:SUBJECT_INN]-(a:ClinicalAssertion)
      -[binding:TARGET_ICD10]->(disease:ICD10 {{code: $icd10_code}})
WHERE {AUTO_CHECKED_CONTRAINDICATION_FILTER.strip()}
RETURN a.id AS assertion_id, inn.name_norm AS drug_inn, disease.code AS icd10_code,
       a.object_name AS disease_name, binding.method AS mapping_method,
       a.description AS description, a.conditions AS conditions,
       a {{ .document_id, .location, .quote }} AS source
ORDER BY a.document_id, a.page_number, a.id
"""

AUTO_CHECKED_INTERACTION_QUERY = f"""
MATCH (first:INN)<-[:SUBJECT_INN]-(a:ClinicalAssertion)-[:OBJECT_INN]->(second:INN)
WHERE {AUTO_CHECKED_INTERACTION_FILTER.strip()}
  AND ((first.key = $first_key AND second.key = $second_key)
       OR (first.key = $second_key AND second.key = $first_key))
RETURN a.id AS assertion_id, first.name_norm AS first_drug_inn,
       second.name_norm AS second_drug_inn, a.description AS description,
       a.conditions AS conditions, a {{ .document_id, .location, .quote }} AS source
ORDER BY a.document_id, a.page_number, a.id
"""


CHECKABLE_LINKS_QUERY = f"""
MATCH (inn:INN)-[r:CONTRAINDICATED_FOR]->(disease:ICD10)
WHERE r.status = 'confirmed' AND inn.key = 'name:' + inn.name_norm
RETURN inn.name_norm AS inn, null AS other_inn, disease.code AS icd10_code, disease.name AS icd10_name
UNION
MATCH (first:INN)-[r:INTERACTS_WITH]->(second:INN)
WHERE r.status = 'confirmed'
  AND first.key = 'name:' + first.name_norm AND second.key = 'name:' + second.name_norm
RETURN first.name_norm AS inn, second.name_norm AS other_inn, null AS icd10_code, null AS icd10_name
UNION
MATCH (inn:INN)<-[:SUBJECT_INN]-(a:ClinicalAssertion)-[binding:TARGET_ICD10]->(disease:ICD10)
WHERE $include_auto_checked AND inn.key = 'name:' + inn.name_norm
  AND {AUTO_CHECKED_CONTRAINDICATION_FILTER.strip()}
RETURN inn.name_norm AS inn, null AS other_inn, disease.code AS icd10_code, disease.name AS icd10_name
UNION
MATCH (first:INN)<-[:SUBJECT_INN]-(a:ClinicalAssertion)-[:OBJECT_INN]->(second:INN)
WHERE $include_auto_checked
  AND first.key = 'name:' + first.name_norm AND second.key = 'name:' + second.name_norm
  AND {AUTO_CHECKED_INTERACTION_FILTER.strip()}
RETURN first.name_norm AS inn, second.name_norm AS other_inn, null AS icd10_code, null AS icd10_name
"""


class CheckableLink(TypedDict):
    inn: str
    other_inn: str | None
    icd10_code: str | None
    icd10_name: str | None


class Neo4jPrescriptionChecker:
    """Соединяет поиск названий с чтением клинических связей.

    Идентификаторы МНН совместимы с импортом ГРЛС из PR #32.
    Подключение и ошибки валидации передаются вызывающему коду.
    """

    def __init__(
        self,
        driver: Driver,
        resolver: DrugNameResolver,
        *,
        database: str | None = None,
        include_auto_checked: bool = False,
    ):
        self.driver = driver
        self.resolver = resolver
        self.database = database
        self.include_auto_checked = include_auto_checked

    def _read(self, query: str, *, transaction_timeout: float | None = None, **parameters) -> list[dict]:
        # Результат полностью читается внутри управляемой транзакции.
        @unit_of_work(timeout=transaction_timeout)
        def read(tx):
            return tx.run(query, **parameters).data()

        with self.driver.session(
            database=self.database, default_access_mode="READ"
        ) as session:
            return session.execute_read(read)

    def checkable_links(self) -> list[CheckableLink]:
        """Возвращает пары с данными, доступными в текущем режиме чекера."""
        return self._read(
            CHECKABLE_LINKS_QUERY, transaction_timeout=15,
            include_auto_checked=self.include_auto_checked,
        )

    def check_drug_disease(
        self, drug_name: str, icd10_code: str | None
    ) -> DrugDiseaseNameCheckResult:
        """Возвращает противопоказания для названия лекарства и кода МКБ-10."""
        search = self.resolver.search(drug_name)
        if (
            search.ambiguous
            or not search.matches
            or not search.matches[0].inn
            or not search.matches[0].inn.strip()
            or not icd10_code
            or not icd10_code.strip()
        ):
            return DrugDiseaseNameCheckResult(drug_search=search)

        inn = search.matches[0].inn.strip()
        code = icd10_code.strip()
        parameters = {"inn_key": "name:" + inn, "icd10_code": code}
        rows = self._read(CONTRAINDICATION_QUERY, **parameters)
        relations = [
            ConfirmedContraindication.model_validate(row["relation"])
            for row in rows
            if row["status"] == "confirmed"
        ]
        result = check_drug_disease(inn, code, relations)
        auto_checked_matches = ()
        if self.include_auto_checked:
            auto_checked_matches = tuple(
                AutoCheckedContraindication.model_validate(row)
                for row in self._read(AUTO_CHECKED_CONTRAINDICATION_QUERY, **parameters)
            )
        return DrugDiseaseNameCheckResult(
            drug_search=search, matches=result.matches, auto_checked_matches=auto_checked_matches,
        )

    def check_drug_drug(
        self, first_drug_name: str, second_drug_name: str
    ) -> DrugDrugNameCheckResult:
        """Возвращает взаимодействия двух лекарств с условиями и источниками."""
        first = self.resolver.search(first_drug_name)
        second = self.resolver.search(second_drug_name)
        if (
            first.ambiguous
            or second.ambiguous
            or not first.matches
            or not second.matches
            or not first.matches[0].inn
            or not first.matches[0].inn.strip()
            or not second.matches[0].inn
            or not second.matches[0].inn.strip()
        ):
            return DrugDrugNameCheckResult(
                first_drug_search=first, second_drug_search=second
            )

        first_inn = first.matches[0].inn.strip()
        second_inn = second.matches[0].inn.strip()
        parameters = {"first_key": "name:" + first_inn, "second_key": "name:" + second_inn}
        rows = self._read(INTERACTION_QUERY, **parameters)
        relations = [
            ConfirmedInteraction.model_validate(row["relation"])
            for row in rows
            if row["status"] == "confirmed"
        ]
        result = check_drug_drug(first_inn, second_inn, relations)
        auto_checked_matches = ()
        if self.include_auto_checked:
            auto_checked_matches = tuple(
                AutoCheckedInteraction.model_validate(row)
                for row in self._read(AUTO_CHECKED_INTERACTION_QUERY, **parameters)
            )
        return DrugDrugNameCheckResult(
            first_drug_search=first, second_drug_search=second,
            matches=result.matches, auto_checked_matches=auto_checked_matches,
        )
