"""Check contraindications and interactions in Neo4j using LangGraph."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

from langgraph.graph import END, START, StateGraph
from neo4j import GraphDatabase
from typing_extensions import NotRequired, TypedDict

from src.agents.verdict import Evidence
from src.graph.grls_search import GRLSGraphResolver
from src.graph.prescription_checker import (
    ConfirmedContraindication,
    ConfirmedInteraction,
    DrugDiseaseNameCheckResult,
    DrugDrugNameCheckResult,
)
from src.graph.prescription_graph import Neo4jPrescriptionChecker


class PrescriptionFinding(TypedDict):
    """A relation found in the graph and its validation status."""

    status: Literal["confirmed", "auto_checked"]
    relation: ConfirmedContraindication | ConfirmedInteraction


class PrescriptionState(TypedDict):
    """Inputs and results shared between workflow steps."""

    drug_name: str
    icd10_code: NotRequired[str]
    second_drug_name: NotRequired[str]
    result: NotRequired[DrugDiseaseNameCheckResult | DrugDrugNameCheckResult]
    alternatives: NotRequired[dict[str, list[str]]]
    findings: NotRequired[list[PrescriptionFinding]]
    evidence: NotRequired[list[Evidence]]


def collect_evidence(findings: list[PrescriptionFinding]) -> list[Evidence]:
    """Prepare evidence from graph relations without passing free-text patient input."""
    data = []
    for finding in findings:
        relation = finding["relation"]
        if isinstance(relation, ConfirmedInteraction):
            pair = f"{relation.first_drug_inn} + {relation.second_drug_inn}"
            kind = "interaction"
        else:
            pair = f"{relation.drug_inn} · МКБ-10 {relation.icd10_code}"
            if name := getattr(relation, "disease_name", ""):
                pair += f" ({name})"
            kind = "contraindication"
        data.append(Evidence(
            pair=pair, kind=kind, status=finding["status"], conditions=list(relation.conditions),
            description=getattr(relation, "description", ""), **relation.source.model_dump(),
        ))
    return data


@contextmanager
def local_prescription_checker() -> Iterator[Neo4jPrescriptionChecker]:
    """Open a Neo4j checker and close its connection after use."""
    from src.config import settings

    with GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
        # A local, interactive check should report connection failures promptly.
        connection_timeout=5,
        connection_acquisition_timeout=10,
        max_transaction_retry_time=0,
    ) as driver:
        resolver = GRLSGraphResolver(driver, include_clinical_inns=True)
        yield Neo4jPrescriptionChecker(driver, resolver, include_auto_checked=True)


def build_prescription_workflow(checker: Neo4jPrescriptionChecker):
    """Build the search and report steps of the prescription workflow."""

    def check(state: PrescriptionState) -> dict:
        """Search for a drug-drug or drug-disease relation."""
        if "second_drug_name" in state:
            result = checker.check_drug_drug(state["drug_name"], state["second_drug_name"])
        else:
            result = checker.check_drug_disease(state["drug_name"], state["icd10_code"])
        return {"result": result}

    def prepare_report(state: PrescriptionState) -> dict:
        """Prepare matched evidence or alternatives for ambiguous drug names."""
        result = state["result"]
        if result.status == "ambiguous":
            searches = (
                (result.first_drug_search, result.second_drug_search)
                if isinstance(result, DrugDrugNameCheckResult) else (result.drug_search,)
            )
            alternatives = {}
            for search in searches:
                if search.ambiguous:
                    alternatives[search.query] = list(dict.fromkeys(
                        f"{match.trade_name} · МНН {match.inn}" if match.inn else match.trade_name
                        for match in search.matches
                    ))
            return {"alternatives": alternatives, "findings": [], "evidence": []}

        findings: list[PrescriptionFinding] = [
            {"status": "confirmed", "relation": relation} for relation in result.matches
        ]
        findings.extend(
            {"status": "auto_checked", "relation": relation} for relation in result.auto_checked_matches
        )
        return {"alternatives": {}, "findings": findings, "evidence": collect_evidence(findings)}

    return (
        StateGraph(PrescriptionState)
        .add_node("check_prescription", check)
        .add_node("prepare_report", prepare_report)
        .add_edge(START, "check_prescription")
        .add_edge("check_prescription", "prepare_report")
        .add_edge("prepare_report", END)
        .compile()
    )
