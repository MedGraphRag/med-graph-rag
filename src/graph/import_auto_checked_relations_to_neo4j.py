"""Import the original clinical assertions and their ICD-10 links into Neo4j."""

import argparse
import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from neo4j import Driver
from neo4j.exceptions import DriverError, Neo4jError
from pydantic import TypeAdapter, ValidationError

from src.graph.disease_name_to_icd10 import DEFAULT_ALIASES, DEFAULT_ICD10, ICD10Index
from src.nlp.clinical_resolver import DrugResolution, ResolvedClinicalRelation


DEFAULT_MANIFEST = Path("data/processed/cr_manifest.json")
EXPORT = TypeAdapter(list[ResolvedClinicalRelation])
RESTRICTION_IN_QUOTE = re.compile(
    r"\b(?:противопоказ\w*|не\s+(?:рекоменд\w*|применя\w*|назнача\w*|допуска\w*)"
    r"|(?:следует|рекомендуется)\s+избегать)\b", re.IGNORECASE,
)

IMPORT_SOURCES = """
UNWIND $sources AS row
MERGE (source:ClinicalAssertionSource {id: row.id})
SET source.document_id = row.document_id, source.title = row.title
WITH source, row
OPTIONAL MATCH (source)-[old:GUIDELINE_ICD10]->(code:ICD10)
WHERE NOT code.code IN row.codes
DELETE old
WITH DISTINCT source, row
UNWIND row.codes AS code
MATCH (target:ICD10 {code: code})
MERGE (source)-[:GUIDELINE_ICD10]->(target)
"""

IMPORT_ASSERTIONS = """
UNWIND $rows AS row
MATCH (source:ClinicalAssertionSource {id: row.source_id})
MERGE (assertion:ClinicalAssertion {id: row.id})
SET assertion += row.properties
MERGE (assertion)-[:FROM_GUIDELINE]->(source)
WITH assertion, row
OPTIONAL MATCH (first:INN {key: row.subject_key})
OPTIONAL MATCH (second:INN {key: row.object_key})
FOREACH (_ IN CASE WHEN first IS NULL THEN [] ELSE [1] END |
    MERGE (assertion)-[:SUBJECT_INN]->(first))
FOREACH (_ IN CASE WHEN second IS NULL THEN [] ELSE [1] END |
    MERGE (assertion)-[:OBJECT_INN]->(second))
RETURN count(*) AS assertions,
       collect(DISTINCT CASE WHEN first IS NULL THEN row.subject_key END) +
       collect(DISTINCT CASE WHEN second IS NULL THEN row.object_key END) AS missing_inns
"""

IMPORT_RESOLVED_INNS = """
UNWIND $inns AS name
MERGE (inn:INN {key: 'name:' + name})
ON CREATE SET inn.name_norm = name, inn.source = 'clinical_export_registration'
"""

IMPORT_TARGETS = """
UNWIND $rows AS row
MATCH (assertion:ClinicalAssertion {id: row.id})
OPTIONAL MATCH (assertion)-[old:TARGET_ICD10]->(previous:ICD10)
WHERE NOT previous.code IN row.codes
DELETE old
WITH DISTINCT assertion, row
UNWIND row.codes AS code
MATCH (target:ICD10 {code: code})
MERGE (assertion)-[binding:TARGET_ICD10]->(target)
SET binding.method = row.properties.icd10_mapping
RETURN count(*) AS links
"""


def read_review(path: Path | None) -> dict:
    if path is None or not path.is_file():
        return {}
    entries: dict[tuple, set[str]] = defaultdict(set)
    for finding in json.loads(path.read_bytes())["findings"]:
        source = finding["source"]
        key = (source["document_id"], source["page_number"], source["quote"],
               finding["subject_inn"], finding["object_inn"], finding["polarity"],
               finding["description"], tuple(finding["conditions"]))
        entries[key].add(finding["result"])
    return {key: next(iter(results)) if len(results) == 1 else "conflicting_review"
            for key, results in entries.items()}


def registry_inn(resolution: DrugResolution | None) -> str | None:
    if resolution is not None and resolution.status == "resolved" and resolution.registration_numbers:
        if any(match.inn == resolution.inn for match in resolution.search.matches):
            return resolution.inn
    return None


def prepare_import(input_path: Path, index: ICD10Index, manifest_path: Path,
                   review_path: Path | None) -> tuple[list[dict], list[dict], dict]:
    payload = input_path.read_bytes()
    snapshot = sha256(payload).hexdigest()
    records = EXPORT.validate_json(payload)
    if not records:
        raise ValueError("The clinical export is empty")
    manifest = {item["CodeVersion"]: item for item in
                json.loads(manifest_path.read_bytes())["items"]}
    review = read_review(review_path)
    sources: dict[str, dict] = {}
    unmapped: dict[str, list[int]] = defaultdict(list)
    mapping_counts: Counter = Counter()
    review_counts: Counter = Counter()
    rows = []
    for number, item in enumerate(records, 1):
        relation = item.relation
        source = relation.source
        document_id = source.document_id
        document = manifest.get(document_id, {})
        if document_id not in sources:
            codes = {entry["MkbCode"] for entry in document.get("Mkbs", [])}
            sources[document_id] = {
                "id": f"{snapshot}:{document_id}", "document_id": document_id,
                "title": document.get("Name"), "codes": sorted(codes & index.names.keys()),
                "unknown_codes": sorted(codes - index.names.keys()),
            }
        subject_inn = item.subject_drug.inn
        object_inn = item.object_drug.inn if item.object_drug is not None else None
        subject_key = "name:" + subject_inn if subject_inn and item.subject_drug.status == "resolved" else None
        object_key = (
            "name:" + object_inn
            if object_inn and item.object_drug is not None and item.object_drug.status == "resolved"
            else None
        )
        method, direct_codes = "not_applicable", ()
        evidence_review = None
        if relation.relation_type == "CONTRAINDICATED_FOR":
            method, direct_codes = index.resolve(relation.object.name)
            if not direct_codes:
                unmapped[relation.object.name].append(number)
            evidence_review = (
                "restriction_wording" if RESTRICTION_IN_QUOTE.search(source.quote)
                else "needs_review"
            )
        else:
            review_key = (document_id, source.page_number, source.quote, subject_inn,
                          object_inn, relation.polarity, relation.description,
                          tuple(relation.conditions))
            evidence_review = review.get(review_key, "unreviewed")
            review_counts[evidence_review] += 1
        mapping_counts[method] += 1
        rows.append({
            "id": f"{snapshot}:{number}", "source_id": sources[document_id]["id"],
            "subject_key": subject_key, "object_key": object_key, "codes": list(direct_codes),
            "registration_inns": [
                name for drug in (item.subject_drug, item.object_drug)
                if (name := registry_inn(drug)) is not None
            ],
            "properties": {
                "snapshot": snapshot, "row_number": number, "relation_type": relation.relation_type,
                "subject_name": relation.subject.name, "object_name": relation.object.name,
                "subject_inn": subject_inn, "object_inn": object_inn,
                "status": relation.status, "polarity": relation.polarity,
                "description": relation.description, "conditions": relation.conditions,
                "document_id": document_id, "location": source.location, "page_number": source.page_number,
                "quote": source.quote, "source_type": source.source_type,
                "icd10_mapping": method, "evidence_review": evidence_review,
            },
        })
    report = {
        "snapshot": snapshot, "input_assertions": len(rows),
        "directly_linked_assertions": sum(bool(row["codes"]) for row in rows),
        "direct_icd10_links": sum(len(row["codes"]) for row in rows),
        "assertions_with_guideline_codes": sum(bool(sources[row["properties"]["document_id"]]["codes"])
                                               for row in rows),
        "mapping_counts": dict(mapping_counts), "interaction_review": dict(review_counts),
        "guidelines_without_codes": sorted(key for key, value in sources.items() if not value["codes"]),
        "unknown_guideline_codes": {key: value["unknown_codes"] for key, value in sources.items()
                                    if value["unknown_codes"]},
        "unmapped_diseases": dict(sorted(unmapped.items())),
    }
    return list(sources.values()), rows, report


def import_assertions(driver: Driver, sources: list[dict], rows: list[dict],
                      *, database: str | None = None) -> dict:
    codes = sorted({code for row in [*sources, *rows] for code in row["codes"]})
    registration_inns = sorted({name for row in rows for name in row["registration_inns"]})

    def write(tx):
        record = tx.run("""
            UNWIND $codes AS code
            OPTIONAL MATCH (target:ICD10 {code: code})
            WITH code, count(target) AS matches
            WHERE matches <> 1
            RETURN collect(code) AS invalid
        """, codes=codes).single(strict=True)
        if record["invalid"]:
            raise ValueError(f"Missing or duplicate ICD10 nodes: {', '.join(record['invalid'])}")
        inn_summary = tx.run(IMPORT_RESOLVED_INNS, inns=registration_inns).consume()
        source_summary = tx.run(IMPORT_SOURCES, sources=sources).consume()
        assertions = tx.run(IMPORT_ASSERTIONS, rows=rows)
        result = assertions.single(strict=True).data()
        assertion_summary = assertions.consume()
        targets = tx.run(IMPORT_TARGETS, rows=rows)
        target_count = targets.single(strict=True)["links"]
        target_summary = targets.consume()
        if result["assertions"] != len(rows) or target_count != sum(len(row["codes"]) for row in rows):
            raise ValueError("Neo4j counts differ from the prepared assertion or ICD-10 link counts")
        counters = [summary.counters for summary in
                    (inn_summary, source_summary, assertion_summary, target_summary)]
        return {
            "imported_assertions": result["assertions"], "linked_targets": target_count,
            "missing_inns": sorted(set(result["missing_inns"])),
            "nodes_created": sum(count.nodes_created for count in counters),
            "relationships_created": sum(count.relationships_created for count in counters),
        }

    with driver.session(database=database) as session:
        for label in ("ClinicalAssertion", "ClinicalAssertionSource"):
            session.run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.id IS UNIQUE").consume()
        return session.execute_write(write)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--icd10", type=Path, default=DEFAULT_ICD10)
    parser.add_argument("--aliases", type=Path, default=DEFAULT_ALIASES)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--interaction-review", type=Path)
    parser.add_argument("--database")
    parser.add_argument("--dry-run", action="store_true", help="Validate without connecting to Neo4j")
    args = parser.parse_args(argv)
    if args.interaction_review is not None and not args.interaction_review.is_file():
        parser.error("--interaction-review file does not exist")
    review_path = args.interaction_review or args.input.with_name("auto_checked_interaction_review.json")
    try:
        index = ICD10Index(args.icd10, args.aliases)
        sources, rows, report = prepare_import(args.input, index, args.manifest, review_path)
        if not args.dry_run:
            from neo4j import GraphDatabase

            from src.config import settings

            with GraphDatabase.driver(settings.neo4j_uri,
                                      auth=(settings.neo4j_user, settings.neo4j_password)) as driver:
                report.update(import_assertions(driver, sources, rows, database=args.database))
    except (OSError, ValueError, DriverError, Neo4jError) as error:
        if isinstance(error, (DriverError, Neo4jError, ValidationError)):
            parser.exit(1, f"Clinical import failed: {type(error).__name__}\n")
        parser.exit(1, f"Clinical import failed: {error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
