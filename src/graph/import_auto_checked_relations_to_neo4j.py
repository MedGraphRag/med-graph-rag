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

from src.graph.disease_name_to_icd10 import DEFAULT_ALIASES, DEFAULT_ICD10, ICD10Index, disease_key, normalize_disease
from src.graph.download_icd10_index import DEFAULT_INDEX
from src.graph.guideline_abbreviations import abbreviation_key, read_guideline_abbreviations
from src.graph.guideline_coding import GuidelineCoding
from src.graph.manual_icd10_mappings import DEFAULT_MANUAL_MAPPINGS, ManualMappings
from src.nlp.clinical_resolver import DrugResolution, ResolvedClinicalRelation


DEFAULT_MANIFEST = Path("data/processed/cr_manifest.json")
EXPORT = TypeAdapter(list[ResolvedClinicalRelation])
RESTRICTION_IN_QUOTE = re.compile(
    r"\b(?:противопоказ\w*|не\s+(?:рекоменд\w*|применя\w*|назнача\w*|допуска\w*)"
    r"|(?:следует|рекомендуется)\s+избегать)\b", re.IGNORECASE,
)
AGE_IS_RESTRICTION = re.compile(
    r"противопоказанием\s+(?:к|для)\s+[^.!?]{1,240}\s+является\s+(?:детский\s+)?возраст"
    r"(?:\s+(?:до|младше|моложе)\s+\d+\s*(?:лет|год\w*|мес\.?|месяц\w*))?"
    r"(?:\s*\[[0-9 ,;-]+\])?\.?"
)
RISK_INTRODUCTION = re.compile(
    r"\b(?:из-за|ввиду|в связи с)\s+(?:возможн\w+\s+)?(?:высок\w+\s+|повышен\w+\s+)?"
    r"риск\w*\s+(?:(?:развити\w*|возникновени\w*|появлени\w*)\s+)?"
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
UNWIND row.targets AS target_row
MATCH (target:ICD10 {code: target_row.code})
MERGE (assertion)-[binding:TARGET_ICD10]->(target)
SET binding += target_row.properties
RETURN count(*) AS links, count(binding.mapping_reason) AS reasons, count(binding.evidence_ref) AS evidence_refs
"""

VALIDATE_TARGET_CODES = """
UNWIND $codes AS code
OPTIONAL MATCH (target:ICD10 {code: code})
WITH code, count(target) AS matches
WHERE matches <> 1
RETURN collect(code) AS invalid
"""

UPDATE_MANUAL_ASSERTIONS = """
UNWIND $rows AS row
MATCH (assertion:ClinicalAssertion {id: row.id})
SET assertion.icd10_mapping = row.properties.icd10_mapping,
    assertion.icd10_candidates = null,
    assertion.evidence_review = row.properties.evidence_review
RETURN count(*) AS assertions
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


def only_in_risk_clause(name: str, quote: str) -> bool:
    key = disease_key(name)
    if not key:
        return False
    mention = re.compile(rf"(?<![\w-]){re.escape(key)}(?![\w-])")
    risk_starts = {risk.end() for risk in RISK_INTRODUCTION.finditer(quote)}
    mentions = {match.start() for match in mention.finditer(quote)} if risk_starts else set()
    return bool(mentions) and mentions <= risk_starts


def prepare_import(input_path: Path, index: ICD10Index, manifest_path: Path,
                   review_path: Path | None, *, guideline_pages: Path | None = None,
                   manual_mappings: ManualMappings | None = None) -> tuple[list[dict], list[dict], dict]:
    payload = input_path.read_bytes()
    snapshot = sha256(payload).hexdigest()
    records = EXPORT.validate_json(payload)
    if not records:
        raise ValueError("The clinical export is empty")
    manifest = {item["CodeVersion"]: item for item in
                json.loads(manifest_path.read_bytes())["items"]}
    pages = guideline_pages or input_path.with_name("pages")
    requested: dict[str, set[str]] = defaultdict(set)
    coding_documents: set[str] = set()
    if pages.is_dir():
        for item in records:
            relation = item.relation
            if relation.relation_type != "CONTRAINDICATED_FOR":
                continue
            document_id = relation.source.document_id
            resolution = index.resolve_disease(relation.object.name, document_id=document_id)
            if resolution.method == "alphabetical_index" or (not resolution.codes and resolution.method != "condition_only"):
                coding_documents.add(document_id)
            if not resolution.codes and (key := abbreviation_key(relation.object.name)):
                requested[document_id].add(key)
    abbreviations = read_guideline_abbreviations(pages, requested)
    coding = GuidelineCoding(pages, coding_documents, set(index.names))
    review = read_review(review_path)
    sources: dict[str, dict] = {}
    unmapped: dict[str, list[int]] = defaultdict(list)
    mapping_review = []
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
        candidate_codes = ()
        expanded_names = ()
        definition_page = None
        coding_page = None
        index_entries = ()
        evidence_review = None
        manual_rules = ()
        if relation.relation_type == "CONTRAINDICATED_FOR":
            key = abbreviation_key(relation.object.name)
            definitions = abbreviations.get(document_id, {}).get(key) if key else None
            resolution = index.resolve_disease(relation.object.name, quote=source.quote, document_id=document_id,
                                               definitions=definitions,
                                               guideline_codes=coding.get(document_id, relation.object.name, definitions))
            method, direct_codes, candidate_codes = resolution.method, resolution.codes, resolution.candidates
            expanded_names, definition_page = resolution.expanded_names, resolution.definition_page
            coding_page = resolution.coding_page
            index_entries = resolution.index_entries
            if manual_mappings is not None:
                manual_rules = manual_mappings.for_disease(document_id, relation.object.name, source.page_number)
            if manual_rules:
                method = "manual_review"
                direct_codes = tuple(rule.code for rule in manual_rules)
                candidate_codes = ()
            quote_text = normalize_disease(source.quote)
            age_is_restriction = bool(AGE_IS_RESTRICTION.fullmatch(quote_text))
            outcome_is_not_target = only_in_risk_clause(relation.object.name, quote_text)
            if age_is_restriction:
                # The diagnosis describes the treatment setting. The only restriction in the quote is age.
                method = "condition_only"
                candidate_codes = direct_codes or candidate_codes
                direct_codes = ()
            elif outcome_is_not_target:
                method = "outcome_in_quote"
                candidate_codes = direct_codes or candidate_codes
                direct_codes = ()
            if not direct_codes:
                unmapped[relation.object.name].append(number)
                if method != "unmapped":
                    mapping_review.append({
                        "row_number": number, "name": relation.object.name, "document_id": document_id,
                        "page_number": source.page_number, "method": method,
                        "candidate_codes": list(candidate_codes), "quoted_codes": list(resolution.quoted_codes),
                        **({"expanded_names": list(expanded_names)} if expanded_names else {}),
                        **({"index_entries": list(index_entries)} if index_entries else {}),
                    })
            evidence_review = (
                "condition_in_quote" if age_is_restriction
                else "outcome_in_quote" if outcome_is_not_target
                else "restriction_wording" if RESTRICTION_IN_QUOTE.search(source.quote)
                else "needs_review"
            )
        else:
            review_key = (document_id, source.page_number, source.quote, subject_inn,
                          object_inn, relation.polarity, relation.description,
                          tuple(relation.conditions))
            evidence_review = review.get(review_key, "unreviewed")
            review_counts[evidence_review] += 1
        mapping_counts[method] += 1
        provenance = {rule.code: rule for rule in manual_rules} if method == "manual_review" else {}
        targets = []
        for code in direct_codes:
            rule = provenance.get(code)
            targets.append({"code": code, "properties": {
                "method": method,
                "mapping_reason": rule.mapping_reason if rule else None,
                "evidence_ref": rule.evidence_ref if rule else None,
                "rule_id": rule.rule_id if rule else None,
                "requires_context": rule.requires_context if rule else None,
            }})
        rows.append({
            "id": f"{snapshot}:{number}", "source_id": sources[document_id]["id"],
            "subject_key": subject_key, "object_key": object_key, "codes": list(direct_codes), "targets": targets,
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
                "icd10_candidates": list(candidate_codes) if candidate_codes else None,
                "icd10_expanded_names": list(expanded_names) if expanded_names else None,
                "icd10_definition_page": definition_page,
                "icd10_coding_page": coding_page,
                "icd10_index_entries": list(index_entries) if index_entries else None,
            },
        })
    report = {
        "snapshot": snapshot, "input_assertions": len(rows),
        "directly_linked_assertions": sum(bool(row["codes"]) for row in rows),
        "direct_icd10_links": sum(len(row["codes"]) for row in rows),
        "manual_icd10_links": sum(len(row["targets"]) for row in rows if row["properties"]["icd10_mapping"] == "manual_review"),
        "assertions_with_guideline_codes": sum(bool(sources[row["properties"]["document_id"]]["codes"])
                                               for row in rows),
        "mapping_counts": dict(mapping_counts), "interaction_review": dict(review_counts),
        "icd10_mapping_inputs": {
            "catalogue_sha256": index.catalogue_sha256, "aliases_sha256": index.aliases_sha256,
            "guideline_abbreviations_sha256": sha256(json.dumps(abbreviations, sort_keys=True).encode()).hexdigest(),
            "guideline_coding_sha256": sha256(json.dumps(coding.entries, sort_keys=True).encode()).hexdigest(),
            "alphabetical_index_version": index.alphabetical.version,
            "alphabetical_index_sha256": index.alphabetical.sha256,
            "manual_mappings_sha256": manual_mappings.sha256 if manual_mappings else None,
        },
        "icd10_mapping_review": mapping_review,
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
        record = tx.run(VALIDATE_TARGET_CODES, codes=codes).single(strict=True)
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


def import_manual_targets(driver: Driver, rows: list[dict], *, database: str | None = None) -> dict:
    rows = [row for row in rows if row["properties"]["icd10_mapping"] == "manual_review"]
    if not rows:
        return {"updated_assertions": 0, "documented_manual_links": 0}
    codes = sorted({code for row in rows for code in row["codes"]})
    expected_links = sum(len(row["targets"]) for row in rows)

    def write(tx):
        invalid = tx.run(VALIDATE_TARGET_CODES, codes=codes).single(strict=True)["invalid"]
        if invalid:
            raise ValueError(f"Missing or duplicate ICD10 nodes: {', '.join(invalid)}")
        assertions = tx.run(UPDATE_MANUAL_ASSERTIONS, rows=rows).single(strict=True)["assertions"]
        if assertions != len(rows):
            raise ValueError(f"Only {assertions} of {len(rows)} manually reviewed assertions already exist in Neo4j")
        result = tx.run(IMPORT_TARGETS, rows=rows).single(strict=True)
        if any(result[key] != expected_links for key in ("links", "reasons", "evidence_refs")):
            raise ValueError("The stored manual ICD-10 links or provenance differ from the prepared records")
        return {"updated_assertions": assertions, "documented_manual_links": result["links"]}

    with driver.session(database=database) as session:
        return session.execute_write(write)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--icd10", type=Path, default=DEFAULT_ICD10)
    parser.add_argument("--alphabetical-index", type=Path, help="Versioned NSI snapshot (.json.gz)")
    parser.add_argument("--aliases", type=Path, default=DEFAULT_ALIASES)
    parser.add_argument("--manual-mappings", type=Path, help="Manually verified ICD-10 mappings and their provenance")
    parser.add_argument("--manual-icd10-only", action="store_true", help="Update only manually reviewed links on existing assertions")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--guideline-pages", type=Path, help="Prepared page checkpoints (defaults to sibling pages/)")
    parser.add_argument("--interaction-review", type=Path)
    parser.add_argument("--database")
    parser.add_argument("--dry-run", action="store_true", help="Validate without connecting to Neo4j")
    args = parser.parse_args(argv)
    if args.interaction_review is not None and not args.interaction_review.is_file():
        parser.error("--interaction-review file does not exist")
    if args.guideline_pages is not None and not args.guideline_pages.is_dir():
        parser.error("--guideline-pages directory does not exist")
    review_path = args.interaction_review or args.input.with_name("auto_checked_interaction_review.json")
    try:
        alphabetical_path = args.alphabetical_index or (DEFAULT_INDEX if DEFAULT_INDEX.is_file() else None)
        index = ICD10Index(args.icd10, args.aliases, alphabetical_path)
        mappings_path = args.manual_mappings or (DEFAULT_MANUAL_MAPPINGS if DEFAULT_MANUAL_MAPPINGS.is_file() else None)
        manual = ManualMappings(mappings_path, set(index.names)) if mappings_path else None
        if args.manual_icd10_only and manual is None:
            parser.error("--manual-icd10-only requires a manual mapping file")
        sources, rows, report = prepare_import(args.input, index, args.manifest, review_path,
                                               guideline_pages=args.guideline_pages, manual_mappings=manual)
        if not args.dry_run:
            from neo4j import GraphDatabase

            from src.config import settings

            with GraphDatabase.driver(settings.neo4j_uri,
                                      auth=(settings.neo4j_user, settings.neo4j_password)) as driver:
                if args.manual_icd10_only:
                    report.update(import_manual_targets(driver, rows, database=args.database))
                else:
                    report.update(import_assertions(driver, sources, rows, database=args.database))
    except (OSError, ValueError, DriverError, Neo4jError) as error:
        if isinstance(error, (DriverError, Neo4jError, ValidationError)):
            parser.exit(1, f"Clinical import failed: {type(error).__name__}\n")
        parser.exit(1, f"Clinical import failed: {error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
