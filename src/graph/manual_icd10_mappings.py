"""Read document-scoped, manually verified ICD-10 decisions with provenance."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path

from src.graph.disease_name_to_icd10 import disease_key


DEFAULT_MANUAL_MAPPINGS = Path(__file__).resolve().parents[2] / "data/reference/icd10_manual_mappings.tsv"
FIELDS = ("rule_id", "document_id", "disease_name", "code", "mapping_reason", "evidence_ref", "page_number", "requires_context")
REQUIRED_FIELDS = tuple(field for field in FIELDS if field != "page_number")


@dataclass(frozen=True)
class ManualMapping:
    code: str
    rule_id: str
    mapping_reason: str
    evidence_ref: str
    requires_context: bool


class ManualMappings:
    def __init__(self, path: Path, known_codes: set[str]):
        raw = path.read_bytes()
        self.sha256 = sha256(raw).hexdigest()
        self.rules: dict[tuple[str, str, int | None], list[ManualMapping]] = defaultdict(list)
        reader = csv.DictReader(StringIO(raw.decode("utf-8-sig")), delimiter="\t")
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Invalid manual ICD-10 mapping columns in {path}")
        rule_ids: set[str] = set()
        for row in reader:
            if None in row or row.get("page_number") is None or not all(row.get(key) and row[key].strip() for key in REQUIRED_FIELDS):
                raise ValueError(f"Incomplete manual ICD-10 mapping at {path}:{reader.line_num}")
            rule_id, document, names, code, reason, evidence, page, context = (row[key].strip() for key in FIELDS)
            if code not in known_codes or rule_id in rule_ids:
                raise ValueError(f"Unknown code or duplicate manual ICD-10 rule at {path}:{reader.line_num}")
            if context not in {"true", "false"}:
                raise ValueError(f"Invalid requires_context at {path}:{reader.line_num}")
            if page and (not page.isdecimal() or int(page) <= 0):
                raise ValueError(f"Invalid assertion page at {path}:{reader.line_num}")
            rule_ids.add(rule_id)
            rule = ManualMapping(code, rule_id, reason, evidence, context == "true")
            for name in names.split("|"):
                key = (document, disease_key(name), int(page) if page else None)
                if not key[1] or any(existing.code == code for existing in self.rules[key]):
                    raise ValueError(f"Empty name or overlapping manual ICD-10 rule at {path}:{reader.line_num}")
                self.rules[key].append(rule)

    def for_disease(self, document_id: str, disease_name: str, page_number: int | None = None) -> tuple[ManualMapping, ...]:
        name = disease_key(disease_name)
        return tuple(self.rules.get((document_id, name, page_number)) or self.rules.get((document_id, name, None), ()))
