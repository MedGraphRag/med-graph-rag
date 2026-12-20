"""Resolve extracted disease names against the project's ICD-10 edition."""

import json
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Literal


DEFAULT_ICD10 = Path("data/processed/icd10.json")
DEFAULT_ALIASES = Path(__file__).resolve().parents[2] / "data/reference/disease_name_to_icd10_aliases.tsv"

# Persisted direct mapping methods, including graphs imported by the extended mapper
# on feat/streamlit-langgraph-prescription-check.
ICD10MappingMethod = Literal[
    "exact_name", "curated_alias", "contextual_alias", "explicit_quote", "inflected_name",
    "guideline_abbreviation", "guideline_coding", "alphabetical_index", "manual_review",
]


def normalize_disease(name: str) -> str:
    text = unicodedata.normalize("NFKC", name).casefold().replace("ё", "е")
    return " ".join(text.split())


class ICD10Index:
    def __init__(self, path: Path, aliases_path: Path):
        data = json.loads(path.read_bytes())
        self.names = {node["code"]: node["name"] for node in data["nodes"]}
        self.codes_by_name: dict[str, set[str]] = defaultdict(set)
        for code, name in self.names.items():
            self.codes_by_name[normalize_disease(name)].add(code)

        self.aliases: dict[str, tuple[str, ...]] = {}
        for number, line in enumerate(aliases_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line or line.startswith("#"):
                continue
            code_text, separator, names = line.partition("\t")
            codes = tuple(code_text.split())
            if not separator or not codes or any(code not in self.names for code in codes):
                raise ValueError(f"Invalid ICD-10 alias codes at {aliases_path}:{number}: {code_text}")
            for name in names.split("|"):
                key = normalize_disease(name)
                if not key or key in self.aliases:
                    raise ValueError(f"Empty or duplicate ICD-10 alias at {aliases_path}:{number}: {name}")
                self.aliases[key] = codes

    def resolve(self, name: str) -> tuple[str, tuple[str, ...]]:
        key = normalize_disease(name)
        if key in self.aliases:
            return "curated_alias", self.aliases[key]
        exact = tuple(sorted(self.codes_by_name.get(key, ())))
        if len(exact) == 1:
            return "exact_name", exact
        if exact:
            return "ambiguous_name", ()
        return "unmapped", ()
