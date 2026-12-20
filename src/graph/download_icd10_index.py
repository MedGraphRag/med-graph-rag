"""Download a versioned copy of the public Russian ICD-10 alphabetical index."""

import argparse
import gzip
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.parse import urlencode
from urllib.request import Request, urlopen


SOURCE = "https://esnsi.gosuslugi.ru/rest/ext/v1/classifiers/5339"
SOURCE_OID = "1.2.643.5.1.13.13.11.1489"
DEFAULT_VERSION = 503
DEFAULT_INDEX = Path(f"data/raw/icd10_alphabetical_index_{DEFAULT_VERSION}.json.gz")
PAGE_SIZE = 1000


def _read(url: str, **params: int) -> dict:
    request = Request(f"{url}?{urlencode(params)}", headers={"Accept": "application/json"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=30) as response:
                result = json.load(response)
            if result.get("errors"):
                raise ValueError(f"NSI returned errors: {result['errors']}")
            return result
        except (OSError, ValueError):
            if attempt == 3:
                raise
            sleep(2 ** attempt)


def download(version: int, output: Path) -> int:
    metadata = _read(SOURCE, version=version)["classifier"]
    if metadata["version"] != version or metadata["code"] != SOURCE_OID:
        raise ValueError(f"NSI returned a different classifier or version for {SOURCE_OID} version {version}")

    def page(number: int) -> dict:
        return _read(f"{SOURCE}/data", pageNumber=number, pageSize=PAGE_SIZE, version=version)

    first = page(1)
    total = first["total"]
    if not total:
        raise ValueError("The ICD-10 alphabetical index is empty")
    fields = {item["value"]: item["order"] for item in first["header"]}
    name_field = fields["Наименование"]
    code_field = fields["Код МКБ-10"]
    id_field = fields["Уникальный идентификатор"]

    def records(result: dict, number: int) -> list[tuple[str, str, str]]:
        expected = min(PAGE_SIZE, total - PAGE_SIZE * (number - 1))
        # On the last partial page NSI may report the remainder instead of the full total.
        valid_totals = {total, expected} if expected < PAGE_SIZE else {total}
        if result["currentPage"] != number or result["total"] not in valid_totals or len(result["body"]) != expected:
            raise ValueError(f"Incomplete or unexpected NSI page {number}")
        rows = []
        for item in result["body"]:
            values = {element["order"]: element["value"] for element in item["elements"]}
            rows.append((values[id_field], values[name_field], values[code_field]))
        return rows

    rows = records(first, 1)
    with ThreadPoolExecutor(max_workers=4) as workers:
        for number, result in enumerate(workers.map(page, range(2, math.ceil(total / PAGE_SIZE) + 1)), 2):
            rows.extend(records(result, number))
            if number % 10 == 0:
                print(f"NSI: received {len(rows)} of {total} rows", flush=True)
    if len({record_id for record_id, _, _ in rows}) != total:
        raise ValueError("Duplicate identifiers in the ICD-10 alphabetical index download")

    payload = {"source": SOURCE, "oid": SOURCE_OID, "version": version, "entries": sorted(rows)}
    data = gzip.compress(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(), mtime=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as file:
        temporary = Path(file.name)
        file.write(data)
    temporary.replace(output)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, default=DEFAULT_VERSION)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or DEFAULT_INDEX.with_name(f"icd10_alphabetical_index_{args.version}.json.gz")
    print(f"Saved {download(args.version, output)} records to {output}")


if __name__ == "__main__":
    main()
