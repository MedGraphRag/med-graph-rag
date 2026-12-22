"""Compare OpenRouter models using Neo4j results or reference examples."""

import argparse
import json
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from statistics import median

from pydantic import BaseModel

from src.agents.verdict import (
    MODELS, PROMPT, REQUEST_OPTIONS, SECTION_LABELS, Evidence, Item, Run, match_quote_excerpt, normalize, request_verdict,
    source_id_diagnostics, validation_diagnostics,
)


class Case(BaseModel):
    """Shared evidence and model responses for one test case."""

    evidence: list[Evidence]
    runs: list[Run]
    reference_id: str = ""


def reference_cases() -> list[Case]:
    """Load guideline examples for testing without a running Neo4j database."""
    path = Path(__file__).resolve().parents[2] / "tests" / "clinical_reference_28_3.json"
    examples = json.loads(path.read_text(encoding="utf-8"))["examples"]
    kinds = {"INTERACTS_WITH": "interaction", "CONTRAINDICATED_FOR": "contraindication"}
    cases = []
    for example in examples:
        entry = example["expected"]
        # Keep only affirmed relations and exclude manual annotation hints.
        if entry["polarity"] != "affirmed":
            continue
        source = entry["source"]
        evidence = Evidence(
            pair=normalize(entry["subject"]["name"] + " · " + entry["object"]["name"]),
            kind=kinds[entry["relation_type"]], status=entry["status"],
            conditions=entry["conditions"], quote=source["quote"],
            document_id=source["document_id"], location=source["location"],
        )
        cases.append(Case(evidence=[evidence], runs=[], reference_id=example["id"]))
    return cases


def dataset(cases: list[Case]) -> str:
    """Name the source of the test cases."""
    if cases[0].reference_id:
        return "Учебные фрагменты КР «Ожирение» (28_3), без Neo4j и экспертной проверки"
    return "Результаты чекера Neo4j"


def summary(cases: list[Case]) -> list[dict]:
    """Calculate response counts, passed checks and median response times."""
    rows = []
    for model in dict.fromkeys(run.model for case in cases for run in case.runs):
        runs = [r for case in cases for r in case.runs if r.model == model]
        elapsed = [r.seconds for r in runs if r.raw]
        row = {"Модель": model, "Запросы": len(runs), "Ответы": len(elapsed)}
        fields = ("Источники", "Текст") if runs[0].interactive else (
            "Источники", "Тип и статус", "Условия", "Цитаты", "Текст")
        if runs[0].aggregate:
            fields = ("Источники", "Текст", "Смысл")
        for name in fields:
            row[name] = sum(r.checks.get(name, False) for r in runs)
        row["Все проверки"] = sum(r.accepted for r in runs)
        row["Медиана, с"] = round(median(elapsed), 2) if elapsed else "—"
        rows.append(row)
    return rows


def report(cases: list[Case], timestamp: str) -> str:
    """Create a Markdown report with sources, verdicts and errors."""
    rows = summary(cases)
    interactive = "Цитаты" not in rows[0]
    lines = [
        "# Вердикты по клиническим рекомендациям", "", timestamp, "", dataset(cases), "",
        "Все модели получили одинаковые данные в каждом примере. Числа в столбцах "
        "проверок показывают количество ответов, прошедших проверку целиком. "
        "Медиана учитывает только запросы с текстовым ответом.", "",
        "| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * len(rows[0])) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(map(str, row.values())) + " |")
    lines += [
        "", ("Проверяем ID и текст. Цитаты и условия взяты из графа. " if interactive else
             "Проверяем полноту ссылок, тип и статус, список условий, дословность фрагмента и текст. ")
        + "Это не оценка медицинской точности. "
        "При чтении сравните объяснение с оригиналом, включая отрицания и ограничения.",
    ]
    for number, case in enumerate(cases, 1):
        lines += ["", f"## Пример {number}", ""]
        for i, src in enumerate(case.evidence, 1):
            lines += [
                f"**[{i}] {src.pair}** · {src.kind} · {src.status}", "",
                f"КР {src.document_id} · {src.location}", "",
                "> " + normalize(src.quote), "",
                "Условия — " + (", ".join(src.conditions) or "отдельно не указаны"), "",
            ]
        for run in case.runs:
            failed = [k for k, ok in run.checks.items() if not ok]
            status = run.error or ("Не пройдены проверки — " + ", ".join(failed) if failed
                                   else "Формальные проверки пройдены")
            lines += [f"### {run.model} · {run.seconds} с", "", status, ""]
            if run.finish_reason or run.completion_tokens is not None:
                lines += [
                    f"Завершение — {run.finish_reason or 'не указано'}. "
                    f"Токены генерации — {run.completion_tokens}, "
                    f"рассуждения — {run.reasoning_tokens}.", "",
                ]
            if run.attempts:
                lines += ["HTTP-попытки — " + ", ".join(
                    str(attempt["http_status"]) for attempt in run.attempts
                ), ""]
            if run.checks.get("Источники") is False:
                lines += [source_id_diagnostics(run, len(case.evidence)), ""]
            if run.aggregate and run.judge:
                lines += [f"Проверяющая модель — {run.judge['model']}.", ""]
            if run.aggregate and run.accepted:
                lines += ["**Общий вывод по найденным связям**", "", normalize(run.overview), ""]
                for category, heading in SECTION_LABELS.items():
                    items = [item for item in run.findings if item.category == category]
                    if items:
                        lines += [f"**{heading}**", ""]
                        for item in items:
                            pair = case.evidence[item.id - 1].pair
                            lines += [f"- [{item.id}] {pair} — {normalize(item.explanation)}"]
                        lines.append("")
            elif run.accepted:
                for item in run.items:
                    lines += [f"[{item.id}] {normalize(item.explanation)}", ""]
                    if isinstance(item, Item):
                        quote = case.evidence[item.id - 1].quote
                        lines += ["> " + normalize(match_quote_excerpt(quote, item.excerpt) or quote), ""]
            elif run.interactive and run.verified_items:
                lines += [f"Неполный ответ: формальные проверки прошли {len(run.verified_items)} из "
                          f"{len(case.evidence)} объяснений. Не пройдены: {validation_diagnostics(run)}.", ""]
                for item in run.verified_items:
                    lines += [f"[{item.id}] {normalize(item.explanation)}", ""]
                    if isinstance(item, Item):
                        quote = case.evidence[item.id - 1].quote
                        lines += ["> " + normalize(match_quote_excerpt(quote, item.excerpt) or quote), ""]
                lines += ["Остальные объяснения отклонены; исходные ответы сохранены в JSON.", ""]
            elif run.raw:
                lines += ["Исходный ответ отклонён. Сохранён в JSON для разбора.", ""]
    return "\n".join(lines)


def export_json(cases: list[Case], timestamp: str) -> str:
    """Save the prompt, original evidence and full responses as JSON."""
    return json.dumps({
        "timestamp": timestamp, "dataset": dataset(cases), "prompt": (cases[0].runs[0].system_prompt if cases[0].runs and cases[0].runs[0].interactive else PROMPT),
        "request_options": REQUEST_OPTIONS, "summary": summary(cases),
        "cases": [case.model_dump() for case in cases],
    }, ensure_ascii=False, indent=2)


def slide(cases: list[Case], timestamp: str) -> str:
    """Create a 16:9 SVG comparison table for a presentation."""
    rows = summary(cases)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900">',
        '<rect width="1600" height="900" fill="#ffffff"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def label(x, y, value, size=28, color="#183c38", weight=400, align="start"):
        """Add an escaped text label to the SVG."""
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" '
                     f'fill="{color}" font-weight="{weight}">{escape(str(value))}</text>')

    green = "#007557"
    label(72, 81, "MedGraphRAG   /   OpenRouter", 28, green, 700)
    label(1528, 81, timestamp[:10], 26, align="end")
    label(72, 167, "Насколько вердикты соответствуют данным из КР?", 53, weight=700)
    label(72, 229, f"{dataset(cases)}. Примеров — {len(cases)}.", 30)
    parts.append('<rect x="72" y="295" width="1456" height="86" fill="#e2f4ea" rx="8"/>')
    label(96, 349, "Модель", 26, weight=700)
    columns = [(590, "Ответы"), (780, "Тип и статус"), (970, "Условия"),
               (1135, "Цитаты"), (1310, "Все проверки"), (1460, "Время")]
    if "Смысл" in rows[0]:
        columns = [(580, "Ответы"), (775, "Источники"), (955, "Текст"),
                   (1100, "Смысл"), (1290, "Все проверки"), (1470, "Время")]
    elif "Цитаты" not in rows[0]:
        columns = [(600, "Ответы"), (825, "Источники"), (1040, "Текст"), (1250, "Все проверки"), (1460, "Время")]
    for x, name in columns:
        label(x, 349, name, 23, weight=700, align="middle")
    for i, row in enumerate(rows):
        y = 449 + i * 102
        label(96, y, row["Модель"].removesuffix(":free"), 26, weight=700)
        for x, name in columns:
            if name == "Время":
                value = row["Медиана, с"]
                cell = f"{value} с" if value != "—" else "—"
            else:
                denominator = row["Запросы"] if name == "Ответы" else row["Ответы"]
                cell = f'{row[name]}/{denominator}' if denominator else "—"
            label(x, y, cell, 29, green if name == "Все проверки" else "#183c38", 700, "middle")
        parts.append(f'<path d="M72 {y+35} H1528" stroke="#bfd6cf"/>')
    label(72, 752, "Ответы — доля запросов с текстом. Остальные проверки учитывают только полученные ответы.", 26)
    label(72, 798, "Время — медиана для полученных ответов. Подробные результаты проверок приведены в JSON.", 26)
    label(72, 847, "Формальное совпадение с источником не гарантирует медицинскую точность.", 26, green, 700)
    return "\n".join(parts + ["</g></svg>"])


def graph_cases() -> list[Case]:
    """Collect example drug and disease pairs from the live Neo4j graph."""
    from src.agents.prescription_workflow import build_prescription_workflow, local_prescription_checker

    # Use the same prescription workflow as Streamlit.
    with local_prescription_checker() as checker:
        workflow = build_prescription_workflow(checker)
        links = checker.checkable_links()
        diseases = sorted({(x["inn"], x["icd10_code"]) for x in links if x["icd10_code"]})
        interactions = sorted({tuple(sorted((x["inn"], x["other_inn"])))
                               for x in links if x["other_inn"]})
        cases = []
        for field, pairs in (("icd10_code", diseases), ("second_drug_name", interactions)):
            found = 0
            for first, second in pairs:
                result = workflow.invoke({"drug_name": first, field: second})
                if result["evidence"]:
                    cases.append(Case(evidence=result["evidence"], runs=[]))
                    found += 1
                    if found == 2:
                        break
    return cases


def main() -> None:
    """Run selected models and save the comparison after each request."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true", help="Фрагменты КР 28_3 без Neo4j")
    parser.add_argument("--cases", nargs="+", type=int, help="Номера примеров (начиная с 1)")
    parser.add_argument("--models", nargs="+", choices=MODELS,
                        help="Конкретные бесплатные модели для контрольного прогона")
    args = parser.parse_args()
    if args.cases and any(i < 1 for i in args.cases):
        parser.error("Номера примеров начинаются с 1.")
    if args.reference:
        import os
        from dotenv import load_dotenv
        from pydantic import SecretStr

        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
        key = SecretStr(os.getenv("OPENROUTER_API_KEY", ""))
    else:
        from src.config import settings

        key = settings.openrouter_api_key
    if not key or not key.get_secret_value().strip():
        raise SystemExit("Добавьте OPENROUTER_API_KEY в .env.")
    cases = reference_cases() if args.reference else graph_cases()
    if args.cases:
        if max(args.cases) > len(cases):
            parser.error(f"Доступно примеров: {len(cases)}.")
        cases = [cases[i - 1] for i in dict.fromkeys(args.cases)]
    if not cases:
        raise SystemExit("Чекер не нашёл однозначных пар с цитатами. Проверьте импорт в Neo4j.")
    now = datetime.now(timezone.utc)
    folder = Path("outputs/verdicts") / now.strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    print(f"{dataset(cases)}. Примеров — {len(cases)}. Отчёт — {folder}", flush=True)
    for i, case in enumerate(cases, 1):
        for model in dict.fromkeys(args.models or MODELS):
            run = request_verdict(case.evidence, model, key)
            case.runs.append(run)
            print(i, model, run.error or run.checks, run.seconds,
                  run.finish_reason, run.error_type, flush=True)
            (folder / "responses.json").write_text(export_json(cases, now.isoformat()), encoding="utf-8")
            (folder / "comparison.md").write_text(report(cases, now.isoformat()), encoding="utf-8")
            (folder / "comparison.svg").write_text(slide(cases, now.isoformat()), encoding="utf-8")
    if not any(run.raw for case in cases for run in case.runs):
        raise SystemExit("Нет текстовых ответов. Проверьте сохранённую диагностику.")
    if len(set(args.models or MODELS)) > 1 and not any(
        sum(bool(run.raw) for run in case.runs) >= 2 for case in cases
    ):
        raise SystemExit("Нет общего примера с ответами двух моделей. Сравнение качества неполное.")


if __name__ == "__main__":
    main()
