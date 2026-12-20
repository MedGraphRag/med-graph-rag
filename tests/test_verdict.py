"""Tests for verdict generation, response validation and benchmark exports."""

import json
from unittest.mock import Mock, patch
from xml.etree import ElementTree

import httpx
import pytest
from pydantic import SecretStr

from src.agents.verdict import (
    ENDPOINT, MODELS, Evidence, Run,
    evaluate, match_quote_excerpt, request_options, request_verdict, source_id_diagnostics, source_recommendation, validation_diagnostics,
)
from src.agents.verdict_benchmark import Case, export_json, reference_cases, report, slide, summary

SOURCE = Evidence(
    pair="A + B", status="auto_checked", kind="interaction",
    document_id="demo", location="стр. 1", conditions=["при условии X"],
    quote="Возможно взаимодействие\nпри условии X.",
)
ITEM = dict(id=1, status=SOURCE.status, kind=SOURCE.kind, conditions=SOURCE.conditions,
            excerpt="Возможно взаимодействие при условии X.",
            explanation="В КР описано возможное взаимодействие при условии X.")
SHORT = {"id": 1, "explanation": ITEM["explanation"]}
KEY = SecretStr("fake-test-key")


def test_same_input_across_models_and_export():
    """Check that all models get the same evidence and exports contain no API key."""
    content = json.dumps({"items": [ITEM]}, ensure_ascii=False)
    response = httpx.Response(200, request=httpx.Request("POST", ENDPOINT),
                              json={"choices": [{"message": {"content": content}}]})
    with patch("src.agents.verdict.httpx.post", return_value=response) as post:
        runs = [request_verdict([SOURCE], model, KEY) for model in MODELS]
    assert all(r.accepted for r in runs)
    assert all(c.kwargs["json"]["messages"] == post.call_args.kwargs["json"]["messages"]
               for c in post.call_args_list)
    assert all(c.kwargs["json"]["model"].endswith(":free") for c in post.call_args_list)
    assert all(c.kwargs["json"]["reasoning"] == {"enabled": False}
               and c.kwargs["json"]["max_tokens"] == 1024 for c in post.call_args_list)
    cases = [Case(evidence=[SOURCE], runs=runs)]
    raw = export_json(cases, "demo")
    assert KEY.get_secret_value() not in raw
    assert json.loads(raw)["cases"][0]["runs"][0]["raw"] == content
    assert ITEM["explanation"] in report(cases, "demo")
    assert all(row["Все проверки"] == 1 for row in summary(cases))


def test_output_budget_grows_with_number_of_relations():
    """Check the minimum, scaling and maximum output token limits."""
    assert request_options(1)["max_tokens"] == 1024
    assert request_options(4)["max_tokens"] == 2560
    assert request_options(100)["max_tokens"] == 8192


def test_only_selected_free_models_are_allowed():
    """Reject unlisted models even when they have a free variant."""
    assert len(MODELS) == 3 and len(set(MODELS)) == 3
    assert all(model.endswith(":free") for model in MODELS)
    with patch("src.agents.verdict.httpx.post") as post:
        with pytest.raises(ValueError):
            request_verdict([SOURCE], "unknown/model:free", KEY)
    post.assert_not_called()


@pytest.mark.parametrize("changes, check", [
    ({"status": "confirmed"}, "Тип и статус"),
    ({"kind": "contraindication"}, "Тип и статус"),
    ({"conditions": []}, "Условия"),
    ({"excerpt": "Выдуманная цитата."}, "Цитаты"),
    ({"id": 2}, "Источники"),
    ({"explanation": "Препараты совместимы."}, "Текст"),
    ({"explanation": "Связь описана, так как препарат меняет давление."}, "Текст"),
    ({"explanation": "Риск возрастает в 30 раз."}, "Текст"),
])
def test_bad_answer_hidden_but_saved_for_audit(changes, check):
    """Reject changed evidence fields or unsafe text but keep the raw response."""
    run = Run(model=MODELS[0], seconds=1, raw=json.dumps({"items": [ITEM | changes]}))
    evaluate(run, [SOURCE])
    assert not run.accepted and not run.checks[check]
    cases = [Case(evidence=[SOURCE], runs=[run])]
    assert "отклонён" in report(cases, "demo")
    assert json.loads(export_json(cases, "demo"))["cases"][0]["runs"][0]["raw"] == run.raw


@pytest.mark.parametrize("items", [[], [ITEM, ITEM]])
def test_missing_or_duplicate_source(items):
    """Reject responses with missing or repeated source IDs."""
    run = Run(model=MODELS[0], seconds=1, raw=json.dumps({"items": items}))
    evaluate(run, [SOURCE])
    assert not run.accepted


def test_reordered_sources():
    """Restore the original source order before validating the response."""
    second = SOURCE.model_copy(update={"status": "confirmed"})
    items = [ITEM | {"id": 2, "status": "confirmed"}, ITEM]
    run = Run(model=MODELS[0], seconds=1, raw=json.dumps({"items": items}))
    evaluate(run, [SOURCE, second])
    assert run.accepted and run.items[0].id == 1


def test_missing_typographic_space_after_comma_matches_original_pdf_excerpt():
    quote = "Первая часть #пример**,продолжение текста.\nЕщё одна строка."
    excerpt = "Первая часть #пример**, продолжение текста."
    src = SOURCE.model_copy(update={"quote": quote})
    run = Run(model=MODELS[0], seconds=1, raw=json.dumps({"items": [ITEM | {"excerpt": excerpt}]}))

    evaluate(run, [src])

    assert run.accepted
    assert match_quote_excerpt(quote, excerpt) == "Первая часть #пример**,продолжение текста."
    assert run.items[0].excerpt == excerpt  # Retain exactly what the model returned for the audit.
    output = report([Case(evidence=[src], runs=[run])], "demo")
    assert "> Первая часть #пример**,продолжение текста.\n" in output
    assert "> Первая часть #пример**, продолжение текста.\n" not in output


@pytest.mark.parametrize("quote, excerpt", [
    ("Описание: 1,5 единиц.", "Описание: 1, 5 единиц."),
    ("Описание: 1, 5 единиц.", "Описание: 1,5 единиц."),
    ("Описание: не применять при условии.", "Описание: применять при условии."),
    ("Описание: первая,вторая часть.", "Описание: первая; вторая часть."),
    ("Описание: первый компонент.", "Описание: второй компонент."),
])
def test_quote_matching_does_not_ignore_substantive_changes(quote, excerpt):
    assert match_quote_excerpt(quote, excerpt) is None


def test_excerpt_returns_original_whitespace_and_accepts_space_removed_after_comma():
    quote = "Введение. Первая строка,\n  продолжение текста. Заключение."
    assert match_quote_excerpt(quote, "Первая строка,продолжение текста.") == "Первая строка,\n  продолжение текста."


def response_with_items(items):
    return httpx.Response(200, request=httpx.Request("POST", ENDPOINT), json={
        "choices": [{"message": {"content": json.dumps({"items": items}, ensure_ascii=False)}}],
    })


def test_interactive_verdict_retries_incomplete_sources_with_exact_ids():
    second_source = SOURCE.model_copy(update={"document_id": "demo-2"})
    missing = response_with_items([SHORT])
    complete = response_with_items([SHORT, SHORT | {"id": 2}])
    with patch("src.agents.verdict.httpx.post", side_effect=[missing, complete]) as post:
        run = request_verdict([SOURCE, second_source], MODELS[0], KEY, retry_validation_failure=True)

    assert run.accepted and post.call_count == 2
    requests = [call.kwargs["json"] for call in post.call_args_list]
    assert requests[0]["messages"][1] == requests[1]["messages"][1]
    assert "Ожидаемые id: [1, 2]" in requests[0]["messages"][0]["content"]
    assert "понятный логический вывод именно из этой цитаты" in requests[0]["messages"][0]["content"]
    assert "Предыдущий ответ не прошёл" in requests[1]["messages"][0]["content"]
    assert run.attempts[0]["checks"] == {"Источники": False}
    assert json.loads(run.attempts[0]["raw"])["items"] == [SHORT]
    assert KEY.get_secret_value() not in export_json([Case(evidence=[SOURCE, second_source], runs=[run])], "demo")


def test_interactive_retry_still_rejects_duplicate_sources():
    evidence = [SOURCE, SOURCE]
    with patch("src.agents.verdict.httpx.post", return_value=response_with_items([SHORT, SHORT])) as post:
        run = request_verdict(evidence, MODELS[0], KEY, retry_validation_failure=True)

    assert not run.accepted and post.call_count == 2
    assert source_id_diagnostics(run, len(evidence)) == "Ожидались ID: 1, 2. Получены ID: 1, 1."


def test_benchmark_does_not_retry_incomplete_sources():
    with patch("src.agents.verdict.httpx.post", return_value=response_with_items([ITEM])) as post:
        run = request_verdict([SOURCE, SOURCE], MODELS[0], KEY)

    assert not run.accepted and post.call_count == 1


def test_interactive_verdict_uses_graph_quote_and_short_response():
    with patch("src.agents.verdict.httpx.post", return_value=response_with_items([SHORT])) as post:
        run = request_verdict([SOURCE], MODELS[0], KEY, retry_validation_failure=True)
    assert run.accepted and post.call_count == 1
    assert run.checks == {"Источники": True, "Текст": True}
    assert "excerpt" not in run.system_prompt
    assert run.items[0].model_dump() == SHORT
    cases = [Case(evidence=[SOURCE], runs=[run])]
    assert "Цитаты" not in summary(cases)[0]
    assert "Цитаты" not in slide(cases, "demo")
    assert "Возможно взаимодействие при условии X." in report(cases, "demo")
    assert json.loads(export_json(cases, "demo"))["cases"][0]["evidence"][0]["quote"] == SOURCE.quote


def test_interactive_does_not_accept_model_supplied_quote():
    run = Run(model=MODELS[0], seconds=1, interactive=True, raw=json.dumps({"items": [ITEM]}))
    evaluate(run, [SOURCE])
    assert not run.accepted and not run.verified_items


def test_text_retry_repairs_loperamide_explanation_with_specific_failure():
    # Source text from the project relation 878_1, page 31; model outputs are
    # simulated because the live service is not required for regression tests.
    source = Evidence(
        description="Не рекомендуется использовать Лоперамид у пациентов с энтероколитом, вызванным C. difficile.",
        pair="лоперамид · МКБ-10 A04.7", kind="contraindication", status="auto_checked",
        conditions=["у пациентов с энтероколитом, вызванным C. difficile"],
        document_id="878_1", location="Страница 31, 3.1.1. Общие рекомендации",
        quote="Не рекомендуется использовать препараты, снижающие моторику желудочно-\n"
              "кишечного тракта (например, Лоперамид**) у пациентов с энтероколитом, \n"
              "вызванным C. difficile, для снижения риска развития осложнений [8, 10].",
    )
    item = {"id": 1,
            "explanation": "В КР не рекомендуется использовать лоперамид, поскольку это повышает риск осложнений."}
    assert source_recommendation(source) == (
        "В КР не рекомендуется использовать Лоперамид у пациентов с энтероколитом, вызванным C. difficile. "
        "Цель рекомендации — снижение риска развития осложнений."
    )
    assert source_recommendation(source.model_copy(update={"description": "Другое описание"})) is None
    assert source_recommendation(source.model_copy(update={"conditions": []})) is None
    assert source_recommendation(source.model_copy(update={"quote": source.quote.replace("Не рекомендуется", "Рекомендуется")})) is None
    for reason, expected in [
        ("это необходимо для снижения риска развития осложнений", True),
        ("это необходимо для снижения риска другого события", False),
        ("это повышает риск развития осложнений", False),
    ]:
        candidate = item | {"explanation": source.description[:-1] + ", так как " + reason + "."}
        trial = Run(model=MODELS[0], seconds=0, interactive=True, raw=json.dumps({"items": [candidate]}))
        evaluate(trial, [source])
        assert trial.accepted is expected
    corrected = item | {"explanation": "В КР не рекомендуется использовать лоперамид у пациентов с энтероколитом, "
                                        "вызванным C. difficile. Указанная цель — снижение риска развития осложнений."}
    with patch("src.agents.verdict.httpx.post", side_effect=[response_with_items([item]),
                                                           response_with_items([corrected])]) as post:
        run = request_verdict([source], MODELS[0], KEY, retry_validation_failure=True)

    assert run.accepted and run.items[0].explanation == corrected["explanation"]
    assert "Цитаты" not in run.attempts[0]["item_checks"][1]
    assert run.attempts[0]["item_checks"][1]["Текст"] is False
    messages = post.call_args.kwargs["json"]["messages"]
    assert "ID 1: не удалось сопоставить объяснение модели с источником. Проверьте оборот «поскольку»" in messages[0]["content"]
    assert json.loads(messages[2]["content"])["items"][0] == item
    assert json.loads(messages[1]["content"])[0]["quote"] == source.quote


@pytest.mark.parametrize("connector", ["так как", "поскольку", "потому что"])
def test_causal_clause_is_not_rejected_when_it_occurs_in_source(connector):
    source = SOURCE.model_copy(update={"quote": "Возможно взаимодействие при условии X, так как наблюдалось изменение показателя."})
    item = ITEM | {"excerpt": source.quote,
                   "explanation": f"В КР описано взаимодействие при условии X, {connector} наблюдалось изменение показателя."}
    run = Run(model=MODELS[0], seconds=1, raw=json.dumps({"items": [item]}))
    evaluate(run, [source])
    assert run.accepted
    assert not run.text_issues


def test_exact_attributed_quote_is_valid_but_added_claim_is_not():
    source = SOURCE.model_copy(update={"quote": "Возможно взаимодействие, поскольку наблюдалось изменение показателя."})
    item = ITEM | {"excerpt": source.quote, "explanation": f"В КР указано: «{source.quote}»."}
    run = Run(model=MODELS[0], seconds=1, raw=json.dumps({"items": [item]}))
    evaluate(run, [source])
    assert run.accepted
    run.raw = json.dumps({"items": [item | {"explanation": item["explanation"] + " Принимайте препарат."}]})
    evaluate(run, [source])
    assert not run.accepted
    assert any("принимайте" in issue for issue in run.text_issues[1])


def test_text_retry_identifies_unsupported_number_and_direct_advice():
    item = ITEM | {"explanation": "Назначьте 999 мг."}
    run = Run(model=MODELS[0], seconds=1, raw=json.dumps({"items": [item]}))
    evaluate(run, [SOURCE])
    assert not run.accepted
    assert "недопустимые формулировки: назначьте" in validation_diagnostics(run)
    assert "числа отсутствуют в источнике: 999" in validation_diagnostics(run)


def test_partial_verdict_keeps_only_valid_items_even_if_retry_is_worse():
    evidence = [SOURCE, SOURCE.model_copy(update={"document_id": "demo-2"})]
    bad_items = [SHORT, SHORT | {"id": 2, "explanation": "Непроверенное описание. Назначьте 999 мг."}]
    with patch("src.agents.verdict.httpx.post", side_effect=[response_with_items(bad_items), httpx.ReadTimeout("timeout")]):
        run = request_verdict(evidence, MODELS[0], KEY, retry_validation_failure=True)

    assert not run.accepted and run.selected_attempt == 1
    assert [item.id for item in run.verified_items] == [1]
    assert "Текст (ID 2)" in validation_diagnostics(run)
    output = report([Case(evidence=evidence, runs=[run])], "demo")
    assert "Неполный ответ" in output and ITEM["explanation"] in output
    assert "Непроверенное описание." not in output


@pytest.mark.parametrize("response", [
    httpx.Response(429, request=httpx.Request("POST", ENDPOINT)),
    httpx.Response(200, request=httpx.Request("POST", ENDPOINT), json={"choices": []}),
    httpx.ReadTimeout("fake-test-key"),
])
def test_api_failure(response):
    """Handle API failures safely without exposing the API key."""
    with patch("src.agents.verdict.httpx.post", side_effect=[response]):
        run = request_verdict([SOURCE], MODELS[0], KEY)
    assert not run.accepted and run.error
    cases = [Case(evidence=[SOURCE], runs=[run])]
    assert KEY.get_secret_value() not in export_json(cases, "demo")
    assert summary(cases)[0]["Ответы"] == 0


def test_invalid_json():
    """Reject a response that is not valid JSON."""
    run = Run(model=MODELS[0], seconds=1, raw="не JSON")
    evaluate(run, [SOURCE])
    assert not run.accepted and run.error


def test_truncated_response_records_the_reason():
    """Record incomplete responses and the reason for the token limit failure."""
    response = httpx.Response(200, request=httpx.Request("POST", ENDPOINT), json={
        "choices": [{"finish_reason": "length", "message": {"content": "{"}}],
        "usage": {"completion_tokens": 4096,
                  "completion_tokens_details": {"reasoning_tokens": 4095}},
    })
    with patch("src.agents.verdict.httpx.post", return_value=response) as post:
        run = request_verdict([SOURCE], MODELS[0], KEY)
    assert not run.accepted and run.raw == "{" and "токенов" in run.error
    assert run.finish_reason == "length" and run.reasoning_tokens == 4095
    assert run.completion_tokens == 4096 and run.http_status == 200
    assert post.call_args.kwargs["json"]["reasoning"] == {"enabled": False}
    assert "response_format" not in post.call_args.kwargs["json"]


def test_rate_limit_diagnostics():
    """Keep the HTTP status, retry time and provider error type."""
    response = httpx.Response(
        429, headers={"Retry-After": "30"}, request=httpx.Request("POST", ENDPOINT),
        json={"error": {"metadata": {"error_type": "rate_limit_exceeded"}}},
    )
    with patch("src.agents.verdict.httpx.post", return_value=response):
        run = request_verdict([SOURCE], MODELS[0], KEY)
    assert run.http_status == 429
    assert run.retry_after == "30" and run.error_type == "rate_limit_exceeded"


def test_short_rate_limit_retried_once_and_saved():
    """Retry a short rate limit once and record both attempts."""
    limited = httpx.Response(429, headers={"Retry-After": "5"},
                             request=httpx.Request("POST", ENDPOINT))
    content = json.dumps({"items": [ITEM]}, ensure_ascii=False)
    success = httpx.Response(200, request=httpx.Request("POST", ENDPOINT),
                             json={"choices": [{"message": {"content": content}}]})
    with patch("src.agents.verdict.httpx.post", side_effect=[limited, success]) as post:
        with patch("src.agents.verdict.sleep") as wait:
            run = request_verdict([SOURCE], MODELS[0], KEY)
    assert run.accepted and post.call_count == 2
    assert [attempt["http_status"] for attempt in run.attempts] == [429, 200]
    wait.assert_called_once_with(5)


def test_relaxed_json_mode_accepts_fenced_json():
    """Accept valid JSON wrapped in a Markdown code block."""
    raw = "```json\n" + json.dumps({"items": [ITEM]}, ensure_ascii=False) + "\n```"
    run = Run(model=MODELS[0], seconds=1, raw=raw)
    evaluate(run, [SOURCE])
    assert run.accepted and run.raw == raw


def test_no_request_without_evidence_or_key_or_for_paid_model(monkeypatch):
    """Do not call the API with missing inputs or an unsupported model."""
    post = Mock()
    monkeypatch.setattr(httpx, "post", post)
    for args in [([], MODELS[0], KEY), ([SOURCE], MODELS[0], SecretStr(" ")),
                 ([SOURCE], "paid", KEY)]:
        with pytest.raises(ValueError):
            request_verdict(*args)
    post.assert_not_called()


def test_reference_does_not_invent_graph_status_or_leak_notes():
    """Keep reference cases separate from graph results and omit manual notes."""
    cases = reference_cases()
    assert len(cases) == 4
    assert all(c.reference_id != "sibutramine_controlled_hypertension" for c in cases)
    assert all(c.evidence[0].status == "unresolved" and not c.evidence[0].description for c in cases)
    assert {c.evidence[0].kind for c in cases} == {"interaction", "contraindication"}
    for case in cases:
        case.runs = [Run(model=m, seconds=0.1, error="HTTP 429") for m in MODELS]
    output = slide(cases, "2026-01-01")
    assert ElementTree.fromstring(output).get("viewBox") == "0 0 1600 900"
    assert "0/4" in output and "без Neo4j" in output
    assert "без Neo4j" in report(cases, "demo")


def test_slide_separates_availability_and_quality():
    """Show response availability separately from checks on received answers."""
    accepted = Run(model=MODELS[0], seconds=1, raw=json.dumps({"items": [ITEM]}))
    evaluate(accepted, [SOURCE])
    unavailable = Run(model=MODELS[0], seconds=1, error="HTTP 429")
    cases = [Case(evidence=[SOURCE], runs=[run]) for run in (accepted, unavailable)]
    output = slide(cases, "demo")
    assert ">1/2<" in output and ">1/1<" in output


def test_numbers_checked_against_their_own_source():
    """Reject numbers copied from another relation rather than the current source."""
    other = SOURCE.model_copy(update={"quote": SOURCE.quote + " Пример 25."})
    for index in (1, 2):
        items = [ITEM.copy(), ITEM | {"id": 2}]
        items[index - 1]["explanation"] = "В КР приведён пример 25."
        run = Run(model=MODELS[0], seconds=1, raw=json.dumps({"items": items}))
        evaluate(run, [SOURCE, other])
        assert run.accepted == (index == 2)


@pytest.mark.parametrize("reason, valid", [
    ("из-за высокого риска летального исхода", True),
    ("из-за повышенного риска летального исхода", False),
    ("из-за низкого риска летального исхода", False),
    ("из-за высокого риска другого исхода", False),
    ("не из-за высокого риска летального исхода", False),
    ("из-за высокого риска летального исхода и осложнений", False),
])
def test_interactive_sepsis_risk_paraphrase(reason, valid):
    src = Evidence(
        pair="гидроксиэтилкрахмал · МКБ-10 A41.9 (сепсисе)", kind="contraindication",
        status="auto_checked", conditions=[], document_id="791_1", location="Страница 34",
        quote="Препараты гидроксиэтилкрахмала** противопоказаны к\nприменению при сепсисе "
              "и септическом шоке, так как связаны с высоким\nриском \nлетального \nисхода \n[180].",
    )
    item = {"id": 1, "explanation": f"В КР препараты гидроксиэтилкрахмала противопоказаны при сепсисе {reason}."}
    with patch("src.agents.verdict.httpx.post", return_value=response_with_items([item])) as post:
        run = request_verdict([src], MODELS[0], KEY, retry_validation_failure=True)
    assert run.accepted is valid
    assert post.call_count == (1 if valid else 2)
    assert "при сепсисе и септическом шоке." in source_recommendation(src)
    assert "с высоким риском летального исхода." in source_recommendation(src)
    for changed in ("не связаны с", "могут быть связаны с"):
        altered = src.model_copy(update={"quote": src.quote.replace("связаны с", changed)})
        evaluate(run, [altered])
        assert not run.accepted
        assert source_recommendation(altered) is None
