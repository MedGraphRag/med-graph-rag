"""Tests for verdict generation, response validation and benchmark exports."""

import json
from unittest.mock import Mock, patch
from xml.etree import ElementTree

import httpx
import pytest
from pydantic import SecretStr

from src.agents.verdict import (
    ENDPOINT, MODELS, Evidence, Run,
    evaluate, request_options, request_verdict,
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
