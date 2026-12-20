import json
from unittest.mock import patch

import httpx
import pytest
from pydantic import SecretStr

from src.agents.combined_verdict import request_combined_verdict
from src.agents.verdict import ENDPOINT, MODELS, Evidence
from src.agents.verdict_benchmark import Case, export_json, report, slide, summary

KEY = SecretStr("test-secret")
SOURCES = [
    Evidence(pair="А · Z99.9", kind="contraindication", status="auto_checked", document_id="a",
             location="стр. 1", conditions=["при X"], quote="А не рекомендуется при X."),
    Evidence(pair="А + Б", kind="interaction", status="confirmed", document_id="b",
             location="стр. 2", conditions=[], quote="Для А и Б описано взаимодействие."),
]
DRAFT = {"source_ids": [1, 2], "conclusion": "При X А не рекомендуется. Для А и Б описано взаимодействие."}
PASS = {"supported": True, "checks": [{"id": 1, "result": "ok"}, {"id": 2, "result": "ok"}]}


def response(data):
    return httpx.Response(200, request=httpx.Request("POST", ENDPOINT), json={
        "choices": [{"message": {"content": json.dumps(data)}}],
    })


def run_calls(*payloads):
    with patch("httpx.post", side_effect=[response(p) if isinstance(p, dict) else p for p in payloads]) as post:
        run = request_combined_verdict(SOURCES, MODELS[0], KEY)
    assert post.call_count == len(payloads)
    return run


@pytest.mark.parametrize("bad", [
    {"supported": "true", "checks": PASS["checks"]},
    {"supported": True, "checks": PASS["checks"][:1]},
    {"supported": True, "checks": PASS["checks"][:1] * 2},
    {"supported": True, "checks": [{"id": 3, "result": "ok"}, {"id": 2, "result": "ok"}]},
    httpx.ReadTimeout("timeout"),
])
def test_judge_unavailable_or_invalid_blocks_output(bad):
    run = run_calls(DRAFT, bad)
    assert not run.accepted and not run.conclusion and not run.verified_items
    assert DRAFT["conclusion"] not in report([Case(evidence=SOURCES, runs=[run])], "demo")


@pytest.mark.parametrize("bad", [
    DRAFT | {"source_ids": [2, 2]}, DRAFT | {"source_ids": [1]},
    DRAFT | {"conclusion": "Назначьте А."}, DRAFT | {"conclusion": "Эффект в 888 раз."},
])
def test_local_guard_rejects_without_review(bad):
    run = run_calls(bad, bad)
    assert not run.accepted and not run.judge


def test_judge_rejects_one_pair_and_checks_revised_combined_text():
    rejected = {"supported": True, "checks": [{"id": 1, "result": "conditions"}, {"id": 2, "result": "ok"}]}
    wrong = DRAFT | {"conclusion": "А противопоказан всегда. Для А и Б описано взаимодействие."}
    run = run_calls(wrong, rejected, DRAFT, PASS)
    assert run.accepted and run.conclusion == DRAFT["conclusion"]
    assert run.attempts[0]["checks"]["Смысл"] is False
    cases = [Case(evidence=SOURCES, runs=[run])]
    assert summary(cases)[0]["Смысл"] == 1 and "Смысл" in slide(cases, "demo")
    assert wrong["conclusion"] not in report(cases, "demo")
    assert DRAFT["conclusion"] in report(cases, "demo")
    raw = export_json(cases, "demo")
    assert "conditions" in raw and KEY.get_secret_value() not in raw


def test_global_rejection_blocks_even_if_all_individual_ids_pass():
    rejected = PASS | {"supported": False}
    run = run_calls(DRAFT, rejected, DRAFT, rejected)
    assert not run.accepted and not run.conclusion


def auto_calls(*payloads):
    from src.agents.combined_verdict import request_automatic_verdict

    with patch("httpx.post", side_effect=[response(p) if isinstance(p, dict) else p for p in payloads]) as post:
        runs = request_automatic_verdict(SOURCES, KEY)
    assert post.call_count == len(payloads)
    return runs, [c.kwargs["json"]["model"] for c in post.call_args_list]


def test_auto_primary_accepted_stops():
    runs, models = auto_calls(DRAFT, PASS)
    assert models == [MODELS[0], MODELS[1]]
    assert runs[0].accepted


def test_auto_judge_timeout_preserves_draft_and_audit():
    runs, models = auto_calls(DRAFT, httpx.ReadTimeout("timeout"), PASS)
    assert models == [MODELS[0], MODELS[1], MODELS[2]]
    assert runs[0].accepted and runs[0].judge["model"] == MODELS[2]
    assert runs[0].judge["previous_failures"][0]["model"] == MODELS[1]


def test_auto_rejection_requires_new_text_before_switching_author():
    rejected = PASS | {"supported": False, "issue": "conditions"}
    second = DRAFT | {"conclusion": "Второй вариант."}
    third = DRAFT | {"conclusion": "Третий вариант."}
    runs, models = auto_calls(DRAFT, rejected, second, rejected, third, PASS)
    assert models == [MODELS[i] for i in (0, 1, 0, 1, 2, 1)]
    assert not runs[0].accepted and runs[1].accepted


def test_auto_never_sends_identical_rejected_draft_to_different_judge():
    rejected = PASS | {"supported": False, "issue": "contradiction"}
    runs, models = auto_calls(DRAFT, rejected, DRAFT, DRAFT, DRAFT, DRAFT, DRAFT)
    assert models == [MODELS[i] for i in (0, 1, 0, 2, 2, 1, 1)]
    assert len(runs) == 3 and not any(r.accepted for r in runs)


def test_auto_last_author_uses_lightning_and_bad_json_retries():
    runs, models = auto_calls(httpx.ReadTimeout("timeout"), httpx.ReadTimeout("timeout"), {}, DRAFT, PASS)
    assert models == [MODELS[i] for i in (0, 2, 1, 1, 0)]
    assert runs[-1].accepted and runs[-1].selected_attempt == 2


def test_auto_authentication_failure_stops():
    runs, models = auto_calls(httpx.Response(401, request=httpx.Request("POST", ENDPOINT)))
    assert models == [MODELS[0]] and not runs[0].accepted


@pytest.mark.parametrize("at_review", [False, True])
def test_daily_free_limit_stops_all_free_requests(at_review):
    limited = httpx.Response(429, request=httpx.Request("POST", ENDPOINT),
                             json={"error": {"message": "Rate limit exceeded: free-models-per-day."}})
    runs, models = auto_calls(*([DRAFT, limited] if at_review else [limited]))
    assert len(runs) == 1 and not runs[0].accepted
    assert "дневной лимит" in runs[0].error
    assert len(models) == (2 if at_review else 1)
