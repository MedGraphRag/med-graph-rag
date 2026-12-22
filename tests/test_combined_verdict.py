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
DRAFT = {
    "summary": "Найдены ограничение и взаимодействие.",
    "findings": [
        {"id": 1, "category": "precaution", "explanation": "Не рекомендуется при X."},
        {"id": 2, "category": "interaction", "explanation": "Описано взаимодействие."},
    ],
}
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
    assert not run.accepted and not run.overview and not run.verified_items
    assert DRAFT["summary"] not in report([Case(evidence=SOURCES, runs=[run])], "demo")


@pytest.mark.parametrize("bad", [
    DRAFT | {"findings": DRAFT["findings"][1:] * 2}, DRAFT | {"findings": DRAFT["findings"][:1]},
    DRAFT | {"summary": "Назначьте А."}, DRAFT | {"summary": "Эффект в 888 раз."},
])
def test_local_guard_rejects_without_review(bad):
    run = run_calls(bad, bad)
    assert not run.accepted and not run.judge


def test_judge_rejects_one_pair_and_checks_revised_combined_text():
    rejected = {"supported": True, "checks": [{"id": 1, "result": "conditions"}, {"id": 2, "result": "ok"}]}
    wrong = DRAFT | {"summary": "А противопоказан всегда. Для А и Б описано взаимодействие."}
    run = run_calls(wrong, rejected, DRAFT, PASS)
    assert run.accepted and run.overview == DRAFT["summary"]
    assert run.attempts[0]["checks"]["Смысл"] is False
    cases = [Case(evidence=SOURCES, runs=[run])]
    assert summary(cases)[0]["Смысл"] == 1 and "Смысл" in slide(cases, "demo")
    assert wrong["summary"] not in report(cases, "demo")
    assert DRAFT["summary"] in report(cases, "demo")
    raw = export_json(cases, "demo")
    assert "conditions" in raw and KEY.get_secret_value() not in raw


def test_global_rejection_blocks_even_if_all_individual_ids_pass():
    rejected = PASS | {"supported": False}
    run = run_calls(DRAFT, rejected, DRAFT, rejected)
    assert not run.accepted and not run.overview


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
    second = DRAFT | {"summary": "Второй вариант."}
    third = DRAFT | {"summary": "Третий вариант."}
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


def test_structured_evidence_reaches_judge_and_report():
    with patch("httpx.post", side_effect=[response(DRAFT), response(PASS)]) as post:
        run = request_combined_verdict(SOURCES, MODELS[0], KEY)
    assert run.accepted
    assert json.loads(post.call_args.kwargs["json"]["messages"][1]["content"])["draft"] == DRAFT
    output = report([Case(evidence=SOURCES, runs=[run])], "demo")
    assert "Ограничения и предостережения" in output and "Взаимодействия препаратов" in output
    assert "Что нужно уточнить" not in output and "**Итог**" not in output and "Требуется уточнение контекста" not in output
    assert run.findings[0].id == 1


@pytest.mark.parametrize("change", [
    {"explanation": "Эффект в 55 раз."}, {"category": "interaction"},
    {"explanation": "Условие не уточнено."},
    {"explanation": "При рСКФ ≥ 30 мл/мин/1,73 м²."},
    {"explanation": "При рСКФ < 30 мг."},
])
def test_local_checks_are_source_specific(change):
    from src.agents.combined_verdict import Draft, draft_issues

    sources = [SOURCES[0].model_copy(update={"conditions": ["при рСКФ < 30 мл/мин/1,73 м2"]}),
               SOURCES[1].model_copy(update={"quote": "Значение 55."})]
    valid = DRAFT["findings"][0] | {"explanation": "При рСКФ < 30 мл/мин/1,73 м²."}
    draft = Draft.model_validate(DRAFT | {"findings": [valid, DRAFT["findings"][1]]})
    assert not draft_issues(draft, sources)
    bad = Draft.model_validate(DRAFT | {"findings": [valid | change, DRAFT["findings"][1]]})
    assert 1 in draft_issues(bad, sources)
    if "55" in change.get("explanation", ""):
        assert "число из другой записи" in " ".join(draft_issues(bad, sources)[1])


@pytest.mark.parametrize("word,sign", [
    ("ниже", "<"), ("менее", "<"), ("меньше чем", "<"), ("выше", ">"),
    ("более", ">"), ("превышает", ">"), ("не менее", "≥"), ("не ниже", "≥"),
    ("не более чем", "≤"), ("не превышает", "≤"), ("не выше", "≤"),
])
def test_threshold_equivalence(word, sign):
    from src.agents.combined_verdict import _thresholds

    assert _thresholds(f"рСКФ {word} 30 мл/мин/1,73 м²") == _thresholds(f"{sign}30 мл/мин/1.73 м2")
    assert _thresholds(f"АД {word} 145/90 мм рт.ст.") == _thresholds(f"{sign} 145/90 мм рт. ст.")


@pytest.mark.parametrize("value", ["не ниже 30 мл/мин/1,73 м2", "выше 30 мл/мин/1,73 м2",
                                   "ниже 30 мг", "ниже 30", "ниже 31 мл/мин/1,73 м2"])
def test_changed_word_threshold_is_rejected(value):
    from src.agents.combined_verdict import Draft, draft_issues

    src = SOURCES[0].model_copy(update={"conditions": ["рСКФ < 30 мл/мин/1,73 м2"]})
    draft = Draft.model_validate(DRAFT)
    draft.findings[0].explanation = "При рСКФ " + value
    assert 1 in draft_issues(draft, [src, SOURCES[1]])


def test_diabetes_and_disclaimer_reach_independent_review():
    src = SOURCES[0].model_copy(update={"pair": "А · E11 (СД 2)", "conditions": ["рСКФ < 30 мл/мин/1,73 м2"]})
    draft = DRAFT | {
        "summary": "Ограничения при диабете 2 типа.",
        "findings": [DRAFT["findings"][0] | {"explanation": "При рСКФ менее 30 мл/мин/1,73 м²."},
                     DRAFT["findings"][1]],
    }
    with patch("httpx.post", side_effect=[response(draft), response(PASS)]) as post:
        run = request_combined_verdict([src, SOURCES[1]], MODELS[0], KEY)
    assert run.accepted and post.call_count == 2
    assert json.loads(post.call_args.kwargs["json"]["messages"][1]["content"])["draft"] == draft


@pytest.mark.parametrize("summary", ["Диабет 1 типа.", "СД 2, доза 2 мг.", "Схема безопасна.",
                                     "Нельзя делать выводы о безопасности. Назначьте препарат."])
def test_overview_still_rejects_unsupported_claims(summary):
    from src.agents.combined_verdict import Draft, draft_issues

    src = SOURCES[0].model_copy(update={"pair": "А · E11 (СД 2)"})
    assert 0 in draft_issues(Draft.model_validate(DRAFT | {"summary": summary}), [src, SOURCES[1]])


def test_longer_summary_still_has_limit():
    from pydantic import ValidationError
    from src.agents.combined_verdict import Draft

    Draft.model_validate(DRAFT | {"summary": "а" * 312})
    with pytest.raises(ValidationError):
        Draft.model_validate(DRAFT | {"summary": "а" * 601})


def test_local_retry_includes_original_draft_and_actionable_feedback():
    bad = DRAFT | {"summary": "Порог ниже 30."}
    with patch("httpx.post", side_effect=[response(bad), response(DRAFT), response(PASS)]) as post:
        run = request_combined_verdict(SOURCES, MODELS[0], KEY)
    messages = post.call_args_list[1].kwargs["json"]["messages"]
    assert json.loads(messages[-2]["content"]) == bad
    assert "обзор: оставь числа только в explanation" in messages[-1]["content"]
    assert run.accepted and run.selected_attempt == 2


def test_hidden_legacy_fields_do_not_block_or_reach_judge():
    legacy = DRAFT | {
        "conclusion": "Нельзя судить о безопасности схемы.",
        "findings": [item | {"missing": ["Назначьте 999 мг"]} for item in DRAFT["findings"]],
    }
    with patch("httpx.post", side_effect=[response(legacy), response(PASS)]) as post:
        run = request_combined_verdict(SOURCES, MODELS[0], KEY)
    assert run.accepted and run.overview == DRAFT["summary"]
    assert json.loads(post.call_args.kwargs["json"]["messages"][1]["content"])["draft"] == DRAFT
    assert "conclusion" not in run.model_dump()
    assert "missing" not in run.findings[0].model_dump()


def test_only_author_can_correct_a_misread_conditional_list():
    src = SOURCES[0].model_copy(update={
        "pair": "Альфа · МКБ-10 N18.4 (ХБП С4)",
        "quote": "Если есть противопоказания к Бета: • Альфа до ХБП С4 включительно",
        "conditions": ["до ХБП С4 включительно"],
    })
    wrong = DRAFT | {"findings": [
        {"id": 1, "category": "contraindication", "explanation": "Альфа противопоказана."},
        DRAFT["findings"][1],
    ]}
    revised = DRAFT | {"findings": [
        {"id": 1, "category": "precaution", "explanation": "Условие относится к Бета."},
        DRAFT["findings"][1],
    ]}
    rejection = {"supported": False, "checks": [{"id": 1, "result": "contradiction"}, PASS["checks"][1]]}
    with patch("httpx.post", side_effect=list(map(response, [wrong, rejection, revised, PASS]))) as post:
        run = request_combined_verdict([src, SOURCES[1]], MODELS[0], KEY)
    for index, original in [(1, wrong), (3, revised)]:
        payload = json.loads(post.call_args_list[index].kwargs["json"]["messages"][1]["content"])
        assert payload["sources"][0]["kind"] == "disease"
        assert payload["sources"][0]["quote"] == src.quote
        assert payload["draft"] == original
    assert run.accepted and run.selected_attempt == 2
    assert json.loads(run.raw) == {"summary": run.overview, "findings": [f.model_dump() for f in run.findings]}
    assert src.kind == "contraindication"


def test_removed_category_requires_new_author_response():
    old = DRAFT | {"findings": [DRAFT["findings"][0] | {"category": "context"}, DRAFT["findings"][1]]}
    run = run_calls(old, DRAFT, PASS)
    assert run.accepted and run.selected_attempt == 2
    assert [f.model_dump() for f in run.findings] == DRAFT["findings"]


def test_multi_source_author_and_review_preserve_selection():
    sources = SOURCES + [SOURCES[0].model_copy(update={"pair": "В · Z99.8"})]
    draft = DRAFT | {"findings": DRAFT["findings"] + [DRAFT["findings"][0] | {"id": 3}]}
    review = PASS | {"checks": PASS["checks"] + [{"id": 3, "result": "ok"}]}
    from src.agents.combined_verdict import request_automatic_verdict

    with patch("httpx.post", side_effect=[response(draft), response(review)]) as post:
        runs = request_automatic_verdict(sources, KEY)
    assert [call.kwargs["json"]["model"] for call in post.call_args_list] == [MODELS[1], MODELS[0]]
    assert runs[0].accepted and runs[0].source_ids == [1, 2, 3]
