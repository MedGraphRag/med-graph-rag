"""Проверка доказательств утверждения без обращения к языковой модели."""

from dataclasses import dataclass
import hashlib
import re
from typing import Literal

from pydantic import Field

from src.nlp.clinical_names import case_forms, name_key
from src.nlp.clinical_relations import (
    ClinicalFragment,
    ClinicalRelation,
    ExtractionModel,
    RelationSource,
)


class EvidenceCheck(ExtractionModel):
    fragment: ClinicalFragment
    relation: ClinicalRelation
    issues: list[str] = Field(default_factory=list)
    quote_start: int | None = None
    quote_end: int | None = None
    text_sha256: str
    original_source: RelationSource | None = None


@dataclass(frozen=True)
class InteractionEvidence:
    result: Literal["supported", "coadministration_only", "needs_review"]
    reason: str
    excerpt: str | None = None


def normalize_text(text: str) -> str:
    """Только пробелы и регистр; без раскрытия групп и изменения названий."""
    return " ".join(text.casefold().split())


_WORD_WRAP = re.compile(r"(?<=[^\W\d_])[-‐‑\u00ad][^\S\r\n]*\r?\n\s*(?=[^\W\d_])")
_REFERENCE_MARKS = re.compile(r"[#*†‡®™]+")


def _literal_in_quote(phrase: str, quote: str) -> bool:
    # Сохраняет прежнюю проверку, в том числе перенос после составного дефиса.
    word_break = r"(?<=[^\W\d_])[-‐‑]\s*(?=[^\W\d_])"
    phrase = re.sub(word_break, "-", normalize_text(phrase))
    quote = re.sub(word_break, "-", normalize_text(quote))
    return re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", quote) is not None


def _evidence_tokens(text: str) -> tuple[str, ...]:
    text = name_key(_REFERENCE_MARKS.sub(" ", text))
    return tuple(re.findall(r"\w+(?:-\w+)*|[^\w\s]", text))


def name_in_quote(name: str, quote: str) -> bool:
    """Ищет полную фразу с учётом сносок, переносов и падежных форм."""
    if _literal_in_quote(name, quote):
        return True

    names = {_evidence_tokens(name), _evidence_tokens(_WORD_WRAP.sub("", name))} - {()}
    quotes = {_evidence_tokens(quote), _evidence_tokens(_WORD_WRAP.sub("", quote))}
    for expected in names:
        variants = [case_forms(token) for token in expected]
        for tokens in quotes:
            for start in range(len(tokens) - len(expected) + 1):
                if all(actual in forms or wanted in case_forms(actual)
                       for actual, wanted, forms in zip(tokens[start:start + len(expected)], expected, variants)):
                    return True
    return False


_STATEMENT_BREAK = re.compile(
    r"(?<=[.!?;])\s+(?=[А-ЯЁA-Z#•])|(?<=\n)[ \t]*(?=[•]|[-–—][ \t]+)"
)
_CO_USE = re.compile(
    r"\b(?:комбинаци\w*|комбинир\w*|сочета\w*|сочетани\w*|совместн\w*|"
    r"одновременн\w*|сопутствующ\w*\s+(?:при[еѐ]м\w*|применени\w*)|добавлени\w*)\b"
)
_PAIR_LINK = re.compile(r"\b(?:с|со|к)\b")
_INTERACTION = re.compile(r"\b(?:взаимодейств\w*|несовместим\w*|потенциру\w*)\b")
_EFFECT = (
    r"(?:метаболизм\w*|концентрац\w*|экспозиц\w*|абсорбц\w*|всасывани\w*|"
    r"биодоступност\w*|клиренс\w*|эффективност\w*|эффект\w*|действи\w*)"
)
_CHANGE = (
    r"(?:повыша(?:[ею]т\w*|ть)|увеличива[ею]т\w*|увеличить|снижа(?:[ею]т\w*|ть)|снизить|"
    r"усилива(?:[ею]т\w*|ть)|усшива[ею]т\w*|усилить|ослабля[ею]т\w*|"
    r"ускоря(?:[ею]т\w*|ть)|ускорить|замедл\w*|нейтрализу[ею]т\w*|ингибиру[ею]т\w*)"
)
_EFFECT_CHANGE = re.compile(
    rf"\b(?:{_CHANGE}\s+(?:\w+\s+){{0,3}}{_EFFECT}|"
    rf"{_EFFECT}\s+(?:\w+\s+){{0,5}}{_CHANGE}|"
    rf"приводи\w*\s+к\s+(?:снижен|повышен|увеличен|ослаблен)\w*\s+{_EFFECT}|"
    r"(?:замедлен|ускорен)\w*\s+(?:\w+\s+){0,2}метаболизм\w*|"
    r"(?:ингибиру\w*|нейтрализу\w*)\s+(?:\w+\s+){0,2}действи\w*)\b"
)
_COMBINATION_WARNING = re.compile(
    r"\b(?:нежелатель\w*|избега\w*|несовместим\w*|противопоказ\w*|"
    r"не\s+(?:рекоменду\w*|допуска\w*|показан\w*|следует|может\s+быть\s+назначен\w*)|"
    r"с\s+осторожностью|соблюда\w*\s+осторожность|"
    r"(?:повыша\w*|увеличива\w*|увеличени\w*|суммировани\w*)\s+(?:\w+\s+){0,2}"
    r"(?:риск\w*|вероятност\w*|токсичност\w*|нефротоксичност\w*)|"
    r"риск\w*\s+суммиру\w*)\b"
)
_OTHER_TREATMENT_GOAL = re.compile(r"\b(?:для|с целью)\s+(?:профилактик|снижен|уменьшен|лечен)\w*\b")
_DOSE_CHANGE = re.compile(
    r"\b(?:сниж\w*|уменьш\w*|увелич\w*|коррекц\w*)\s+(?:\w+\s+){0,2}доз\w*\b"
)
_DOSE_CRITERIA = re.compile(
    r"\b\d+\s*(?:мг|мкг|ме)\b.*\b(?:критери\w*|в случае|при наличии)\b.*\bсопутствующ\w*"
)
_TREATMENT_SWITCH = re.compile(r"\bс\s+последующ\w*\s+перевод\w*\s+на\b")
_OUTCOME_COMPARISON = re.compile(r"\bпо\s+сравнени\w*\s+с\s+монотерапи\w*\b")
_PARENTHESIS = re.compile(r"\([^()]*\)")
_NEGATIVE_EFFECT = re.compile(
    rf"\b(?:не\s+(?:влия\w*\s+на|изменя\w*|{_CHANGE})\s+(?:\w+\s+){{0,2}}{_EFFECT}|"
    r"не\s+(?:выяв\w*|отмеч\w*|обнаруж\w*|наблюда\w*|установлен\w*)|"
    r"отсутстви\w*\s+(?:\w+\s+){0,3}взаимодейств\w*)\b"
)
_MIXED_EFFECT = re.compile(r"\b(?:но|однако)\s+не\s+(?:с|со|для|при)\b")
_EVIDENCE_GAP = re.compile(
    r"\b(?:неизвестно|не\s+(?:изучен|исследован)\w*|отсутству\w*\s+данные|недостаточно\s+данных)\b"
)


def _linked_combination(statement: str, first: str, second: str, marker: re.Match[str]) -> bool:
    links = list(_PAIR_LINK.finditer(statement, marker.end()))
    if not links:
        return True  # Например, «совместное применение А и Б».
    for link in links:
        left, right = statement[:link.start()], statement[link.end():]
        if (name_in_quote(first, left) and name_in_quote(second, right)
                or name_in_quote(second, left) and name_in_quote(first, right)):
            return True
    return False


def check_interaction_evidence(relation: ClinicalRelation, quote: str | None = None) -> InteractionEvidence:
    """Оценивает формулировку внутри цитаты, сверяя её с заявленной парой и полярностью."""
    first, second = relation.subject.name, relation.object.name
    candidates = []
    combined = None
    unclear = None
    for excerpt in _STATEMENT_BREAK.split(quote if quote is not None else relation.source.quote):
        plain = _REFERENCE_MARKS.sub(" ", excerpt)
        spellings = dict.fromkeys((name_key(_WORD_WRAP.sub("", plain)), name_key(plain)))
        statement = next((text for text in spellings
                          if name_in_quote(first, text) and name_in_quote(second, text)), None)
        if statement is None:
            continue

        co_use = _CO_USE.search(statement)
        interaction = _INTERACTION.search(statement)
        effect = _EFFECT_CHANGE.search(statement)
        negative = _NEGATIVE_EFFECT.search(statement)
        if (_EVIDENCE_GAP.search(statement) or _MIXED_EFFECT.search(statement)
                or (co_use and not _linked_combination(statement, first, second, co_use))):
            unclear = excerpt
            continue
        if negative and (interaction or effect or re.match(r"не\s+(?:влия|изменя)", negative[0])):
            candidates.append(("negated", "explicit_absence_of_interaction", excerpt))
        elif interaction or effect:
            candidates.append(("affirmed", "explicit_interaction_or_effect", excerpt))
        elif co_use:
            # Например, возрастное ограничение одной формы может стоять рядом со схемой.
            warning_text = _PARENTHESIS.sub(lambda m: m[0] if _CO_USE.search(m[0]) else " ", statement)
            if _COMBINATION_WARNING.search(warning_text):
                if _OTHER_TREATMENT_GOAL.search(warning_text):
                    unclear = excerpt
                else:
                    candidates.append(("affirmed", "combination_safety_warning", excerpt))
            else:
                regimen = _TREATMENT_SWITCH.split(statement)[-1]
                if (_DOSE_CHANGE.search(regimen) or _DOSE_CRITERIA.search(regimen)
                        or _OUTCOME_COMPARISON.search(regimen)):
                    unclear = excerpt
                else:
                    combined = excerpt

    if candidates:
        if {polarity for polarity, _, _ in candidates} != {relation.polarity}:
            return InteractionEvidence("needs_review", "interaction_polarity_mismatch", candidates[0][2])
        _, reason, excerpt = candidates[0]
        return InteractionEvidence("supported", reason, excerpt)
    if unclear is not None:
        return InteractionEvidence("needs_review", "interaction_needs_context", unclear)
    if combined is not None:
        return InteractionEvidence("coadministration_only", "coadministration_without_explicit_interaction", combined)
    return InteractionEvidence("needs_review", "interaction_evidence_not_found")


def find_quote_span(text: str, quote: str) -> tuple[int | None, int | None, str | None]:
    """Ищет цитату точно, затем с допуском только на пробельные символы."""
    start = text.find(quote)
    if start >= 0:
        if text.find(quote, start + 1) >= 0:
            return None, None, "ambiguous_quote"
        return start, start + len(quote), None

    words = quote.split()
    if not words:
        return None, None, "quote_not_found"
    pattern = re.compile(r"\s+".join(re.escape(word) for word in words))
    match = pattern.search(text)
    if match is None:
        return None, None, "quote_not_found"
    if pattern.search(text, match.start() + 1) is not None:
        return None, None, "ambiguous_quote"
    return match.start(), match.end(), None


def check_relation(fragment: ClinicalFragment, relation: ClinicalRelation) -> EvidenceCheck:
    """Проверяет буквальное доказательство, сохраняя отрицание и условия.

    Для взаимодействий также проверяет признаки эффекта и полярность в тексте.
    Полнота условий и сложные формулировки требуют отдельной сверки.
    """
    relation = relation.model_copy(deep=True)
    issues = []
    original_source = None
    source = relation.source
    if (
        source.document_id != fragment.document_id
        or source.page_number != fragment.page_number
        or source.location != fragment.location
    ):
        issues.append("source_mismatch")
        original_source = source.model_copy(deep=True)

    quote = source.quote
    start, end, quote_issue = find_quote_span(fragment.text, quote)
    if quote_issue:
        issues.append(quote_issue)
    else:
        # Сохраняем дословный фрагмент источника, включая его переносы строк.
        quote = fragment.text[start:end]

    if not name_in_quote(relation.subject.name, quote):
        issues.append("subject_not_in_quote")
    if not name_in_quote(relation.object.name, quote):
        issues.append("object_not_in_quote")
    normalized_quote = " ".join(quote.split())
    if any(" ".join(condition.split()) not in normalized_quote and not name_in_quote(condition, quote)
           for condition in relation.conditions):
        issues.append("condition_not_in_quote")
    if relation.polarity == "uncertain":
        issues.append("uncertain_statement")
    if relation.relation_type == "INTERACTS_WITH" and not issues and relation.status != "rejected":
        evidence = check_interaction_evidence(relation, quote)
        if evidence.result != "supported":
            issues.append(evidence.reason)
    if relation.status == "disputed" and not issues:
        issues.append("previously_disputed")

    # Метаданные документа задаёт код. Исходная ошибка остаётся в original_source.
    relation.source = RelationSource(
        document_id=fragment.document_id,
        page_number=fragment.page_number,
        location=fragment.location,
        quote=quote,
    )
    if relation.status != "rejected":
        relation.status = "disputed" if issues else "unresolved"

    return EvidenceCheck(
        fragment=fragment.model_copy(deep=True),
        relation=relation,
        issues=issues,
        quote_start=start,
        quote_end=end,
        text_sha256=hashlib.sha256(fragment.text.encode("utf-8")).hexdigest(),
        original_source=original_source,
    )


_QUOTE_PUNCTUATION = {
    char: pattern
    for chars, pattern in (
        ('"«»“”„', '["«»“”„]'),
        ("'‘’", "['‘’]"),
        ("-‐‑–—", r"[-‐‑–—]"),
    )
    for char in chars
}


def check_and_repair_quote(fragment: ClinicalFragment, relation: ClinicalRelation) -> EvidenceCheck:
    """Восстанавливает единственную типографически эквивалентную цитату."""
    checked = check_relation(fragment, relation)
    if "quote_not_found" not in checked.issues or relation.status == "rejected":
        return checked
    # Исправление не добавляет слова, не убирает отрицания и не меняет числа.
    # Сравниваются только пробелы, регистр, типографские кавычки и дефисы.
    quote = re.sub(r"(?<=[^\W\d_])-\s*\n\s*(?=[^\W\d_])", "", relation.source.quote)
    tokens = list(re.finditer(r"\w+|[^\w\s]", quote))
    if not tokens:
        return checked

    pattern = [r"(?<!\w)"] if tokens[0][0][0].isalnum() else []
    for index, token in enumerate(tokens):
        value = token[0]
        if index:
            previous = tokens[index - 1]
            gap = quote[previous.end():token.start()]
            separated_words = previous[0][-1].isalnum() and value[0].isalnum()
            if gap or not separated_words:
                pattern.append(r"\s+" if separated_words else r"\s*")
        if value.isalpha():
            pattern.append(r"(?:-\s*\n\s*)?".join(map(re.escape, value)))
        else:
            pattern.append(_QUOTE_PUNCTUATION.get(value, re.escape(value)))
    if tokens[-1][0][-1].isalnum():
        pattern.append(r"(?!\w)")

    matcher = re.compile("".join(pattern), flags=re.IGNORECASE)
    match = matcher.search(fragment.text)
    if match is None or matcher.search(fragment.text, match.start() + 1) is not None:
        return checked

    candidate = relation.model_copy(deep=True)
    candidate.status = "unresolved"
    candidate.source.quote = match[0]
    repaired = check_relation(fragment, candidate)
    return repaired if not repaired.issues else checked
