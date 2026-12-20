"""UI formatting must never rewrite clinical evidence or medical notation."""

from src.ui.components.clinical_text import format_clinical_text


def test_pdf_quote_is_readable_without_mutating_reference_marks_in_original():
    quote = "• Назначение #Препарата**  не рекомендуется\n  при указанном условии [47]."
    assert format_clinical_text(quote, hide_reference_marks=True) == (
        "Назначение Препарата не рекомендуется при указанном условии [47]."
    )
    assert "#Препарата**" in format_clinical_text(quote)


def test_preserve_numbers_negation_and_clinically_meaningful_symbols():
    text = "Не применять при X < 1,5 мг; Y ≥ 2; ± 5%; 2–3; 5*6; #123."
    assert format_clinical_text(text, hide_reference_marks=True) == text


def test_normalize_unicode_and_remove_visual_line_wraps_preserving_list_boundaries():
    text = "• Рецидивирующий  текст,продолжение.\n  Следующая строка.\n• Мягки\u00ad\nй перенос."
    assert format_clinical_text(text, hide_reference_marks=True) == (
        "Рецидивирующий текст, продолжение. Следующая строка.\n\nМягкий перенос."
    )


def test_compound_word_wrapped_at_hyphen():
    assert format_clinical_text("желудочно-\nкишечного тракта") == "желудочно-кишечного тракта"
