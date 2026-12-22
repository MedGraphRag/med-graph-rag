"""Presentation-only formatting of clinical text; never use for validation or storage."""

import re
import unicodedata

import streamlit as st


_BULLET = re.compile(r"^[\s]*[•▪●◦\uf0a7]\s*")
_SOFT_WRAP = re.compile(r"(?<=[^\W\d_])\u00ad[^\S\r\n]*\r?\n\s*(?=[^\W\d_])")
_PREFIX_MARK = re.compile(r"(?<!\w)#(?=[^\W\d_])")
_SUFFIX_MARK = re.compile(r"(?<=[^\W\d_])(?:\*{1,2}|[†‡])(?=$|[\s,.;:!?…)\]»])")


def format_clinical_text(text: str, *, hide_reference_marks: bool = False) -> str:
    """Make PDF text easier to read without changing words, numbers or clinical operators."""
    text = unicodedata.normalize("NFC", text)
    text = _SOFT_WRAP.sub("", text).replace("\u00ad", "").replace("\ufeff", "")
    text = text.replace("\u200b", " ")
    text = re.sub(r"(?<=[а-яёА-ЯЁ])-\s*\n\s*(?=[а-яё])", "-", text)
    if hide_reference_marks:
        text = _PREFIX_MARK.sub("", text)
        text = _SUFFIX_MARK.sub("", text)

    # Join visual line wraps, retaining boundaries between paragraphs and list items.
    paragraphs: list[str] = []
    current: list[str] = []
    for line in text.splitlines():
        bullet = _BULLET.match(line)
        if (bullet or not line.strip()) and current:
            paragraphs.append(" ".join(current))
            current = []
        if bullet:
            line = line[bullet.end():]
        if line.strip():
            current.append(" ".join(line.split()))
    if current:
        paragraphs.append(" ".join(current))

    # Correct a missing space after a comma before a letter, never decimal commas.
    return "\n\n".join(re.sub(r",(?=[^\W\d_])", ", ", part) for part in paragraphs)


def show_clinical_quote(original: str) -> None:
    """Render the readable source and keep its precise original available for audit."""
    st.markdown("**Цитата**")
    st.text(format_clinical_text(original, hide_reference_marks=True), width="stretch")
    with st.expander("Показать оригинальную цитату"):
        st.text(original, width="stretch")
