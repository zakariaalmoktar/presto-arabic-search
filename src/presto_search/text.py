import re
import unicodedata

_TATWEEL_AND_DIACRITICS = re.compile(r"[\u0640\u064b-\u065f\u0670]")
_WHITESPACE = re.compile(r"\s+")
_LETTER_VARIANTS: dict[str, str | int | None] = {
    "\u0623": "\u0627",
    "\u0625": "\u0627",
    "\u0622": "\u0627",
    "\u0671": "\u0627",
    "\u0649": "\u064a",
    "\u0624": "\u0648",
    "\u0626": "\u064a",
    "\u0629": "\u0647",
}


def normalize_arabic(text: object) -> str:
    """Apply conservative normalization while preserving Arabic and brand tokens."""
    value = unicodedata.normalize("NFKC", "" if text is None else str(text)).lower()
    value = _TATWEEL_AND_DIACRITICS.sub("", value)
    value = value.translate(str.maketrans(_LETTER_VARIANTS))
    return _WHITESPACE.sub(" ", value).strip()
