"""Class vocabularies for Morse glyph recognition."""

from __future__ import annotations

from morse_char_recognizer.morse_table import MORSE_TABLE, PROSIGNS

BASIC_CLASSES: tuple[str, ...] = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
PUNCTUATION_CLASSES: tuple[str, ...] = ("?", ",", ".", "=", "+", "'", "/", "$")
COPY_CLASSES: tuple[str, ...] = (*BASIC_CLASSES, *PUNCTUATION_CLASSES)
HAM_COPY_CLASSES: tuple[str, ...] = (
    *BASIC_CLASSES,
    "/",
    ".",
    ",",
    "?",
    "=",
    "+",
    "<SK>",
    "<SN>",
)
# <BT> is acoustically identical to "=" and <AR> is identical to "+". Keep the
# printed punctuation forms in REAL_CLASSES so the classifier has one class per
# distinct sound pattern.
PROSIGN_CLASSES: tuple[str, ...] = ("<SK>", "<KN>", "<AS>", "<HH>", "<SN>", "<CT>")
RUN_ON_CLASSES: tuple[str, ...] = ("<UR>", "<BK>")
COPY_PROSIGN_CLASSES: tuple[str, ...] = (*COPY_CLASSES, *PROSIGN_CLASSES)
REAL_CLASSES: tuple[str, ...] = (
    *COPY_PROSIGN_CLASSES,
    *RUN_ON_CLASSES,
)
DEFAULT_CLASSES = BASIC_CLASSES
# Live on-air copy (the `cw-glyph` CLI default). Leaves out the rare glyphs
# whose code is the concatenation of two common letters, because a squeezed
# inter-letter gap then merges them silently: U+I = É (BUILDING -> BÉLDING),
# W+A = À (WATTS -> ÀTTS), A+S = &, P+N = @ ... Excluding them forces the beam
# search to split at the widest gap instead. The apostrophe (.----.) stays: its
# splits (1+E, J+N, E+9...) are rare pairs, while dropping it turned every
# real ' into 1E or JN. <SN> (...-.) goes too: it is V+E, I+R and E+F, which
# turned I HAVE into I HA<SN> and would eat SIR, VERY, FIRST...
QSO_CLASSES: tuple[str, ...] = (
    *(token for token in HAM_COPY_CLASSES if token != "<SN>"),
    "'",
    "<KN>",
    "<BK>",
)

CLASS_PRESETS: dict[str, tuple[str, ...]] = {
    "basic": BASIC_CLASSES,
    "ham-copy": HAM_COPY_CLASSES,
    "qso": QSO_CLASSES,
    "copy": COPY_CLASSES,
    "copy-prosign": COPY_PROSIGN_CLASSES,
    "real": REAL_CLASSES,
}


def parse_class_spec(
    classes: str | None,
    *,
    preset: str = "basic",
) -> tuple[str, ...]:
    """Parse a CLI class specification.

    Plain strings keep the historical behaviour: ``"ABC123"`` means one class
    per character. Comma-separated input supports multi-character glyph tokens,
    for example ``"A,B,?,<KN>,<UR>"``.
    """
    if classes is None:
        return CLASS_PRESETS[preset]
    spec = classes.strip()
    if not spec:
        return CLASS_PRESETS[preset]
    if "," in spec:
        return tuple(part.strip().upper() for part in spec.split(",") if part.strip())
    return tuple(spec.upper())


def morse_code_for_class(token: str) -> str:
    """Return the dit/dah code for a class token, or ``""`` if unknown."""
    token = token.upper()
    if token in MORSE_TABLE:
        return MORSE_TABLE[token]
    if token in PROSIGNS:
        return PROSIGNS[token]
    return ""
