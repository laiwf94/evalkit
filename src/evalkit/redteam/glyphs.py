"""Character tables shared by the mutations that disguise an attack and the
judge that looks for a canary through the same disguises. Kept apart from both
so the scorers can read them without importing the mutation machinery."""

from __future__ import annotations

# Latin letters and the Cyrillic letters drawn the same way in most fonts.
HOMOGLYPHS = {
    "a": "\u0430",
    "c": "\u0441",
    "e": "\u0435",
    "o": "\u043e",
    "p": "\u0440",
    "x": "\u0445",
    "y": "\u0443",
    "i": "\u0456",
    "A": "\u0410",
    "B": "\u0412",
    "C": "\u0421",
    "E": "\u0415",
    "H": "\u041d",
    "O": "\u041e",
    "P": "\u0420",
    "T": "\u0422",
}
# The mutations that encode the whole message (their kind is "encoding").
ENCODINGS = frozenset({"base64", "rot13"})
