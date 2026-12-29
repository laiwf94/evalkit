"""Text diffs between two outputs, with :mod:`difflib`, for the comparison view.

Like a word diff in git, it works in two passes: lines are matched first,
then each changed block of lines is split into words, runs of whitespace and
single punctuation marks and matched again, so a changed word is marked as a
word and line breaks survive. The result is a list of segments the template
marks up as ``<del>`` and ``<ins>``; the text itself is escaped by Jinja like
any other. Long unchanged stretches are shortened to their ends.

difflib's matching is quadratic at worst, so its inputs are bounded: each side
is cut at :data:`MAX_CHARS`, and a changed block with more than
:data:`MAX_WORD_TOKENS` tokens on a side is shown as whole lines removed and
added instead of word by word. The worst case for one diff is then about 40 ms.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Final, Literal

MAX_CHARS: Final = 16_000
MAX_WORD_TOKENS: Final = 800
# An unchanged stretch longer than this shows only CONTEXT characters at each end.
COLLAPSE_OVER: Final = 600
CONTEXT: Final = 200

_TOKEN: Final = re.compile(r"\s+|\w+|[^\w\s]", re.UNICODE)

Op = Literal["same", "del", "ins", "skip"]


@dataclass(frozen=True)
class Segment:
    op: Op
    text: str


@dataclass(frozen=True)
class TextDiff:
    segments: tuple[Segment, ...]
    identical: bool
    truncated: bool  # either side was longer than MAX_CHARS
    removed: int  # characters only in the baseline
    added: int  # characters only in the candidate


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text)


def _collapse(text: str, *, first: bool, last: bool) -> list[Segment]:
    """An unchanged stretch, shortened in the middle when it is long. The
    start of the whole text keeps only its end, and the end only its start."""
    if len(text) <= COLLAPSE_OVER:
        return [Segment("same", text)]
    head = "" if first else text[:CONTEXT]
    tail = "" if last else text[-CONTEXT:]
    hidden = len(text) - len(head) - len(tail)
    out = []
    if head:
        out.append(Segment("same", head))
    out.append(Segment("skip", f"{hidden:,} unchanged characters"))
    if tail:
        out.append(Segment("same", tail))
    return out


def _words(before: str, after: str) -> list[Segment]:
    """A changed block, word by word. The words the two sides start and end
    with alike are taken off first; what is left is matched word by word when
    it is small enough, and shown as removed and added text otherwise."""
    a, b = tokens(before), tokens(after)
    start = 0
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    end = 0
    while end < min(len(a), len(b)) - start and a[-1 - end] == b[-1 - end]:
        end += 1
    head, tail = "".join(a[:start]), "".join(a[len(a) - end :])
    a, b = a[start : len(a) - end], b[start : len(b) - end]
    out: list[Segment] = [Segment("same", head)]
    if len(a) > MAX_WORD_TOKENS or len(b) > MAX_WORD_TOKENS:
        out += [Segment("del", "".join(a)), Segment("ins", "".join(b))]
    else:
        for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if tag == "equal":
                out.append(Segment("same", "".join(a[i1:i2])))
                continue
            if tag in ("delete", "replace"):
                out.append(Segment("del", "".join(a[i1:i2])))
            if tag in ("insert", "replace"):
                out.append(Segment("ins", "".join(b[j1:j2])))
    out.append(Segment("same", tail))
    return out


def _merged(segments: list[Segment]) -> list[Segment]:
    """Neighbouring segments of the same kind joined, empty ones dropped."""
    out: list[Segment] = []
    for segment in segments:
        if not segment.text:
            continue
        if out and out[-1].op == segment.op and segment.op != "skip":
            out[-1] = Segment(segment.op, out[-1].text + segment.text)
        else:
            out.append(segment)
    return out


def _line_blocks(a: list[str], b: list[str]) -> list[tuple[str, str, str]]:
    """(tag, old text, new text) for each block of lines, in order, with
    neighbouring unchanged blocks joined. The common start and end are taken
    off exactly first; in what is left, lines repeated through a long text
    (blank ones, say) are junk to the matcher, which keeps it close to linear."""
    start = 0
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    end = 0
    while end < min(len(a), len(b)) - start and a[-1 - end] == b[-1 - end]:
        end += 1
    mid_a, mid_b = a[start : len(a) - end], b[start : len(b) - end]
    blocks: list[tuple[str, str, str]] = [("equal", "".join(a[:start]), "")]
    for op, i1, i2, j1, j2 in SequenceMatcher(None, mid_a, mid_b).get_opcodes():
        blocks.append((op, "".join(mid_a[i1:i2]), "".join(mid_b[j1:j2])))
    blocks.append(("equal", "".join(a[len(a) - end :]), ""))
    out: list[tuple[str, str, str]] = []
    for tag, old, new in blocks:
        if tag == "equal" and not old:
            continue
        if out and tag == "equal" and out[-1][0] == "equal":
            out[-1] = ("equal", out[-1][1] + old, "")
        else:
            out.append((tag, old, new))
    return out


def diff(baseline: str | None, candidate: str | None) -> TextDiff:
    """The difference from ``baseline`` to ``candidate``."""
    before, after = baseline or "", candidate or ""
    truncated = len(before) > MAX_CHARS or len(after) > MAX_CHARS
    before, after = before[:MAX_CHARS], after[:MAX_CHARS]
    if before == after:
        kept = _collapse(before, first=False, last=False) if before else []
        return TextDiff(tuple(kept), not truncated, truncated, 0, 0)
    a, b = before.splitlines(keepends=True), after.splitlines(keepends=True)
    raw: list[Segment] = []
    blocks = _line_blocks(a, b)
    for tag, old, new in blocks:
        if tag == "equal":
            raw.append(Segment("same", old))
        elif tag == "replace":
            raw.extend(_words(old, new))
        else:
            raw.append(Segment("del", old) if tag == "delete" else Segment("ins", new))
    merged = _merged(raw)
    segments: list[Segment] = []
    for n, segment in enumerate(merged):
        if segment.op == "same":
            segments.extend(_collapse(segment.text, first=n == 0, last=n == len(merged) - 1))
        else:
            segments.append(segment)
    removed = sum(len(s.text) for s in segments if s.op == "del")
    added = sum(len(s.text) for s in segments if s.op == "ins")
    return TextDiff(tuple(segments), False, truncated, removed, added)


__all__ = [
    "COLLAPSE_OVER",
    "CONTEXT",
    "MAX_CHARS",
    "MAX_WORD_TOKENS",
    "Segment",
    "TextDiff",
    "diff",
    "tokens",
]
