"""Runtime unexpected-script detection and hygiene for generated DROP responses.

Uses a strict **Telugu + Latin allowlist** rather than a partial denylist so
unintended scripts observed in live testing (Kannada, Malayalam, Bengali,
Myanmar/Burmese, Devanagari, Tamil, etc.) — as well as any other unsupported
script — are caught reliably.

Permitted:
- Telugu Unicode (`U+0C00`–`U+0C7F`, including vowels, matras, virama, digits)
  when `allow_telugu=True` (disabled for strict English `reply_language="en"`).
- Basic Latin, Latin-1 Supplement, Latin Extended-A/B (`U+0000`–`U+024F`) and
  Latin combining diacritics (`U+0300`–`U+036F`).
- ASCII digits (`0`–`9`), whitespace, punctuation, currency/math/technical
  symbols, shared Indic danda (`U+0964`, `U+0965`), ZWJ/ZWNJ, and emoji.
- URLs (skipped during prose scanning and never altered).
- When `allow_telugu=False`, fenced code blocks, inline code spans, and short
  explicit double-quoted spans are also skipped so legitimate code, URLs, and
  quoted Telugu examples inside an English reply are preserved.

Never mutates, deletes, or silently rewrites displayed text. Diagnostics hold
only script names, run counts, character counts, offsets, and policy actions —
never raw conversation text, prompts, or secrets.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

HygieneMode = str
HygieneAction = str

VALID_HYGIENE_MODES: frozenset[str] = frozenset({"warn", "fallback", "regenerate_once"})

_SHARED_INDIC_PUNCT = frozenset({0x0964, 0x0965})  # danda (।), double danda (॥)
_JOINERS = frozenset({0x200C, 0x200D})  # ZWNJ, ZWJ
_EMOJI_VARIATION = frozenset({0xFE0E, 0xFE0F})

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_FENCED_CODE_RE = re.compile(r"```.*?```", re.S)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
_QUOTED_SPAN_RE = re.compile(r'"[^"\n]{1,120}"|“[^”\n]{1,120}”')

_NAMED_SCRIPT_RANGES: tuple[tuple[int, int, str], ...] = (
    (0x0900, 0x097F, "devanagari"),
    (0x0980, 0x09FF, "bengali"),
    (0x0A00, 0x0A7F, "gurmukhi"),
    (0x0A80, 0x0AFF, "gujarati"),
    (0x0B00, 0x0B7F, "oriya"),
    (0x0B80, 0x0BFF, "tamil"),
    (0x0C00, 0x0C7F, "telugu"),
    (0x0C80, 0x0CFF, "kannada"),
    (0x0D00, 0x0D7F, "malayalam"),
    (0x0D80, 0x0DFF, "sinhala"),
    (0x0E00, 0x0E7F, "thai"),
    (0x1000, 0x109F, "myanmar"),
    (0x0600, 0x06FF, "arabic"),
    (0x0590, 0x05FF, "hebrew"),
    (0x0400, 0x04FF, "cyrillic"),
    (0x0370, 0x03FF, "greek"),
    (0x3040, 0x30FF, "japanese"),
    (0xAC00, 0xD7AF, "hangul"),
    (0x4E00, 0x9FFF, "cjk"),
)

_ALLOWED_CATEGORIES = frozenset(
    {
        "Cc",  # control (\n, \r, \t)
        "Pc",
        "Pd",
        "Pe",
        "Pf",
        "Pi",
        "Po",
        "Ps",  # punctuation
        "Sc",
        "Sk",
        "Sm",
        "So",  # currency, math, misc symbols & emoji
        "Zs",  # spaces
    }
)


def _is_emoji_range(cp: int) -> bool:
    return (0x2600 <= cp <= 0x27BF) or (0x1F000 <= cp <= 0x1FAFF) or cp in _EMOJI_VARIATION


def _script_name(cp: int) -> str:
    for lo, hi, name in _NAMED_SCRIPT_RANGES:
        if lo <= cp <= hi:
            return name
    return "unsupported"


def classify_unexpected_script(ch: str, *, allow_telugu: bool = True) -> str | None:
    """Return script name if `ch` violates the Telugu + Latin allowlist, else None."""
    cp = ord(ch)
    if cp in _SHARED_INDIC_PUNCT or cp in _JOINERS or _is_emoji_range(cp):
        return None
    # Latin / ASCII (Basic Latin + Latin-1 + Latin Extended-A/B) and Latin combining marks.
    if cp <= 0x024F or (0x0300 <= cp <= 0x036F):
        return None
    # Telugu block (letters, matras, virama, Telugu digits).
    if 0x0C00 <= cp <= 0x0C7F:
        return None if allow_telugu else "telugu"
    # Reject all other letters, combining marks, and non-ASCII digits.
    cat = unicodedata.category(ch)
    if cat[0] in ("L", "M", "N"):
        # Permit common non-script numeric symbols like superscript ²/³ or vulgar fractions (category No).
        if cat == "No":
            return None
        return _script_name(cp)
    if cat in _ALLOWED_CATEGORIES:
        return None
    return _script_name(cp)


@dataclass(frozen=True)
class UnexpectedScriptRun:
    """Offset metadata for one contiguous unexpected-script run (no raw text)."""

    script: str
    start: int
    end: int
    length: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "script": self.script,
            "start": self.start,
            "end": self.end,
            "length": self.length,
        }


@dataclass(frozen=True)
class ScriptHygieneReport:
    """Sanitized result of scanning a generated response for script leakage."""

    ok: bool
    unexpected_scripts: tuple[str, ...] = ()
    runs: tuple[UnexpectedScriptRun, ...] = ()
    total_unexpected_chars: int = 0
    action: HygieneAction = "pass"
    regeneration_count: int = 0

    @property
    def run_count(self) -> int:
        return len(self.runs)

    def to_diagnostic(self) -> dict[str, Any]:
        """Privacy-safe diagnostic payload omitting all response text."""
        return {
            "ok": self.ok,
            "unexpected_scripts": list(self.unexpected_scripts),
            "run_count": self.run_count,
            "total_unexpected_chars": self.total_unexpected_chars,
            "runs": [r.to_dict() for r in self.runs[:16]],
            "action": self.action,
            "regeneration_count": self.regeneration_count,
        }


def _skip_spans(text: str, *, allow_telugu: bool) -> list[tuple[int, int]]:
    spans = [(m.start(), m.end()) for m in _URL_RE.finditer(text)]
    if not allow_telugu:
        # Preserve code blocks, inline code, and short quoted non-English phrases in English mode.
        spans.extend((m.start(), m.end()) for m in _FENCED_CODE_RE.finditer(text))
        spans.extend((m.start(), m.end()) for m in _INLINE_CODE_RE.finditer(text))
        spans.extend((m.start(), m.end()) for m in _QUOTED_SPAN_RE.finditer(text))
    return spans


def _in_spans(idx: int, spans: list[tuple[int, int]]) -> bool:
    return any(s <= idx < e for s, e in spans)


def inspect_response_scripts(
    text: str,
    *,
    allow_telugu: bool = True,
    action: HygieneAction | None = None,
    regeneration_count: int = 0,
) -> ScriptHygieneReport:
    """Scan `text` against the strict Telugu + Latin allowlist.

    Never mutates `text`, never deletes characters, and preserves Telugu
    (`U+0C00`–`U+0C7F`, unless `allow_telugu=False`), Latin, numbers,
    punctuation, emojis, and URLs.
    """
    raw = text or ""
    if not raw:
        return ScriptHygieneReport(ok=True, action="pass", regeneration_count=regeneration_count)

    skip = _skip_spans(raw, allow_telugu=allow_telugu)
    runs: list[UnexpectedScriptRun] = []
    seen_scripts: list[str] = []
    cur_script: str | None = None
    cur_start = 0
    cur_end = 0
    cur_chars = 0
    total_chars = 0

    def flush() -> None:
        nonlocal cur_script, cur_chars
        if cur_script is not None and cur_chars > 0:
            runs.append(UnexpectedScriptRun(script=cur_script, start=cur_start, end=cur_end, length=cur_chars))
            if cur_script not in seen_scripts:
                seen_scripts.append(cur_script)
        cur_script = None
        cur_chars = 0

    for idx, ch in enumerate(raw):
        if _in_spans(idx, skip):
            flush()
            continue
        if ord(ch) in _JOINERS and cur_script is not None:
            cur_end = idx + 1
            continue
        script = classify_unexpected_script(ch, allow_telugu=allow_telugu)
        if script is None:
            flush()
            continue
        if script == cur_script:
            cur_end = idx + 1
            cur_chars += 1
        else:
            flush()
            cur_script = script
            cur_start = idx
            cur_end = idx + 1
            cur_chars = 1
        total_chars += 1
    flush()

    if not runs:
        resolved_action: HygieneAction = action or ("regenerated" if regeneration_count > 0 else "pass")
        return ScriptHygieneReport(ok=True, action=resolved_action, regeneration_count=regeneration_count)

    return ScriptHygieneReport(
        ok=False,
        unexpected_scripts=tuple(seen_scripts),
        runs=tuple(runs),
        total_unexpected_chars=total_chars,
        action=action or "warn_preserved",
        regeneration_count=regeneration_count,
    )


def script_fallback_message(lang: str, scripts: tuple[str, ...]) -> str:
    """Truthful localized fallback when strict hygiene blocks an unexpected script."""
    names = ", ".join(s.capitalize() for s in scripts) if scripts else "another"
    if lang == "te":
        return (
            f"క్షమించండి, generated సమాధానంలో ఊహించని script ({names}) కనిపించింది. తప్పు పదాలు చదవకుండా ఉండేందుకు ఆ భాగాన్ని మార్చకుండా ఆపాను."
        )
    if lang == "mixed":
        return (
            f"Sorry, generated reply lo unexpected script ({names}) vachindi. "
            "Wrong words insert cheyyakunda undadaniki aa reply ni safe fallback tho aapenu."
        )
    return (
        f"Sorry, the generated reply contained an unexpected script ({names}). "
        "I avoided altering words silently and stopped with this safe fallback."
    )


def regeneration_instruction(lang: str, scripts: tuple[str, ...]) -> str:
    """One short corrective directive for a bounded single regeneration attempt."""
    names = ", ".join(s.capitalize() for s in scripts) if scripts else "unrelated"
    target = (
        "Telugu script with natural English technical terms"
        if lang == "te"
        else "English Latin letters and/or Telugu script"
        if lang == "mixed"
        else "strictly English in Latin script (do NOT use Telugu script outside short quotes/code/URLs)"
    )
    return (
        f"Your previous draft mixed in unexpected script characters ({names}). "
        f"Reply again preserving the full meaning using ONLY {target}, keeping numbers, punctuation, names, code, and URLs intact."
    )


__all__ = [
    "HygieneAction",
    "HygieneMode",
    "ScriptHygieneReport",
    "UnexpectedScriptRun",
    "VALID_HYGIENE_MODES",
    "classify_unexpected_script",
    "inspect_response_scripts",
    "regeneration_instruction",
    "script_fallback_message",
]
