"""Preferred reply language metadata, validation, and guided translation policy.

Provides a single reusable source of truth for DROP's three user-selectable
reply language modes:
- ``"te"``: Telugu — Natural Telugu (everyday conversational Telugu script with
  natural English technical/everyday words, numbers, dates, and times kept intact).
- ``"en"``: English (clear, natural English with accurate technical terminology).
- ``"mixed"``: Tenglish — Telugu + English (conversational Telugu-English mix
  preferring Roman/English script and natural Telugu grammar).

``"auto"`` is reserved solely for legacy/unconfigured installations where no
explicit preference or current-turn language directive is set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ReplyLanguage = Literal["te", "en", "mixed"]
PreferredReplyLanguage = Literal["te", "en", "mixed", "auto"]

_LEGACY_ALIASES: dict[str, PreferredReplyLanguage] = {
    "": "auto",
    "auto": "auto",
    "detect": "auto",
    "default": "auto",
    "te": "te",
    "tel": "te",
    "telugu": "te",
    "te-in": "te",
    "te_in": "te",
    "natural-telugu": "te",
    "en": "en",
    "eng": "en",
    "english": "en",
    "en-in": "en",
    "en_in": "en",
    "en-us": "en",
    "en_us": "en",
    "mixed": "mixed",
    "tenglish": "mixed",
    "telugu-english": "mixed",
    "telugu_english": "mixed",
    "te-en": "mixed",
    "te_en": "mixed",
}


@dataclass(frozen=True)
class ReplyLanguageOption:
    code: ReplyLanguage
    label: str
    description: str
    preview: str
    tts_language_hint: str


REPLY_LANGUAGE_OPTIONS: tuple[ReplyLanguageOption, ...] = (
    ReplyLanguageOption(
        code="te",
        label="Telugu — Natural Telugu",
        description=(
            "Everyday conversational Telugu in Telugu script, naturally keeping familiar "
            "English words, product names, numbers, dates, times, and technical terms."
        ),
        preview=(
            "ఈ రోజు December 27, 2026. Meeting 3 PM కి schedule అయింది. "
            "Machine Learning అంటే computer కి data నుంచి patterns నేర్చుకునేలా చేయడం."
        ),
        tts_language_hint="te-IN",
    ),
    ReplyLanguageOption(
        code="en",
        label="English",
        description="Clear, natural English with accurate technical terminology.",
        preview=(
            "Today is December 27, 2026. The meeting is scheduled for 3 PM. "
            "Machine Learning teaches computers to learn patterns from data."
        ),
        tts_language_hint="en-IN",
    ),
    ReplyLanguageOption(
        code="mixed",
        label="Tenglish — Telugu + English",
        description=(
            "Conversational Telugu-English mix written in Roman/English script using "
            "natural Telugu grammar and commonly used English terms."
        ),
        preview=(
            "Ee roju December 27, 2026. Meeting 3 PM ki schedule ayindi. "
            "Machine Learning ante computer ki data nunchi patterns nerchukune la cheyyadam."
        ),
        tts_language_hint="mixed-policy",
    ),
)

_BY_CODE: dict[str, ReplyLanguageOption] = {opt.code: opt for opt in REPLY_LANGUAGE_OPTIONS}

_GUIDED_TELUGU_POLICY = (
    "Reply in natural, everyday conversational Telugu script (Telugu — Natural Telugu). "
    "Translate meaning, not word-for-word. "
    "Use natural Telugu grammar and sentence structure; avoid Sanskrit-heavy, literary, archaic, "
    "or textbook-like Telugu unless the user explicitly asks for formal Telugu. "
    "Naturally keep familiar English words that Telugu speakers use daily "
    "(such as year, date, time, meeting, file, folder, download, update, settings, browser, app), "
    "as well as product names, software names, file names, URLs, programming terms, Arabic numerals, "
    "and familiar English month/date/time formats instead of forcing unnatural translations. "
    "Explain unfamiliar concepts in simple Telugu while keeping established technical vocabulary in English. "
    "Never mix unrelated scripts such as Malayalam, Devanagari/Hindi, Tamil, Kannada, Bengali, or Myanmar. "
    'Style example: "Machine Learning అంటే computer కి data నుంచి patterns నేర్చుకునేలా చేయడం. '
    'తర్వాత ఆ knowledge ఉపయోగించి predictions చేస్తుంది." '
    'Date/time example: "ఈ రోజు December 27, 2026. Meeting 3 PM కి schedule అయింది."'
)

_GUIDED_TENGLISH_POLICY = (
    "Reply in conversational Tenglish (Telugu + English mix) using Roman/English script. "
    "Use natural Telugu grammar and sentence structure combined with commonly used English words "
    "and technical terms; do NOT write disconnected English sentences sprinkled with random Telugu words, "
    "and avoid overly formal or literal transliteration. "
    "Keep product names, software names, file names, URLs, numbers, dates, times, and technical terms intact. "
    "Never mix unrelated scripts such as Malayalam, Devanagari/Hindi, Tamil, Kannada, Bengali, or Myanmar. "
    'Style example: "Machine Learning ante computer ki data nunchi patterns nerchukune la cheyyadam. '
    'Tarvata aa knowledge use chesi predictions chestundi."'
)

_GUIDED_ENGLISH_POLICY = (
    "MANDATORY OUTPUT LANGUAGE: Reply strictly in clear, natural English using Latin script ONLY. "
    "ALWAYS answer in English EVEN IF the user speaks or types in Telugu or Tenglish, AND EVEN IF "
    "previous assistant turns in the conversation history were in Telugu or Tenglish. "
    "Do NOT translate your answer into Telugu. "
    "Use accurate English technical terminology and preserve names, code, file names, URLs, numbers, "
    "dates, times, and short explicitly quoted terms."
)


def normalize_preferred_reply_language(raw: str | None) -> PreferredReplyLanguage:
    """Validate and safely migrate a stored/CLI preferred reply language string."""
    if raw is None:
        return "auto"
    key = str(raw).strip().lower()
    if key in _LEGACY_ALIASES:
        return _LEGACY_ALIASES[key]
    raise ValueError(
        f"preferred_reply_language must be te, en, mixed or auto (aliases: telugu, english, tenglish), got {raw!r}"
    )


def get_reply_language_options() -> tuple[ReplyLanguageOption, ...]:
    """Return the exact three user-selectable primary reply language options."""
    return REPLY_LANGUAGE_OPTIONS


def get_reply_language_option(code: str) -> ReplyLanguageOption | None:
    return _BY_CODE.get(str(code or "").strip().lower())


def build_reply_language_instruction(lang: ReplyLanguage) -> str:
    """Build the guided system-prompt language policy for `te`, `en`, or `mixed`."""
    if lang == "te":
        return _GUIDED_TELUGU_POLICY
    if lang == "mixed":
        return _GUIDED_TENGLISH_POLICY
    return _GUIDED_ENGLISH_POLICY


__all__ = [
    "PreferredReplyLanguage",
    "REPLY_LANGUAGE_OPTIONS",
    "ReplyLanguage",
    "ReplyLanguageOption",
    "build_reply_language_instruction",
    "get_reply_language_option",
    "get_reply_language_options",
    "normalize_preferred_reply_language",
]
