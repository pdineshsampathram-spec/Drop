"""Pre-TTS text normalization for Telugu, English, and Tenglish speech payloads.

Transforms ONLY the string handed to `SpeechCoordinator` / TTS synthesis — never
the displayed `say` caption, `handle_turn()["reply"]`, conversation history, or
SQLite transcripts.

Goals:
- Keep technical acronyms and English terms natural inside Telugu sentences
  (do NOT expand `AI`, `API`, `Chrome`, `DROP`, `Gemini`, etc. into awkward phonetics).
- Simplify URLs, local file paths, fenced code blocks, markdown punctuation,
  and currency/percent symbols so speech stays clear and concise.
- Guarantee idempotency: `normalize_for_tts(normalize_for_tts(x)) == normalize_for_tts(x)`.
"""

from __future__ import annotations

import posixpath
import re
from urllib.parse import urlsplit

# Fenced code blocks (multiline OR already whitespace-collapsed onto one line).
_FENCED_CODE_RE = re.compile(r"```.*?```", re.S)
# Inline code spans (`snake_case`, `foo_bar.py`).
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
# Markdown links: keep spoken label only.
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+|www\.[^)\s]+)\)", re.I)
# Bare URLs with optional trailing sentence punctuation preserved outside the match.
_URL_RE = re.compile(r"(?P<url>(?:https?://|www\.)[^\s<>()]+)", re.I)
# Unix/macOS absolute, home, or relative file paths (requires explicit root prefix or >=2 segments).
_FILE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_:/])(?P<path>(?:~|\.\.?)/(?:[^\s,;:\"'()]+)(?:/[^\s,;:\"'()]*)*|"
    r"/(?:Users|Applications|System|Library|Volumes|private|tmp|var|opt|etc|home|src|tests|app)"
    r"(?:/[^\s,;:\"'()]*)+|"
    r"/(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]+)"
)
# Markdown emphasis / heading markers without harming math or snake_case.
_MD_BOLD_ITALIC_RE = re.compile(r"\*\*([^*]+)\*\*|\*([^*\n]+)\*")
_MD_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_MD_BULLET_RE = re.compile(r"(?m)^\s*[-*•]\s+")

# Currency and percentages.
_RUPEE_RE = re.compile(r"₹\s*(\d+(?:,\d+)*(?:\.\d+)?)")
_DOLLAR_RE = re.compile(r"\$\s*(\d+(?:,\d+)*(?:\.\d+)?)")
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")

# Gentle symbol / shorthand replacements.
_ARROW_RE = re.compile(r"\s*(?:->|→)\s*")
_AMP_RE = re.compile(r"\s+&\s+")
_ACRONYM_SLASH_RE = re.compile(r"\b([A-Z]{2,5})/([A-Z]{2,5})\b")
_ABBREV_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\be\.g\.(?=\s|,|$)", re.I), "for example"),
    (re.compile(r"\bi\.e\.(?=\s|,|$)", re.I), "that is"),
    (re.compile(r"\bvs\.(?=\s|,|$)", re.I), "versus"),
    (re.compile(r"\betc\.(?=\s|,|$)", re.I), "etcetera"),
)


def _strip_url_trailing_punct(url: str) -> tuple[str, str]:
    trail = ""
    while url and url[-1] in ".,;:!?)]}\"'":
        trail = url[-1] + trail
        url = url[:-1]
    return url, trail


def _spoken_url(raw_url: str) -> str:
    url, trail = _strip_url_trailing_punct(raw_url)
    candidate = url if "://" in url else f"https://{url}"
    try:
        parsed = urlsplit(candidate)
        host = (parsed.hostname or "").strip()
    except ValueError:
        host = ""
    if host.lower().startswith("www."):
        host = host[4:]
    return (host or "link") + trail


def _spoken_path(raw_path: str) -> str:
    trail = ""
    path = raw_path
    while path and path[-1] in ".,;:!?)]}\"'":
        trail = path[-1] + trail
        path = path[:-1]
    cleaned = path.rstrip("/")
    if not cleaned or cleaned in ("~", ".", ".."):
        return raw_path
    base = posixpath.basename(cleaned)
    if not base:
        return raw_path
    return base + trail


def _spoken_code_span(content: str) -> str:
    inner = content.strip()
    if not inner:
        return ""
    if inner.startswith("/") or inner.startswith("~/") or inner.startswith("./"):
        inner = _spoken_path(inner)
    # Keep file extensions like `.py` or `.json` intact while smoothing snake_case underscores.
    return re.sub(r"_+", " ", inner).strip()


def _placeholder_code_block(language: str) -> str:
    return "కోడ్ బ్లాక్" if (language or "").lower().startswith("te") else "code block"


def normalize_for_tts(text: str, *, language: str = "te-IN") -> str:
    """Return a speech-friendly version of `text` without mutating display text."""
    raw = text or ""
    if not raw.strip():
        return ""

    out = raw
    # 1. Markdown links first so their URLs don't get spoken separately.
    out = _MD_LINK_RE.sub(lambda m: m.group(1).strip(), out)

    # 2. Fenced code blocks -> concise spoken placeholder.
    placeholder = _placeholder_code_block(language)
    out = _FENCED_CODE_RE.sub(f" {placeholder} ", out)

    # 3. Inline code spans -> drop backticks, smooth snake_case & paths.
    out = _INLINE_CODE_RE.sub(lambda m: _spoken_code_span(m.group(1)), out)

    # 4. Bare URLs -> clean hostname (no scheme, query string, or tracking hash).
    out = _URL_RE.sub(lambda m: _spoken_url(m.group("url")), out)

    # 5. Local file paths -> spoken basename (preserving Telugu/English prose & CI/CD).
    out = _FILE_PATH_RE.sub(lambda m: _spoken_path(m.group("path")), out)

    # 6. Markdown headings, bullets, and emphasis markers.
    out = _MD_HEADING_RE.sub("", out)
    out = _MD_BULLET_RE.sub("", out)
    out = _MD_BOLD_ITALIC_RE.sub(lambda m: m.group(1) if m.group(1) is not None else m.group(2), out)

    # 7. Numbers, currency, percentages, and gentle punctuation symbols.
    out = _RUPEE_RE.sub(r"\1 rupees", out)
    out = _DOLLAR_RE.sub(r"\1 dollars", out)
    out = _PERCENT_RE.sub(r"\1 percent", out)
    out = _ARROW_RE.sub(" to ", out)
    amp_word = " మరియు " if (language or "").lower().startswith("te") and _has_telugu(out) else " and "
    out = _AMP_RE.sub(amp_word, out)

    # 8. Slashed uppercase acronyms (`ASR/TTS` -> `ASR TTS`, `CI/CD` -> `CI CD`) without touching prose.
    out = _ACRONYM_SLASH_RE.sub(r"\1 \2", out)

    # 9. Common Latin abbreviations that TTS engines sometimes stumble on.
    for pat, repl in _ABBREV_MAP:
        out = pat.sub(repl, out)

    out = " ".join(out.split()).strip()
    if not any(ch.isalnum() for ch in out):
        return ""
    return out


def _has_telugu(text: str) -> bool:
    return any(0x0C00 <= ord(ch) <= 0x0C7F for ch in text)


__all__ = ["normalize_for_tts"]
