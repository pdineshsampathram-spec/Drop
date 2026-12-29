"""Incremental sentence-level speech chunk buffer for low-latency TTS delivery.

Turns arbitrary streamed LLM text deltas into ordered, complete, speakable
sentences or safe clauses without:
- speaking incomplete Markdown links, inline code spans, fenced code blocks,
  URLs, or `<think>...</think>` reasoning tags;
- splitting abbreviations (`Dr.`, `e.g.`, `vs.`), decimals/versions (`4.6`),
  domain names, Telugu words, or mixed Telugu-English phrases unnecessarily;
- emitting duplicate chunks or losing the final unpunctuated sentence on flush.

Pure stdlib, zero external dependencies, zero I/O.
"""

from __future__ import annotations

import re

# Matches common abbreviations or a single capital initial right before a period.
_ABBREV_RE = re.compile(
    r"(?:\b(?:dr|mr|mrs|ms|prof|sr|jr|st|no|vs|etc|inc|ltd|co|approx|fig|eq|e\.g|i\.e|u\.s|u\.k|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)|\b[A-Z])\.$",
    re.I,
)
_SENTENCE_END_RE = re.compile(r"[.?!।]+(?:[\"'”’)\]]*)(?=\s)")
_FENCE_CLOSE_RE = re.compile(r"```(?=\s)")
_CLOSED_MD_LINK_RE = re.compile(r"\[[^\]]*\]\([^)\s]*\)")
_CLAUSE_END_RE = re.compile(r"[,;:\u2014](?=\s)")
_LIST_MARKER_RE = re.compile(r"(?:^|\s)(?:\d{1,3}|[a-zA-Z])\.$")
_BEFORE_LIST_MARKER_RE = re.compile(r"(?<=:)\s+(?=\d{1,3}\.\s)|\n+\s*(?=\d{1,3}\.\s)")
_URL_TOKEN_RE = re.compile(r"(?:https?://|www\.)\S*$", re.I)
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def _has_speakable_content(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


def _in_unclosed_markdown_or_url(prefix: str) -> bool:
    """True when splitting at the end of `prefix` would break code, links, or URLs."""
    # Unclosed fenced code block (odd count of ```).
    if prefix.count("```") % 2 == 1:
        return True
    # Unclosed inline code span (odd count of single backticks after removing fences).
    no_fences = prefix.replace("```", "")
    if no_fences.count("`") % 2 == 1:
        return True
    # Unclosed markdown link label `[label` or link target `[label](url`.
    if prefix.count("[") > prefix.count("]"):
        return True
    last_md_open = prefix.rfind("](")
    if last_md_open != -1 and prefix.find(")", last_md_open + 2) == -1:
        return True
    # Active URL token with no trailing whitespace yet (ignoring already-closed markdown links).
    no_closed_links = _CLOSED_MD_LINK_RE.sub("", prefix)
    if _URL_TOKEN_RE.search(no_closed_links):
        return True
    return False


def _find_sentence_cut(buf: str, *, min_chars: int) -> int | None:
    """Return index immediately after a safe completed sentence or closed code block."""
    best: int | None = None
    for m in _SENTENCE_END_RE.finditer(buf):
        end = m.end()
        candidate = buf[:end].strip()
        if len(candidate) < min_chars or not _has_speakable_content(candidate):
            continue
        # Skip decimals/versions and standalone abbreviations or numbered list markers (`1.`, `2.`, `a.`).
        if buf[m.start()] == "." and (_ABBREV_RE.search(candidate) or _LIST_MARKER_RE.search(candidate)):
            continue
        if _in_unclosed_markdown_or_url(buf[:end]):
            continue
        best = end
        break
    # Split cleanly *before* a numbered list item (`intro: 1. First...` -> `intro:` | `1. First...`)
    # so `1.` is never attached to the end of the preceding sentence.
    for lm in _BEFORE_LIST_MARKER_RE.finditer(buf):
        l_end = lm.start()
        if l_end <= 0:
            continue
        candidate = buf[:l_end].strip()
        if len(candidate) < min_chars or not _has_speakable_content(candidate):
            continue
        if _in_unclosed_markdown_or_url(buf[:l_end]):
            continue
        if best is None or l_end < best:
            best = l_end
        break
    # Allow a completed fenced code block (` ``` ... ``` `) followed by whitespace to flush cleanly.
    if "```" in buf:
        for fm in _FENCE_CLOSE_RE.finditer(buf):
            f_end = fm.end()
            if buf[:f_end].count("```") >= 2 and buf[:f_end].count("```") % 2 == 0:
                if best is None or f_end < best:
                    candidate = buf[:f_end].strip()
                    if len(candidate) >= min_chars and _has_speakable_content(candidate):
                        best = f_end
                break
    return best


def _find_clause_cut(buf: str, *, min_clause_chars: int, max_chunk_chars: int) -> int | None:
    """Return a safe clause or word boundary when a single sentence grows too long."""
    if len(buf) < min_clause_chars:
        return None
    best_clause: int | None = None
    for m in _CLAUSE_END_RE.finditer(buf):
        end = m.end()
        if end > max_chunk_chars:
            break
        candidate = buf[:end].strip()
        if len(candidate) < min_clause_chars or not _has_speakable_content(candidate):
            continue
        if _in_unclosed_markdown_or_url(buf[:end]):
            continue
        best_clause = end
    if best_clause is not None:
        return best_clause

    # Only fall back to a whitespace split when the unpunctuated buffer exceeds
    # 1.5x max_chunk_chars AND we are not inside an unclosed code block/URL/link.
    if len(buf) < int(max_chunk_chars * 1.5):
        return None
    ws_idx = buf.rfind(" ", 0, max_chunk_chars)
    if ws_idx <= 0:
        return None
    prefix = buf[:ws_idx]
    if not _has_speakable_content(prefix) or _in_unclosed_markdown_or_url(prefix):
        return None
    return ws_idx


class SentenceStreamBuffer:
    """Incrementally buffers streamed deltas into complete, ordered speech chunks."""

    def __init__(
        self,
        *,
        min_chars: int = 4,
        max_chunk_chars: int = 320,
        clause_split_at: int = 180,
    ) -> None:
        self.min_chars = max(1, int(min_chars))
        self.max_chunk_chars = max(60, int(max_chunk_chars))
        self.clause_split_at = max(60, min(int(clause_split_at), self.max_chunk_chars))
        self._buf = ""
        self._in_think = False
        self._think_tail = ""
        self.chunks_emitted = 0

    @property
    def buffered_chars(self) -> int:
        return len(self._buf)

    def _strip_think_tags(self, delta: str) -> str:
        """Suppress `<think>...</think>` blocks across arbitrary delta boundaries."""
        if not delta:
            return ""
        text = self._think_tail + delta
        self._think_tail = ""
        out: list[str] = []
        pos = 0
        while pos < len(text):
            low = text.lower()
            if self._in_think:
                end_idx = low.find(_THINK_CLOSE, pos)
                if end_idx == -1:
                    # Keep short tail in case `</think>` spans the next delta.
                    keep = len(_THINK_CLOSE) - 1
                    self._think_tail = text[max(pos, len(text) - keep) :]
                    return "".join(out)
                self._in_think = False
                pos = end_idx + len(_THINK_CLOSE)
            else:
                start_idx = low.find(_THINK_OPEN, pos)
                if start_idx == -1:
                    # Hold back only a trailing prefix that could start `<think>`.
                    lt_idx = text.rfind("<", pos)
                    if lt_idx != -1:
                        tail = text[lt_idx:]
                        if len(tail) < len(_THINK_OPEN) and _THINK_OPEN.startswith(tail.lower()):
                            out.append(text[pos:lt_idx])
                            self._think_tail = tail
                            return "".join(out)
                    out.append(text[pos:])
                    return "".join(out)
                out.append(text[pos:start_idx])
                self._in_think = True
                pos = start_idx + len(_THINK_OPEN)
        return "".join(out)

    def _drain(self, *, final: bool) -> list[str]:
        emitted: list[str] = []
        while self._buf:
            cut = _find_sentence_cut(self._buf, min_chars=self.min_chars)
            if cut is not None:
                chunk = self._buf[:cut].strip()
                self._buf = self._buf[cut:].lstrip()
                if chunk and _has_speakable_content(chunk):
                    emitted.append(chunk)
                    self.chunks_emitted += 1
                continue
            if not final:
                clause_cut = _find_clause_cut(
                    self._buf,
                    min_clause_chars=self.clause_split_at,
                    max_chunk_chars=self.max_chunk_chars,
                )
                if clause_cut is not None:
                    chunk = self._buf[:clause_cut].strip()
                    self._buf = self._buf[clause_cut:].lstrip()
                    if chunk and _has_speakable_content(chunk):
                        emitted.append(chunk)
                        self.chunks_emitted += 1
                    continue
                break
            rem = self._buf.strip()
            self._buf = ""
            if rem and _has_speakable_content(rem):
                emitted.append(rem)
                self.chunks_emitted += 1
            break
        return emitted

    def feed(self, delta: str) -> list[str]:
        """Append one streamed text delta and return 0+ newly completed chunks."""
        if not delta:
            return []
        visible = self._strip_think_tags(delta)
        if not visible:
            return []
        self._buf += visible
        return self._drain(final=False)

    def flush(self) -> list[str]:
        """Flush remaining speakable text at normal stream completion."""
        if self._in_think:
            # Never leak an unclosed internal reasoning block on completion.
            self._think_tail = ""
            self._in_think = False
            self._buf = ""
            return []
        if self._think_tail:
            self._buf += self._think_tail
            self._think_tail = ""
        return self._drain(final=True)

    def discard(self) -> None:
        """Drop any incomplete buffered text on cancellation or interrupted stream."""
        self._buf = ""
        self._think_tail = ""
        self._in_think = False


__all__ = ["SentenceStreamBuffer"]
