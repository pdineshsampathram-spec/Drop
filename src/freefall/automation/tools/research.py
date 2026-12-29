"""General multi-source web research tools (`web.search`, `web.fetch_page`).

Design guarantees:
- Reuses `validators.validate_safe_url()` for every search result URL, fetch URL,
  and redirect hop (HTTPS-only, SSRF/private/CGNAT/IDN/creds/port protection).
- Refuses sending sensitive personal or credential queries to public web search.
- Supports injectable `WebSearchBackend` and `WebFetchBackend` so offline tests run
  with zero network access and live network egress is opt-in only (`enabled=True`).
- Never bypasses CAPTCHAs or bot-protection gates: reports `search_blocked_or_captcha`
  or `page_blocked` honestly.
- Preserves exact source URLs and reports inaccessible/failed sources explicitly.
"""

from __future__ import annotations

import re
import socket
import ssl
from collections import Counter
from dataclasses import dataclass, field
from html import unescape
from html.parser import HTMLParser
from typing import Any, Protocol
from urllib.parse import parse_qs, unquote, urljoin, urlsplit

from ...safety.risk_policy import contains_sensitive_data
from ...safety.validators import validate_safe_url
from ..contracts import ALL_MODES, ActionRequest, CancellationToken, ParamSpec, ToolSpec
from ..registry import ToolRegistry

MAX_FETCH_BYTES = 262_144
MAX_REDIRECT_HOPS = 3
TRANSPORT_FALLBACK_ERROR_CODES: frozenset[str] = frozenset(
    {
        "tls_cert_error",
        "tls_error",
        "connection_timeout",
        "timeout",
        "connection_reset",
        "connection_refused",
        "transport_error",
    }
)


def classify_http_transport_error(exc: BaseException) -> tuple[str, str]:
    """Distinguish DNS, TLS cert, TLS, timeout, reset, refused, and generic transport errors.

    Walks `__cause__` / `__context__` so wrapped `httpx.ConnectError` exceptions are
    never flattened into a misleading `page_inaccessible` error.
    """
    chain: list[BaseException] = []
    cur: BaseException | None = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen and len(chain) < 8:
        seen.add(id(cur))
        chain.append(cur)
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__

    joined = " | ".join(f"{type(e).__name__}: {e}" for e in chain).lower()
    for e in chain:
        if isinstance(e, ssl.SSLCertVerificationError):
            code = getattr(e, "verify_code", "")
            msg = getattr(e, "verify_message", str(e))
            return "tls_cert_error", f"TLS certificate verification failed ({code}: {msg})"[:180]
    if "certificate_verify_failed" in joined or "unable to get local issuer certificate" in joined:
        return "tls_cert_error", "TLS certificate verification failed (missing local issuer CA)"
    for e in chain:
        if isinstance(e, ssl.SSLError):
            return "tls_error", f"TLS handshake error: {type(e).__name__}"[:180]
    if "ssl:" in joined or "tls" in joined and "error" in joined:
        return "tls_error", "TLS handshake error"
    for e in chain:
        if isinstance(e, socket.gaierror):
            return "dns_error", f"DNS resolution failed: {e}"[:180]
    if "nodename nor servname" in joined or "name or service not known" in joined or "temporary failure in name resolution" in joined:
        return "dns_error", "DNS resolution failed"
    for e in chain:
        if isinstance(e, TimeoutError) or "timeout" in type(e).__name__.lower():
            return "connection_timeout", f"connection timed out ({type(e).__name__})"
    for e in chain:
        if isinstance(e, ConnectionRefusedError):
            return "connection_refused", "connection refused by remote host"
    if "connection refused" in joined:
        return "connection_refused", "connection refused by remote host"
    for e in chain:
        if isinstance(e, ConnectionResetError) or type(e).__name__ in ("ReadError", "RemoteProtocolError"):
            return "connection_reset", f"connection reset or dropped ({type(e).__name__})"
    if "connection reset" in joined or "broken pipe" in joined:
        return "connection_reset", "connection reset by remote host"
    return "transport_error", f"{type(exc).__name__}"[:180]
_ALLOWED_CONTENT_TYPES = (
    "text/html",
    "application/xhtml+xml",
    "text/plain",
    "text/markdown",
    "application/json",
)
_CAPTCHA_MARKER_RE = re.compile(
    r"(?:\bcaptcha\b|verify you are human|are you a robot|cloudflare turnstile|"
    r"enable javascript and cookies to continue|anomaly-modal|challenge-form|"
    r"bots use duckduckgo|select all squares|unusual traffic)",
    re.I,
)
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{2,}")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "you", "your", "can", "will", "all",
        "into", "about", "more", "than", "when", "what", "which", "who", "how",
        "its", "also", "use", "using", "used", "one", "two", "may", "our", "out",
        "they", "their", "them", "been", "over", "such", "only", "new", "some",
        "http", "https", "www", "com", "org", "net", "page", "site", "read", "click",
    }
)


@dataclass(frozen=True)
class WebFetchResponse:
    ok: bool
    status_code: int = 0
    final_url: str = ""
    content_type: str = ""
    body: bytes = b""
    error_code: str = ""
    message: str = ""
    redirects: tuple[str, ...] = ()


class WebSearchBackend(Protocol):
    async def search(
        self,
        query: str,
        *,
        max_results: int,
        token: CancellationToken,
    ) -> dict[str, Any]: ...


class WebFetchBackend(Protocol):
    async def fetch(
        self,
        url: str,
        *,
        max_bytes: int,
        timeout_s: float,
        token: CancellationToken,
    ) -> WebFetchResponse: ...


class DisabledWebSearchBackend:
    """Default safe offline search backend (never hits the network implicitly)."""

    async def search(self, query: str, *, max_results: int, token: CancellationToken) -> dict[str, Any]:
        token.check()
        return {
            "ok": False,
            "error_code": "search_backend_unavailable",
            "message": "general web search backend is not enabled in this session",
            "results": [],
        }


class DisabledWebFetchBackend:
    """Default safe offline fetch backend (never hits the network implicitly)."""

    async def fetch(
        self,
        url: str,
        *,
        max_bytes: int,
        timeout_s: float,
        token: CancellationToken,
    ) -> WebFetchResponse:
        token.check()
        return WebFetchResponse(
            ok=False,
            final_url=url,
            error_code="fetch_backend_unavailable",
            message="web page fetch backend is not enabled in this session",
        )


class _ReadableHTMLParser(HTMLParser):
    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "template", "iframe"})
    _HEADING_TAGS = frozenset({"h1", "h2", "h3"})
    _BLOCK_TAGS = frozenset({"p", "div", "li", "br", "tr", "article", "section", "h1", "h2", "h3", "h4"})

    def __init__(self, base_url: str = "") -> None:
        super().__init__(convert_charrefs=True)
        self._base_url = base_url
        self._skip_depth = 0
        self._in_title = False
        self._active_heading = ""
        self.title_parts: list[str] = []
        self.description = ""
        self.headings: list[str] = []
        self._heading_buf: list[str] = []
        self.text_parts: list[str] = []
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if t == "title":
            self._in_title = True
        elif t == "meta":
            name = attr_map.get("name", "").lower() or attr_map.get("property", "").lower()
            if name in ("description", "og:description") and not self.description:
                self.description = attr_map.get("content", "").strip()[:320]
        elif t in self._HEADING_TAGS:
            self._active_heading = t
            self._heading_buf = []
        elif t == "a":
            href = attr_map.get("href", "").strip()
            if href and self._base_url:
                joined = urljoin(self._base_url, href)
                if joined.startswith("https://") and len(joined) <= 2048:
                    self.links.append(joined)
        if t in self._BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
            return
        if self._skip_depth:
            return
        if t == "title":
            self._in_title = False
        elif t == self._active_heading:
            h = " ".join("".join(self._heading_buf).split()).strip()
            if h and len(self.headings) < 20:
                self.headings.append(h[:160])
            self._active_heading = ""
            self._heading_buf = []
        if t in self._BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._in_title:
            self.title_parts.append(data)
        if self._active_heading:
            self._heading_buf.append(data)
        self.text_parts.append(data)


def extract_html_readable_text(html_text: str, *, base_url: str = "", max_chars: int = 20_000) -> dict[str, Any]:
    """Extract clean readable text, title, meta description, headings, and safe HTTPS links."""
    parser = _ReadableHTMLParser(base_url=base_url)
    parser.feed(html_text)
    parser.close()
    title = " ".join("".join(parser.title_parts).split()).strip()[:200]
    raw_lines = [" ".join(line.split()) for line in "".join(parser.text_parts).splitlines()]
    clean_text = "\n".join(line for line in raw_lines if line)
    truncated = len(clean_text) > max_chars
    text = clean_text[:max_chars] if truncated else clean_text
    dedup_links: list[str] = []
    seen: set[str] = set()
    for link in parser.links:
        if link not in seen and validate_safe_url(link) is None:
            seen.add(link)
            dedup_links.append(link)
            if len(dedup_links) >= 25:
                break
    return {
        "title": title,
        "description": parser.description,
        "headings": parser.headings,
        "text": text,
        "excerpt": " ".join(text.split())[:420],
        "links": dedup_links,
        "truncated": truncated,
    }


def _unwrap_ddg_url(raw_href: str) -> str:
    href = unescape(raw_href.strip())
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlsplit(href)
    if parsed.hostname and parsed.hostname.endswith("duckduckgo.com") and parsed.path == "/l/":
        qs = parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if uddg:
            return unquote(uddg[0])
    return href


class _DDGResultParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._in_title_a = False
        self._in_snippet = False
        self._cur_href = ""
        self._title_buf: list[str] = []
        self._snippet_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        amap = {k.lower(): (v or "") for k, v in attrs}
        cls = amap.get("class", "")
        if tag.lower() == "a" and "result__a" in cls.split():
            self._in_title_a = True
            self._cur_href = _unwrap_ddg_url(amap.get("href", ""))
            self._title_buf = []
        elif tag.lower() in ("a", "div") and "result__snippet" in cls.split():
            self._in_snippet = True
            self._snippet_buf = []

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._in_title_a:
            self._in_title_a = False
            title = " ".join("".join(self._title_buf).split()).strip()
            if self._cur_href and title:
                self.results.append({"url": self._cur_href, "title": title, "snippet": ""})
        elif tag.lower() in ("a", "div") and self._in_snippet:
            self._in_snippet = False
            snippet = " ".join("".join(self._snippet_buf).split()).strip()
            if self.results and not self.results[-1]["snippet"]:
                self.results[-1]["snippet"] = snippet

    def handle_data(self, data: str) -> None:
        if self._in_title_a:
            self._title_buf.append(data)
        elif self._in_snippet:
            self._snippet_buf.append(data)


class HttpxWebFetchBackend:
    """Opt-in HTTPS fetch backend with manual redirect validation and strict byte caps."""

    def __init__(self, *, enabled: bool = False, user_agent: str = "DROP-Research/0.1") -> None:
        self._enabled = bool(enabled)
        self._user_agent = user_agent

    async def fetch(
        self,
        url: str,
        *,
        max_bytes: int,
        timeout_s: float,
        token: CancellationToken,
    ) -> WebFetchResponse:
        if not self._enabled:
            return WebFetchResponse(
                ok=False,
                final_url=url,
                error_code="fetch_backend_unavailable",
                message="live web fetching is disabled unless explicitly enabled",
            )
        import httpx

        current = url
        redirects: list[str] = []
        cap = min(max_bytes, MAX_FETCH_BYTES)
        async with httpx.AsyncClient(follow_redirects=False, timeout=timeout_s) as client:
            for hop in range(MAX_REDIRECT_HOPS + 1):
                token.check()
                err = validate_safe_url(current)
                if err is not None:
                    return WebFetchResponse(
                        ok=False,
                        final_url=current,
                        error_code="unsafe_redirect" if hop > 0 else "unsafe_url",
                        message=err,
                        redirects=tuple(redirects),
                    )
                try:
                    async with client.stream("GET", current, headers={"User-Agent": self._user_agent}) as resp:
                        if resp.status_code in (301, 302, 303, 307, 308):
                            loc = resp.headers.get("location", "").strip()
                            if not loc or hop >= MAX_REDIRECT_HOPS:
                                return WebFetchResponse(
                                    ok=False,
                                    status_code=resp.status_code,
                                    final_url=current,
                                    error_code="page_inaccessible",
                                    message="too many or empty redirects",
                                    redirects=tuple(redirects),
                                )
                            next_url = urljoin(current, loc)
                            redirects.append(next_url)
                            current = next_url
                            continue
                        ctype = (resp.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                        if resp.status_code == 403 or resp.status_code == 429:
                            return WebFetchResponse(
                                ok=False,
                                status_code=resp.status_code,
                                final_url=current,
                                content_type=ctype,
                                error_code="page_blocked",
                                message=f"HTTP {resp.status_code} access blocked or rate limited",
                                redirects=tuple(redirects),
                            )
                        if resp.status_code >= 400:
                            return WebFetchResponse(
                                ok=False,
                                status_code=resp.status_code,
                                final_url=current,
                                content_type=ctype,
                                error_code="page_inaccessible",
                                message=f"HTTP {resp.status_code}",
                                redirects=tuple(redirects),
                            )
                        if ctype and ctype not in _ALLOWED_CONTENT_TYPES:
                            return WebFetchResponse(
                                ok=False,
                                status_code=resp.status_code,
                                final_url=current,
                                content_type=ctype,
                                error_code="unsupported_content_type",
                                message=f"unsupported content-type {ctype}",
                                redirects=tuple(redirects),
                            )
                        buf = bytearray()
                        async for chunk in resp.aiter_bytes():
                            token.check()
                            buf.extend(chunk)
                            if len(buf) >= cap:
                                buf = buf[:cap]
                                break
                        return WebFetchResponse(
                            ok=True,
                            status_code=resp.status_code,
                            final_url=current,
                            content_type=ctype or "text/html",
                            body=bytes(buf),
                            redirects=tuple(redirects),
                        )
                except httpx.TimeoutException as exc:
                    err_code, err_msg = classify_http_transport_error(exc)
                    return WebFetchResponse(
                        ok=False,
                        final_url=current,
                        error_code=err_code,
                        message=err_msg,
                        redirects=tuple(redirects),
                    )
                except httpx.HTTPError as exc:
                    err_code, err_msg = classify_http_transport_error(exc)
                    return WebFetchResponse(
                        ok=False,
                        final_url=current,
                        error_code=err_code,
                        message=err_msg,
                        redirects=tuple(redirects),
                    )
        return WebFetchResponse(
            ok=False,
            final_url=current,
            error_code="page_inaccessible",
            message="redirect limit exceeded",
            redirects=tuple(redirects),
        )


class DuckDuckGoHtmlSearchBackend:
    """Opt-in general web search backend via DuckDuckGo HTML (no CAPTCHA bypass)."""

    def __init__(self, *, enabled: bool = False, fetcher: WebFetchBackend | None = None) -> None:
        self._enabled = bool(enabled)
        self._fetcher = fetcher if fetcher is not None else HttpxWebFetchBackend(enabled=enabled)

    async def search(self, query: str, *, max_results: int, token: CancellationToken) -> dict[str, Any]:
        if not self._enabled:
            return {
                "ok": False,
                "error_code": "search_backend_unavailable",
                "message": "live web search is disabled unless explicitly enabled",
                "results": [],
            }
        from urllib.parse import urlencode

        url = f"https://html.duckduckgo.com/html/?{urlencode({'q': query})}"
        resp = await self._fetcher.fetch(url, max_bytes=MAX_FETCH_BYTES, timeout_s=10.0, token=token)
        if not resp.ok:
            return {
                "ok": False,
                "error_code": "search_blocked_or_captcha" if resp.error_code == "page_blocked" else resp.error_code,
                "message": resp.message,
                "results": [],
            }
        html_text = resp.body.decode("utf-8", errors="replace")
        if resp.status_code == 202 or _CAPTCHA_MARKER_RE.search(html_text):
            return {
                "ok": False,
                "status_code": resp.status_code,
                "error_code": "search_blocked_or_captcha",
                "message": (
                    f"search endpoint returned HTTP {resp.status_code} anti-bot or CAPTCHA challenge; "
                    "stopped without bypassing"
                ),
                "results": [],
            }
        parser = _DDGResultParser()
        parser.feed(html_text)
        parser.close()
        return {
            "ok": True,
            "provider": "duckduckgo_html",
            "status_code": resp.status_code,
            "result_count": len(parser.results),
            "results": parser.results[:max_results],
        }


def _domain_of(url: str) -> str:
    return (urlsplit(url).hostname or "").lower().removeprefix("www.")


def _key_terms(text: str, *, limit: int = 12) -> list[str]:
    words = [w.lower() for w in _WORD_RE.findall(text) if w.lower() not in _STOPWORDS]
    return [term for term, _ in Counter(words).most_common(limit)]


@dataclass(frozen=True)
class SourceComparison:
    query: str
    verified_count: int
    failed_count: int
    domains: tuple[str, ...]
    shared_themes: tuple[str, ...]
    per_source: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    limitations: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "verified_count": self.verified_count,
            "failed_count": self.failed_count,
            "domains": list(self.domains),
            "shared_themes": list(self.shared_themes),
            "per_source": list(self.per_source),
            "limitations": list(self.limitations),
        }

    def to_markdown(self) -> str:
        lines: list[str] = ["## Comparison Across Verified Sources", ""]
        if not self.per_source:
            lines.append("No verified sources were available to compare.")
            return "\n".join(lines)
        lines.append("| # | Domain | Title | Key Terms | Summary Excerpt |")
        lines.append("| --- | --- | --- | --- | --- |")
        for idx, src in enumerate(self.per_source, 1):
            title = str(src.get("title") or src.get("domain") or "Source").replace("|", "/")
            terms = ", ".join(src.get("key_terms") or []) or "-"
            excerpt = str(src.get("excerpt") or "").replace("|", "/").replace("\n", " ")[:180]
            lines.append(f"| {idx} | {src.get('domain', '')} | {title} | {terms} | {excerpt} |")
        lines.append("")
        if self.shared_themes:
            lines.append(f"**Shared themes (>=2 sources):** {', '.join(self.shared_themes)}")
        else:
            lines.append("**Shared themes (>=2 sources):** None detected across multiple distinct sources.")
        if self.limitations:
            lines.append("")
            lines.append("### Limitations & Coverage Gaps")
            for lim in self.limitations:
                lines.append(f"- {lim}")
        return "\n".join(lines)


def compare_research_sources(
    verified_sources: list[dict[str, Any]],
    failed_sources: list[dict[str, Any]] | None = None,
    *,
    query: str = "",
) -> SourceComparison:
    """Compare verified web/document sources deterministically without fabricating claims."""
    failed = failed_sources or []
    term_doc_counts: Counter[str] = Counter()
    per_source: list[dict[str, Any]] = []
    domains: list[str] = []
    seen_domains: set[str] = set()

    for src in verified_sources:
        url = str(src.get("final_url") or src.get("url") or "")
        domain = str(src.get("domain") or (_domain_of(url) if url else "local_document"))
        if domain and domain not in seen_domains:
            seen_domains.add(domain)
            domains.append(domain)
        text = " ".join(
            str(src.get(k) or "") for k in ("title", "description", "text", "excerpt")
        )
        terms = _key_terms(text, limit=8)
        for t in set(terms):
            term_doc_counts[t] += 1
        per_source.append(
            {
                "url": url,
                "domain": domain,
                "title": str(src.get("title") or "")[:160],
                "headings": list(src.get("headings") or [])[:5],
                "key_terms": terms[:6],
                "excerpt": str(src.get("excerpt") or "")[:240],
                "word_count": int(src.get("word_count") or 0),
                "verified_content": bool(src.get("verified_content", False)),
            }
        )

    shared = tuple(term for term, cnt in term_doc_counts.most_common(12) if cnt >= 2)
    limitations: list[str] = []
    if len(domains) < 2 and verified_sources:
        limitations.append("Only one distinct domain was verified; multi-source corroboration is limited.")
    if failed:
        limitations.append(f"{len(failed)} candidate source(s) could not be verified and were excluded from findings.")
    if not verified_sources:
        limitations.append("Zero sources were successfully fetched and verified.")

    return SourceComparison(
        query=query,
        verified_count=len(verified_sources),
        failed_count=len(failed),
        domains=tuple(domains),
        shared_themes=shared,
        per_source=tuple(per_source),
        limitations=tuple(limitations),
    )


def register_research_tools(
    registry: ToolRegistry,
    *,
    search_backend: WebSearchBackend | None = None,
    fetch_backend: WebFetchBackend | None = None,
) -> None:
    """Register `web.search` and `web.fetch_page` onto `registry`."""
    searcher: WebSearchBackend = search_backend if search_backend is not None else DisabledWebSearchBackend()
    fetcher: WebFetchBackend = fetch_backend if fetch_backend is not None else DisabledWebFetchBackend()

    def preview_search(spec: ToolSpec, args: dict[str, Any]) -> str:
        return f"[dry-run] web.search | query={args.get('query', '')!r} | max_results={args.get('max_results', 5)}"

    async def handle_search(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        query = " ".join(req.arguments["query"].split()).strip()
        if not query:
            return {"ok": False, "error_code": "invalid_arguments", "message": "search query cannot be empty"}
        sens = contains_sensitive_data(query)
        if sens:
            return {
                "ok": False,
                "error_code": "sensitive_query_refused",
                "message": f"refused public web search containing {sens}",
            }
        max_results = int(req.arguments["max_results"])
        res = await searcher.search(query, max_results=max_results, token=token)
        token.check()
        if not res.get("ok"):
            return {
                "ok": False,
                "error_code": str(res.get("error_code") or "search_failed"),
                "message": str(res.get("message") or "web search failed"),
                "query": query,
                "results": [],
                "rejected_results": [],
            }
        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        for rank, item in enumerate(res.get("results") or [], 1):
            raw_url = str(item.get("url") or "").strip()
            safe_err = validate_safe_url(raw_url)
            if safe_err is not None:
                rejected.append({"url": raw_url[:240], "reason": safe_err})
                continue
            if raw_url in seen_urls:
                continue
            seen_urls.add(raw_url)
            accepted.append(
                {
                    "rank": len(accepted) + 1,
                    "original_rank": rank,
                    "url": raw_url,
                    "domain": _domain_of(raw_url),
                    "title": str(item.get("title") or "")[:200],
                    "snippet": str(item.get("snippet") or "")[:400],
                }
            )
            if len(accepted) >= max_results:
                break
        return {
            "ok": True,
            "query": query,
            "provider": str(res.get("provider") or "configured"),
            "results": accepted,
            "count": len(accepted),
            "rejected_results": rejected,
        }

    registry.register(
        ToolSpec(
            tool_id="web.search",
            description="Search multiple public websites via the configured general web search backend (HTTPS-validated URLs).",
            params=(
                ParamSpec("query", "str", "Public web search query", max_len=240),
                ParamSpec("max_results", "int", "Maximum results to return", required=False, default=5, min_value=1, max_value=10),
            ),
            safety="read_only",
            allowed_modes=ALL_MODES,
            default_timeout_s=15.0,
        ),
        handle_search,
        preview_fn=preview_search,
    )

    def preview_fetch(spec: ToolSpec, args: dict[str, Any]) -> str:
        url = args.get("url", "")
        err = validate_safe_url(url)
        warnings = [err] if err is not None else []
        return f"[dry-run] web.fetch_page | url={url!r} | warnings={warnings}"

    async def handle_fetch(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        url = req.arguments["url"].strip()
        err = validate_safe_url(url)
        if err is not None:
            return {"ok": False, "error_code": "unsafe_url", "message": err, "url": url}
        max_bytes = int(req.arguments["max_bytes"])
        resp = await fetcher.fetch(url, max_bytes=max_bytes, timeout_s=10.0, token=token)
        token.check()
        if not resp.ok:
            return {
                "ok": False,
                "url": url,
                "final_url": resp.final_url or url,
                "domain": _domain_of(resp.final_url or url),
                "status_code": resp.status_code,
                "error_code": resp.error_code or "page_inaccessible",
                "message": resp.message or "page could not be fetched",
                "verified_content": False,
                "redirects": list(resp.redirects),
            }
        final_url = resp.final_url or url
        final_err = validate_safe_url(final_url)
        if final_err is not None:
            return {
                "ok": False,
                "url": url,
                "final_url": final_url,
                "error_code": "unsafe_redirect",
                "message": final_err,
                "verified_content": False,
            }
        ctype = (resp.content_type or "text/html").split(";", 1)[0].strip().lower()
        if ctype not in _ALLOWED_CONTENT_TYPES:
            return {
                "ok": False,
                "url": url,
                "final_url": final_url,
                "error_code": "unsupported_content_type",
                "message": f"unsupported content-type {ctype}",
                "verified_content": False,
            }
        decoded = resp.body[:max_bytes].decode("utf-8", errors="replace")
        if _CAPTCHA_MARKER_RE.search(decoded[:8000]):
            return {
                "ok": False,
                "url": url,
                "final_url": final_url,
                "domain": _domain_of(final_url),
                "status_code": resp.status_code,
                "error_code": "page_blocked",
                "message": "page returned a CAPTCHA or anti-bot gate; stopped without bypassing",
                "verified_content": False,
            }
        if ctype in ("text/html", "application/xhtml+xml"):
            parsed = extract_html_readable_text(decoded, base_url=final_url, max_chars=20_000)
            text = parsed["text"]
            title = parsed["title"]
            description = parsed["description"]
            headings = parsed["headings"]
            excerpt = parsed["excerpt"]
            links = parsed["links"]
            truncated = parsed["truncated"]
        else:
            text = decoded[:20_000].strip()
            title = ""
            description = ""
            headings = []
            excerpt = " ".join(text.split())[:420]
            links = []
            truncated = len(decoded) > 20_000

        verified = resp.status_code == 200 and bool(text.strip())
        if not verified:
            return {
                "ok": False,
                "url": url,
                "final_url": final_url,
                "domain": _domain_of(final_url),
                "status_code": resp.status_code,
                "error_code": "page_inaccessible",
                "message": "page returned empty readable content",
                "verified_content": False,
            }
        return {
            "ok": True,
            "url": url,
            "final_url": final_url,
            "domain": _domain_of(final_url),
            "status_code": resp.status_code,
            "content_type": ctype,
            "title": title,
            "description": description,
            "headings": headings,
            "excerpt": excerpt,
            "text": text,
            "char_count": len(text),
            "word_count": len(text.split()),
            "links": links,
            "truncated": truncated,
            "redirects": list(resp.redirects),
            "verified_content": True,
        }

    registry.register(
        ToolSpec(
            tool_id="web.fetch_page",
            description="Fetch and extract readable text from a validated HTTPS webpage (no CAPTCHA bypass or SSRF).",
            params=(
                ParamSpec("url", "str", "HTTPS URL to retrieve", max_len=2048),
                ParamSpec(
                    "max_bytes",
                    "int",
                    "Maximum response bytes to download",
                    required=False,
                    default=MAX_FETCH_BYTES,
                    min_value=1024,
                    max_value=MAX_FETCH_BYTES,
                ),
            ),
            safety="read_only",
            allowed_modes=ALL_MODES,
            default_timeout_s=15.0,
        ),
        handle_fetch,
        preview_fn=preview_fetch,
    )


__all__ = [
    "DisabledWebFetchBackend",
    "DisabledWebSearchBackend",
    "DuckDuckGoHtmlSearchBackend",
    "HttpxWebFetchBackend",
    "MAX_FETCH_BYTES",
    "SourceComparison",
    "TRANSPORT_FALLBACK_ERROR_CODES",
    "WebFetchBackend",
    "WebFetchResponse",
    "WebSearchBackend",
    "classify_http_transport_error",
    "compare_research_sources",
    "extract_html_readable_text",
    "register_research_tools",
]
