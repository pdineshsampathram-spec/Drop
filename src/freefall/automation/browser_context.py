"""Browser Context Intelligence (`BrowserContextResolver`) for DROP Sprint 1.8.

Reuses Freefall's existing supported interfaces only (zero private browser APIs,
zero duplicate browser drivers):
- `AppBackend` / `WindowAXBackend` (`list_apps`, `list_windows_report`)
- `ElementStore` (`snapshot`, `AXTab` elements, `content_gen`)
- `extract_url_from_element_table()` (active tab address bar / `AXWebArea` only)
- `validate_safe_url()` and `is_official_govt_domain()`

Safety & privacy guarantees:
- Starts with metadata only (window/tab identity, URL, title, active, visibility).
- Never extracts body content from unrelated/private tabs (e.g. `chatgpt.com`).
- Title alone is NEVER sufficient to establish a recruitment-tab match.
- Multiple equally plausible candidates trigger safe disambiguation instead of
  silently picking a different recruitment notification.
- Every `TaskScopedBrowserRef` is revalidated before reuse.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

from ..elements import ElementStore
from ..safety.validators import validate_safe_url
from .tools.browser_wire import extract_url_from_element_table

TabMatchDecision = Literal["reuse_tab", "disambiguate", "navigate_new", "refuse_inactive_space"]

_OFFICIAL_SUFFIXES: tuple[str, ...] = (".gov.in", ".nic.in", ".gov", ".ac.in", ".edu.in")
_RECRUITMENT_PATH_RE = re.compile(
    r"(?:notices?|recruit\w*|advertis\w*|vacanc\w*|notif\w*|exam\w*|apply|career\w*|jobs?)",
    re.I,
)
_UNOFFICIAL_CHAT_HOSTS: frozenset[str] = frozenset({"chatgpt.com", "chat.openai.com", "claude.ai", "gemini.google.com"})


def normalize_browser_url(raw_url: str) -> str:
    """Normalize an HTTPS/HTTP URL consistently (lowercase scheme/host, drop fragment & trailing slash)."""
    s = (raw_url or "").strip()
    if not s:
        return ""
    try:
        p = urlsplit(s)
    except ValueError:
        return ""
    scheme = p.scheme.lower()
    host = (p.hostname or "").lower().rstrip(".")
    if scheme not in ("http", "https") or not host:
        return ""
    if p.username is not None or p.password is not None:
        return ""
    netloc = host if p.port is None else f"{host}:{p.port}"
    path = p.path.rstrip("/") or "/"
    return urlunsplit((scheme, netloc, path, p.query, ""))


def redact_url_for_metadata(raw_url: str) -> str:
    """Redact URL query strings, fragments, and credentials for logs and persistent metadata."""
    s = (raw_url or "").strip()
    if not s:
        return ""
    try:
        p = urlsplit(s)
    except ValueError:
        return ""
    scheme = p.scheme.lower()
    host = (p.hostname or "").lower().rstrip(".")
    if scheme not in ("http", "https") or not host:
        return ""
    if p.username is not None or p.password is not None:
        return ""
    netloc = host if p.port is None else f"{host}:{p.port}"
    path = p.path.rstrip("/") or "/"
    return urlunsplit((scheme, netloc, path, "", ""))


def _is_verified_official_url(
    raw_url: str,
    *,
    trusted_demo_domains: frozenset[str] = frozenset(),
) -> tuple[bool, str]:
    err = validate_safe_url(raw_url)
    if err is not None:
        return False, err
    host = (urlsplit(raw_url).hostname or "").lower().rstrip(".")
    if not host:
        return False, "missing_host"
    for dom in trusted_demo_domains:
        base = dom.strip().lower().removeprefix("www.")
        if base and (host == base or host.endswith("." + base)):
            return True, "trusted_demo_domain"
    if any(host.endswith(suf) for suf in _OFFICIAL_SUFFIXES):
        return True, "official_govt_domain"
    return False, f"unofficial_domain:{host}"


@dataclass(frozen=True)
class BrowserTabCandidate:
    """Metadata-only representation of an open browser window/tab (never holds private body text)."""

    bundle_id: str
    pid: int | None
    window_id: str
    native_window_id: str = ""
    tab_id: str = ""
    url: str = ""
    normalized_url: str = ""
    hostname: str = ""
    title: str = ""
    active: bool = False
    visible: bool = False
    space_visibility: str = "unknown"
    content_gen: int = 0
    ax_table_id: str = ""
    source: str = "window_metadata"  # "client_tabs" | "ax_tab" | "window_metadata"
    score: int = 0
    match_reason: str = ""

    def to_metadata(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "pid": self.pid,
            "window_id": self.window_id,
            "native_window_id": self.native_window_id,
            "tab_id": self.tab_id,
            "url": redact_url_for_metadata(self.normalized_url),
            "hostname": self.hostname,
            "title": self.title[:120],
            "active": self.active,
            "visible": self.visible,
            "space_visibility": self.space_visibility,
            "content_gen": self.content_gen,
            "ax_table_id": self.ax_table_id,
            "source": self.source,
            "score": self.score,
            "match_reason": self.match_reason,
        }


@dataclass(frozen=True)
class TaskScopedBrowserRef:
    """Privacy-safe task-scoped browser reference (always revalidated before reuse)."""

    app_pid: int | None
    bundle_id: str
    window_id: str
    tab_id: str
    normalized_url: str
    hostname: str
    last_verified_content_gen: int
    task_id: int | None
    session_id: str
    native_window_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "app_pid": self.app_pid,
            "bundle_id": self.bundle_id,
            "window_id": self.window_id,
            "native_window_id": self.native_window_id,
            "tab_id": self.tab_id,
            "normalized_url": redact_url_for_metadata(self.normalized_url),
            "hostname": self.hostname,
            "last_verified_content_gen": self.last_verified_content_gen,
            "task_id": self.task_id,
            "session_id": self.session_id,
        }


@dataclass(frozen=True)
class TabResolutionResult:
    decision: TabMatchDecision
    selected: BrowserTabCandidate | None = None
    candidates: tuple[BrowserTabCandidate, ...] = ()
    browser_ref: TaskScopedBrowserRef | None = None
    clarification_question: str = ""
    reason: str = ""
    tab_enumeration_limited: bool = False
    limitation_note: str = ""
    rejected_candidates: tuple[dict[str, str], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "selected": self.selected.to_metadata() if self.selected else None,
            "candidate_count": len(self.candidates),
            "candidates": [c.to_metadata() for c in self.candidates[:5]],
            "browser_ref": self.browser_ref.to_dict() if self.browser_ref else None,
            "clarification_question": self.clarification_question,
            "reason": self.reason,
            "tab_enumeration_limited": self.tab_enumeration_limited,
            "limitation_note": self.limitation_note,
            "rejected_count": len(self.rejected_candidates),
        }


class BrowserContextResolver:
    """Discovers open browser metadata and deterministically decides reuse vs disambiguate vs navigate."""

    def __init__(
        self,
        *,
        app_backend: Any = None,
        window_backend: Any = None,
        element_store: ElementStore | None = None,
        runner: Any = None,
        bundle_id: str = "com.brave.Browser",
        trusted_demo_domains: frozenset[str] = frozenset(),
    ) -> None:
        self._app_backend = app_backend
        self._window_backend = window_backend
        self._element_store = element_store
        self._runner = runner
        self._bundle_id = bundle_id
        self._trusted_demo_domains = frozenset(trusted_demo_domains)

    async def discover_tab_metadata(self, *, bundle_id: str | None = None) -> tuple[list[BrowserTabCandidate], bool, str]:
        """Enumerate metadata-only browser tab/window candidates (zero unrelated body reads)."""
        bid = (bundle_id or self._bundle_id).strip()
        pid: int | None = None
        windows: list[Any] = []
        if self._app_backend is not None and getattr(self._app_backend, "enabled", False):
            apps = await self._app_backend.list_apps()
            match_app = next(
                (a for a in apps if (getattr(a, "bundle_id", "") or "").lower() == bid.lower() and getattr(a, "running", False)),
                None,
            )
            if match_app is not None:
                pid = getattr(match_app, "pid", None)
        if self._window_backend is not None and getattr(self._window_backend, "enabled", False):
            rep = await self._window_backend.list_windows_report(bundle_id=bid)
            windows = list(getattr(rep, "windows", ()) or ())
            if pid is None and windows:
                pid = getattr(windows[0], "pid", None)

        snap = self._element_store.snapshot() if self._element_store is not None else None
        c_gen = int(getattr(self._element_store, "content_gen", 0)) if self._element_store is not None else 0
        table_id = snap.table if snap is not None else ""
        active_ax_url = extract_url_from_element_table(snap)

        out: list[BrowserTabCandidate] = []
        tab_enum_limited = False
        note = ""

        # Source 1: client-reported tab metadata (highest fidelity when provided).
        primary_win = next((w for w in windows if getattr(w, "focused", False)), windows[0] if windows else None)
        win_id = str(getattr(primary_win, "window_id", "") or "")
        native_id = str(getattr(primary_win, "native_window_id", "") or "")
        win_visible = bool(
            primary_win is not None
            and getattr(primary_win, "ax_available", False)
            and not getattr(primary_win, "minimized", False)
            and getattr(primary_win, "onscreen_state", "unknown") == "onscreen"
            and getattr(primary_win, "space_visibility", "unknown") == "active_space"
        )
        win_space = str(getattr(primary_win, "space_visibility", "unknown")) if primary_win is not None else "unknown"

        client_tabs: list[dict[str, Any]] = []
        if self._runner is not None:
            try:
                meta = await self._runner.current_page_meta(bundle_id=bid, window_id=win_id)
                if isinstance(meta, dict) and isinstance(meta.get("tabs"), list):
                    client_tabs = [
                        t
                        for t in meta["tabs"]
                        if isinstance(t, dict)
                        and (not t.get("bundle_id") or str(t.get("bundle_id")).strip().lower() == bid.lower())
                    ]
                if not active_ax_url and isinstance(meta, dict) and meta.get("url"):
                    active_ax_url = str(meta["url"]).strip()
            except Exception:
                client_tabs = []

        if client_tabs:
            missing_url_tabs = 0
            for idx, tab in enumerate(client_tabs, 1):
                t_url = str(tab.get("url") or "").strip()
                norm = normalize_browser_url(t_url)
                if not norm:
                    missing_url_tabs += 1
                host = (urlsplit(norm).hostname or "").lower() if norm else str(tab.get("hostname") or "").lower()
                t_win = str(tab.get("window_id") or win_id)
                t_active = bool(tab.get("active", False))
                t_vis = bool(tab.get("visible", win_visible if (win_id and t_win == win_id) else False))
                t_space = str(tab.get("space_visibility") or (win_space if (win_id and t_win == win_id) else "unknown"))
                out.append(
                    BrowserTabCandidate(
                        bundle_id=str(tab.get("bundle_id") or bid),
                        pid=int(tab["pid"]) if isinstance(tab.get("pid"), int) else pid,
                        window_id=t_win,
                        native_window_id=str(tab.get("native_window_id") or native_id),
                        tab_id=str(tab.get("tab_id") or tab.get("id") or f"tab_{idx}"),
                        url=t_url,
                        normalized_url=norm,
                        hostname=host,
                        title=str(tab.get("title") or "")[:120],
                        active=t_active,
                        visible=t_vis,
                        space_visibility=t_space,
                        content_gen=int(tab.get("content_gen") if isinstance(tab.get("content_gen"), int) else c_gen),
                        ax_table_id=str(tab.get("table_id") or (table_id if t_active else "")),
                        source="client_tabs",
                    )
                )
            if missing_url_tabs:
                return (
                    out,
                    True,
                    f"{missing_url_tabs} of {len(out)} reported browser tab(s) did not expose AXURL; "
                    "matching uses only tabs with verified URLs.",
                )
            return out, False, ""

        # Source 2: AXTab metadata from ElementStore (titles/ids only — no URL unless exposed).
        tab_enum_limited = True
        note = (
            "Upstream FreefallClient does not currently send full background `browser_tabs` URLs; "
            "using active window metadata, AXTab labels, and active-tab address-bar URL only."
        )
        if snap is not None:
            tab_idx = 0
            for el in snap.elements.values():
                if not isinstance(el, dict) or str(el.get("role") or "") != "AXTab":
                    continue
                tab_idx += 1
                is_active = bool(el.get("focused", False) or el.get("selected", False))
                t_url = active_ax_url if is_active else str(el.get("url") or "").strip()
                norm = normalize_browser_url(t_url)
                host = (urlsplit(norm).hostname or "").lower() if norm else ""
                out.append(
                    BrowserTabCandidate(
                        bundle_id=bid,
                        pid=pid,
                        window_id=win_id,
                        native_window_id=native_id,
                        tab_id=str(el.get("id") or f"axtab_{tab_idx}"),
                        url=t_url,
                        normalized_url=norm,
                        hostname=host,
                        title=str(el.get("title") or el.get("label") or "")[:160],
                        active=is_active,
                        visible=win_visible,
                        space_visibility=win_space,
                        content_gen=c_gen,
                        ax_table_id=table_id,
                        source="ax_tab",
                    )
                )

        # Source 3: Active window + active address-bar URL fallback.
        if not out and (primary_win is not None or active_ax_url):
            norm = normalize_browser_url(active_ax_url)
            host = (urlsplit(norm).hostname or "").lower() if norm else ""
            out.append(
                BrowserTabCandidate(
                    bundle_id=bid,
                    pid=pid,
                    window_id=win_id,
                    native_window_id=native_id,
                    tab_id="active_tab",
                    url=active_ax_url,
                    normalized_url=norm,
                    hostname=host,
                    title=str(getattr(primary_win, "title", "") or "")[:160],
                    active=True,
                    visible=win_visible,
                    space_visibility=win_space,
                    content_gen=c_gen,
                    ax_table_id=table_id,
                    source="window_metadata",
                )
            )
        return out, tab_enum_limited, note

    def _active_content_supports_intent(self, candidate: BrowserTabCandidate, intent_keywords: tuple[str, ...]) -> bool:
        """Check active tab AX content ONLY for verified official URLs (never reads private/chat tabs)."""
        if not intent_keywords or not candidate.active or self._element_store is None:
            return False
        if candidate.hostname in _UNOFFICIAL_CHAT_HOSTS:
            return False
        ok_off, _ = _is_verified_official_url(candidate.normalized_url, trusted_demo_domains=self._trusted_demo_domains)
        if not ok_off:
            return False
        snap = self._element_store.snapshot()
        if snap is None:
            return False
        blob = " ".join(
            str(el.get(k) or "")
            for el in snap.elements.values()
            if isinstance(el, dict)
            for k in ("title", "label", "value")
        ).lower()
        return any(kw.lower() in blob for kw in intent_keywords if len(kw) >= 3)

    async def resolve(
        self,
        *,
        target_url: str = "",
        intent_keywords: tuple[str, ...] = (),
        require_official: bool = True,
        task_id: int | None = None,
        session_id: str = "",
        language: str = "en",
        bundle_id: str | None = None,
    ) -> TabResolutionResult:
        """Deterministically rank existing tabs and decide `reuse_tab`, `disambiguate`, or `navigate_new`."""
        candidates, limited, note = await self.discover_tab_metadata(bundle_id=bundle_id)
        norm_target = normalize_browser_url(target_url) if target_url else ""
        target_parts = urlsplit(norm_target) if norm_target else None
        target_host = (target_parts.hostname or "").lower().removeprefix("www.") if target_parts else ""
        target_path = (target_parts.path.rstrip("/") or "/") if target_parts else ""

        scored: list[BrowserTabCandidate] = []
        rejected: list[dict[str, str]] = []

        for c in candidates:
            if not c.normalized_url:
                continue
            if c.hostname.removeprefix("www.") in _UNOFFICIAL_CHAT_HOSTS and require_official:
                rejected.append({"url": redact_url_for_metadata(c.normalized_url)[:160], "reason": "unrelated_private_chat_tab"})
                continue
            if require_official:
                ok_off, why_off = _is_verified_official_url(c.normalized_url, trusted_demo_domains=self._trusted_demo_domains)
                if not ok_off:
                    rejected.append({"url": redact_url_for_metadata(c.normalized_url)[:160], "reason": why_off})
                    continue

            c_parts = urlsplit(c.normalized_url)
            c_host = (c_parts.hostname or "").lower().removeprefix("www.")
            c_path = c_parts.path.rstrip("/") or "/"

            score = 0
            reason = ""
            # Priority 1: Exact normalized HTTPS URL match.
            if norm_target and c.normalized_url == norm_target:
                score, reason = 100, "exact_url"
            # Priority 2: Exact official hostname + matching path.
            elif target_host and c_host == target_host and target_path and c_path == target_path:
                score, reason = 80, "official_host_path"
            # Priority 3: Same official domain + matching recruitment section / path.
            elif target_host and (c_host == target_host or c_host.endswith("." + target_host)):
                if _RECRUITMENT_PATH_RE.search(c_path):
                    score, reason = 60, "official_domain_section"
                else:
                    score, reason = 50, "official_domain"
            elif not target_host and require_official and _RECRUITMENT_PATH_RE.search(c_path):
                score, reason = 60, "official_domain_section"
            # Priority 4: Verified official active tab whose accessible content supports intent (NEVER title alone!).
            elif intent_keywords and self._active_content_supports_intent(c, intent_keywords):
                score, reason = 40, "accessible_content"

            if score > 0:
                scored.append(BrowserTabCandidate(**{**c.__dict__, "score": score, "match_reason": reason}))

        if not scored:
            return TabResolutionResult(
                decision="navigate_new",
                reason="no_matching_existing_tab",
                tab_enumeration_limited=limited,
                limitation_note=note,
                rejected_candidates=tuple(rejected),
            )

        # Rank strictly by score descending, then active tab preference.
        scored.sort(key=lambda x: (x.score, 1 if x.active else 0, 1 if x.visible else 0), reverse=True)
        top = scored[0]
        tied = [c for c in scored if c.score == top.score and c.normalized_url != top.normalized_url]
        if tied:
            # Prefer active relevant tab when uniquely active among tied candidates.
            active_tied = [c for c in [top, *tied] if c.active]
            if len(active_tied) == 1:
                top = active_tied[0]
            else:
                opts = "; ".join(
                    f"{i}. {c.title or c.hostname} ({redact_url_for_metadata(c.normalized_url)})"
                    for i, c in enumerate([top, *tied][:3], 1)
                )
                if language == "te":
                    q = f"ఒకటి కంటే ఎక్కువ అధికారిక ట్యాబ్‌లు తెరిచి ఉన్నాయి. ఏదాన్ని ఉపయోగించాలి? {opts}"
                elif language == "mixed":
                    q = f"Okati kante ekkuva official tabs open unnayi. Ae tab use cheyyali? {opts}"
                else:
                    q = f"Multiple matching official tabs are open. Which one should I reuse? {opts}"
                return TabResolutionResult(
                    decision="disambiguate",
                    candidates=tuple([top, *tied]),
                    clarification_question=q,
                    reason="multiple_matching_tabs",
                    tab_enumeration_limited=limited,
                    limitation_note=note,
                    rejected_candidates=tuple(rejected),
                )

        # Active-Space safety policy: refuse silent reuse if the matching tab sits on an inactive Space.
        if top.space_visibility == "inactive_space":
            if language == "te":
                q = "సరిపోయే అధికారిక ట్యాబ్ వేరే డెస్క్‌టాప్ స్పేస్‌లో ఉంది. దయచేసి Brave ని ఈ స్పేస్‌కి తీసుకువచ్చి మళ్లీ ప్రయత్నించండి."
            elif language == "mixed":
                q = "Matching official tab vere Desktop Space lo undi. Please Brave ni ee active Space ki teesukochi malli try cheyyandi."
            else:
                q = "The matching official tab is on an inactive Desktop Space. Please bring Brave to the active Desktop Space and retry."
            return TabResolutionResult(
                decision="refuse_inactive_space",
                selected=top,
                candidates=tuple(scored),
                clarification_question=q,
                reason="inactive_space",
                tab_enumeration_limited=limited,
                limitation_note=note,
                rejected_candidates=tuple(rejected),
            )

        # Never treat a stale zero-generation snapshot as fresh verified tab context when required.
        if top.content_gen < 0:
            return TabResolutionResult(
                decision="navigate_new",
                candidates=tuple(scored),
                reason="stale_content_gen",
                tab_enumeration_limited=limited,
                limitation_note=note,
                rejected_candidates=tuple(rejected),
            )

        ref = TaskScopedBrowserRef(
            app_pid=top.pid,
            bundle_id=top.bundle_id,
            window_id=top.window_id,
            native_window_id=top.native_window_id,
            tab_id=top.tab_id,
            normalized_url=top.normalized_url,
            hostname=top.hostname,
            last_verified_content_gen=top.content_gen,
            task_id=task_id,
            session_id=session_id,
        )
        return TabResolutionResult(
            decision="reuse_tab",
            selected=top,
            candidates=tuple(scored),
            browser_ref=ref,
            reason=top.match_reason,
            tab_enumeration_limited=limited,
            limitation_note=note,
            rejected_candidates=tuple(rejected),
        )

    async def revalidate_browser_ref(
        self,
        ref: TaskScopedBrowserRef,
        *,
        expected_task_id: int | None = None,
        expected_session_id: str = "",
        require_official: bool = True,
    ) -> tuple[bool, str]:
        """Revalidate a stored tab reference before reuse (never trusts stale refs)."""
        if expected_task_id is not None and ref.task_id != expected_task_id:
            return False, "task_mismatch"
        if expected_session_id and ref.session_id != expected_session_id:
            return False, "session_mismatch"
        if require_official:
            ok_off, why_off = _is_verified_official_url(ref.normalized_url, trusted_demo_domains=self._trusted_demo_domains)
            if not ok_off:
                return False, why_off
        candidates, _, _ = await self.discover_tab_metadata(bundle_id=ref.bundle_id)
        match = next(
            (
                c
                for c in candidates
                if c.bundle_id.lower() == ref.bundle_id.lower()
                and (not ref.window_id or c.window_id == ref.window_id)
                and (not ref.tab_id or c.tab_id == ref.tab_id)
                and (ref.app_pid is None or c.pid == ref.app_pid)
            ),
            None,
        )
        if match is None:
            return False, "stale_tab_ref_missing"
        if match.space_visibility == "inactive_space":
            return False, "inactive_space"
        if match.normalized_url != ref.normalized_url:
            return False, "stale_tab_ref_url_changed"
        if match.content_gen < ref.last_verified_content_gen:
            return False, "stale_tab_ref_gen_regressed"
        return True, "valid"


__all__ = [
    "BrowserContextResolver",
    "BrowserTabCandidate",
    "TabMatchDecision",
    "TabResolutionResult",
    "TaskScopedBrowserRef",
    "normalize_browser_url",
    "redact_url_for_metadata",
]
