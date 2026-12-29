"""Safe browser automation adapter reusing upstream Freefall primitives (M3).

Reuses directly (zero duplicate engines):
- `freefall.open_links.link_error` (URL scheme / syntax checks)
- `freefall.safety.validators.validate_safe_url` (SSRF / private / IDN / cred checks)
- `freefall.commands.parse_line` / `quote` / `GUIDE_VERBS` / `MUTATING` (command grammar)
- `freefall.elements.ElementTable` / `ElementStore` / `SECURE_ROLES` (AX element tables)
- `freefall.decide.local.RISKY` (side-effect risk keyword floor)
- `freefall.automation.tools.window_classify.select_window` + M2.8.3 runtime identity
- Upstream `FreefallClient` (`ElementReader`, `AXSearch`, `Executor`, `CGEventPoster`,
  `ProcessIdentity`) sits behind the injectable `BrowserCommandRunner` protocol.

Default safety posture:
- `BrowserCommandRunner` live execution is DISABLED by default (`enabled=False`).
- Dry-run is non-mutating (`ToolRegistry` skips handlers on `dry-run`).
- Consequential side effects require `auth.approved_by_user=True`.
- Never silently retries a potentially consequential operation (`retryable=False`).
"""

from __future__ import annotations

import asyncio
import math
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, runtime_checkable
from urllib.parse import parse_qs, urlsplit

from ...commands import (
    GUIDE_VERBS,
    Command,
    Rejected,
    element_name,
    element_role,
    parse_line,
    quote,
)
from ...decide.local import RISKY as _UPSTREAM_RISKY_RE
from ...elements import SECURE_ROLES, ElementStore, ElementTable
from ...open_links import link_error
from ...safety.risk_policy import (
    YOUTUBE_SEARCH_ALLOWED_HOSTS,
    build_youtube_search_url,
    validate_youtube_search_url,
)
from ...safety.validators import validate_safe_url
from ..contracts import (
    ALL_MODES,
    ActionRequest,
    CancellationToken,
    ParamSpec,
    ToolSpec,
    VerificationResult,
)
from ..registry import ToolRegistry
from .apps import normalize_app_name
from .backends import AppBackend, AppIdentity, WindowAXBackend, WindowInfo
from .window_classify import select_window

SUPPORTED_BROWSERS: dict[str, str] = {
    "com.google.chrome": "Google Chrome",
    "com.brave.browser": "Brave Browser",
    "com.apple.safari": "Safari",
    "company.thebrowser.browser": "Arc",
    "org.mozilla.firefox": "Firefox",
    "com.microsoft.edgemac": "Microsoft Edge",
}

M3_BROWSER_TOOL_IDS: tuple[str, ...] = (
    "browser.command",
    "browser.discover",
    "browser.inspect_page",
    "browser.navigate",
)

_ALLOWED_BROWSER_VERBS: frozenset[str] = frozenset(
    {"inspect", "el_press", "el_type", "el_focus", "el_point", "point_at", "scroll"}
)
_EXTRA_SIDE_EFFECT_RE = re.compile(
    r"\b(download(?:s|ing)?|upload(?:s|ing)?|checkout|account|security|message(?:s|d)?|"
    r"subscrib(?:e|es|ing)|unsubscrib(?:e|es|ing)|settings?|profile|password|sign\s*out|log\s*out)\b",
    re.I,
)
_SEARCH_ROLES: frozenset[str] = frozenset({"AXSearchField", "AXTextField", "AXComboBox"})
_SEARCH_LABEL_RE = re.compile(r"\b(search|find|query|వెతుకు|శోధించు)\b", re.I)
_EXACT_SEARCH_BUTTON_WORDS: frozenset[str] = frozenset({"search", "find", "go", "submit", "వెతుకు", "శోధించు"})
_SEARCH_BUTTON_EXCLUDE_RE = re.compile(
    r"\b(voice|microphone|mic|dictat\w*|clear|reset|dismiss|erase|cancel|"
    r"tab\s+search|search\s+tabs?|filters?|filter\s+by|settings?|history|suggestions?|autocomplete)\b",
    re.I,
)
_ADDRESS_BAR_EXCLUDE_RE = re.compile(
    r"\b(address(?:\s+and\s+search)?\s*bar|smart\s+search\s+field|url|location|omnibox)\b",
    re.I,
)
_SEARCH_BUTTON_ROLES: frozenset[str] = frozenset({"AXButton", "AXLink"})
_ACTING_MODES = frozenset({"dry-run", "background", "drive"})
_MAX_INSPECT_ELEMENTS = 100
DEFAULT_SETTLE_TIMEOUT_S = 8.0
DEFAULT_QUIET_SETTLE_S = 0.45
_SETTLE_ABORT_SLICE_S = 0.15
DEFAULT_DISCOVER_RETRY_BUDGET_S = 0.6
DEFAULT_DISCOVER_RETRY_INTERVAL_S = 0.15
_TRANSIENT_DISCOVER_ERROR_CODES: frozenset[str] = frozenset(
    {"ax_cannot_complete", "ax_invalid_ui_element", "ax_failure", "ax_windows_unavailable"}
)


def _fill_discovery_diagnostics(
    out: dict[str, Any] | None,
    *,
    app: AppIdentity | None,
    win: WindowInfo | None,
    wins: list[WindowInfo],
    report: Any,
    ax_trusted: bool | None,
    error_category: str,
    attempts: int,
    started_at: float,
) -> None:
    if out is None:
        return
    cur_thread = threading.current_thread()
    err_codes: list[str] = []
    ax_err_codes: list[int] = []
    if report is not None:
        rep_err = str(getattr(report, "error_code", "") or "")
        if rep_err:
            err_codes.append(rep_err)
        for item in getattr(report, "app_errors", ()) or ():
            if isinstance(item, dict):
                ec = str(item.get("error_code") or "")
                if ec and ec not in err_codes:
                    err_codes.append(ec)
                ac = item.get("ax_error_code")
                if isinstance(ac, int) and not isinstance(ac, bool) and ac not in ax_err_codes:
                    ax_err_codes.append(ac)
        for item in getattr(report, "metadata_errors", ()) or ():
            if isinstance(item, dict):
                ec = str(item.get("error_code") or "")
                if ec and ec not in err_codes:
                    err_codes.append(ec)
    for w in wins:
        if w.error_code and w.error_code not in err_codes:
            err_codes.append(w.error_code)
        if (
            isinstance(w.ax_error_code, int)
            and not isinstance(w.ax_error_code, bool)
            and w.ax_error_code not in ax_err_codes
        ):
            ax_err_codes.append(w.ax_error_code)
    acc_count = sum(1 for w in wins if w.ax_available)
    corr_count = (
        int(getattr(report, "correlated_window_count", 0))
        if report is not None
        else sum(
            1
            for w in wins
            if w.ax_available and w.has_stable_runtime_id and w.identity_source == "cg_window_id_correlated"
        )
    )
    cg_count = int(getattr(report, "cg_window_count", 0)) if report is not None else 0
    ax_win_count = int(getattr(report, "ax_windows_count", len(wins))) if report is not None else len(wins)
    fb_used = bool(getattr(report, "ax_fallback_used", False)) if report is not None else False
    fb_cands = int(getattr(report, "ax_fallback_candidates", 0)) if report is not None else 0
    onscreen_count = (
        int(getattr(report, "onscreen_window_count", 0))
        if report is not None
        else sum(1 for w in wins if w.ax_available and getattr(w, "onscreen_state", "unknown") == "onscreen")
    )
    space_vis = (
        str(getattr(report, "space_visibility", "") or "")
        if report is not None
        else ("ax_exposed_empty" if not wins else "ax_exposed")
    )
    if report is not None and not wins and getattr(report, "apps_zero_windows", 0):
        space_vis = "ax_exposed_empty"
    if error_category == "window_on_inactive_space":
        space_vis = "inactive_space"
    elif error_category == "window_space_visibility_unknown":
        space_vis = "unknown"
    out.clear()
    out.update(
        {
            "process_pid": os.getpid(),
            "app_found": app is not None,
            "pid_match": app is not None and error_category != "stale_process_id",
            "target_bundle_id": app.bundle_id if app is not None else "",
            "target_pid": app.pid if app is not None else None,
            "ax_trusted": ax_trusted,
            "ax_window_count": len(wins),
            "ax_windows_count": ax_win_count,
            "ax_fallback_used": fb_used,
            "ax_fallback_candidates": fb_cands,
            "accessible_window_count": acc_count,
            "cg_window_count": cg_count,
            "correlated_window_count": corr_count,
            "onscreen_window_count": onscreen_count,
            "selected_window_id": win.window_id if win is not None else "",
            "selected_native_window_id": win.native_window_id if win is not None else "",
            "selected_identity_source": win.identity_source if win is not None else "",
            "selected_identity_confidence": win.identity_confidence if win is not None else "",
            "discovery_error": error_category,
            "error_category": error_category,
            "error_codes": err_codes,
            "ax_error_codes": ax_err_codes,
            "attempts": attempts,
            "elapsed_ms": max(0, int(round((time.monotonic() - started_at) * 1000))),
            "thread_name": str(getattr(report, "thread_name", "") or cur_thread.name),
            "is_main_thread": (
                bool(report.is_main_thread)
                if report is not None and getattr(report, "is_main_thread", None) is not None
                else (cur_thread is threading.main_thread())
            ),
            "space_visibility": space_vis,
        }
    )


def _is_transient_empty_discovery(report: Any, wins: list[WindowInfo]) -> bool:
    """Return True only when an empty AX result may clear transiently (never on permission/ambiguity errors)."""
    if report is not None:
        if getattr(report, "permission_blocked", False):
            return False
        rep_code = str(getattr(report, "error_code", "") or "")
        if rep_code == "ax_api_disabled":
            return False
        if getattr(report, "apps_zero_windows", 0) > 0 and not wins:
            return True
        if rep_code in _TRANSIENT_DISCOVER_ERROR_CODES:
            return True
        app_errs = getattr(report, "app_errors", ()) or ()
        if app_errs and all(
            isinstance(e, dict) and str(e.get("error_code") or "") in _TRANSIENT_DISCOVER_ERROR_CODES for e in app_errs
        ):
            return True
        return False
    if not wins:
        return True
    return all((not w.ax_available) and w.error_code in _TRANSIENT_DISCOVER_ERROR_CODES for w in wins)


@dataclass(frozen=True)
class BrowserPageSnapshot:
    """Privacy-safe snapshot projected from Freefall's `ElementTable` (no page body dump)."""

    bundle_id: str
    window_id: str
    url: str
    title: str
    table_id: str
    frame_seq: int
    width: int
    height: int
    elements: tuple[dict[str, Any], ...] = ()
    truncated: bool = False
    tabs: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "window_id": self.window_id,
            "url": self.url,
            "title": self.title,
            "table_id": self.table_id,
            "frame_seq": self.frame_seq,
            "width": self.width,
            "height": self.height,
            "element_count": len(self.elements),
            "elements": list(self.elements),
            "truncated": self.truncated,
            "tab_count": len(self.tabs),
            "tabs": list(self.tabs),
        }


@dataclass(frozen=True)
class BrowserCommandOutcome:
    """Result from executing one validated Freefall command line via a client runner."""

    ok: bool
    error: str = ""
    observed: dict[str, Any] = field(default_factory=dict)
    current_url: str = ""
    page_title: str = ""


@runtime_checkable
class BrowserCommandRunner(Protocol):
    """Thin seam over Freefall's `WireSink`/`SafetyGate` + Swift `FreefallClient`."""

    enabled: bool

    async def execute_command(
        self,
        *,
        command: Command,
        bundle_id: str,
        window_id: str,
        pid: int | None,
        mode: str,
        confirmed: bool,
        cancel: CancellationToken,
    ) -> BrowserCommandOutcome: ...

    async def current_page_meta(self, *, bundle_id: str, window_id: str) -> dict[str, Any]: ...


class DisabledBrowserCommandRunner:
    """Safe default runner: never executes OS or browser actions until wired and enabled."""

    def __init__(self) -> None:
        self.enabled = False

    async def execute_command(
        self,
        *,
        command: Command,
        bundle_id: str,
        window_id: str,
        pid: int | None,
        mode: str,
        confirmed: bool,
        cancel: CancellationToken,
    ) -> BrowserCommandOutcome:
        return BrowserCommandOutcome(ok=False, error="browser_runner_disabled")

    async def current_page_meta(self, *, bundle_id: str, window_id: str) -> dict[str, Any]:
        return {}


class MockBrowserCommandRunner:
    """Offline deterministic runner simulating FreefallClient acks, stale checks, and page state."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        element_store: ElementStore | None = None,
        url: str = "about:blank",
        title: str = "",
        tabs: list[dict[str, Any]] | None = None,
        on_command: Callable[[Command, str, str], BrowserCommandOutcome | None] | None = None,
        fail_error: str = "",
    ) -> None:
        self.enabled = bool(enabled)
        self.element_store = element_store
        self.url = url
        self.title = title
        self.tabs = list(tabs or [])
        self._on_command = on_command
        self._fail_error = fail_error
        self.commands: list[tuple[str, str, str, bool]] = []

    async def execute_command(
        self,
        *,
        command: Command,
        bundle_id: str,
        window_id: str,
        pid: int | None,
        mode: str,
        confirmed: bool,
        cancel: CancellationToken,
    ) -> BrowserCommandOutcome:
        cancel.check()
        if not self.enabled:
            return BrowserCommandOutcome(ok=False, error="browser_runner_disabled")
        self.commands.append((command.raw, bundle_id, window_id, confirmed))
        if self._fail_error:
            return BrowserCommandOutcome(ok=False, error=self._fail_error)
        if self._on_command is not None:
            custom = self._on_command(command, bundle_id, window_id)
            if custom is not None:
                if custom.current_url:
                    self.url = custom.current_url
                if custom.page_title:
                    self.title = custom.page_title
                return custom
        if command.verb == "open":
            self.url = str(command.args.get("text") or self.url)
            host = urlsplit(self.url).hostname or self.url
            self.title = self.title or host
            return BrowserCommandOutcome(
                ok=True,
                observed={"open": "url", "url": self.url},
                current_url=self.url,
                page_title=self.title,
            )
        return BrowserCommandOutcome(
            ok=True,
            observed={"via": "mock-freefall-client", "verb": command.verb},
            current_url=self.url,
            page_title=self.title,
        )

    async def current_page_meta(self, *, bundle_id: str, window_id: str) -> dict[str, Any]:
        return {"url": self.url, "title": self.title, "tabs": list(self.tabs)}


def validate_browser_url(raw_url: str) -> tuple[str | None, str, str]:
    """Validate browser navigation URL using BOTH `open_links.link_error` and `validate_safe_url`.

    Returns `(normalized_url_or_None, error_code, message)`.
    """
    url = (raw_url or "").strip()
    if not url:
        return None, "unsafe_url", "URL must not be empty."
    if "://" not in url and not url.lower().startswith(("mailto:", "javascript:", "data:", "file:", "chrome:")):
        return None, "unsafe_url", "Browser navigation requires an explicit http:// or https:// URL."
    link_err = link_error(url)
    if link_err is not None:
        code = "open_scheme_refused" if link_err.startswith("open_scheme_refused") else "unsafe_url"
        return None, code, link_err
    scheme = urlsplit(url).scheme.lower()
    if scheme not in ("http", "https"):
        return None, "open_scheme_refused", f"Disallowed browser URL scheme '{scheme}'; only http/https allowed."
    val_err = validate_safe_url(url, allow_http=True)
    if val_err is not None:
        return None, "unsafe_url", val_err
    return url, "", ""


def project_element_table(
    table: ElementTable,
    *,
    limit: int = _MAX_INSPECT_ELEMENTS,
) -> tuple[tuple[dict[str, Any], ...], bool]:
    """Convert Freefall's `ElementTable` into privacy-safe browser element rows.

    Preserves `SECURE_ROLES` masking: password fields expose role and bounds only.
    """
    out: list[dict[str, Any]] = []
    items = list(table.elements.items())
    for n, el in items[: max(1, limit)]:
        raw_role = str(el.get("role") or "")
        if raw_role in SECURE_ROLES:
            out.append(
                {
                    "n": n,
                    "role": raw_role,
                    "secure": True,
                    "enabled": el.get("enabled") is not False,
                    "x": el["x"],
                    "y": el["y"],
                    "w": el["w"],
                    "h": el["h"],
                }
            )
            continue
        row: dict[str, Any] = {
            "n": n,
            "role": raw_role,
            "role_label": element_role(el),
            "name": element_name(el),
            "enabled": el.get("enabled") is not False,
            "x": el["x"],
            "y": el["y"],
            "w": el["w"],
            "h": el["h"],
        }
        if el.get("layer"):
            row["layer"] = el["layer"]
        out.append(row)
    return tuple(out), bool(table.truncated or len(items) > max(1, limit))


def _search_candidates_detail(table: ElementTable) -> tuple[list[int], list[int], list[int]]:
    """Return `(enabled_inputs, disabled_inputs, search_buttons)`, excluding browser address bars."""
    enabled_search_fields: list[int] = []
    enabled_labeled_inputs: list[int] = []
    disabled_search_fields: list[int] = []
    disabled_labeled_inputs: list[int] = []
    buttons: list[int] = []
    for n, el in table.elements.items():
        raw_role = str(el.get("role") or "")
        if raw_role in SECURE_ROLES:
            continue
        label = " ".join(str(el.get(k) or "") for k in ("title", "label", "placeholder", "id", "help"))
        if _ADDRESS_BAR_EXCLUDE_RE.search(label):
            continue
        disabled = el.get("enabled") is False
        if raw_role == "AXSearchField":
            (disabled_search_fields if disabled else enabled_search_fields).append(n)
        elif raw_role in _SEARCH_ROLES and _SEARCH_LABEL_RE.search(label):
            (disabled_labeled_inputs if disabled else enabled_labeled_inputs).append(n)
        elif not disabled and raw_role in _SEARCH_BUTTON_ROLES and _SEARCH_LABEL_RE.search(label):
            buttons.append(n)
    # Prefer native AXSearchField over generic AXTextField/AXComboBox when present.
    enabled_inputs = enabled_search_fields if enabled_search_fields else enabled_labeled_inputs
    disabled_inputs = disabled_search_fields if disabled_search_fields else disabled_labeled_inputs
    return enabled_inputs, disabled_inputs, buttons


def find_search_elements(table: ElementTable) -> tuple[list[int], list[int]]:
    """Locate unambiguous page search input(s) and button(s), excluding browser address bars."""
    inputs, _disabled, buttons = _search_candidates_detail(table)
    return inputs, buttons


def _norm_label(value: Any) -> str:
    return " ".join(str(value or "").split()).strip().lower()


def _valid_box(el: dict[str, Any] | None) -> tuple[int, int, int, int] | None:
    if not isinstance(el, dict):
        return None
    vals = [el.get(k) for k in ("x", "y", "w", "h")]
    if not all(type(v) is int for v in vals):
        return None
    x, y, w, h = vals
    if w <= 0 or h <= 0:
        return None
    return x, y, w, h


def _disambiguate_search_buttons_by_geometry(
    table: ElementTable,
    candidates: list[int],
    input_el: dict[str, Any] | None,
) -> list[int]:
    """Narrow multiple candidates strictly by same-row, non-overlapping right proximity; else fail closed."""
    if len(candidates) <= 1:
        return candidates
    inp_box = _valid_box(input_el)
    if inp_box is None:
        return candidates
    ix, iy, iw, ih = inp_box
    inp_right = ix + iw
    inp_cy = iy + ih / 2.0
    max_gap = max(ih * 4, iw * 0.5)
    row_right: list[tuple[int, float, int]] = []
    for n in candidates:
        box = _valid_box(table.elements.get(n))
        if box is None:
            # Never drop an unmeasured competing button and pick another by accident.
            return candidates
        bx, by, _bw, bh = box
        gap = bx - inp_right
        vert_overlap = min(iy + ih, by + bh) - max(iy, by)
        dy = abs((by + bh / 2.0) - inp_cy)
        row_tol = max(ih, bh) * 0.6
        if gap >= 0 and gap <= max_gap and vert_overlap > 0 and dy <= row_tol:
            row_right.append((gap, dy, n))
    if len(row_right) == 1:
        return [row_right[0][2]]
    if len(row_right) > 1:
        row_right.sort(key=lambda item: (item[0], item[1]))
        first_gap, _first_dy, first_id = row_right[0]
        second_gap = row_right[1][0]
        if first_gap <= ih * 1.5 and (second_gap - first_gap) >= max(1.0, float(ih)):
            return [first_id]
    return candidates


def _safe_post_type_search_buttons(
    table: ElementTable,
    *,
    query: str,
    input_el: dict[str, Any] | None = None,
) -> list[int]:
    """Return conservative search-submit button candidate(s), preferring exact labels and row proximity."""
    norm_q = _norm_label(query)
    exact_ax_buttons: list[int] = []
    exact_ax_links: list[int] = []
    sub_ax_buttons: list[int] = []
    for n, el in table.elements.items():
        raw_role = str(el.get("role") or "")
        if raw_role not in _SEARCH_BUTTON_ROLES or raw_role in SECURE_ROLES:
            continue
        if el.get("enabled") is False:
            continue
        if el.get("layer") in ("menu", "popover"):
            continue
        combined = " ".join(str(el.get(k) or "") for k in ("title", "label", "placeholder", "id", "help"))
        if _ADDRESS_BAR_EXCLUDE_RE.search(combined) or _SEARCH_BUTTON_EXCLUDE_RE.search(combined):
            continue
        title_norm = _norm_label(el.get("title"))
        label_norm = _norm_label(el.get("label"))
        value_norm = _norm_label(el.get("value"))
        is_exact = title_norm in _EXACT_SEARCH_BUTTON_WORDS or label_norm in _EXACT_SEARCH_BUTTON_WORDS
        if not is_exact and len(norm_q) >= 3 and any(norm_q in s for s in (title_norm, label_norm, value_norm)):
            continue
        if is_exact:
            if raw_role == "AXButton":
                exact_ax_buttons.append(n)
            else:
                exact_ax_links.append(n)
        elif raw_role == "AXButton" and _SEARCH_LABEL_RE.search(combined):
            sub_ax_buttons.append(n)
    if exact_ax_buttons:
        chosen = exact_ax_buttons
    elif exact_ax_links:
        chosen = exact_ax_links
    else:
        chosen = sub_ax_buttons
    return _disambiguate_search_buttons_by_geometry(table, chosen, input_el)


def _requires_side_effect_approval(cmd: Command) -> tuple[bool, str]:
    """Fail-closed approval guard reusing `freefall.decide.local.RISKY` + secure-field checks."""
    if cmd.verb == "el_type":
        el = cmd.args.get("element") or {}
        if str(el.get("role") or "") in SECURE_ROLES:
            return True, "secure_field_approval_required"
        text = str(cmd.args.get("text") or "")
        if "\n" in text or "\r" in text:
            return True, "approval_required"
        # Typing into a non-search field whose own name indicates a sensitive target requires approval.
        el_text = " ".join(str(el.get(k) or "") for k in ("title", "label", "placeholder", "id", "help", "dialog"))
        if _UPSTREAM_RISKY_RE.search(el_text):
            return True, "approval_required"
        return False, ""
    if cmd.verb in ("el_press", "el_focus"):
        el = cmd.args.get("element") or {}
        el_text = " ".join(str(el.get(k) or "") for k in ("title", "label", "placeholder", "id", "help", "dialog"))
        if _UPSTREAM_RISKY_RE.search(el_text) or _EXTRA_SIDE_EFFECT_RE.search(el_text):
            return True, "approval_required"
    return False, ""


async def _resolve_browser(
    app_backend: AppBackend,
    window_backend: WindowAXBackend,
    *,
    bundle_id: str = "",
    browser_name: str = "",
    window_id: str = "",
    expected_pid: int | None = None,
    expected_native_id: str = "",
    diagnostics_out: dict[str, Any] | None = None,
    cancel: CancellationToken | None = None,
    runner: BrowserCommandRunner | None = None,
    retry_budget_s: float = 0.0,
    retry_interval_s: float = DEFAULT_DISCOVER_RETRY_INTERVAL_S,
    require_stable_identity: bool = False,
) -> tuple[AppIdentity | None, WindowInfo | None, list[AppIdentity], list[WindowInfo], str, str]:
    t0 = time.monotonic()
    eff_budget = max(0.0, float(retry_budget_s)) if math.isfinite(retry_budget_s) else 0.0
    eff_interval = (
        max(0.01, float(retry_interval_s)) if math.isfinite(retry_interval_s) else DEFAULT_DISCOVER_RETRY_INTERVAL_S
    )
    deadline = t0 + eff_budget
    if cancel is not None:
        cancel.check()
    if runner is not None and getattr(runner, "invalidated", False):
        _fill_discovery_diagnostics(
            diagnostics_out,
            app=None,
            win=None,
            wins=[],
            report=None,
            ax_trusted=None,
            error_category="runner_invalidated",
            attempts=0,
            started_at=t0,
        )
        return None, None, [], [], "runner_invalidated", "browser runner was invalidated"
    if runner is not None and hasattr(runner, "is_connected") and not runner.is_connected:
        _fill_discovery_diagnostics(
            diagnostics_out,
            app=None,
            win=None,
            wins=[],
            report=None,
            ax_trusted=None,
            error_category="wire_disconnected",
            attempts=0,
            started_at=t0,
        )
        return None, None, [], [], "wire_disconnected", "session disconnected before discovery"

    apps = await app_backend.list_apps(running_only=True)
    browsers = [a for a in apps if a.bundle_id.strip().lower() in SUPPORTED_BROWSERS]
    if bundle_id:
        want = bundle_id.strip().lower()
        if want not in SUPPORTED_BROWSERS:
            _fill_discovery_diagnostics(
                diagnostics_out,
                app=None,
                win=None,
                wins=[],
                report=None,
                ax_trusted=None,
                error_category="browser_not_supported",
                attempts=0,
                started_at=t0,
            )
            return None, None, browsers, [], "browser_not_supported", f"unsupported browser bundle_id: {bundle_id}"
        matches = [a for a in browsers if a.bundle_id.strip().lower() == want]
    elif browser_name:
        want_name = normalize_app_name(browser_name)
        matches = [
            a
            for a in browsers
            if normalize_app_name(a.display_name) == want_name
            or normalize_app_name(SUPPORTED_BROWSERS[a.bundle_id.lower()]) == want_name
        ]
    else:
        matches = browsers

    if not matches:
        _fill_discovery_diagnostics(
            diagnostics_out,
            app=None,
            win=None,
            wins=[],
            report=None,
            ax_trusted=None,
            error_category="browser_not_found",
            attempts=0,
            started_at=t0,
        )
        return None, None, browsers, [], "browser_not_found", "no matching supported running browser found"
    if len(matches) > 1:
        _fill_discovery_diagnostics(
            diagnostics_out,
            app=None,
            win=None,
            wins=[],
            report=None,
            ax_trusted=None,
            error_category="ambiguous_browser",
            attempts=0,
            started_at=t0,
        )
        return None, None, matches, [], "ambiguous_browser_window", "multiple supported browsers are running"
    app = matches[0]
    if expected_pid is not None and app.pid != expected_pid:
        _fill_discovery_diagnostics(
            diagnostics_out,
            app=app,
            win=None,
            wins=[],
            report=None,
            ax_trusted=None,
            error_category="stale_process_id",
            attempts=0,
            started_at=t0,
        )
        return app, None, [app], [], "stale_process_id", "browser PID changed since discovery"

    ax_ok = await window_backend.is_ax_available()
    if not ax_ok:
        _fill_discovery_diagnostics(
            diagnostics_out,
            app=app,
            win=None,
            wins=[],
            report=None,
            ax_trusted=False,
            error_category="ax_unavailable",
            attempts=0,
            started_at=t0,
        )
        return app, None, [app], [], "ax_unavailable", "Accessibility permission unavailable"

    attempts = 0
    report: Any = None
    wins: list[WindowInfo] = []
    accessible: list[WindowInfo] = []
    has_report_api = callable(getattr(window_backend, "list_windows_report", None))
    while True:
        if cancel is not None:
            cancel.check()
        if runner is not None and getattr(runner, "invalidated", False):
            _fill_discovery_diagnostics(
                diagnostics_out,
                app=app,
                win=None,
                wins=wins,
                report=report,
                ax_trusted=True,
                error_category="runner_invalidated",
                attempts=attempts,
                started_at=t0,
            )
            return app, None, [app], wins, "runner_invalidated", "browser runner was invalidated"
        if runner is not None and hasattr(runner, "is_connected") and not runner.is_connected:
            _fill_discovery_diagnostics(
                diagnostics_out,
                app=app,
                win=None,
                wins=wins,
                report=report,
                ax_trusted=True,
                error_category="wire_disconnected",
                attempts=attempts,
                started_at=t0,
            )
            return app, None, [app], wins, "wire_disconnected", "session disconnected during discovery"
        attempts += 1
        if has_report_api:
            report = await window_backend.list_windows_report(bundle_id=app.bundle_id)
            wins = list(getattr(report, "windows", ()) or ())
        else:
            report = None
            wins = await window_backend.list_windows(bundle_id=app.bundle_id)
        accessible = [w for w in wins if w.ax_available]
        if accessible:
            break
        if report is not None and (
            getattr(report, "permission_blocked", False) or getattr(report, "error_code", "") == "ax_api_disabled"
        ):
            _fill_discovery_diagnostics(
                diagnostics_out,
                app=app,
                win=None,
                wins=wins,
                report=report,
                ax_trusted=False,
                error_category="ax_api_disabled",
                attempts=attempts,
                started_at=t0,
            )
            return app, None, [app], wins, "ax_unavailable", "Accessibility API reported kAXErrorAPIDisabled"
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not _is_transient_empty_discovery(report, wins):
            break
        await asyncio.sleep(min(eff_interval, remaining))

    if not accessible:
        if report is not None and getattr(report, "cg_window_count", 0) > 0 and not wins:
            err_cat = "cg_present_ax_empty"
            err_msg = "browser has CG window(s) but exposed zero Accessibility windows"
        elif wins and all(not w.ax_available for w in wins):
            err_cat = "ax_windows_unavailable"
            err_msg = "browser Accessibility window queries failed"
        else:
            err_cat = "ax_windows_empty"
            err_msg = "browser exposed no accessible windows"
        _fill_discovery_diagnostics(
            diagnostics_out,
            app=app,
            win=None,
            wins=wins,
            report=report,
            ax_trusted=True,
            error_category=err_cat,
            attempts=attempts,
            started_at=t0,
        )
        return app, None, [app], wins, "window_not_found", err_msg

    # M2.8.3: Honor stable native runtime ID when provided.
    if expected_native_id:
        native_hits = [w for w in accessible if not w.identity_ambiguous and w.native_window_id == expected_native_id]
        if len(native_hits) > 1:
            _fill_discovery_diagnostics(
                diagnostics_out,
                app=app,
                win=None,
                wins=accessible,
                report=report,
                ax_trusted=True,
                error_category="duplicate_native_window_id",
                attempts=attempts,
                started_at=t0,
            )
            return app, None, [app], accessible, "duplicate_native_window_id", "duplicate native browser window ID"
        if not native_hits:
            err_c = (
                "ambiguous_window_identity"
                if any(w.identity_ambiguous for w in accessible)
                else "native_window_id_mismatch"
            )
            err_m = (
                "ambiguous browser window identity"
                if err_c == "ambiguous_window_identity"
                else "browser window native ID changed"
            )
            _fill_discovery_diagnostics(
                diagnostics_out,
                app=app,
                win=None,
                wins=accessible,
                report=report,
                ax_trusted=True,
                error_category=err_c,
                attempts=attempts,
                started_at=t0,
            )
            return app, None, [app], accessible, err_c, err_m
        chosen = native_hits[0]
        if chosen.minimized:
            _fill_discovery_diagnostics(
                diagnostics_out,
                app=app,
                win=chosen,
                wins=accessible,
                report=report,
                ax_trusted=True,
                error_category="window_minimized",
                attempts=attempts,
                started_at=t0,
            )
            return app, None, [app], accessible, "window_minimized", "matched browser window is minimized"
        if (
            getattr(chosen, "onscreen_state", "unknown") == "offscreen"
            or getattr(chosen, "space_visibility", "unknown") == "inactive_space"
        ):
            _fill_discovery_diagnostics(
                diagnostics_out,
                app=app,
                win=None,
                wins=accessible,
                report=report,
                ax_trusted=True,
                error_category="window_on_inactive_space",
                attempts=attempts,
                started_at=t0,
            )
            return (
                app,
                None,
                [app],
                accessible,
                "window_on_inactive_space",
                "matched browser window is on an inactive Desktop Space",
            )
        if (
            getattr(chosen, "discovery_source", "ax_windows") != "ax_windows"
            and getattr(chosen, "onscreen_state", "unknown") != "onscreen"
        ):
            _fill_discovery_diagnostics(
                diagnostics_out,
                app=app,
                win=None,
                wins=accessible,
                report=report,
                ax_trusted=True,
                error_category="window_space_visibility_unknown",
                attempts=attempts,
                started_at=t0,
            )
            return (
                app,
                None,
                [app],
                accessible,
                "window_space_visibility_unknown",
                "browser window active-Space visibility could not be confirmed",
            )
        _fill_discovery_diagnostics(
            diagnostics_out,
            app=app,
            win=chosen,
            wins=accessible,
            report=report,
            ax_trusted=True,
            error_category="",
            attempts=attempts,
            started_at=t0,
        )
        return app, chosen, [app], accessible, "", ""

    sel = select_window(
        wins,
        window_id=window_id,
        bundle_id=app.bundle_id,
        category="standard_window",
    )
    if sel.status == "selected" and sel.window is not None:
        chosen = sel.window
        if chosen.minimized:
            _fill_discovery_diagnostics(
                diagnostics_out,
                app=app,
                win=chosen,
                wins=accessible,
                report=report,
                ax_trusted=True,
                error_category="window_minimized",
                attempts=attempts,
                started_at=t0,
            )
            return app, None, [app], accessible, "window_minimized", "matched browser window is minimized"
        if require_stable_identity and (
            not chosen.has_stable_runtime_id
            or chosen.identity_ambiguous
            or chosen.identity_source != "cg_window_id_correlated"
        ):
            _fill_discovery_diagnostics(
                diagnostics_out,
                app=app,
                win=chosen,
                wins=accessible,
                report=report,
                ax_trusted=True,
                error_category="uncorrelated_window_identity",
                attempts=attempts,
                started_at=t0,
            )
            return (
                app,
                None,
                [app],
                accessible,
                "uncorrelated_window_identity",
                "browser window lacked correlated native runtime identity",
            )
        if (
            getattr(chosen, "onscreen_state", "unknown") == "offscreen"
            or getattr(chosen, "space_visibility", "unknown") == "inactive_space"
        ):
            _fill_discovery_diagnostics(
                diagnostics_out,
                app=app,
                win=None,
                wins=accessible,
                report=report,
                ax_trusted=True,
                error_category="window_on_inactive_space",
                attempts=attempts,
                started_at=t0,
            )
            return (
                app,
                None,
                [app],
                accessible,
                "window_on_inactive_space",
                "matched browser window is on an inactive Desktop Space",
            )
        if (
            getattr(chosen, "discovery_source", "ax_windows") != "ax_windows"
            and getattr(chosen, "onscreen_state", "unknown") != "onscreen"
        ):
            _fill_discovery_diagnostics(
                diagnostics_out,
                app=app,
                win=None,
                wins=accessible,
                report=report,
                ax_trusted=True,
                error_category="window_space_visibility_unknown",
                attempts=attempts,
                started_at=t0,
            )
            return (
                app,
                None,
                [app],
                accessible,
                "window_space_visibility_unknown",
                "browser window active-Space visibility could not be confirmed",
            )
        _fill_discovery_diagnostics(
            diagnostics_out,
            app=app,
            win=chosen,
            wins=accessible,
            report=report,
            ax_trusted=True,
            error_category="",
            attempts=attempts,
            started_at=t0,
        )
        return app, chosen, [app], accessible, "", ""
    if sel.status in ("ambiguous", "clarification_required"):
        _fill_discovery_diagnostics(
            diagnostics_out,
            app=app,
            win=None,
            wins=accessible,
            report=report,
            ax_trusted=True,
            error_category="ambiguous_browser_window",
            attempts=attempts,
            started_at=t0,
        )
        return (
            app,
            None,
            [app],
            accessible,
            "ambiguous_browser_window",
            sel.clarification_question or "multiple browser windows matched",
        )
    if window_id:
        _fill_discovery_diagnostics(
            diagnostics_out,
            app=app,
            win=None,
            wins=accessible,
            report=report,
            ax_trusted=True,
            error_category="stale_target",
            attempts=attempts,
            started_at=t0,
        )
        return app, None, [app], accessible, "stale_target", "requested browser window_id is no longer exposed"
    _fill_discovery_diagnostics(
        diagnostics_out,
        app=app,
        win=None,
        wins=accessible,
        report=report,
        ax_trusted=True,
        error_category="no_standard_window",
        attempts=attempts,
        started_at=t0,
    )
    return app, None, [app], accessible, "window_not_found", sel.reason or "no matching standard browser window"


def _host_matches(obs_host: str, expected_host: str) -> bool:
    exp = (expected_host or "").strip().lower()
    obs = (obs_host or "").strip().lower()
    if not exp or not obs:
        return False
    # Treat www.<domain> and <domain> symmetrically without allowing unrelated domains.
    base = exp[4:] if exp.startswith("www.") else exp
    return obs == base or obs.endswith("." + base)


async def _wait_for_fresh_browser_state(
    *,
    element_store: ElementStore,
    runner: BrowserCommandRunner,
    app_backend: AppBackend,
    window_backend: WindowAXBackend,
    bundle_id: str,
    window_id: str,
    expected_pid: int | None,
    expected_native_id: str,
    pre_action_seq: int,
    pre_content_gen: int | None = None,
    timeout_s: float,
    cancel: CancellationToken,
    evaluate_fn: Callable[[ElementTable, dict[str, Any]], tuple[str, str, str, dict[str, Any]]],
    timeout_code: str,
    timeout_message: str,
) -> VerificationResult:
    """Event-driven monotonic wait for a strictly newer full AX table matching the exact target."""
    loop = asyncio.get_running_loop()
    eff_timeout = max(0.0, float(timeout_s)) if math.isfinite(timeout_s) else DEFAULT_SETTLE_TIMEOUT_S
    deadline = loop.time() + eff_timeout
    last_checked: ElementTable | None = None
    last_checked_gen = -1
    last_seq = pre_action_seq

    while True:
        cancel.check()
        if getattr(runner, "invalidated", False):
            return VerificationResult(
                ok=False, code="runner_invalidated", message="browser runner was invalidated while verifying"
            )
        if hasattr(runner, "is_connected") and not runner.is_connected:
            return VerificationResult(
                ok=False, code="wire_disconnected", message="session disconnected while verifying"
            )

        raw_latest = element_store.latest
        cur_gen = int(getattr(element_store, "content_gen", 0))
        cur_content_seq = int(getattr(element_store, "content_seq", raw_latest.frame_seq if raw_latest else -1))
        snap = element_store.snapshot()
        if (
            raw_latest is not None
            and snap is not None
            and (raw_latest is not last_checked or cur_gen != last_checked_gen)
        ):
            last_checked = raw_latest
            last_checked_gen = cur_gen
            gen_ok = pre_content_gen is None or cur_gen > pre_content_gen
            if gen_ok and cur_content_seq > pre_action_seq:
                last_seq = cur_content_seq
                app, win, _apps, _wins, err_code, err_msg = await _resolve_browser(
                    app_backend,
                    window_backend,
                    bundle_id=bundle_id,
                    window_id=window_id,
                    expected_pid=expected_pid,
                    expected_native_id=expected_native_id,
                )
                if err_code or app is None or win is None:
                    return VerificationResult(
                        ok=False,
                        code=err_code or "target_identity_lost",
                        message=err_msg or "target browser window identity changed during verification",
                        observed={"frame_seq": snap.frame_seq},
                    )
                matcher = getattr(runner, "_target_matches_session", None)
                if callable(matcher) and not matcher(bundle_id):
                    return VerificationResult(
                        ok=False,
                        code="off_target_app",
                        message="session target_app no longer matches requested browser",
                        observed={"frame_seq": snap.frame_seq},
                    )
                meta = await runner.current_page_meta(bundle_id=app.bundle_id, window_id=win.window_id)
                cancel.check()
                if getattr(runner, "invalidated", False):
                    return VerificationResult(
                        ok=False, code="runner_invalidated", message="browser runner was invalidated while verifying"
                    )
                if hasattr(runner, "is_connected") and not runner.is_connected:
                    return VerificationResult(
                        ok=False, code="wire_disconnected", message="session disconnected while verifying"
                    )
                # Pass exact counters of the frozen `snap` (never conflate with heartbeat `frame_seq`).
                eval_meta = {
                    **dict(meta),
                    "_content_seq": cur_content_seq,
                    "_content_gen": cur_gen,
                }
                status, code, message, obs = evaluate_fn(snap, eval_meta)
                if status == "ok":
                    return VerificationResult(ok=True, code=code, message=message, observed=obs)
                if status == "fail":
                    return VerificationResult(ok=False, code=code, message=message, observed=obs)

        left = deadline - loop.time()
        if left <= 0:
            return VerificationResult(
                ok=False,
                code=timeout_code,
                message=timeout_message,
                observed={"pre_action_seq": pre_action_seq, "last_frame_seq": last_seq},
            )
        element_store._replaced.clear()
        cur = element_store.latest
        cur_gen_after = int(getattr(element_store, "content_gen", 0))
        cur_seq_after = int(getattr(element_store, "content_seq", cur.frame_seq if cur else -1))
        if (
            cur is not None
            and (cur is not last_checked or cur_gen_after != last_checked_gen)
            and (pre_content_gen is None or cur_gen_after > pre_content_gen)
            and cur_seq_after > pre_action_seq
        ):
            continue
        try:
            async with asyncio.timeout(min(left, _SETTLE_ABORT_SLICE_S)):
                await element_store._replaced.wait()
        except TimeoutError:
            pass


async def _wait_for_stable_post_type_state(
    *,
    element_store: ElementStore,
    runner: BrowserCommandRunner,
    app_backend: AppBackend,
    window_backend: WindowAXBackend,
    bundle_id: str,
    window_id: str,
    expected_pid: int | None,
    expected_native_id: str,
    pre_action_seq: int,
    timeout_s: float,
    quiet_settle_s: float,
    cancel: CancellationToken,
    evaluate_fn: Callable[[ElementTable, dict[str, Any]], tuple[str, str, str, dict[str, Any]]],
) -> VerificationResult:
    """Event-driven wait for a fresh post-typing AX state that remains unchanged for `quiet_settle_s`."""
    loop = asyncio.get_running_loop()
    eff_timeout = max(0.0, float(timeout_s)) if math.isfinite(timeout_s) else DEFAULT_SETTLE_TIMEOUT_S
    eff_quiet = max(0.0, float(quiet_settle_s)) if math.isfinite(quiet_settle_s) else DEFAULT_QUIET_SETTLE_S
    start_t = loop.time()
    deadline = start_t + eff_timeout
    last_checked: ElementTable | None = None
    last_checked_gen = -1
    last_seq = pre_action_seq
    table_changed_after_type = False
    stable_since: float | None = None
    stable_gen = -1
    last_candidate: dict[str, Any] | None = None

    while True:
        cancel.check()
        if getattr(runner, "invalidated", False):
            return VerificationResult(
                ok=False, code="runner_invalidated", message="browser runner was invalidated while settling"
            )
        if hasattr(runner, "is_connected") and not runner.is_connected:
            return VerificationResult(ok=False, code="wire_disconnected", message="session disconnected while settling")

        raw_latest = element_store.latest
        cur_gen = int(getattr(element_store, "content_gen", 0))
        cur_seq = int(getattr(element_store, "content_seq", raw_latest.frame_seq if raw_latest else -1))
        snap = element_store.snapshot()
        if (
            raw_latest is not None
            and snap is not None
            and (raw_latest is not last_checked or cur_gen != last_checked_gen)
        ):
            last_checked = raw_latest
            last_checked_gen = cur_gen
            if cur_seq > pre_action_seq:
                last_seq = cur_seq
                table_changed_after_type = True
                app, win, _apps, _wins, err_code, err_msg = await _resolve_browser(
                    app_backend,
                    window_backend,
                    bundle_id=bundle_id,
                    window_id=window_id,
                    expected_pid=expected_pid,
                    expected_native_id=expected_native_id,
                )
                if err_code or app is None or win is None:
                    return VerificationResult(
                        ok=False,
                        code=err_code or "target_identity_lost",
                        message=err_msg or "target browser window identity changed during post-type settle",
                        observed={"frame_seq": snap.frame_seq},
                    )
                matcher = getattr(runner, "_target_matches_session", None)
                if callable(matcher) and not matcher(bundle_id):
                    return VerificationResult(
                        ok=False,
                        code="off_target_app",
                        message="session target_app no longer matches requested browser",
                        observed={"frame_seq": snap.frame_seq},
                    )
                meta = await runner.current_page_meta(bundle_id=app.bundle_id, window_id=win.window_id)
                cancel.check()
                if getattr(runner, "invalidated", False):
                    return VerificationResult(
                        ok=False, code="runner_invalidated", message="browser runner was invalidated while settling"
                    )
                if hasattr(runner, "is_connected") and not runner.is_connected:
                    return VerificationResult(
                        ok=False, code="wire_disconnected", message="session disconnected while settling"
                    )
                status, code, message, obs = evaluate_fn(snap, meta)
                if status == "fail":
                    return VerificationResult(ok=False, code=code, message=message, observed=obs)
                if status == "ok":
                    last_candidate = dict(obs)
                    stable_since = loop.time()
                    stable_gen = cur_gen
                else:
                    last_candidate = None
                    stable_since = None
                    stable_gen = -1

        now = loop.time()
        quiet_left: float | None = None
        if last_candidate is not None and stable_since is not None:
            quiet_left = (stable_since + eff_quiet) - now
            if quiet_left <= 0:
                # Final pre-dispatch identity and table stability check before allowing submit.
                cancel.check()
                if getattr(runner, "invalidated", False):
                    return VerificationResult(
                        ok=False, code="runner_invalidated", message="browser runner was invalidated before submit"
                    )
                if hasattr(runner, "is_connected") and not runner.is_connected:
                    return VerificationResult(
                        ok=False, code="wire_disconnected", message="session disconnected before submit"
                    )
                check_gen = int(getattr(element_store, "content_gen", 0))
                check_snap = element_store.snapshot()
                # Compare content_gen and table ID only: `unchanged: true` heartbeats
                # legitimately advance `frame_seq` in place without replacing table content.
                if (
                    check_snap is None
                    or check_gen != stable_gen
                    or check_snap.table != last_candidate.get("table")
                    or check_snap.frame_seq < int(last_candidate.get("frame_seq", 0))
                ):
                    # A genuine new table arrived at the boundary; loop immediately to revalidate it.
                    continue
                app, win, _apps, _wins, err_code, err_msg = await _resolve_browser(
                    app_backend,
                    window_backend,
                    bundle_id=bundle_id,
                    window_id=window_id,
                    expected_pid=expected_pid,
                    expected_native_id=expected_native_id,
                )
                if err_code or app is None or win is None:
                    return VerificationResult(
                        ok=False,
                        code=err_code or "target_identity_lost",
                        message=err_msg or "target browser window identity changed before submit",
                        observed={"frame_seq": check_snap.frame_seq},
                    )
                return VerificationResult(
                    ok=True,
                    code="submit_target_ready",
                    message="verified stable post-typing search target",
                    observed={
                        **last_candidate,
                        "table_changed_after_type": table_changed_after_type,
                        "quiet_settle_ms": round((loop.time() - start_t) * 1000),
                    },
                )

        overall_left = deadline - now
        if overall_left <= 0:
            code = "post_type_unstable_timeout" if last_candidate is not None else "post_type_verification_timeout"
            msg = (
                "post-typing AX snapshot kept changing until settle deadline"
                if last_candidate is not None
                else "timed out waiting for fresh post-typing AX snapshot with requested query"
            )
            return VerificationResult(
                ok=False,
                code=code,
                message=msg,
                observed={
                    "pre_action_seq": pre_action_seq,
                    "last_frame_seq": last_seq,
                    "table_changed_after_type": table_changed_after_type,
                    "quiet_settle_ms": round((now - start_t) * 1000),
                },
            )

        element_store._replaced.clear()
        cur = element_store.latest
        cur_gen_after = int(getattr(element_store, "content_gen", 0))
        cur_seq_after = int(getattr(element_store, "content_seq", cur.frame_seq if cur else -1))
        if (
            cur is not None
            and (cur is not last_checked or cur_gen_after != last_checked_gen)
            and cur_seq_after > pre_action_seq
        ):
            continue
        wait_s = min(overall_left, _SETTLE_ABORT_SLICE_S)
        if quiet_left is not None and quiet_left > 0:
            wait_s = min(wait_s, quiet_left)
        try:
            async with asyncio.timeout(wait_s):
                await element_store._replaced.wait()
        except TimeoutError:
            pass


def _count_result_elements(table: ElementTable) -> int:
    """Count non-chrome result elements (excludes address bar and search input fields)."""
    count = 0
    for el in table.elements.values():
        role = str(el.get("role") or "")
        label = " ".join(str(el.get(k) or "") for k in ("title", "label", "placeholder", "id", "help"))
        if role in _SEARCH_ROLES and (_ADDRESS_BAR_EXCLUDE_RE.search(label) or _SEARCH_LABEL_RE.search(label)):
            continue
        count += 1
    return count


class _BrowserNavVerifier:
    def __init__(
        self,
        runner: BrowserCommandRunner,
        *,
        element_store: ElementStore | None = None,
        app_backend: AppBackend | None = None,
        window_backend: WindowAXBackend | None = None,
        settle_timeout_s: float = DEFAULT_SETTLE_TIMEOUT_S,
    ) -> None:
        self._runner = runner
        self._element_store = element_store
        self._app_backend = app_backend
        self._window_backend = window_backend
        self._settle_timeout_s = max(0.0, float(settle_timeout_s))

    async def verify(
        self,
        request: ActionRequest,
        raw_output: dict[str, Any],
        cancel: CancellationToken,
    ) -> VerificationResult:
        cancel.check()
        expected_host = (
            urlsplit(str(raw_output.get("url") or request.arguments.get("url") or "")).hostname or ""
        ).lower()
        expected_path = str(request.arguments.get("expected_path") or raw_output.get("expected_path") or "")
        expected_query = str(request.arguments.get("expected_query") or raw_output.get("expected_query") or "")
        require_results = bool(request.arguments.get("require_results") or raw_output.get("require_results"))
        strict_youtube_search = bool(expected_path == "/results" or expected_query or require_results)
        pre_content_seq = int(
            raw_output["pre_content_seq"]
            if isinstance(raw_output.get("pre_content_seq"), int)
            else raw_output.get("pre_action_seq", -1)
        )
        pre_content_gen = (
            int(raw_output["pre_content_gen"]) if isinstance(raw_output.get("pre_content_gen"), int) else None
        )
        require_fresh = bool(getattr(self._runner, "requires_fresh_table", False)) or strict_youtube_search
        can_wait = (
            self._element_store is not None and self._app_backend is not None and self._window_backend is not None
        )
        observed_url = str(raw_output.get("observed_url") or "")

        def _judge_url(
            url: str,
            snap: ElementTable | None,
            *,
            post_content_seq: int | None = None,
            post_content_gen: int | None = None,
        ) -> tuple[str, str, str, dict[str, Any]]:
            parsed = urlsplit(url)
            obs_host = (parsed.hostname or "").lower()
            obs: dict[str, Any] = {
                "expected_host": expected_host,
                "final_host": obs_host,
                "redirect_classification": "pending",
                "verification_stage": "freshness_wait",
                "observed_url": url,
                "frame_seq": snap.frame_seq if snap is not None else -1,
                "pre_content_seq": pre_content_seq,
                "pre_content_gen": pre_content_gen,
                "post_content_seq": post_content_seq,
                "post_content_gen": post_content_gen,
            }
            if not strict_youtube_search:
                if _host_matches(obs_host, expected_host):
                    return ("ok", "nav_verified", f"navigated to {obs_host}", obs)
                return ("fail", "nav_host_mismatch", f"expected host '{expected_host}' but observed '{obs_host}'", obs)
            # Strict freshness gate: require full table replacement strictly newer than pre-navigation.
            if (
                snap is None
                or post_content_seq is None
                or post_content_gen is None
                or pre_content_gen is None
                or post_content_gen <= pre_content_gen
                or post_content_seq <= pre_content_seq
                or snap.frame_seq < post_content_seq
            ):
                return ("wait", "", "", obs)
            # Verify the replacement table is paired with a valid post-navigation frame when ring is exposed.
            sess = getattr(self._runner, "session", None)
            ring = getattr(sess, "ring", None)
            if ring is not None and callable(getattr(ring, "newest", None)):
                cur_frame = ring.newest()
                if (
                    cur_frame is None
                    or cur_frame.seq <= pre_content_seq
                    or cur_frame.seq < post_content_seq
                    or not snap.fits(cur_frame.width, cur_frame.height)
                ):
                    return ("wait", "", "", obs)
            # Strict direct YouTube search verification: origin/redirect/path/params/query/results.
            obs["verification_stage"] = "origin_check"
            if parsed.scheme.lower() != "https":
                obs["redirect_classification"] = "disallowed_scheme"
                return (
                    "fail",
                    "nav_redirect_rejected",
                    f"navigation redirected outside permitted YouTube origin ({obs_host or parsed.scheme})",
                    obs,
                )
            if obs_host not in YOUTUBE_SEARCH_ALLOWED_HOSTS:
                obs["redirect_classification"] = "external_redirect"
                return (
                    "fail",
                    "nav_redirect_rejected",
                    f"navigation redirected outside permitted YouTube origin ({obs_host or parsed.scheme})",
                    obs,
                )
            obs["redirect_classification"] = "allowed_host"
            if parsed.path != "/results":
                obs["verification_stage"] = "path_wait"
                return ("wait", "", "", obs)
            obs["verification_stage"] = "url_validation"
            ok_u, u_reason = validate_youtube_search_url(url, expected_query=expected_query)
            if not ok_u:
                code_map = {
                    "query_mismatch": "postcondition_query_mismatch",
                    "duplicate_search_query": "postcondition_query_mismatch",
                    "empty_search_query": "postcondition_query_mismatch",
                    "unexpected_query_param": "nav_unexpected_param",
                    "credentials_not_allowed": "nav_redirect_rejected",
                    "unexpected_port": "nav_redirect_rejected",
                    "fragment_not_allowed": "nav_unexpected_param",
                }
                if u_reason in ("credentials_not_allowed", "unexpected_port"):
                    obs["redirect_classification"] = "invalid_url_security"
                return ("fail", code_map.get(u_reason, "nav_url_invalid"), f"final URL rejected ({u_reason})", obs)
            elem_count = _count_result_elements(snap)
            obs["element_count"] = len(snap.elements)
            obs["result_element_count"] = elem_count
            if require_results and elem_count <= 0:
                obs["verification_stage"] = "results_wait"
                return ("wait", "", "", obs)
            obs["verification_stage"] = "results_verified"
            return ("ok", "results_verified", "verified fresh YouTube search results", obs)

        if strict_youtube_search and not can_wait:
            return VerificationResult(
                ok=False,
                code="verification_unavailable",
                message="fresh post-navigation verification context unavailable",
            )

        if can_wait and (require_fresh or not observed_url):
            assert self._element_store is not None
            assert self._app_backend is not None
            assert self._window_backend is not None
            exp_pid = raw_output.get("expected_pid")

            def _eval_nav(snap: ElementTable, meta: dict[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
                if strict_youtube_search:
                    # Extract URL strictly from the SAME frozen snapshot as the result elements.
                    from .browser_wire import extract_url_from_element_table

                    url = extract_url_from_element_table(snap)
                else:
                    url = str(meta.get("url") or "")
                if not url:
                    return ("wait", "", "", {})
                obs_host = (urlsplit(url).hostname or "").lower()
                if not obs_host:
                    return ("wait", "", "", {})
                p_cseq = meta.get("_content_seq")
                p_cgen = meta.get("_content_gen")
                return _judge_url(
                    url,
                    snap,
                    post_content_seq=int(p_cseq) if isinstance(p_cseq, int) else None,
                    post_content_gen=int(p_cgen) if isinstance(p_cgen, int) else None,
                )

            return await _wait_for_fresh_browser_state(
                element_store=self._element_store,
                runner=self._runner,
                app_backend=self._app_backend,
                window_backend=self._window_backend,
                bundle_id=str(raw_output.get("bundle_id") or ""),
                window_id=str(raw_output.get("window_id") or ""),
                expected_pid=exp_pid if isinstance(exp_pid, int) else None,
                expected_native_id=str(raw_output.get("expected_native_id") or ""),
                pre_action_seq=pre_content_seq,
                pre_content_gen=pre_content_gen if strict_youtube_search else None,
                timeout_s=self._settle_timeout_s,
                cancel=cancel,
                evaluate_fn=_eval_nav,
                timeout_code="search_verification_timeout" if strict_youtube_search else "nav_verification_timeout",
                timeout_message=(
                    "timed out waiting for fresh verified YouTube search results"
                    if strict_youtube_search
                    else f"timed out waiting for fresh AX URL matching '{expected_host}'"
                ),
            )

        if not observed_url:
            meta = await self._runner.current_page_meta(
                bundle_id=str(raw_output.get("bundle_id") or ""),
                window_id=str(raw_output.get("window_id") or ""),
            )
            observed_url = str(meta.get("url") or "")
        snap_now = self._element_store.snapshot() if self._element_store is not None else None
        status, code, msg, obs = _judge_url(observed_url, snap_now)
        if status == "ok":
            return VerificationResult(ok=True, code=code, message=msg, observed=obs)
        return VerificationResult(
            ok=False,
            code=code or "nav_host_mismatch",
            message=msg or f"expected host '{expected_host}' but observed empty URL",
            observed=obs,
        )


class _BrowserCmdVerifier:
    def __init__(
        self,
        runner: BrowserCommandRunner | None = None,
        *,
        element_store: ElementStore | None = None,
        app_backend: AppBackend | None = None,
        window_backend: WindowAXBackend | None = None,
        settle_timeout_s: float = DEFAULT_SETTLE_TIMEOUT_S,
    ) -> None:
        self._runner = runner
        self._element_store = element_store
        self._app_backend = app_backend
        self._window_backend = window_backend
        self._settle_timeout_s = max(0.0, float(settle_timeout_s))

    async def verify(
        self,
        request: ActionRequest,
        raw_output: dict[str, Any],
        cancel: CancellationToken,
    ) -> VerificationResult:
        cancel.check()
        if raw_output.get("runner_ok") is not True:
            return VerificationResult(
                ok=False, code="command_not_verified", message="client did not acknowledge command"
            )
        expected = request.expected_state or {}
        expected_substr = str(expected.get("url_contains") or "")
        expected_host = str(expected.get("expected_host") or "").lower()
        expected_query = str(expected.get("expected_query") or "").strip()
        require_elements = bool(expected.get("require_elements"))
        want_fresh = bool(expected.get("require_fresh_table")) or bool(
            getattr(self._runner, "requires_fresh_table", False)
        )
        can_wait = (
            self._runner is not None
            and self._element_store is not None
            and self._app_backend is not None
            and self._window_backend is not None
        )

        if expected_substr and can_wait and want_fresh:
            assert self._runner is not None
            assert self._element_store is not None
            assert self._app_backend is not None
            assert self._window_backend is not None
            pre_seq = int(raw_output.get("pre_action_seq", -1))
            exp_pid = raw_output.get("expected_pid")
            want_tokens = [tok for tok in re.split(r"\s+", expected_query.lower()) if tok]
            v_start = asyncio.get_running_loop().time()
            diag: dict[str, Any] = {
                "saw_fresh_snapshot": False,
                "last_url_state": "no_fresh_snapshot",
                "post_submit_content_seq": pre_seq,
                "last_element_count": 0,
            }

            def _eval_cmd(snap: ElementTable, meta: dict[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
                diag["saw_fresh_snapshot"] = True
                diag["post_submit_content_seq"] = max(int(diag["post_submit_content_seq"]), snap.frame_seq)
                diag["last_element_count"] = len(snap.elements)
                url = str(meta.get("url") or "")
                if not url:
                    diag["last_url_state"] = "url_missing"
                    return ("wait", "", "", {})
                parsed = urlsplit(url)
                obs_host = (parsed.hostname or "").lower()
                obs = {
                    "observed_url": url,
                    "frame_seq": snap.frame_seq,
                    "element_count": len(snap.elements),
                    "verb": raw_output.get("verb", ""),
                }
                if expected_host and obs_host and not _host_matches(obs_host, expected_host):
                    diag["last_url_state"] = "host_mismatch"
                    return (
                        "fail",
                        "nav_host_mismatch",
                        f"expected host '{expected_host}' but observed '{obs_host}'",
                        obs,
                    )
                if expected_host and "youtube.com" in expected_host and expected_substr.lower() == "results":
                    if parsed.path.lower() != "/results":
                        diag["last_url_state"] = "homepage"
                        return ("wait", "", "", {})
                elif expected_substr.lower() not in url.lower():
                    diag["last_url_state"] = "homepage"
                    return ("wait", "", "", {})
                if want_tokens:
                    qs = parse_qs(parsed.query)
                    search_q = " ".join(qs.get("search_query", ())).strip().lower()
                    if not search_q or not all(tok in search_q for tok in want_tokens):
                        diag["last_url_state"] = "query_mismatch"
                        return (
                            "fail",
                            "postcondition_query_mismatch",
                            "fresh results URL did not match requested search query",
                            obs,
                        )
                if require_elements and not snap.elements:
                    diag["last_url_state"] = "results_empty"
                    return ("wait", "", "", {})
                diag["last_url_state"] = "results_verified"
                return ("ok", "command_verified", f"client verified {raw_output.get('canonical_line', '')}", obs)

            vr = await _wait_for_fresh_browser_state(
                element_store=self._element_store,
                runner=self._runner,
                app_backend=self._app_backend,
                window_backend=self._window_backend,
                bundle_id=str(raw_output.get("bundle_id") or ""),
                window_id=str(raw_output.get("window_id") or ""),
                expected_pid=exp_pid if isinstance(exp_pid, int) else None,
                expected_native_id=str(raw_output.get("expected_native_id") or ""),
                pre_action_seq=pre_seq,
                timeout_s=self._settle_timeout_s,
                cancel=cancel,
                evaluate_fn=_eval_cmd,
                timeout_code="search_verification_timeout",
                timeout_message="timed out waiting for fresh verified search results",
            )
            elapsed_ms = round((asyncio.get_running_loop().time() - v_start) * 1000)
            if vr.ok:
                status_label = "results_verified"
            elif vr.code == "search_verification_timeout":
                status_map = {
                    "no_fresh_snapshot": "acknowledged_no_fresh_snapshot",
                    "homepage": "fresh_snapshot_homepage",
                    "url_missing": "fresh_snapshot_url_missing",
                    "results_empty": "fresh_snapshot_results_empty",
                }
                status_label = status_map.get(str(diag["last_url_state"]), "verification_timeout")
            elif vr.code == "postcondition_query_mismatch":
                status_label = "query_mismatch"
            elif vr.code == "nav_host_mismatch":
                status_label = "host_mismatch"
            else:
                status_label = vr.code
            post_seq = int(diag["post_submit_content_seq"]) if diag["saw_fresh_snapshot"] else None
            enriched = {
                **dict(vr.observed),
                "result_verification_status": status_label,
                "pre_submit_content_seq": pre_seq,
                "post_submit_content_seq": post_seq,
                "result_verification_elapsed_ms": elapsed_ms,
                "saw_fresh_snapshot": bool(diag["saw_fresh_snapshot"]),
            }
            return VerificationResult(ok=vr.ok, code=vr.code, message=vr.message, observed=enriched)

        if expected_substr:
            obs_url = str(raw_output.get("observed_url") or "")
            if expected_substr.lower() not in obs_url.lower():
                return VerificationResult(
                    ok=False,
                    code="postcondition_url_mismatch",
                    message=f"expected URL containing '{expected_substr}'",
                    observed={"observed_url": obs_url},
                )
        return VerificationResult(
            ok=True,
            code="command_verified",
            message=f"client verified {raw_output.get('canonical_line', '')}",
            observed={"observed_url": raw_output.get("observed_url", ""), "verb": raw_output.get("verb", "")},
        )


def register_browser_tools(
    registry: ToolRegistry,
    *,
    app_backend: AppBackend,
    window_backend: WindowAXBackend,
    element_store: ElementStore,
    command_runner: BrowserCommandRunner | None = None,
    settle_timeout_s: float = DEFAULT_SETTLE_TIMEOUT_S,
    quiet_settle_s: float | None = None,
    discover_retry_budget_s: float = DEFAULT_DISCOVER_RETRY_BUDGET_S,
    discover_retry_interval_s: float = DEFAULT_DISCOVER_RETRY_INTERVAL_S,
) -> ToolRegistry:
    """Register M3 typed browser tools onto the existing M1 `ToolRegistry`."""
    runner: BrowserCommandRunner = command_runner if command_runner is not None else DisabledBrowserCommandRunner()
    eff_settle = max(0.0, float(settle_timeout_s)) if math.isfinite(settle_timeout_s) else DEFAULT_SETTLE_TIMEOUT_S
    if quiet_settle_s is None:
        eff_quiet = min(DEFAULT_QUIET_SETTLE_S, eff_settle * 0.25) if eff_settle < 2.0 else DEFAULT_QUIET_SETTLE_S
    else:
        eff_quiet = max(0.0, float(quiet_settle_s)) if math.isfinite(quiet_settle_s) else DEFAULT_QUIET_SETTLE_S
    eff_disc_budget = (
        max(0.0, float(discover_retry_budget_s))
        if math.isfinite(discover_retry_budget_s)
        else DEFAULT_DISCOVER_RETRY_BUDGET_S
    )
    eff_disc_interval = (
        max(0.01, float(discover_retry_interval_s))
        if math.isfinite(discover_retry_interval_s)
        else DEFAULT_DISCOVER_RETRY_INTERVAL_S
    )

    async def discover_handler(req: ActionRequest, cancel: CancellationToken) -> dict[str, Any]:
        cancel.check()
        bid = str(req.arguments.get("bundle_id") or "")
        bname = str(req.arguments.get("browser_name") or "")
        wid = str(req.arguments.get("window_id") or "")
        diag: dict[str, Any] = {}
        app, win, apps, wins, err_code, err_msg = await _resolve_browser(
            app_backend,
            window_backend,
            bundle_id=bid,
            browser_name=bname,
            window_id=wid,
            diagnostics_out=diag,
            cancel=cancel,
            runner=runner,
            retry_budget_s=eff_disc_budget,
            retry_interval_s=eff_disc_interval,
            require_stable_identity=True,
        )
        if err_code:
            return {
                "ok": False,
                "error_code": err_code,
                "message": err_msg,
                "browsers": [a.to_dict() for a in apps],
                "windows": [w.to_dict() for w in wins],
                "clarification_needed": err_code == "ambiguous_browser_window",
                "diagnostics": diag,
            }
        assert app is not None and win is not None
        meta = await runner.current_page_meta(bundle_id=app.bundle_id, window_id=win.window_id)
        tabs = list(meta.get("tabs") or [])
        return {
            "ok": True,
            "browser": app.to_dict(),
            "window": win.to_dict(),
            "url": str(meta.get("url") or ""),
            "title": str(meta.get("title") or win.title),
            "tabs": tabs,
            "tab_count": len(tabs),
            "multiple_tabs_ambiguous": len(tabs) > 1 and not any(t.get("active") is True for t in tabs),
            "diagnostics": diag,
        }

    async def inspect_handler(req: ActionRequest, cancel: CancellationToken) -> dict[str, Any]:
        cancel.check()
        bid = str(req.arguments.get("bundle_id") or "")
        bname = str(req.arguments.get("browser_name") or "")
        wid = str(req.arguments.get("window_id") or "")
        app, win, apps, wins, err_code, err_msg = await _resolve_browser(
            app_backend, window_backend, bundle_id=bid, browser_name=bname, window_id=wid
        )
        if err_code:
            return {
                "ok": False,
                "error_code": err_code,
                "message": err_msg,
                "browsers": [a.to_dict() for a in apps],
                "windows": [w.to_dict() for w in wins],
                "clarification_needed": err_code == "ambiguous_browser_window",
            }
        assert app is not None and win is not None
        snap = element_store.snapshot()
        if snap is None:
            return {
                "ok": False,
                "error_code": "element_table_missing",
                "message": "no Accessibility element table received for the browser page",
            }
        exp_table = str(req.arguments.get("expected_table") or "")
        exp_seq = req.arguments.get("expected_frame_seq")
        if (exp_table and snap.table != exp_table) or (isinstance(exp_seq, int) and snap.frame_seq < exp_seq):
            return {
                "ok": False,
                "error_code": "element_table_stale",
                "message": "browser Accessibility element table is stale",
            }
        meta = await runner.current_page_meta(bundle_id=app.bundle_id, window_id=win.window_id)
        tabs = list(meta.get("tabs") or [])
        if len(tabs) > 1 and not any(t.get("active") is True for t in tabs):
            return {
                "ok": False,
                "error_code": "multiple_tabs_ambiguous",
                "message": "multiple browser tabs are present with no single active tab identified",
                "clarification_needed": True,
                "tabs": tabs,
            }
        rows, truncated = project_element_table(snap)
        page = BrowserPageSnapshot(
            bundle_id=app.bundle_id,
            window_id=win.window_id,
            url=str(meta.get("url") or ""),
            title=str(meta.get("title") or win.title),
            table_id=snap.table,
            frame_seq=snap.frame_seq,
            width=snap.width,
            height=snap.height,
            elements=rows,
            truncated=truncated,
            tabs=tuple(tabs),
        )
        return {"ok": True, "page": page.to_dict(), "browser": app.to_dict(), "window": win.to_dict()}

    async def navigate_handler(req: ActionRequest, cancel: CancellationToken) -> dict[str, Any]:
        cancel.check()
        safe_url, u_err, u_msg = validate_browser_url(str(req.arguments.get("url") or ""))
        if safe_url is None:
            return {"ok": False, "error_code": u_err, "message": u_msg}
        bid = str(req.arguments.get("bundle_id") or "")
        bname = str(req.arguments.get("browser_name") or "")
        wid = str(req.arguments.get("window_id") or "")
        exp_pid = req.arguments.get("expected_pid")
        exp_native = str(req.arguments.get("expected_native_id") or "")
        app, win, _apps, _wins, err_code, err_msg = await _resolve_browser(
            app_backend,
            window_backend,
            bundle_id=bid,
            browser_name=bname,
            window_id=wid,
            expected_pid=exp_pid if isinstance(exp_pid, int) else None,
            expected_native_id=exp_native,
        )
        if err_code:
            return {
                "ok": False,
                "error_code": err_code,
                "message": err_msg,
                "clarification_needed": err_code in ("ambiguous_browser_window", "ambiguous_window_identity"),
            }
        assert app is not None and win is not None
        if not runner.enabled:
            return {
                "ok": False,
                "error_code": "backend_unavailable",
                "message": "browser command runner is disabled",
            }
        parsed = parse_line(f"open {quote(safe_url)}")
        if not isinstance(parsed, Command) or parsed.verb != "open":
            reason = parsed.reason if isinstance(parsed, Rejected) else "failed to parse open command"
            return {"ok": False, "error_code": "invalid_command", "message": reason}
        cancel.check()
        # Capture content_seq and content_gen separately (never conflate with heartbeat frame_seq).
        pre_content_seq = int(getattr(element_store, "content_seq", -1))
        pre_content_gen = int(getattr(element_store, "content_gen", 0))
        outcome = await runner.execute_command(
            command=parsed,
            bundle_id=app.bundle_id,
            window_id=win.window_id,
            pid=app.pid,
            mode=req.auth.mode,
            confirmed=req.auth.approved_by_user,
            cancel=cancel,
        )
        if not outcome.ok:
            return {
                "ok": False,
                "error_code": outcome.error.split(":")[0].strip() or "navigation_failed",
                "message": outcome.error or "browser navigation failed",
            }
        return {
            "ok": True,
            "url": safe_url,
            "observed_url": outcome.current_url or str(outcome.observed.get("url") or ""),
            "title": outcome.page_title,
            "bundle_id": app.bundle_id,
            "window_id": win.window_id,
            "expected_pid": app.pid,
            "expected_native_id": win.native_window_id,
            "pre_action_seq": pre_content_seq,
            "pre_content_seq": pre_content_seq,
            "pre_content_gen": pre_content_gen,
            "canonical_line": parsed.raw,
            "expected_path": str(req.arguments.get("expected_path") or ""),
            "expected_query": str(req.arguments.get("expected_query") or ""),
            "require_results": bool(req.arguments.get("require_results", False)),
            "observed": dict(outcome.observed),
        }

    async def command_handler(req: ActionRequest, cancel: CancellationToken) -> dict[str, Any]:
        cancel.check()
        line = str(req.arguments.get("command_line") or "").strip()
        if not line:
            return {"ok": False, "error_code": "invalid_command", "message": "command_line is empty"}
        bid = str(req.arguments.get("bundle_id") or "")
        bname = str(req.arguments.get("browser_name") or "")
        wid = str(req.arguments.get("window_id") or "")
        exp_pid = req.arguments.get("expected_pid")
        exp_native = str(req.arguments.get("expected_native_id") or "")
        app, win, _apps, _wins, err_code, err_msg = await _resolve_browser(
            app_backend,
            window_backend,
            bundle_id=bid,
            browser_name=bname,
            window_id=wid,
            expected_pid=exp_pid if isinstance(exp_pid, int) else None,
            expected_native_id=exp_native,
        )
        if err_code:
            return {
                "ok": False,
                "error_code": err_code,
                "message": err_msg,
                "clarification_needed": err_code in ("ambiguous_browser_window", "ambiguous_window_identity"),
            }
        assert app is not None and win is not None
        snap = element_store.snapshot()
        exp_table = str(req.arguments.get("expected_table") or "")
        exp_seq = req.arguments.get("expected_frame_seq")
        if snap is not None and (
            (exp_table and snap.table != exp_table) or (isinstance(exp_seq, int) and snap.frame_seq < exp_seq)
        ):
            return {"ok": False, "error_code": "stale_target", "message": "element table changed before execution"}

        parsed = parse_line(
            line,
            elements=snap,
            width=snap.width if snap is not None else None,
            height=snap.height if snap is not None else None,
        )
        if isinstance(parsed, Rejected):
            code = "stale_target" if "no element" in parsed.reason else "invalid_command"
            return {"ok": False, "error_code": code, "message": parsed.reason}
        if not isinstance(parsed, Command):
            return {"ok": False, "error_code": "invalid_command", "message": "line did not parse to a Freefall command"}

        # Allow `press return` strictly when caller opts into search submission (never arbitrary chords).
        allow_search_return = bool(req.arguments.get("allow_search_submit"))
        is_search_return = (
            allow_search_return and parsed.verb == "press" and list(parsed.args.get("keys") or []) == ["return"]
        )
        if parsed.verb not in _ALLOWED_BROWSER_VERBS and not is_search_return:
            return {
                "ok": False,
                "error_code": "invalid_command",
                "message": f"command '{parsed.verb}' is not allowed through browser.command",
            }
        if req.auth.mode == "guide" and parsed.verb not in GUIDE_VERBS:
            return {
                "ok": False,
                "error_code": "guide_mode_refused",
                "message": "Guide mode only permits inspect and point commands",
            }

        needs_approval, app_code = _requires_side_effect_approval(parsed)
        if needs_approval and not req.auth.approved_by_user:
            return {
                "ok": False,
                "error_code": app_code,
                "message": "explicit user approval is required before this browser action",
            }
        if req.arguments.get("ax_only") is True:
            extra_args: dict[str, Any] = {"ax_only": True}
            if is_search_return:
                for key in ("focus_table", "focus_frame_seq", "focus_element_id", "focus_query", "confirm_summary"):
                    if key in req.arguments and req.arguments[key] not in (None, ""):
                        extra_args[key] = req.arguments[key]
            parsed = replace(parsed, args={**parsed.args, **extra_args})
        if not runner.enabled:
            return {
                "ok": False,
                "error_code": "backend_unavailable",
                "message": "browser command runner is disabled",
            }
        cancel.check()
        pre_action_seq = snap.frame_seq if snap is not None else -1
        outcome = await runner.execute_command(
            command=parsed,
            bundle_id=app.bundle_id,
            window_id=win.window_id,
            pid=app.pid,
            mode=req.auth.mode,
            confirmed=req.auth.approved_by_user,
            cancel=cancel,
        )
        if not outcome.ok:
            code = outcome.error.split(":")[0].strip() or "browser_command_failed"
            fail_out: dict[str, Any] = {
                "ok": False,
                "error_code": code,
                "message": outcome.error or "browser command failed",
            }
            if isinstance(outcome.observed, dict) and outcome.observed:
                fail_out["observed"] = dict(outcome.observed)
            return fail_out
        return {
            "ok": True,
            "runner_ok": True,
            "verb": parsed.verb,
            "canonical_line": parsed.raw,
            "bundle_id": app.bundle_id,
            "window_id": win.window_id,
            "expected_pid": app.pid,
            "expected_native_id": win.native_window_id,
            "pre_action_seq": pre_action_seq,
            "observed_url": outcome.current_url,
            "title": outcome.page_title,
            "observed": dict(outcome.observed),
        }

    registry.register(
        ToolSpec(
            tool_id="browser.discover",
            description="Discover running supported browsers, their standard window, and current page metadata.",
            params=(
                ParamSpec("bundle_id", "str", required=False, default="", max_len=200),
                ParamSpec("browser_name", "str", required=False, default="", max_len=100),
                ParamSpec("window_id", "str", required=False, default="", max_len=256),
            ),
            safety="read_only",
            allowed_modes=ALL_MODES,
            requires_permissions=("accessibility",),
            default_timeout_s=10.0,
        ),
        discover_handler,
    )
    registry.register(
        ToolSpec(
            tool_id="browser.inspect_page",
            description="Inspect interactive Accessibility elements of the current browser page (secure fields masked).",
            params=(
                ParamSpec("bundle_id", "str", required=False, default="", max_len=200),
                ParamSpec("browser_name", "str", required=False, default="", max_len=100),
                ParamSpec("window_id", "str", required=False, default="", max_len=256),
                ParamSpec("expected_table", "str", required=False, default="", max_len=64),
                ParamSpec("expected_frame_seq", "int", required=False, default=None, min_value=0),
            ),
            safety="read_only",
            allowed_modes=ALL_MODES,
            requires_permissions=("accessibility",),
            default_timeout_s=10.0,
        ),
        inspect_handler,
    )
    registry.register(
        ToolSpec(
            tool_id="browser.navigate",
            description="Open a validated HTTP/HTTPS URL in a supported browser via Freefall's `open` command.",
            params=(
                ParamSpec("url", "str", required=True, max_len=2048),
                ParamSpec("bundle_id", "str", required=False, default="", max_len=200),
                ParamSpec("browser_name", "str", required=False, default="", max_len=100),
                ParamSpec("window_id", "str", required=False, default="", max_len=256),
                ParamSpec("expected_pid", "int", required=False, default=None, min_value=1),
                ParamSpec("expected_native_id", "str", required=False, default="", max_len=256),
                ParamSpec("expected_path", "str", required=False, default="", max_len=128),
                ParamSpec("expected_query", "str", required=False, default="", max_len=220),
                ParamSpec("require_results", "bool", required=False, default=False),
            ),
            safety="reversible",
            allowed_modes=_ACTING_MODES,
            requires_permissions=("accessibility",),
            requires_verification=True,
            default_timeout_s=max(20.0, eff_settle + 5.0),
        ),
        navigate_handler,
        verifier=_BrowserNavVerifier(
            runner,
            element_store=element_store,
            app_backend=app_backend,
            window_backend=window_backend,
            settle_timeout_s=eff_settle,
        ),
    )
    registry.register(
        ToolSpec(
            tool_id="browser.command",
            description="Run one validated Freefall browser command (inspect, click/press/focus/type/point #N, scroll).",
            params=(
                ParamSpec("command_line", "str", required=True, max_len=2200),
                ParamSpec("bundle_id", "str", required=False, default="", max_len=200),
                ParamSpec("browser_name", "str", required=False, default="", max_len=100),
                ParamSpec("window_id", "str", required=False, default="", max_len=256),
                ParamSpec("expected_table", "str", required=False, default="", max_len=64),
                ParamSpec("expected_frame_seq", "int", required=False, default=None, min_value=0),
                ParamSpec("expected_pid", "int", required=False, default=None, min_value=1),
                ParamSpec("expected_native_id", "str", required=False, default="", max_len=256),
                ParamSpec("allow_search_submit", "bool", required=False, default=False),
                ParamSpec("ax_only", "bool", required=False, default=False),
                ParamSpec("focus_table", "str", required=False, default="", max_len=64),
                ParamSpec("focus_frame_seq", "int", required=False, default=None, min_value=0),
                ParamSpec("focus_element_id", "int", required=False, default=None, min_value=1),
                ParamSpec("focus_query", "str", required=False, default="", max_len=220),
                ParamSpec("confirm_summary", "str", required=False, default="", max_len=160),
            ),
            safety="reversible",
            allowed_modes=ALL_MODES,
            requires_permissions=("accessibility",),
            requires_verification=True,
            default_timeout_s=max(20.0, eff_settle + 5.0),
        ),
        command_handler,
        verifier=_BrowserCmdVerifier(
            runner,
            element_store=element_store,
            app_backend=app_backend,
            window_backend=window_backend,
            settle_timeout_s=eff_settle,
        ),
    )
    registry._browser_ctx = {  # type: ignore[attr-defined]
        "runner": runner,
        "app_backend": app_backend,
        "window_backend": window_backend,
        "settle_timeout_s": eff_settle,
        "quiet_settle_s": eff_quiet,
    }
    return registry


async def execute_direct_youtube_search_slice(
    registry: ToolRegistry,
    *,
    query: str,
    element_store: ElementStore,
    auth: Any,
    browser_name: str = "",
    bundle_id: str = "",
    cancel: CancellationToken | None = None,
) -> dict[str, Any]:
    """Direct task-scoped YouTube search via validated HTTPS `/results?search_query=...` navigation.

    Reuses `browser.discover` + `browser.navigate` + `WireSink` + `WireGate` + fresh
    `_BrowserNavVerifier` without typing into Chromium's unsupported `AXComboBox` or pressing Return.
    """
    ct = cancel or CancellationToken()
    steps: list[dict[str, Any]] = []

    def _rec(res: Any) -> dict[str, Any]:
        item = {
            "tool_id": res.tool_id,
            "status": res.status,
            "error_code": res.error.code if res.error else "",
            "message": res.error.message if res.error else "",
        }
        steps.append(item)
        return item

    clean_query = " ".join(str(query or "").split()).strip()
    try:
        search_url = build_youtube_search_url(clean_query)
    except ValueError as exc:
        return {
            "ok": False,
            "stage": "validate",
            "steps": steps,
            "error_code": "invalid_search_url",
            "message": str(exc),
        }

    target_args: dict[str, Any] = {}
    if bundle_id:
        target_args["bundle_id"] = bundle_id
    elif browser_name:
        target_args["browser_name"] = browser_name
    r_disc = await registry.dispatch(
        ActionRequest(tool_id="browser.discover", arguments=target_args, auth=auth), token=ct
    )
    _rec(r_disc)
    if not r_disc.ok:
        disc_out: dict[str, Any] = {
            "ok": False,
            "stage": "discover",
            "steps": steps,
            "error_code": r_disc.error.code if r_disc.error else "",
            "message": r_disc.error.message if r_disc.error else "",
        }
        if isinstance(r_disc.output, dict) and isinstance(r_disc.output.get("diagnostics"), dict):
            disc_out["diagnostics"] = dict(r_disc.output["diagnostics"])
        return disc_out
    if r_disc.dry_run:
        return {"ok": True, "stage": "dry_run_preview", "dry_run": True, "steps": steps}

    b_info = r_disc.output.get("browser") or {}
    w_info = r_disc.output.get("window") or {}
    bid = str(b_info.get("bundle_id") or "")
    wid = str(w_info.get("window_id") or "")
    pid = b_info.get("pid")
    native_id = str(w_info.get("native_window_id") or "")

    nav_args: dict[str, Any] = {
        "url": search_url,
        "bundle_id": bid,
        "window_id": wid,
        "expected_path": "/results",
        "expected_query": clean_query,
        "require_results": True,
    }
    if isinstance(pid, int):
        nav_args["expected_pid"] = pid
    if native_id:
        nav_args["expected_native_id"] = native_id

    r_nav = await registry.dispatch(ActionRequest(tool_id="browser.navigate", arguments=nav_args, auth=auth), token=ct)
    _rec(r_nav)
    nav_out = r_nav.output if isinstance(r_nav.output, dict) else {}
    nav_obs = nav_out.get("observed") if isinstance(nav_out.get("observed"), dict) else {}
    v_obs = (r_nav.verification.observed if r_nav.verification is not None else None) or {}
    diagnostics: dict[str, Any] = {
        "route": "direct_search_navigation",
        "search_url_verified": bool(r_nav.ok and r_nav.verification is not None and r_nav.verification.ok),
        "query_typed_count": 0,
        "submit_press_count": 0,
        "pre_nav_content_seq": (
            int(nav_out["pre_content_seq"]) if isinstance(nav_out.get("pre_content_seq"), int) else None
        ),
        "pre_nav_content_gen": (
            int(nav_out["pre_content_gen"]) if isinstance(nav_out.get("pre_content_gen"), int) else None
        ),
        "post_nav_content_seq": (
            int(v_obs["post_content_seq"]) if isinstance(v_obs.get("post_content_seq"), int) else None
        ),
        "post_nav_content_gen": (
            int(v_obs["post_content_gen"]) if isinstance(v_obs.get("post_content_gen"), int) else None
        ),
        "result_element_count": int(v_obs.get("result_element_count") or 0),
        "result_verification_status": (
            str(r_nav.verification.code)
            if r_nav.verification is not None
            else (r_nav.error.code if r_nav.error else "")
        ),
        "expected_host": str(v_obs.get("expected_host") or "www.youtube.com"),
        "final_host": str(v_obs.get("final_host") or ""),
        "redirect_classification": str(v_obs.get("redirect_classification") or ""),
        "verification_stage": str(v_obs.get("verification_stage") or ""),
    }
    for rk in ("risk_tier", "risk_decision", "task_scoped", "authorization_source"):
        if rk in nav_obs:
            diagnostics[rk] = nav_obs[rk]
    if not r_nav.ok:
        err_code = (
            r_nav.error.code
            if r_nav.error
            else (r_nav.verification.code if r_nav.verification is not None else "navigation_failed")
        )
        if err_code == "cancelled":
            return {
                "ok": False,
                "stage": "cancelled",
                "steps": steps,
                "error_code": "cancelled",
                "diagnostics": diagnostics,
            }
        return {
            "ok": False,
            "stage": "navigate",
            "steps": steps,
            "error_code": err_code,
            "message": r_nav.error.message
            if r_nav.error
            else (r_nav.verification.message if r_nav.verification else ""),
            "diagnostics": diagnostics,
        }

    final_url = str(v_obs.get("observed_url") or nav_out.get("observed_url") or "")
    snap_final = element_store.snapshot()
    elem_count = int(v_obs.get("result_element_count") or (_count_result_elements(snap_final) if snap_final else 0))
    return {
        "ok": True,
        "stage": "succeeded",
        "steps": steps,
        "url": final_url,
        "title": str(nav_out.get("title") or ""),
        "element_count": elem_count,
        "diagnostics": diagnostics,
    }


async def execute_browser_search_slice(
    registry: ToolRegistry,
    *,
    url: str,
    query: str,
    element_store: ElementStore,
    auth: Any,
    browser_name: str = "",
    bundle_id: str = "",
    cancel: CancellationToken | None = None,
) -> dict[str, Any]:
    """Hackathon vertical slice: discover -> navigate -> inspect AX -> type query -> submit -> verify."""
    ct = cancel or CancellationToken()
    steps: list[dict[str, Any]] = []

    def _rec(res: Any) -> dict[str, Any]:
        item = {
            "tool_id": res.tool_id,
            "status": res.status,
            "error_code": res.error.code if res.error else "",
            "message": res.error.message if res.error else "",
        }
        steps.append(item)
        return item

    # 1. Discover exact running browser and window.
    target_args: dict[str, Any] = {}
    if bundle_id:
        target_args["bundle_id"] = bundle_id
    elif browser_name:
        target_args["browser_name"] = browser_name
    r_disc = await registry.dispatch(
        ActionRequest(tool_id="browser.discover", arguments=target_args, auth=auth), token=ct
    )
    _rec(r_disc)
    if not r_disc.ok:
        disc_out: dict[str, Any] = {
            "ok": False,
            "stage": "discover",
            "steps": steps,
            "error_code": r_disc.error.code if r_disc.error else "",
            "message": r_disc.error.message if r_disc.error else "",
        }
        if isinstance(r_disc.output, dict) and isinstance(r_disc.output.get("diagnostics"), dict):
            disc_out["diagnostics"] = dict(r_disc.output["diagnostics"])
        return disc_out
    if r_disc.dry_run:
        return {"ok": True, "stage": "dry_run_preview", "dry_run": True, "steps": steps}

    b_info = r_disc.output.get("browser") or {}
    w_info = r_disc.output.get("window") or {}
    bid = str(b_info.get("bundle_id") or "")
    wid = str(w_info.get("window_id") or "")
    pid = b_info.get("pid")
    native_id = str(w_info.get("native_window_id") or "")

    nav_args: dict[str, Any] = {"url": url, "bundle_id": bid, "window_id": wid}
    if isinstance(pid, int):
        nav_args["expected_pid"] = pid
    if native_id:
        nav_args["expected_native_id"] = native_id

    # 2. Navigate and verify destination host.
    r_nav = await registry.dispatch(ActionRequest(tool_id="browser.navigate", arguments=nav_args, auth=auth), token=ct)
    _rec(r_nav)
    if not r_nav.ok:
        return {"ok": False, "stage": "navigate", "steps": steps, "error_code": r_nav.error.code if r_nav.error else ""}

    # 3. Inspect current page and wait (bounded, event-driven) for a valid enabled unique search field.
    r_insp = await registry.dispatch(
        ActionRequest(tool_id="browser.inspect_page", arguments={"bundle_id": bid, "window_id": wid}, auth=auth),
        token=ct,
    )
    _rec(r_insp)
    if not r_insp.ok:
        return {
            "ok": False,
            "stage": "inspect",
            "steps": steps,
            "error_code": r_insp.error.code if r_insp.error else "",
        }

    nav_pre_seq = int(r_nav.output.get("pre_action_seq", -1))
    expected_host = (urlsplit(url).hostname or "").lower()
    ctx = getattr(registry, "_browser_ctx", None)
    eff_runner = ctx["runner"] if isinstance(ctx, dict) else None
    eff_app_b = ctx["app_backend"] if isinstance(ctx, dict) else None
    eff_win_b = ctx["window_backend"] if isinstance(ctx, dict) else None
    eff_settle = float(ctx["settle_timeout_s"]) if isinstance(ctx, dict) else DEFAULT_SETTLE_TIMEOUT_S
    eff_quiet = (
        float(ctx["quiet_settle_s"]) if isinstance(ctx, dict) and "quiet_settle_s" in ctx else DEFAULT_QUIET_SETTLE_S
    )

    def _only_address_bar(table: ElementTable) -> bool:
        saw_addr = False
        for el in table.elements.values():
            raw_role = str(el.get("role") or "")
            if raw_role not in _SEARCH_ROLES:
                continue
            label = " ".join(str(el.get(k) or "") for k in ("title", "label", "placeholder", "id", "help"))
            if _ADDRESS_BAR_EXCLUDE_RE.search(label):
                saw_addr = True
            else:
                return False
        return saw_addr

    def _eval_search_table(table: ElementTable, meta: dict[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
        obs_url = str(meta.get("url") or "")
        if expected_host and obs_url:
            obs_host = (urlsplit(obs_url).hostname or "").lower()
            if obs_host and not _host_matches(obs_host, expected_host):
                return (
                    "fail",
                    "nav_host_mismatch",
                    f"expected host '{expected_host}' but observed '{obs_host}'",
                    {"frame_seq": table.frame_seq},
                )
        inputs, disabled_inputs, btns = _search_candidates_detail(table)
        if len(inputs) > 1:
            return (
                "fail",
                "ambiguous_search_element",
                "multiple enabled search controls matched",
                {"frame_seq": table.frame_seq, "candidates": len(inputs)},
            )
        if not inputs and disabled_inputs:
            return (
                "fail",
                "search_box_disabled",
                "matching search control is disabled",
                {"frame_seq": table.frame_seq},
            )
        if len(inputs) == 1:
            return (
                "ok",
                "search_box_ready",
                "verified unique enabled search control",
                {
                    "frame_seq": table.frame_seq,
                    "table": table.table,
                    "search_id": inputs[0],
                    "search_buttons": btns,
                    "truncated": table.truncated,
                },
            )
        return ("wait", "", "", {"truncated": table.truncated, "address_bar_only": _only_address_bar(table)})

    snap = element_store.snapshot()
    if snap is None:
        return {"ok": False, "stage": "inspect", "steps": steps, "error_code": "element_table_missing"}

    search_id: int | None = None
    if snap.frame_seq > nav_pre_seq:
        s0, c0, m0, o0 = _eval_search_table(snap, {})
        if s0 == "ok":
            search_id = int(o0["search_id"])
        elif s0 == "fail":
            return {"ok": False, "stage": "find_search", "steps": steps, "error_code": c0, "message": m0}

    if search_id is None:
        if eff_runner is None or eff_app_b is None or eff_win_b is None:
            return {"ok": False, "stage": "find_search", "steps": steps, "error_code": "search_box_not_found"}
        wait_pre_seq = max(nav_pre_seq, snap.frame_seq) if snap.frame_seq > nav_pre_seq else nav_pre_seq
        vr = await _wait_for_fresh_browser_state(
            element_store=element_store,
            runner=eff_runner,
            app_backend=eff_app_b,
            window_backend=eff_win_b,
            bundle_id=bid,
            window_id=wid,
            expected_pid=pid if isinstance(pid, int) else None,
            expected_native_id=native_id,
            pre_action_seq=wait_pre_seq,
            timeout_s=eff_settle,
            cancel=ct,
            evaluate_fn=_eval_search_table,
            timeout_code="search_box_verification_timeout",
            timeout_message=(
                "timed out waiting for fresh enabled search control"
                + (" (element table truncated)" if snap.truncated else "")
            ),
        )
        if not vr.ok:
            extra_msg = vr.message
            latest_after = element_store.snapshot()
            if vr.code == "search_box_verification_timeout" and latest_after is not None:
                if latest_after.truncated:
                    extra_msg = "timed out waiting for fresh enabled search control (element table truncated)"
                elif _only_address_bar(latest_after):
                    extra_msg = "search control unavailable (only address bar exposed)"
            if vr.code == "cancelled":
                return {"ok": False, "stage": "cancelled", "steps": steps, "error_code": "cancelled"}
            return {
                "ok": False,
                "stage": "find_search",
                "steps": steps,
                "error_code": vr.code,
                "message": extra_msg,
            }
        snap = element_store.snapshot()
        if snap is None:
            return {"ok": False, "stage": "find_search", "steps": steps, "error_code": "element_table_missing"}
        search_id = int(vr.observed["search_id"])

    # 4. Type search query via Freefall `type #N "..."` command.
    common_args: dict[str, Any] = {
        "bundle_id": bid,
        "window_id": wid,
        "expected_table": snap.table,
        "expected_frame_seq": snap.frame_seq,
    }
    if isinstance(pid, int):
        common_args["expected_pid"] = pid
    if native_id:
        common_args["expected_native_id"] = native_id
    r_type = await registry.dispatch(
        ActionRequest(
            tool_id="browser.command",
            arguments={**common_args, "command_line": f"type #{search_id} {quote(query)}"},
            auth=auth,
        ),
        token=ct,
    )
    _rec(r_type)
    if not r_type.ok:
        return {
            "ok": False,
            "stage": "type_query",
            "steps": steps,
            "error_code": r_type.error.code if r_type.error else "",
        }

    # 5. Post-typing fresh target revalidation: never reuse pre-typing table/frame/button IDs.
    pre_type_seq = max(int(r_type.output.get("pre_action_seq", snap.frame_seq)), snap.frame_seq)
    if eff_runner is None or eff_app_b is None or eff_win_b is None:
        return {
            "ok": False,
            "stage": "submit_search",
            "steps": steps,
            "error_code": "post_type_verification_unavailable",
            "message": "cannot revalidate post-typing search target without browser verification context",
        }
    norm_query = " ".join(query.split()).strip().lower()

    def _eval_post_type(table: ElementTable, meta: dict[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
        obs_url = str(meta.get("url") or "")
        if expected_host and obs_url:
            obs_host = (urlsplit(obs_url).hostname or "").lower()
            if obs_host and not _host_matches(obs_host, expected_host):
                return (
                    "fail",
                    "nav_host_mismatch",
                    f"expected host '{expected_host}' but observed '{obs_host}'",
                    {"frame_seq": table.frame_seq},
                )
        inputs, disabled_inputs, _btns = _search_candidates_detail(table)
        if len(inputs) > 1:
            return (
                "fail",
                "ambiguous_search_element",
                "multiple enabled search controls matched after typing",
                {"frame_seq": table.frame_seq, "candidates": len(inputs)},
            )
        if not inputs and disabled_inputs:
            return (
                "fail",
                "search_box_disabled",
                "search control became disabled after typing",
                {"frame_seq": table.frame_seq},
            )
        if not inputs:
            return (
                "fail",
                "search_box_not_found",
                "search control disappeared after typing",
                {"frame_seq": table.frame_seq},
            )
        fresh_search_id = inputs[0]
        search_el = table.elements[fresh_search_id]
        raw_val = str(search_el.get("value") or "")
        norm_val = " ".join(raw_val.split()).strip().lower()
        placeholder_norm = " ".join(str(search_el.get("placeholder") or "").split()).strip().lower()
        if not norm_val or (placeholder_norm and norm_val == placeholder_norm and norm_query != placeholder_norm):
            return ("wait", "", "", {"frame_seq": table.frame_seq, "reason": "query_not_reflected"})
        if norm_val != norm_query:
            return (
                "fail",
                "search_query_mismatch",
                "search field value did not match requested query",
                {"frame_seq": table.frame_seq},
            )
        safe_btns = _safe_post_type_search_buttons(table, query=query, input_el=search_el)
        if search_el.get("focused") is True:
            return (
                "ok",
                "submit_target_ready",
                "verified focused search field for native AXConfirm submission",
                {
                    "table": table.table,
                    "frame_seq": table.frame_seq,
                    "search_id": fresh_search_id,
                    "submit_line": "press return",
                    "allow_search_submit": True,
                    "ax_only": True,
                    "submit_method": "ax_confirm",
                    "native_ax_action": "AXConfirm",
                    "focused_verified": True,
                    "focus_frame_seq": table.frame_seq,
                },
            )
        if len(safe_btns) == 1:
            return (
                "ok",
                "submit_target_ready",
                "verified fresh search button for native AXPress submission",
                {
                    "table": table.table,
                    "frame_seq": table.frame_seq,
                    "search_id": fresh_search_id,
                    "submit_line": f"press #{safe_btns[0]}",
                    "allow_search_submit": False,
                    "ax_only": True,
                    "submit_method": "ax_press",
                    "native_ax_action": "AXPress",
                    "focused_verified": False,
                    "focus_frame_seq": None,
                    "button_id": safe_btns[0],
                },
            )
        err_code = "ambiguous_search_button" if len(safe_btns) > 1 else "search_focus_unverified"
        err_msg = (
            "multiple search buttons matched and search field focus is not verified"
            if len(safe_btns) > 1
            else "no unique safe search button found and search field focus is not verified"
        )
        return ("fail", err_code, err_msg, {"frame_seq": table.frame_seq})

    vr_post = await _wait_for_stable_post_type_state(
        element_store=element_store,
        runner=eff_runner,
        app_backend=eff_app_b,
        window_backend=eff_win_b,
        bundle_id=bid,
        window_id=wid,
        expected_pid=pid if isinstance(pid, int) else None,
        expected_native_id=native_id,
        pre_action_seq=pre_type_seq,
        timeout_s=eff_settle,
        quiet_settle_s=eff_quiet,
        cancel=ct,
        evaluate_fn=_eval_post_type,
    )
    diagnostics: dict[str, Any] = {
        "submit_method": str(vr_post.observed.get("submit_method") or ""),
        "execution_via": "",
        "native_ax_action": str(vr_post.observed.get("native_ax_action") or ""),
        "focused_verified": bool(vr_post.observed.get("focused_verified", False)),
        "focus_frame_seq": (
            int(vr_post.observed["focus_frame_seq"])
            if isinstance(vr_post.observed.get("focus_frame_seq"), int)
            else None
        ),
        "pre_submit_content_seq": (
            int(vr_post.observed["frame_seq"]) if isinstance(vr_post.observed.get("frame_seq"), int) else None
        ),
        "post_submit_content_seq": None,
        "table_changed_after_type": bool(vr_post.observed.get("table_changed_after_type", False)),
        "quiet_settle_ms": int(vr_post.observed.get("quiet_settle_ms") or 0),
        "submit_acknowledged": False,
        "result_verification_elapsed_ms": None,
        "result_verification_status": vr_post.code if not vr_post.ok else "",
    }
    if not vr_post.ok:
        if vr_post.code == "cancelled":
            return {
                "ok": False,
                "stage": "cancelled",
                "steps": steps,
                "error_code": "cancelled",
                "diagnostics": diagnostics,
            }
        return {
            "ok": False,
            "stage": "submit_search",
            "steps": steps,
            "error_code": vr_post.code,
            "message": vr_post.message,
            "diagnostics": diagnostics,
        }

    submit_args: dict[str, Any] = {
        "bundle_id": bid,
        "window_id": wid,
        "expected_table": str(vr_post.observed["table"]),
        "expected_frame_seq": int(vr_post.observed["frame_seq"]),
        "command_line": str(vr_post.observed["submit_line"]),
        "allow_search_submit": bool(vr_post.observed["allow_search_submit"]),
        "ax_only": bool(vr_post.observed.get("ax_only", True)),
    }
    if vr_post.observed.get("submit_method") == "ax_confirm" and vr_post.observed.get("focused_verified") is True:
        clean_q = " ".join(query.split()).strip()
        site_label = "YouTube" if "youtube.com" in expected_host else (expected_host or "browser")
        summary = f"Submit the {site_label} search for {clean_q}?"
        if len(summary) > 160:
            summary = summary[:156].rstrip() + "...?"
        submit_args.update(
            {
                "focus_table": str(vr_post.observed["table"]),
                "focus_frame_seq": int(vr_post.observed["focus_frame_seq"]),
                "focus_element_id": int(vr_post.observed["search_id"]),
                "focus_query": query,
                "confirm_summary": summary,
            }
        )
    if isinstance(pid, int):
        submit_args["expected_pid"] = pid
    if native_id:
        submit_args["expected_native_id"] = native_id
    is_youtube = "youtube.com" in url.lower()
    r_sub = await registry.dispatch(
        ActionRequest(
            tool_id="browser.command",
            arguments=submit_args,
            auth=auth,
            expected_state=(
                {
                    "url_contains": "results",
                    "expected_host": urlsplit(url).hostname or "www.youtube.com",
                    "expected_query": query,
                    "require_elements": True,
                }
                if is_youtube
                else None
            ),
        ),
        token=ct,
    )
    _rec(r_sub)
    raw_sub_obs = (r_sub.output.get("observed") if isinstance(r_sub.output, dict) else None) or {}
    if isinstance(raw_sub_obs, dict):
        if isinstance(raw_sub_obs.get("via"), str):
            diagnostics["execution_via"] = raw_sub_obs["via"]
        for rk in ("risk_tier", "risk_decision", "task_scoped", "authorization_source"):
            if rk in raw_sub_obs:
                diagnostics[rk] = raw_sub_obs[rk]
        for ek, dk in (
            ("reason", "confirm_failure_reason"),
            ("ax_error_code", "ax_error_code"),
            ("ax_error_name", "ax_error_name"),
            ("supported_actions", "supported_actions"),
            ("focused_role", "focused_role"),
        ):
            if isinstance(raw_sub_obs.get(ek), str) and raw_sub_obs[ek]:
                diagnostics[dk] = raw_sub_obs[ek]
    diagnostics["submit_acknowledged"] = bool(isinstance(r_sub.output, dict) and r_sub.output.get("runner_ok") is True)
    v_obs = (r_sub.verification.observed if r_sub.verification is not None else None) or {}
    if isinstance(v_obs, dict):
        if "pre_submit_content_seq" in v_obs:
            diagnostics["pre_submit_content_seq"] = v_obs.get("pre_submit_content_seq")
        if "post_submit_content_seq" in v_obs:
            diagnostics["post_submit_content_seq"] = v_obs.get("post_submit_content_seq")
        if "result_verification_elapsed_ms" in v_obs:
            diagnostics["result_verification_elapsed_ms"] = v_obs.get("result_verification_elapsed_ms")
        if v_obs.get("result_verification_status"):
            diagnostics["result_verification_status"] = str(v_obs["result_verification_status"])
    if not r_sub.ok:
        return {
            "ok": False,
            "stage": "submit_search",
            "steps": steps,
            "error_code": r_sub.error.code if r_sub.error else "",
            "diagnostics": diagnostics,
        }

    # 6. Verify page after search.
    r_post = await registry.dispatch(
        ActionRequest(tool_id="browser.inspect_page", arguments={"bundle_id": bid, "window_id": wid}, auth=auth),
        token=ct,
    )
    _rec(r_post)
    if not r_post.ok:
        return {
            "ok": False,
            "stage": "verify",
            "steps": steps,
            "error_code": r_post.error.code if r_post.error else "",
            "diagnostics": diagnostics,
        }
    page = r_post.output.get("page") or {}
    return {
        "ok": True,
        "stage": "succeeded",
        "url": page.get("url", ""),
        "title": page.get("title", ""),
        "query": query,
        "element_count": page.get("element_count", 0),
        "steps": steps,
        "diagnostics": diagnostics,
    }


__all__ = [
    "BrowserCommandOutcome",
    "BrowserCommandRunner",
    "BrowserPageSnapshot",
    "DisabledBrowserCommandRunner",
    "M3_BROWSER_TOOL_IDS",
    "MockBrowserCommandRunner",
    "SUPPORTED_BROWSERS",
    "execute_browser_search_slice",
    "find_search_elements",
    "project_element_table",
    "register_browser_tools",
    "validate_browser_url",
]
