"""Documented macOS Accessibility window classification, provenance, and semantic selection.

Pure offline helpers — zero macOS API calls, zero mutation actions.
Never fabricates missing AXRole/AXSubrole metadata or numeric confidence scores,
never guesses from window geometry or partial title substrings, and always fails
closed on ambiguity.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .apps import normalize_app_name
from .backends import WindowCategory, WindowInfo

DROP_COMPANION_BUNDLE_IDS: frozenset[str] = frozenset({"ai.freefall.app"})
_MENUBAR_BUNDLE_IDS: frozenset[str] = frozenset({"com.apple.menubaragent"})
_SYSTEM_SURFACE_BUNDLE_IDS: frozenset[str] = frozenset(
    {
        "com.apple.menubaragent",
        "com.apple.systemuiserver",
        "com.apple.controlcenter",
        "com.apple.dock",
        "com.apple.windowmanager",
    }
)
_MENU_ROLES: frozenset[str] = frozenset({"AXMenu", "AXMenuBar", "AXMenuBarItem", "AXMenuExtra"})
_MENU_SUBROLES: frozenset[str] = frozenset({"AXMenu", "AXMenuBar", "AXMenuExtra"})
_PANEL_ROLES: frozenset[str] = frozenset({"AXPopover", "AXDrawer"})
_NON_DOCUMENT_CATEGORIES: frozenset[str] = frozenset({"menu", "desktop_surface", "helper_system"})

SelectionStatus = Literal["selected", "ambiguous", "not_found", "incomplete_ax", "clarification_required"]


@dataclass(frozen=True)
class WindowClassification:
    """Category plus explicit provenance for one Accessibility surface (no fake confidence scores)."""

    category: WindowCategory
    subtype: str = ""
    rule: str = ""
    ambiguous: bool = False
    observed_role: str = ""
    observed_subrole: str = ""
    observed_bundle_id: str = ""
    observed_policy: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "subtype": self.subtype,
            "rule": self.rule,
            "ambiguous": self.ambiguous,
            "observed_role": self.observed_role,
            "observed_subrole": self.observed_subrole,
            "observed_bundle_id": self.observed_bundle_id,
            "observed_policy": self.observed_policy,
        }


def normalize_window_title(value: str) -> str:
    """Conservative exact title normalization (reuses `normalize_app_name`)."""
    return normalize_app_name(value)


def classify_window_surface_detail(
    *,
    ax_role: str = "",
    ax_subrole: str = "",
    bundle_id: str = "",
    activation_policy: str = "",
    ax_available: bool = True,
) -> WindowClassification:
    """Classify a macOS AX surface using documented attributes and exact bundle identity.

    Live-evidence priority (without relying on geometry or empty titles):
    1. Unavailable surfaces -> `unknown` (`ambiguous=True`).
    2. Missing `AXRole` and `AXSubrole` -> `unknown` (`ambiguous=True`).
    3. Explicit desktop (`AXDesktop` or Finder `AXScrollArea`) and explicit menu roles.
    4. Known `com.apple.MenuBarAgent` `AXWindow + AXDialog` menu strips -> `menu` / `menubar_surface`.
    5. Exact DROP companion (`ai.freefall.app`, `accessory`) `AXWindow + AXSystemDialog`
       overlays (`OverlayPanel` / `DrawPanel`) -> `helper_system` / `companion_overlay`.
    6. Sheets, dialogs (generic `AXDialog` / third-party `AXSystemDialog`), panels, helpers,
       and explicit `AXWindow + AXStandardWindow`.
    7. Missing `AXSubrole` on `AXWindow` or unrecognized roles -> `unknown` (`ambiguous=True`).
    """
    role = (ax_role or "").strip()
    sub = (ax_subrole or "").strip()
    raw_bid = (bundle_id or "").strip()
    bid = raw_bid.lower()
    pol = (activation_policy or "").strip().lower()

    def mk(cat: WindowCategory, *, subtype: str = "", rule: str, ambiguous: bool = False) -> WindowClassification:
        return WindowClassification(
            category=cat,
            subtype=subtype,
            rule=rule,
            ambiguous=ambiguous,
            observed_role=role,
            observed_subrole=sub,
            observed_bundle_id=raw_bid,
            observed_policy=pol,
        )

    if not ax_available:
        return mk("unknown", rule="ax_unavailable", ambiguous=True)
    if not role and not sub:
        return mk("unknown", rule="missing_ax_role_and_subrole", ambiguous=True)
    if role == "AXDesktop" or sub == "AXDesktop":
        return mk("desktop_surface", subtype="desktop", rule="explicit_ax_desktop")
    if bid == "com.apple.finder" and role == "AXScrollArea":
        return mk("desktop_surface", subtype="finder_desktop", rule="finder_desktop_scroll_area")
    if role in _MENU_ROLES or sub in _MENU_SUBROLES:
        return mk("menu", subtype="menu_surface", rule="explicit_ax_menu")
    # Live M2.6 evidence: MenuBarAgent reports its accessory menu-bar strips as AXWindow + AXDialog.
    if (
        bid in _MENUBAR_BUNDLE_IDS
        and pol in ("accessory", "prohibited", "")
        and role == "AXWindow"
        and sub == "AXDialog"
    ):
        return mk("menu", subtype="menubar_surface", rule="menubar_agent_system_menu")
    # Live M2.6 evidence: DROP's accessory OverlayPanel/DrawPanel expose AXWindow + AXSystemDialog.
    if bid in DROP_COMPANION_BUNDLE_IDS and pol == "accessory" and role == "AXWindow" and sub == "AXSystemDialog":
        return mk("helper_system", subtype="companion_overlay", rule="drop_companion_overlay")
    if role == "AXSheet" or sub == "AXSheet":
        return mk("sheet", subtype="sheet", rule="explicit_ax_sheet")
    if sub == "AXSystemDialog":
        return mk("dialog", subtype="system_dialog", rule="explicit_ax_system_dialog")
    if sub == "AXDialog":
        return mk("dialog", subtype="dialog", rule="explicit_ax_dialog")
    if sub == "AXSystemFloatingWindow":
        if pol in ("accessory", "prohibited") or bid in _SYSTEM_SURFACE_BUNDLE_IDS:
            return mk("helper_system", subtype="system_floating_window", rule="system_floating_window")
        return mk("utility_panel", subtype="system_floating_panel", rule="explicit_ax_system_floating_panel")
    if sub == "AXFloatingWindow" or role in _PANEL_ROLES:
        return mk("utility_panel", subtype="panel", rule="explicit_ax_panel")
    if (bid in _SYSTEM_SURFACE_BUNDLE_IDS or pol == "prohibited") and role in ("AXWindow", "AXGroup"):
        return mk("helper_system", subtype="system_helper", rule="system_agent_surface")
    if role == "AXWindow" and sub == "AXStandardWindow":
        return mk("standard_window", subtype="standard_window", rule="explicit_ax_standard_window")
    if role == "AXWindow" and not sub:
        return mk("unknown", rule="missing_ax_subrole", ambiguous=True)
    return mk("unknown", rule="unknown_ax_role_or_subrole", ambiguous=True)


def classify_window_surface(
    *,
    ax_role: str = "",
    ax_subrole: str = "",
    bundle_id: str = "",
    activation_policy: str = "",
    ax_available: bool = True,
) -> WindowCategory:
    """Backward-compatible wrapper returning only the canonical `WindowCategory`."""
    return classify_window_surface_detail(
        ax_role=ax_role,
        ax_subrole=ax_subrole,
        bundle_id=bundle_id,
        activation_policy=activation_policy,
        ax_available=ax_available,
    ).category


@dataclass(frozen=True)
class WindowSelectionResult:
    """Structured outcome of read-only semantic window matching."""

    status: SelectionStatus
    window: WindowInfo | None = None
    candidates: tuple[WindowInfo, ...] = ()
    reason: str = ""
    clarification_question: str = ""
    matched_by: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "window": self.window.to_dict() if self.window is not None else None,
            "candidates": [c.to_dict() for c in self.candidates],
            "reason": self.reason,
            "clarification_question": self.clarification_question,
            "matched_by": list(self.matched_by),
        }


def _matches_app_identity(win: WindowInfo, *, bundle_id: str, display_name: str) -> tuple[bool, list[str]]:
    by: list[str] = []
    if bundle_id:
        want = bundle_id.strip().lower()
        got = (win.bundle_id or "").strip().lower()
        if not got or got != want:
            return False, []
        by.append("bundle_id")
    if display_name:
        want_name = normalize_app_name(display_name)
        got_name = normalize_app_name(win.app_name or "")
        if not want_name or got_name != want_name:
            return False, []
        by.append("display_name")
    return True, by


def select_window(
    windows: Sequence[WindowInfo],
    *,
    window_id: str = "",
    bundle_id: str = "",
    display_name: str = "",
    title: str = "",
    role: str = "",
    subrole: str = "",
    category: str = "",
    subtype: str = "",
    prefer_focused: bool = False,
) -> WindowSelectionResult:
    """Read-only semantic window matcher respecting surface classification and provenance.

    Rules:
    - Never uses substring title matching and never selects unavailable placeholders.
    - Companion overlays, menus, desktop surfaces, and system helpers are never selected
      unless the caller explicitly requests `window_id`, `role`, `subrole`, `category`,
      or `subtype`.
    - Dialogs and sheets remain selectable when requested by explicit criteria or exact title.
    - Ambiguously classified `unknown` surfaces require explicit `window_id` or
      (`title` + `role`/`subrole`) evidence before selection.
    """
    wid = (window_id or "").strip()
    bid = (bundle_id or "").strip()
    name = (display_name or "").strip()
    ttl = (title or "").strip()
    want_role = (role or "").strip()
    want_sub = (subrole or "").strip()
    want_cat = (category or "").strip()
    want_subtype = (subtype or "").strip()

    if not any((wid, bid, name, ttl, want_role, want_sub, want_cat, want_subtype)):
        return WindowSelectionResult(
            status="clarification_required",
            reason="missing_selection_criteria",
            clarification_question="Which application or window do you mean?",
        )

    explicit_surface = bool(wid or want_role or want_sub or want_cat or want_subtype)
    explicit_unknown_ok = bool(wid or (ttl and (want_role or want_sub)))

    matched: list[WindowInfo] = []
    matched_by: list[str] = []
    excluded_non_doc: list[WindowInfo] = []
    norm_title = normalize_window_title(ttl) if ttl else ""

    for win in windows:
        criteria: list[str] = []
        if wid:
            if win.window_id != wid:
                continue
            criteria.append("window_id")
        ok_app, app_by = _matches_app_identity(win, bundle_id=bid, display_name=name)
        if not ok_app:
            continue
        criteria.extend(app_by)
        if ttl:
            if normalize_window_title(win.title or "") != norm_title:
                continue
            criteria.append("title")
        if want_role:
            if (win.ax_role or "").strip() != want_role:
                continue
            criteria.append("ax_role")
        if want_sub:
            if (win.ax_subrole or "").strip() != want_sub:
                continue
            criteria.append("ax_subrole")
        if want_cat:
            if win.surface_category != want_cat:
                continue
            criteria.append("surface_category")
        if want_subtype:
            if win.surface_subtype != want_subtype:
                continue
            criteria.append("surface_subtype")
        if (
            not explicit_surface
            and win.ax_available
            and (win.surface_category in _NON_DOCUMENT_CATEGORIES or win.surface_subtype == "companion_overlay")
        ):
            excluded_non_doc.append(win)
            continue
        matched.append(win)
        if not matched_by:
            matched_by = criteria

    if not matched:
        if excluded_non_doc:
            return WindowSelectionResult(
                status="not_found",
                candidates=tuple(excluded_non_doc),
                reason="non_document_surface_excluded",
            )
        return WindowSelectionResult(status="not_found", reason="window_not_found")

    accessible = [w for w in matched if w.ax_available]
    incomplete = [w for w in matched if not w.ax_available]

    if not accessible:
        return WindowSelectionResult(
            status="incomplete_ax",
            candidates=tuple(incomplete),
            reason="ax_incomplete",
            matched_by=tuple(matched_by),
        )

    distinct_apps = {w.process_key for w in accessible}
    if not wid and not bid and name and len(distinct_apps) > 1:
        return WindowSelectionResult(
            status="clarification_required",
            candidates=tuple(accessible + incomplete),
            reason="ambiguous_application",
            clarification_question="Multiple windows match your request. Which one do you mean?",
            matched_by=tuple(matched_by),
        )

    # Ambiguously classified unknown surfaces require explicit evidence before selection.
    if (
        len(accessible) == 1
        and not incomplete
        and accessible[0].surface_category == "unknown"
        and accessible[0].classification_ambiguous
        and not explicit_unknown_ok
    ):
        return WindowSelectionResult(
            status="clarification_required",
            candidates=(accessible[0],),
            reason="unknown_surface_requires_explicit_evidence",
            clarification_question="This window's Accessibility classification is ambiguous. Which window do you mean?",
            matched_by=tuple(matched_by),
        )

    if len(accessible) == 1 and not incomplete:
        return WindowSelectionResult(
            status="selected",
            window=accessible[0],
            candidates=(accessible[0],),
            reason="exact_match",
            matched_by=tuple(matched_by),
        )

    if incomplete and len(accessible) == 1:
        return WindowSelectionResult(
            status="clarification_required",
            candidates=tuple(accessible + incomplete),
            reason="ambiguous_with_incomplete_ax",
            clarification_question="Multiple windows match your request. Which one do you mean?",
            matched_by=tuple(matched_by),
        )

    if prefer_focused:
        focused = [w for w in accessible if w.focused]
        if len(focused) == 1 and not incomplete:
            if (
                focused[0].surface_category == "unknown"
                and focused[0].classification_ambiguous
                and not explicit_unknown_ok
            ):
                return WindowSelectionResult(
                    status="clarification_required",
                    candidates=tuple(accessible),
                    reason="unknown_surface_requires_explicit_evidence",
                    clarification_question="This window's Accessibility classification is ambiguous. Which window do you mean?",
                    matched_by=tuple(matched_by),
                )
            return WindowSelectionResult(
                status="selected",
                window=focused[0],
                candidates=tuple(accessible),
                reason="focused_match",
                matched_by=tuple(matched_by + ["focused"]),
            )

    return WindowSelectionResult(
        status="clarification_required",
        candidates=tuple(accessible + incomplete),
        reason="ambiguous_window",
        clarification_question="Multiple windows match your request. Which one do you mean?",
        matched_by=tuple(matched_by),
    )


__all__ = [
    "DROP_COMPANION_BUNDLE_IDS",
    "SelectionStatus",
    "WindowClassification",
    "WindowSelectionResult",
    "classify_window_surface",
    "classify_window_surface_detail",
    "normalize_window_title",
    "select_window",
]
