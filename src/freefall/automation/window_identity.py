"""Stable runtime macOS window identity and public CGWindowID-to-AX correlation (M2.8.3).

SDK findings (verified against macOS CommandLineTools SDK headers):
- `_AXUIElementGetWindow` appears ONLY in `.tbd` linker stubs, NOT in public `.h` headers.
  It is a private SPI and is intentionally NOT used here.
- `AXWindowNumber` does NOT exist in public `AXAttributeConstants.h`.
- `kAXIdentifierAttribute` (`"AXIdentifier"`) IS public and documented, though apps may
  omit or duplicate it — used only when non-empty and unique per process.
- Public `CGWindowListCopyWindowInfo` (`CoreGraphics/CGWindow.h`) exposes `kCGWindowNumber`,
  `kCGWindowOwnerPID`, `kCGWindowBounds`, `kCGWindowLayer`, `kCGWindowName`, `kCGWindowIsOnscreen`,
  and `kCGWindowAlpha`, with NO guaranteed public 1:1 bridge from `AXUIElementRef`.

Therefore correlation is strictly bijective and conservative:
- Never guesses when multiple CG records or AX windows match (duplicate titles / bounds).
- Never treats an `AXWindows` enumeration index as a durable actionable identity.
- Marks all runtime identities `runtime_only=True` (paired with `bundle_id` and `pid`).
- Never persists raw `AXUIElement` references.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Literal, Protocol, runtime_checkable

from .tools.apps import normalize_app_name

IdentitySource = Literal[
    "cg_window_id_correlated",
    "ax_identifier",
    "semantic",
    "enumeration_index",
    "unavailable",
]
IdentityConfidence = Literal["high", "medium", "low", "none"]
OnScreenState = Literal["onscreen", "offscreen", "unknown"]

_CORRELATABLE_CATEGORIES: frozenset[str] = frozenset({"standard_window", "dialog", "sheet", "utility_panel"})


@dataclass(frozen=True)
class CGWindowRecord:
    """Sanitized public CoreGraphics window-list row (`kCGWindow*` keys)."""

    window_number: int
    owner_pid: int
    x: int
    y: int
    width: int
    height: int
    layer: int = 0
    name: str = ""
    is_onscreen: bool = False
    alpha: float = 1.0
    onscreen_state: OnScreenState = "unknown"


def _finite_int(val: Any) -> int | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        return None
    return int(round(val))


def parse_cg_window_records(
    raw_rows: Any,
    *,
    onscreen_window_ids: set[int] | frozenset[int] | None = None,
) -> tuple[CGWindowRecord, ...]:
    """Parse public `CGWindowListCopyWindowInfo` dictionaries safely (zero private keys)."""
    if not raw_rows or isinstance(raw_rows, (str, bytes, dict)):
        return ()
    out: list[CGWindowRecord] = []
    for row in raw_rows:
        if not isinstance(row, dict) and not callable(getattr(row, "get", None)):
            continue
        wnum = _finite_int(row.get("kCGWindowNumber"))
        pid = _finite_int(row.get("kCGWindowOwnerPID"))
        layer = _finite_int(row.get("kCGWindowLayer"))
        bounds = row.get("kCGWindowBounds")
        if wnum is None or wnum <= 0 or pid is None or pid <= 0 or layer is None:
            continue
        if not isinstance(bounds, dict) and not callable(getattr(bounds, "get", None)):
            continue
        bx = _finite_int(bounds.get("X"))
        by = _finite_int(bounds.get("Y"))
        bw = _finite_int(bounds.get("Width"))
        bh = _finite_int(bounds.get("Height"))
        if None in (bx, by, bw, bh) or bw <= 0 or bh <= 0:  # type: ignore[operator]
            continue
        raw_name = row.get("kCGWindowName")
        name = raw_name if isinstance(raw_name, str) else ""
        raw_on = row.get("kCGWindowIsOnscreen")
        onscreen_state: OnScreenState
        if onscreen_window_ids is not None:
            onscreen_state = "onscreen" if wnum in onscreen_window_ids else "offscreen"
        elif isinstance(raw_on, bool):
            onscreen_state = "onscreen" if raw_on else "offscreen"
        else:
            onscreen_state = "unknown"
        is_on = onscreen_state == "onscreen"
        raw_alpha = row.get("kCGWindowAlpha")
        alpha = (
            float(raw_alpha)
            if isinstance(raw_alpha, (int, float)) and not isinstance(raw_alpha, bool) and math.isfinite(raw_alpha)
            else 1.0
        )
        out.append(
            CGWindowRecord(
                window_number=wnum,
                owner_pid=pid,
                x=bx,  # type: ignore[arg-type]
                y=by,  # type: ignore[arg-type]
                width=bw,  # type: ignore[arg-type]
                height=bh,  # type: ignore[arg-type]
                layer=layer,
                name=name,
                is_onscreen=is_on,
                alpha=alpha,
                onscreen_state=onscreen_state,
            )
        )
    return tuple(out)


@runtime_checkable
class CGWindowListProvider(Protocol):
    def list_cg_windows(self, *, owner_pid: int | None = None) -> tuple[CGWindowRecord, ...]: ...


class NativeCGWindowListProvider:
    """Public `CGWindowListCopyWindowInfo` provider (disabled by default; lazy Quartz import)."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        list_fn: Callable[[], Any] | None = None,
        onscreen_list_fn: Callable[[], Any] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self._list_fn = list_fn
        self._onscreen_list_fn = onscreen_list_fn

    def list_onscreen_window_ids(self) -> frozenset[int] | None:
        """Return active-Space on-screen `CGWindowID` set, or `None` when indeterminate."""
        if not self.enabled:
            return None
        raw_on: Any
        if self._onscreen_list_fn is not None:
            try:
                raw_on = self._onscreen_list_fn()
            except Exception:
                return None
        elif self._list_fn is not None:
            return None
        else:
            try:
                import Quartz

                opts = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
                raw_on = Quartz.CGWindowListCopyWindowInfo(opts, Quartz.kCGNullWindowID)
            except Exception:
                return None
        if raw_on is None or isinstance(raw_on, (str, bytes, dict)):
            return None
        ids: set[int] = set()
        for row in raw_on:
            if not isinstance(row, dict) and not callable(getattr(row, "get", None)):
                continue
            wnum = _finite_int(row.get("kCGWindowNumber"))
            if wnum is not None and wnum > 0:
                ids.add(wnum)
        return frozenset(ids)

    def list_cg_windows(self, *, owner_pid: int | None = None) -> tuple[CGWindowRecord, ...]:
        if not self.enabled:
            return ()
        raw: Any
        if self._list_fn is not None:
            try:
                raw = self._list_fn()
            except Exception:
                return ()
        else:
            try:
                import Quartz

                opts = Quartz.kCGWindowListOptionAll | Quartz.kCGWindowListExcludeDesktopElements
                raw = Quartz.CGWindowListCopyWindowInfo(opts, Quartz.kCGNullWindowID)
            except Exception:
                return ()
        onscreen_ids = self.list_onscreen_window_ids()
        records = parse_cg_window_records(raw, onscreen_window_ids=onscreen_ids)
        if owner_pid is not None:
            return tuple(r for r in records if r.owner_pid == owner_pid)
        return records


@dataclass(frozen=True)
class WindowIdentity:
    """Typed runtime window identity separating durable runtime IDs from array indices."""

    bundle_id: str
    pid: int | None
    native_window_id: str = ""
    cg_window_id: int | None = None
    ax_identifier: str = ""
    enumeration_index: int | None = None
    identity_source: IdentitySource = "enumeration_index"
    identity_confidence: IdentityConfidence = "low"
    identity_ambiguous: bool = False
    runtime_only: bool = True
    correlation_basis: tuple[str, ...] = ()
    correlation_error: str = ""

    @property
    def has_stable_runtime_id(self) -> bool:
        return (
            bool(self.native_window_id)
            and not self.identity_ambiguous
            and self.identity_source in ("cg_window_id_correlated", "ax_identifier")
            and self.pid is not None
            and self.pid > 0
        )

    @property
    def runtime_key(self) -> str:
        """Stable key for the lifetime of this process, or `""` when only index-identified."""
        if not self.has_stable_runtime_id:
            return ""
        prefix = self.bundle_id.strip() or f"pid:{self.pid}"
        if self.identity_source == "cg_window_id_correlated" and self.cg_window_id is not None:
            return f"{prefix}:{self.pid}:cg:{self.cg_window_id}"
        return f"{prefix}:{self.pid}:axid:{self.ax_identifier}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "pid": self.pid,
            "native_window_id": self.native_window_id,
            "cg_window_id": self.cg_window_id,
            "ax_identifier": self.ax_identifier,
            "enumeration_index": self.enumeration_index,
            "identity_source": self.identity_source,
            "identity_confidence": self.identity_confidence,
            "identity_ambiguous": self.identity_ambiguous,
            "runtime_only": self.runtime_only,
            "runtime_key": self.runtime_key,
            "has_stable_runtime_id": self.has_stable_runtime_id,
            "correlation_basis": list(self.correlation_basis),
            "correlation_error": self.correlation_error,
        }


@dataclass(frozen=True)
class AXWindowCandidate:
    """Minimal AX snapshot metadata used for deterministic CGWindowID/AXIdentifier correlation."""

    enumeration_index: int
    x: int
    y: int
    width: int
    height: int
    title: str = ""
    ax_identifier: str = ""
    surface_category: str = "unknown"
    ax_available: bool = True


def _bounds_match(ax: AXWindowCandidate, cg: CGWindowRecord, tolerance_px: int) -> bool:
    return (
        abs(ax.x - cg.x) <= tolerance_px
        and abs(ax.y - cg.y) <= tolerance_px
        and abs(ax.width - cg.width) <= tolerance_px
        and abs(ax.height - cg.height) <= tolerance_px
    )


def correlate_ax_windows_with_cg(
    *,
    bundle_id: str,
    pid: int | None,
    ax_items: list[AXWindowCandidate] | tuple[AXWindowCandidate, ...],
    cg_records: list[CGWindowRecord] | tuple[CGWindowRecord, ...] = (),
    bounds_tolerance_px: int = 2,
) -> dict[int, WindowIdentity]:
    """Correlate one process's exposed AX windows to public CGWindowIDs or unique AXIdentifiers.

    Enforces strict bijective matching: duplicates or ambiguous overlaps fail closed
    (`identity_ambiguous=True`, `native_window_id=""`, never guessed).
    """
    tol = max(0, int(bounds_tolerance_px))
    if not ax_items:
        return {}

    # 1. Detect duplicate AXIdentifiers within this process.
    axid_counts: dict[str, int] = {}
    for item in ax_items:
        aid = item.ax_identifier.strip()
        if aid:
            axid_counts[aid] = axid_counts.get(aid, 0) + 1

    # 2. Prepare layer-0 CG records for this PID; reject duplicate CG window numbers.
    pid_cg = [
        r
        for r in cg_records
        if pid is not None and r.owner_pid == pid and r.layer == 0 and r.width > 0 and r.height > 0
    ]
    cg_num_counts: dict[int, int] = {}
    for r in pid_cg:
        cg_num_counts[r.window_number] = cg_num_counts.get(r.window_number, 0) + 1
    dup_cg_nums = {num for num, count in cg_num_counts.items() if count > 1}

    # 3. Compute candidate matches between correlatable AX items and valid layer-0 CG records.
    ax_to_cgs: dict[int, list[CGWindowRecord]] = {}
    cg_to_axs: dict[int, list[int]] = {}
    ambiguous_ax: dict[int, str] = {}

    for item in ax_items:
        if not item.ax_available or item.surface_category not in _CORRELATABLE_CATEGORIES:
            continue
        if item.width <= 0 or item.height <= 0:
            continue
        norm_ax_title = normalize_app_name(item.title) if item.title else ""
        matched: list[CGWindowRecord] = []
        for rec in pid_cg:
            if not _bounds_match(item, rec, tol):
                continue
            norm_cg_name = normalize_app_name(rec.name) if rec.name else ""
            # If both titles exist and disagree, do not pair them.
            if norm_ax_title and norm_cg_name and norm_ax_title != norm_cg_name:
                continue
            if rec.window_number in dup_cg_nums:
                ambiguous_ax[item.enumeration_index] = "duplicate_native_window_id"
                continue
            matched.append(rec)
        if matched:
            ax_to_cgs[item.enumeration_index] = matched
            for rec in matched:
                cg_to_axs.setdefault(rec.window_number, []).append(item.enumeration_index)

    # 4. Build strict bijective identities.
    result: dict[int, WindowIdentity] = {}
    for item in ax_items:
        idx = item.enumeration_index
        aid = item.ax_identifier.strip()
        if not item.ax_available:
            result[idx] = WindowIdentity(
                bundle_id=bundle_id,
                pid=pid,
                enumeration_index=idx,
                identity_source="unavailable",
                identity_confidence="none",
                identity_ambiguous=True,
                correlation_error="ax_unavailable",
            )
            continue

        cgs = ax_to_cgs.get(idx, [])
        if idx in ambiguous_ax:
            result[idx] = WindowIdentity(
                bundle_id=bundle_id,
                pid=pid,
                ax_identifier=aid,
                enumeration_index=idx,
                identity_source="enumeration_index",
                identity_confidence="none",
                identity_ambiguous=True,
                correlation_error=ambiguous_ax[idx],
            )
            continue
        if len(cgs) == 1:
            rec = cgs[0]
            if len(cg_to_axs.get(rec.window_number, [])) == 1:
                basis = ["pid", "layer_0", "bounds"]
                if item.title and rec.name:
                    basis.append("title")
                result[idx] = WindowIdentity(
                    bundle_id=bundle_id,
                    pid=pid,
                    native_window_id=str(rec.window_number),
                    cg_window_id=rec.window_number,
                    ax_identifier=aid,
                    enumeration_index=idx,
                    identity_source="cg_window_id_correlated",
                    identity_confidence="high",
                    identity_ambiguous=False,
                    correlation_basis=tuple(basis),
                )
                continue
            # Multiple AX windows matched the same CGWindowID (duplicate titles/identical geometry!).
            result[idx] = WindowIdentity(
                bundle_id=bundle_id,
                pid=pid,
                ax_identifier=aid,
                enumeration_index=idx,
                identity_source="enumeration_index",
                identity_confidence="none",
                identity_ambiguous=True,
                correlation_error="cg_correlation_ambiguous",
            )
            continue
        if len(cgs) > 1:
            result[idx] = WindowIdentity(
                bundle_id=bundle_id,
                pid=pid,
                ax_identifier=aid,
                enumeration_index=idx,
                identity_source="enumeration_index",
                identity_confidence="none",
                identity_ambiguous=True,
                correlation_error="cg_correlation_ambiguous",
            )
            continue

        # Fallback: unique documented AXIdentifier within this process.
        if aid:
            if axid_counts.get(aid, 0) == 1:
                result[idx] = WindowIdentity(
                    bundle_id=bundle_id,
                    pid=pid,
                    native_window_id=aid,
                    ax_identifier=aid,
                    enumeration_index=idx,
                    identity_source="ax_identifier",
                    identity_confidence="medium",
                    identity_ambiguous=False,
                    correlation_basis=("pid", "ax_identifier_unique"),
                )
                continue
            result[idx] = WindowIdentity(
                bundle_id=bundle_id,
                pid=pid,
                ax_identifier=aid,
                enumeration_index=idx,
                identity_source="enumeration_index",
                identity_confidence="none",
                identity_ambiguous=True,
                correlation_error="duplicate_native_window_id",
            )
            continue

        # Last resort: unstable index-only diagnostic entry (NOT actionable for live mutations!).
        result[idx] = WindowIdentity(
            bundle_id=bundle_id,
            pid=pid,
            enumeration_index=idx,
            identity_source="enumeration_index",
            identity_confidence="low",
            identity_ambiguous=False,
            correlation_basis=("enumeration_index_only",),
        )
    return result


def validate_mutation_identity(
    expected: WindowIdentity,
    current_win: Any,
    *,
    expected_role: str = "",
    expected_subrole: str = "",
    expected_category: str = "",
) -> tuple[bool, str]:
    """Fail-closed mutation-time identity revalidation (never authorizes index-only matches)."""
    if current_win is None or not getattr(current_win, "ax_available", False):
        return False, "ax_unavailable"
    cur_bid = (getattr(current_win, "bundle_id", "") or "").strip()
    cur_pid = getattr(current_win, "pid", None)
    if expected.bundle_id and cur_bid.lower() != expected.bundle_id.strip().lower():
        return False, "stale_target"
    if expected.pid is None or expected.pid <= 0 or cur_pid != expected.pid:
        return False, "stale_process_id"
    if not expected.has_stable_runtime_id:
        if expected.identity_ambiguous:
            return False, expected.correlation_error or "ambiguous_window_identity"
        return False, "enumeration_index_only_rejected"
    if getattr(current_win, "identity_ambiguous", False):
        return False, "ambiguous_window_identity"
    cur_native = (getattr(current_win, "native_window_id", "") or "").strip()
    cur_src = (getattr(current_win, "identity_source", "") or "").strip()
    if not cur_native:
        return False, "missing_native_window_identity"
    if cur_native != expected.native_window_id or cur_src != expected.identity_source:
        return False, "native_window_id_mismatch"
    if expected.cg_window_id is not None and getattr(current_win, "cg_window_id", None) != expected.cg_window_id:
        return False, "native_window_id_mismatch"
    if expected_role and (getattr(current_win, "ax_role", "") or "").strip() != expected_role:
        return False, "identity_mismatch"
    if expected_subrole and (getattr(current_win, "ax_subrole", "") or "").strip() != expected_subrole:
        return False, "identity_mismatch"
    if expected_category and (getattr(current_win, "surface_category", "") or "").strip() != expected_category:
        return False, "identity_mismatch"
    return True, "ok"


__all__ = [
    "AXWindowCandidate",
    "CGWindowListProvider",
    "CGWindowRecord",
    "IdentityConfidence",
    "IdentitySource",
    "NativeCGWindowListProvider",
    "OnScreenState",
    "WindowIdentity",
    "correlate_ax_windows_with_cg",
    "parse_cg_window_records",
    "validate_mutation_identity",
]
