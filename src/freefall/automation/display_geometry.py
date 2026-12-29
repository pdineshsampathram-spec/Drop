"""Native macOS display geometry provider (`NSScreen`) with AppKit-to-AX coordinate conversion.

Safety invariants:
- Disabled by default (`enabled=False`): never imports `AppKit` and never queries
  real displays unless explicitly enabled.
- Lazy framework import + injectable `screens_fn` for 100% offline testing.
- Uses `visibleFrame` directly as the usable working area (does NOT subtract
  menu bar or Dock insets twice!).
- Converts AppKit bottom-left global coordinates (anchored at the primary `(0, 0)`
  display height `P_h`) into macOS Accessibility / Quartz top-left coordinates:
      ax_x = appkit_x
      ax_y = P_h - (appkit_y + appkit_h)
- Never invents dimensions; rejects missing, non-finite, negative, or inconsistent bounds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

from .targeting import DisplayGeometry
from .tools.backends import WindowInfo


def _finite(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        return None
    return float(val)


def _rect_tuple(raw: Any) -> tuple[float, float, float, float] | None:
    """Extract `(x, y, width, height)` from NSRect-like objects or 4-tuples."""
    try:
        if hasattr(raw, "origin") and hasattr(raw, "size"):
            x = _finite(raw.origin.x)
            y = _finite(raw.origin.y)
            w = _finite(raw.size.width)
            h = _finite(raw.size.height)
        elif isinstance(raw, (list, tuple)) and len(raw) == 4:
            x, y, w, h = (_finite(v) for v in raw)
        else:
            return None
    except Exception:
        return None
    if None in (x, y, w, h) or w <= 0 or h <= 0:  # type: ignore[operator]
        return None
    return x, y, w, h  # type: ignore[return-value]


def appkit_rect_to_ax(
    rect: tuple[float, float, float, float],
    *,
    primary_display_height: float,
) -> tuple[int, int, int, int] | None:
    """Convert an AppKit global rect `(x, y, w, h)` (bottom-left origin) to AX (top-left origin).

    Uses the **primary** `(0, 0)` display height `P_h` (NOT `NSScreen.mainScreen()`,
    which follows the key window).
    """
    ph = _finite(primary_display_height)
    if ph is None or ph <= 0:
        return None
    x, y, w, h = (_finite(v) for v in rect)
    if None in (x, y, w, h) or w <= 0 or h <= 0:  # type: ignore[operator]
        return None
    assert x is not None and y is not None and w is not None and h is not None
    ax_x = int(round(x))
    ax_y = int(round(ph - (y + h)))
    return ax_x, ax_y, int(round(w)), int(round(h))


@dataclass(frozen=True)
class NativeDisplayInfo:
    """Normalized display record preserving both AppKit and AX coordinate frames."""

    display_id: str
    is_primary: bool
    backing_scale_factor: float
    appkit_frame: tuple[int, int, int, int]
    appkit_visible_frame: tuple[int, int, int, int]
    ax_frame: tuple[int, int, int, int]
    ax_visible_frame: tuple[int, int, int, int]
    menu_bar_height: int
    dock_left: int
    dock_right: int
    dock_bottom: int

    def to_usable_display_geometry(self) -> DisplayGeometry:
        """Return `DisplayGeometry` anchored directly at `ax_visible_frame` (no double subtraction!)."""
        vx, vy, vw, vh = self.ax_visible_frame
        return DisplayGeometry(
            x=vx,
            y=vy,
            width=vw,
            height=vh,
            menu_bar_height=0,
            dock_left=0,
            dock_right=0,
            dock_bottom=0,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "display_id": self.display_id,
            "is_primary": self.is_primary,
            "backing_scale_factor": self.backing_scale_factor,
            "appkit_frame": list(self.appkit_frame),
            "appkit_visible_frame": list(self.appkit_visible_frame),
            "ax_frame": list(self.ax_frame),
            "ax_visible_frame": list(self.ax_visible_frame),
            "menu_bar_height": self.menu_bar_height,
            "dock_left": self.dock_left,
            "dock_right": self.dock_right,
            "dock_bottom": self.dock_bottom,
        }


class NativeMacDisplayGeometryProvider:
    """`DisplayGeometryProvider` backed by macOS `NSScreen` (disabled by default)."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        screens_fn: Callable[[], list[Any]] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self._screens_fn = screens_fn

    def _raw_screens(self) -> list[Any]:
        if not self.enabled:
            return []
        if self._screens_fn is not None:
            try:
                raw = self._screens_fn()
                return list(raw) if raw is not None else []
            except Exception:
                return []
        try:
            from AppKit import NSScreen

            raw = NSScreen.screens()
            return list(raw) if raw is not None else []
        except Exception:
            return []

    def _extract_display_id(self, screen: Any, index: int) -> str:
        try:
            desc = screen.deviceDescription()
            if desc is not None:
                val = desc.get("NSScreenNumber") if hasattr(desc, "get") else None
                if val is None and callable(getattr(desc, "objectForKey_", None)):
                    val = desc.objectForKey_("NSScreenNumber")
                if val is not None and not isinstance(val, bool):
                    return str(val).strip()
        except Exception:
            pass
        return f"screen:{index}"

    def list_displays(self) -> tuple[NativeDisplayInfo, ...]:
        """Return validated displays with AppKit and AX rects (empty when disabled/invalid)."""
        raw_screens = self._raw_screens()
        if not raw_screens:
            return ()

        parsed: list[tuple[int, Any, tuple[float, float, float, float], tuple[float, float, float, float], float]] = []
        primary_height: float | None = None

        for idx, scr in enumerate(raw_screens):
            try:
                fr = _rect_tuple(scr.frame())
                vf = _rect_tuple(scr.visibleFrame())
                scale_raw = scr.backingScaleFactor() if callable(getattr(scr, "backingScaleFactor", None)) else 1.0
                scale = _finite(scale_raw)
            except Exception:
                continue
            if fr is None or vf is None or scale is None or scale <= 0:
                continue
            fx, fy, fw, fh = fr
            vx, vy, vw, vh = vf
            # Visible frame must sit inside display frame (tiny float epsilon allowed).
            eps = 1e-3
            if vx < fx - eps or vy < fy - eps or (vx + vw) > (fx + fw) + eps or (vy + vh) > (fy + fh) + eps:
                continue
            if abs(fx) < eps and abs(fy) < eps:
                primary_height = fh
            parsed.append((idx, scr, fr, vf, scale))

        if not parsed:
            return ()
        # Never guess primary height from an unrelated secondary display if `(0, 0)` screen is missing.
        if primary_height is None:
            return ()

        out: list[NativeDisplayInfo] = []
        for idx, scr, fr, vf, scale in parsed:
            ax_fr = appkit_rect_to_ax(fr, primary_display_height=primary_height)
            ax_vf = appkit_rect_to_ax(vf, primary_display_height=primary_height)
            if ax_fr is None or ax_vf is None:
                continue
            fx, fy, fw, fh = fr
            vx, vy, vw, vh = vf
            is_primary = abs(fx) < 1e-3 and abs(fy) < 1e-3
            # Derive diagnostic insets without double-subtracting them from `ax_visible_frame`.
            menu_h = max(0, int(round((fy + fh) - (vy + vh))))
            dock_l = max(0, int(round(vx - fx)))
            dock_r = max(0, int(round((fx + fw) - (vx + vw))))
            dock_b = max(0, int(round(vy - fy)))
            out.append(
                NativeDisplayInfo(
                    display_id=self._extract_display_id(scr, idx),
                    is_primary=is_primary,
                    backing_scale_factor=scale,
                    appkit_frame=(int(round(fx)), int(round(fy)), int(round(fw)), int(round(fh))),
                    appkit_visible_frame=(int(round(vx)), int(round(vy)), int(round(vw)), int(round(vh))),
                    ax_frame=ax_fr,
                    ax_visible_frame=ax_vf,
                    menu_bar_height=menu_h,
                    dock_left=dock_l,
                    dock_right=dock_r,
                    dock_bottom=dock_b,
                )
            )
        return tuple(out)

    def get_primary_display(self) -> DisplayGeometry | None:
        """Return usable AX `DisplayGeometry` for the primary `(0, 0)` display, or `None`."""
        displays = self.list_displays()
        primary = next((d for d in displays if d.is_primary), None)
        if primary is None:
            return None
        geom = primary.to_usable_display_geometry()
        return geom if geom.is_valid() else None

    def resolve_display_for_window(self, win: WindowInfo) -> tuple[DisplayGeometry | None, str]:
        """Resolve usable display geometry for `win`, surfacing multi-display ambiguity cleanly."""
        displays = self.list_displays()
        if not displays:
            return None, "missing_display_geometry"
        if len(displays) == 1:
            geom = displays[0].to_usable_display_geometry()
            return (geom, "") if geom.is_valid() else (None, "invalid_geometry")
        if not win.ax_available or win.width <= 0 or win.height <= 0:
            return None, "ambiguous_display"

        wx1, wy1 = win.x, win.y
        wx2, wy2 = win.x + win.width, win.y + win.height
        overlapping: list[NativeDisplayInfo] = []
        for d in displays:
            dx, dy, dw, dh = d.ax_frame
            if wx1 < dx + dw and wx2 > dx and wy1 < dy + dh and wy2 > dy:
                overlapping.append(d)
        if len(overlapping) == 1:
            geom = overlapping[0].to_usable_display_geometry()
            return (geom, "") if geom.is_valid() else (None, "invalid_geometry")
        return None, "ambiguous_display"


__all__ = [
    "NativeDisplayInfo",
    "NativeMacDisplayGeometryProvider",
    "appkit_rect_to_ax",
]
