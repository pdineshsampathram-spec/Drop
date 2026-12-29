"""Visual coordinate intelligence, structured inventory parsing, and AX grounding.

Design principles (Stage 14.3.7):
- Canonical DROP bounding-box order is always ``[x1, y1, x2, y2]``.
- Provider-specific coordinate orders are kept separate and never assumed:
  Gemini returns ``box_2d`` in ``[y1, x1, y2, x2]`` order on a ``0..1000`` grid
  (confirmed in the Stage 14.3.6 live test). Unknown providers fail closed unless
  a known format is explicitly declared.
- Coordinate spaces are strictly typed and distinguished:
  ``norm1000_xyxy``, ``viewport_px_xyxy``, ``display_px_xyxy``, and
  ``screen_pt_xyxy`` (Quartz global points, Y down, Retina-scaled via
  ``DisplayGeometry``).
- Transforms never guess Retina scaling, browser chrome, or viewport origin:
  missing or unmeasured metadata raises ``CoordinateTransformError``.
- Model-generated coordinates NEVER directly authorize clicks. Grounding
  requires fresh frame-sequence validation, adequate confidence, non-truncated
  output, and a unique, unambiguous, enabled, non-secure Accessibility match;
  ``SafetyGate`` and ``WireGate`` always remain authoritative.
- Original model response text is preserved verbatim for diagnostics; raw
  screenshots or image bytes are never stored here.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Literal

from .elements import SECURE_ROLES, ElementTable
from .types import DisplayGeometry

GRID_MIN = 0.0
GRID_MAX = 1000.0
MIN_GROUNDING_CONFIDENCE = 0.70
MIN_AX_IOU = 0.30
AMBIGUITY_IOU_MARGIN = 0.15
MIN_TOGGLE_CONTAINMENT = 0.85
MAX_TOGGLE_ROW_HEIGHT_PX = 96.0
MAX_TOGGLE_ROW_HEIGHT_RATIO = 4.5
MIN_TOGGLE_HEIGHT_FRACTION = 0.20
VISUAL_INVENTORY_MIN_MAX_TOKENS = 512
VISUAL_INVENTORY_MAX_MAX_TOKENS = 4096

_TOGGLE_VISUAL_TYPES: dict[str, frozenset[str]] = {
    "AXCheckBox": frozenset({"checkbox", "check", "check box", "toggle", "switch"}),
    "AXRadioButton": frozenset({"radio", "radiobutton", "radio_button", "radio button"}),
}
_LABEL_NORM_RE = re.compile(r"[^a-z0-9\u0c00-\u0c7f]+", re.I)

CoordinateFormat = Literal[
    "norm1000_xyxy",
    "norm1000_yxyx",
    "viewport_px_xyxy",
    "display_px_xyxy",
    "screen_pt_xyxy",
]
BoxOrder = Literal["xyxy", "yxyx"]

_CANONICAL_FORMATS = frozenset({"norm1000_xyxy", "viewport_px_xyxy", "display_px_xyxy", "screen_pt_xyxy"})
_DECLARED_INPUT_FORMATS = frozenset({"norm1000_xyxy", "norm1000_yxyx"})
_GEMINI_VENDORS = frozenset({"gemini", "google"})
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.S | re.I)


class CoordinateError(ValueError):
    """Base error for invalid or malformed visual coordinates."""


class CoordinateTransformError(CoordinateError):
    """Raised when a coordinate transform lacks required measured metadata or exits bounds."""


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _require_finite_number(value: Any, name: str) -> float:
    if not _is_finite_number(value):
        raise CoordinateError(f"{name} must be a finite number, got {type(value).__name__}")
    return float(value)


def _require_positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise CoordinateTransformError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_quad(raw: Any, label: str) -> tuple[float, float, float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise CoordinateError(f"{label} must be a 4-element numeric sequence")
    return tuple(_require_finite_number(v, f"{label}[{i}]") for i, v in enumerate(raw))  # type: ignore[return-value]


@dataclass(frozen=True)
class BoundingBox:
    """Canonical ``[x1, y1, x2, y2]`` rectangle with an explicit coordinate space."""

    x1: float
    y1: float
    x2: float
    y2: float
    coord_format: CoordinateFormat

    def __post_init__(self) -> None:
        if self.coord_format not in _CANONICAL_FORMATS:
            raise CoordinateError(f"BoundingBox requires a canonical coordinate format, got {self.coord_format!r}")
        for name, val in (("x1", self.x1), ("y1", self.y1), ("x2", self.x2), ("y2", self.y2)):
            _require_finite_number(val, name)
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise CoordinateError(
                f"BoundingBox is reversed or degenerate: [{self.x1}, {self.y1}, {self.x2}, {self.y2}]"
            )
        if self.coord_format == "norm1000_xyxy":
            if self.x1 < GRID_MIN or self.y1 < GRID_MIN or self.x2 > GRID_MAX or self.y2 > GRID_MAX:
                raise CoordinateError(
                    f"norm1000_xyxy box out of [0, 1000] bounds: [{self.x1}, {self.y1}, {self.x2}, {self.y2}]"
                )

    def as_list(self) -> list[float]:
        return [round(self.x1, 3), round(self.y1, 3), round(self.x2, 3), round(self.y2, 3)]

    def width(self) -> float:
        return self.x2 - self.x1

    def height(self) -> float:
        return self.y2 - self.y1

    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def iou(self, other: BoundingBox) -> float:
        """Intersection-over-union between two boxes in the SAME coordinate space."""
        if self.coord_format != other.coord_format:
            raise CoordinateTransformError(
                f"cannot compute IoU across different spaces: {self.coord_format} vs {other.coord_format}"
            )
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        union = self.area() + other.area() - inter
        return inter / union if union > 0.0 else 0.0


@dataclass(frozen=True)
class ViewportGeometry:
    """Measured browser content viewport inside a captured display frame (frame pixels).

    ``measured`` must be ``True``; DROP refuses guessed browser-chrome offsets.
    """

    origin_x_px: float
    origin_y_px: float
    width_px: float
    height_px: float
    measured: bool
    source: str

    def __post_init__(self) -> None:
        if self.measured is not True:
            raise CoordinateTransformError("viewport geometry must be measured; guessed offsets are disallowed")
        if not isinstance(self.source, str) or not self.source.strip():
            raise CoordinateTransformError("viewport geometry requires a non-empty measurement source")
        for name, val in (
            ("origin_x_px", self.origin_x_px),
            ("origin_y_px", self.origin_y_px),
            ("width_px", self.width_px),
            ("height_px", self.height_px),
        ):
            _require_finite_number(val, name)
        if self.origin_x_px < 0 or self.origin_y_px < 0:
            raise CoordinateTransformError("viewport origin pixels cannot be negative")
        if self.width_px <= 0 or self.height_px <= 0:
            raise CoordinateTransformError("viewport dimensions must be positive")

    @classmethod
    def from_chrome_offsets(
        cls,
        frame_width: int,
        frame_height: int,
        *,
        top_chrome_px: float,
        left_chrome_px: float = 0.0,
        right_chrome_px: float = 0.0,
        bottom_chrome_px: float = 0.0,
        measured: bool,
        source: str,
    ) -> ViewportGeometry:
        fw = _require_positive_int(frame_width, "frame_width")
        fh = _require_positive_int(frame_height, "frame_height")
        for name, val in (
            ("top_chrome_px", top_chrome_px),
            ("left_chrome_px", left_chrome_px),
            ("right_chrome_px", right_chrome_px),
            ("bottom_chrome_px", bottom_chrome_px),
        ):
            fval = _require_finite_number(val, name)
            if fval < 0:
                raise CoordinateTransformError(f"{name} cannot be negative")
        width_px = fw - float(left_chrome_px) - float(right_chrome_px)
        height_px = fh - float(top_chrome_px) - float(bottom_chrome_px)
        return cls(
            origin_x_px=float(left_chrome_px),
            origin_y_px=float(top_chrome_px),
            width_px=width_px,
            height_px=height_px,
            measured=measured,
            source=source,
        )


def _provider_vendor(provider: Any) -> str:
    if provider is None:
        return ""
    if isinstance(provider, str):
        spec = provider.strip().lower()
        return spec.partition(":")[0]
    vendor = getattr(provider, "vendor", "")
    if isinstance(vendor, str) and vendor.strip():
        return vendor.strip().lower()
    name = getattr(provider, "name", "")
    if isinstance(name, str) and name.strip():
        return name.strip().lower().partition(":")[0]
    return ""


def resolve_provider_box_order(provider: Any) -> BoxOrder | None:
    """Return a provider's verified bounding-box order, or ``None`` if unknown.

    Never guesses a default order across providers.
    """
    if provider is not None and not isinstance(provider, str):
        declared = getattr(provider, "box_order", None)
        if declared in ("xyxy", "yxyx"):
            return declared
    vendor = _provider_vendor(provider)
    if vendor in _GEMINI_VENDORS:
        return "yxyx"
    return None


def parse_gemini_box_2d(raw: Any) -> BoundingBox:
    """Parse Gemini's native ``[y1, x1, y2, x2]`` (0..1000) into canonical ``norm1000_xyxy``."""
    y1, x1, y2, x2 = _validate_quad(raw, "gemini.box_2d")
    if y1 < GRID_MIN or x1 < GRID_MIN or y2 > GRID_MAX or x2 > GRID_MAX:
        raise CoordinateError(f"gemini.box_2d out of [0, 1000] bounds: [{y1}, {x1}, {y2}, {x2}]")
    if y2 <= y1 or x2 <= x1:
        raise CoordinateError(f"gemini.box_2d is reversed or degenerate: [{y1}, {x1}, {y2}, {x2}]")
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2, coord_format="norm1000_xyxy")


def parse_xyxy_norm1000(raw: Any) -> BoundingBox:
    """Parse canonical ``[x1, y1, x2, y2]`` (0..1000) without swapping axes."""
    x1, y1, x2, y2 = _validate_quad(raw, "box_xyxy")
    if x1 < GRID_MIN or y1 < GRID_MIN or x2 > GRID_MAX or y2 > GRID_MAX:
        raise CoordinateError(f"box_xyxy out of [0, 1000] bounds: [{x1}, {y1}, {x2}, {y2}]")
    if x2 <= x1 or y2 <= y1:
        raise CoordinateError(f"box_xyxy is reversed or degenerate: [{x1}, {y1}, {x2}, {y2}]")
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2, coord_format="norm1000_xyxy")


def parse_provider_box(
    raw: Any,
    *,
    provider: Any = None,
    declared_format: str | None = None,
) -> tuple[BoundingBox, tuple[float, float, float, float], CoordinateFormat]:
    """Dispatch strictly to the matching provider-specific coordinate parser.

    Returns ``(canonical_box, raw_quad, raw_format)``. Fails closed for unknown
    providers without an explicit format and for contradictory Gemini metadata.
    """
    vendor = _provider_vendor(provider)
    provider_order = resolve_provider_box_order(provider)
    fmt = declared_format.strip().lower() if isinstance(declared_format, str) and declared_format.strip() else None

    if fmt is not None and fmt not in _DECLARED_INPUT_FORMATS:
        raise CoordinateError(f"unsupported input coordinate format: {declared_format!r}")

    if provider_order == "yxyx" or vendor in _GEMINI_VENDORS:
        if fmt == "norm1000_xyxy":
            raise CoordinateError(
                f"conflicting coordinate_format={fmt!r} for provider {vendor or 'yxyx'!r}; expected norm1000_yxyx"
            )
        raw_quad = _validate_quad(raw, "gemini.box_2d")
        return parse_gemini_box_2d(raw_quad), raw_quad, "norm1000_yxyx"

    if fmt == "norm1000_yxyx":
        raw_quad = _validate_quad(raw, "box_2d")
        return parse_gemini_box_2d(raw_quad), raw_quad, "norm1000_yxyx"

    if fmt == "norm1000_xyxy" or provider_order == "xyxy":
        raw_quad = _validate_quad(raw, "box_xyxy")
        return parse_xyxy_norm1000(raw_quad), raw_quad, "norm1000_xyxy"

    raise CoordinateError(
        f"unknown coordinate order for provider {vendor or '<unspecified>'!r}; explicit format required"
    )


def _validate_display(display: DisplayGeometry | None) -> DisplayGeometry:
    if display is None:
        raise CoordinateTransformError("measured DisplayGeometry is required for screen-coordinate conversion")
    for name, val in (
        ("display.x", display.x),
        ("display.y", display.y),
        ("display.width_pt", display.width_pt),
        ("display.height_pt", display.height_pt),
        ("display.scale", display.scale),
    ):
        _require_finite_number(val, name)
    if display.width_pt <= 0 or display.height_pt <= 0:
        raise CoordinateTransformError("display point dimensions must be positive")
    if display.scale <= 0:
        raise CoordinateTransformError("display backing scale must be positive")
    return display


def resolve_frame_display_geometry(
    frame: Any,
    displays: dict[int, dict[str, Any]] | None = None,
    *,
    main_display_id: int | None = None,
) -> DisplayGeometry | None:
    """Resolve measured ``DisplayGeometry`` for ``frame`` without guessing.

    Prefers ``frame.display`` when populated and valid; otherwise resolves
    ``displays[frame.meta["display"]]`` (and respects ``frame.meta["region"]``
    when present for cropped target-app captures). Returns ``None`` (fail
    closed) whenever geometry metadata is missing, conflicting, non-finite, or
    invalid. Never fabricates ``scale=1.0``, origins, or browser chrome offsets.
    """
    if frame is None:
        return None
    explicit = getattr(frame, "display", None)
    if explicit is not None:
        try:
            return _validate_display(explicit)
        except CoordinateError:
            return None
    meta = getattr(frame, "meta", None)
    if not isinstance(meta, dict) or not isinstance(displays, dict):
        return None
    display_id = meta.get("display")
    if type(display_id) is not int or display_id < 0:
        return None
    raw = displays.get(display_id)
    if not isinstance(raw, dict):
        return None
    origin = raw.get("origin")
    if not (isinstance(origin, (list, tuple)) and len(origin) == 2):
        return None
    ox_raw, oy_raw = origin
    w_raw = raw.get("width_pt")
    h_raw = raw.get("height_pt")
    s_raw = raw.get("scale")
    if not all(_is_finite_number(v) for v in (ox_raw, oy_raw, w_raw, h_raw, s_raw)):
        return None
    ox, oy, w_pt, h_pt, scale = float(ox_raw), float(oy_raw), float(w_raw), float(h_raw), float(s_raw)
    if w_pt <= 0 or h_pt <= 0 or scale <= 0:
        return None
    if "scale" in meta:
        meta_scale = meta["scale"]
        if not _is_finite_number(meta_scale) or float(meta_scale) <= 0:
            return None
        if abs(float(meta_scale) - scale) > 1e-3:
            return None
    # Cropped target-app captures report their exact Quartz-point region.
    if "region" in meta and meta["region"] is not None:
        region = meta["region"]
        if not (isinstance(region, (list, tuple)) and len(region) == 4):
            return None
        if not all(_is_finite_number(v) for v in region):
            return None
        rx, ry, rw, rh = (float(v) for v in region)
        if rw <= 0 or rh <= 0:
            return None
        ox, oy, w_pt, h_pt = rx, ry, rw, rh
    is_main = (
        (display_id == main_display_id)
        if main_display_id is not None
        else bool(raw.get("is_main", ox == 0.0 and oy == 0.0))
    )
    try:
        return _validate_display(
            DisplayGeometry(
                display_id=display_id,
                x=ox,
                y=oy,
                width_pt=w_pt,
                height_pt=h_pt,
                scale=scale,
                is_main=is_main,
            )
        )
    except CoordinateError:
        return None


def norm1000_to_display_px(box: BoundingBox, *, frame_width: int, frame_height: int) -> BoundingBox:
    """Convert canonical ``norm1000_xyxy`` box to captured display/frame pixels."""
    if box.coord_format != "norm1000_xyxy":
        raise CoordinateTransformError(f"expected norm1000_xyxy box, got {box.coord_format}")
    fw = _require_positive_int(frame_width, "frame_width")
    fh = _require_positive_int(frame_height, "frame_height")
    return BoundingBox(
        x1=box.x1 * fw / GRID_MAX,
        y1=box.y1 * fh / GRID_MAX,
        x2=box.x2 * fw / GRID_MAX,
        y2=box.y2 * fh / GRID_MAX,
        coord_format="display_px_xyxy",
    )


def display_px_to_viewport_px(box: BoundingBox, *, viewport: ViewportGeometry | None) -> BoundingBox:
    """Convert frame/display pixels to browser viewport pixels using measured bounds."""
    if box.coord_format != "display_px_xyxy":
        raise CoordinateTransformError(f"expected display_px_xyxy box, got {box.coord_format}")
    if viewport is None or viewport.measured is not True:
        raise CoordinateTransformError("measured viewport metadata is required; never guess browser chrome offsets")
    vx1 = box.x1 - viewport.origin_x_px
    vy1 = box.y1 - viewport.origin_y_px
    vx2 = box.x2 - viewport.origin_x_px
    vy2 = box.y2 - viewport.origin_y_px
    if vx1 < 0 or vy1 < 0 or vx2 > viewport.width_px or vy2 > viewport.height_px:
        raise CoordinateTransformError(
            f"box [{vx1:.1f}, {vy1:.1f}, {vx2:.1f}, {vy2:.1f}] lies outside measured viewport "
            f"{viewport.width_px:.1f}x{viewport.height_px:.1f}"
        )
    return BoundingBox(x1=vx1, y1=vy1, x2=vx2, y2=vy2, coord_format="viewport_px_xyxy")


def viewport_px_to_display_px(box: BoundingBox, *, viewport: ViewportGeometry | None) -> BoundingBox:
    """Convert browser viewport pixels to frame/display pixels using measured bounds."""
    if box.coord_format != "viewport_px_xyxy":
        raise CoordinateTransformError(f"expected viewport_px_xyxy box, got {box.coord_format}")
    if viewport is None or viewport.measured is not True:
        raise CoordinateTransformError("measured viewport metadata is required; never guess browser chrome offsets")
    if box.x1 < 0 or box.y1 < 0 or box.x2 > viewport.width_px or box.y2 > viewport.height_px:
        raise CoordinateTransformError(
            f"viewport box [{box.x1:.1f}, {box.y1:.1f}, {box.x2:.1f}, {box.y2:.1f}] exceeds "
            f"{viewport.width_px:.1f}x{viewport.height_px:.1f}"
        )
    return BoundingBox(
        x1=box.x1 + viewport.origin_x_px,
        y1=box.y1 + viewport.origin_y_px,
        x2=box.x2 + viewport.origin_x_px,
        y2=box.y2 + viewport.origin_y_px,
        coord_format="display_px_xyxy",
    )


def display_px_to_screen_pt(
    box: BoundingBox,
    *,
    frame_width: int,
    frame_height: int,
    display: DisplayGeometry | None,
) -> BoundingBox:
    """Convert captured display/frame pixels to macOS global Quartz points.

    Uses ``DisplayGeometry.width_pt / height_pt`` and origin ``(x, y)`` so
    Retina backing scales and secondary-display offsets are handled accurately
    without ever guessing scale=1.0.
    """
    if box.coord_format != "display_px_xyxy":
        raise CoordinateTransformError(f"expected display_px_xyxy box, got {box.coord_format}")
    fw = _require_positive_int(frame_width, "frame_width")
    fh = _require_positive_int(frame_height, "frame_height")
    d = _validate_display(display)
    if box.x1 < 0 or box.y1 < 0 or box.x2 > fw or box.y2 > fh:
        raise CoordinateTransformError(
            f"display box [{box.x1:.1f}, {box.y1:.1f}, {box.x2:.1f}, {box.y2:.1f}] exceeds {fw}x{fh}"
        )
    sx = d.width_pt / fw
    sy = d.height_pt / fh
    return BoundingBox(
        x1=d.x + box.x1 * sx,
        y1=d.y + box.y1 * sy,
        x2=d.x + box.x2 * sx,
        y2=d.y + box.y2 * sy,
        coord_format="screen_pt_xyxy",
    )


def screen_pt_to_display_px(
    box: BoundingBox,
    *,
    frame_width: int,
    frame_height: int,
    display: DisplayGeometry | None,
) -> BoundingBox:
    """Inverse of ``display_px_to_screen_pt``; fails closed outside display bounds."""
    if box.coord_format != "screen_pt_xyxy":
        raise CoordinateTransformError(f"expected screen_pt_xyxy box, got {box.coord_format}")
    fw = _require_positive_int(frame_width, "frame_width")
    fh = _require_positive_int(frame_height, "frame_height")
    d = _validate_display(display)
    lx1, ly1 = box.x1 - d.x, box.y1 - d.y
    lx2, ly2 = box.x2 - d.x, box.y2 - d.y
    if lx1 < 0 or ly1 < 0 or lx2 > d.width_pt or ly2 > d.height_pt:
        raise CoordinateTransformError(
            f"screen box [{box.x1:.1f}, {box.y1:.1f}, {box.x2:.1f}, {box.y2:.1f}] outside display "
            f"{d.display_id} ({d.width_pt:.1f}x{d.height_pt:.1f}pt at {d.x:.1f},{d.y:.1f})"
        )
    sx = fw / d.width_pt
    sy = fh / d.height_pt
    return BoundingBox(x1=lx1 * sx, y1=ly1 * sy, x2=lx2 * sx, y2=ly2 * sy, coord_format="display_px_xyxy")


def screen_pt_to_backing_px(box: BoundingBox, *, display: DisplayGeometry | None) -> tuple[float, float, float, float]:
    """Convert display-relative macOS Quartz points to physical Retina backing pixels."""
    if box.coord_format != "screen_pt_xyxy":
        raise CoordinateTransformError(f"expected screen_pt_xyxy box, got {box.coord_format}")
    d = _validate_display(display)
    return (
        (box.x1 - d.x) * d.scale,
        (box.y1 - d.y) * d.scale,
        (box.x2 - d.x) * d.scale,
        (box.y2 - d.y) * d.scale,
    )


def norm1000_to_screen_pt(
    box: BoundingBox,
    *,
    frame_width: int,
    frame_height: int,
    display: DisplayGeometry | None,
) -> BoundingBox:
    """Convert canonical ``norm1000_xyxy`` -> ``display_px_xyxy`` -> ``screen_pt_xyxy``."""
    return display_px_to_screen_pt(
        norm1000_to_display_px(box, frame_width=frame_width, frame_height=frame_height),
        frame_width=frame_width,
        frame_height=frame_height,
        display=display,
    )


@dataclass(frozen=True)
class DetectedElement:
    """One validated visible UI control in canonical ``[x1, y1, x2, y2]`` coordinates."""

    label: str
    element_type: str
    box: BoundingBox
    confidence: float
    raw_box: tuple[float, float, float, float] | None = None
    raw_format: str = ""
    ax_element_id: int | None = None
    ax_iou: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise CoordinateError("DetectedElement label must be a non-empty string")
        if not isinstance(self.element_type, str) or not self.element_type.strip():
            raise CoordinateError("DetectedElement element_type must be a non-empty string")
        conf = _require_finite_number(self.confidence, "confidence")
        if conf < 0.0 or conf > 1.0:
            raise CoordinateError(f"confidence must be in [0.0, 1.0], got {conf}")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "label": self.label,
            "type": self.element_type,
            "box": self.box.as_list(),
            "confidence": round(float(self.confidence), 4),
            "coordinate_format": self.box.coord_format,
        }
        if self.raw_box is not None:
            out["raw_box"] = [round(v, 3) for v in self.raw_box]
        if self.raw_format:
            out["raw_format"] = self.raw_format
        if self.ax_element_id is not None:
            out["ax_element_id"] = self.ax_element_id
            out["ax_iou"] = round(float(self.ax_iou or 0.0), 4)
        return out


@dataclass(frozen=True)
class VisualAnalysisResult:
    """Compact structured screen-understanding output with verbatim raw diagnostics."""

    summary: str
    elements: tuple[DetectedElement, ...]
    coordinate_format: CoordinateFormat = "norm1000_xyxy"
    raw_response: str = ""
    provider: str = ""
    frame_seq: int | None = None
    frame_width: int | None = None
    frame_height: int | None = None
    truncated: bool = False
    rejected_elements: tuple[dict[str, Any], ...] = ()
    parse_error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "coordinate_format": self.coordinate_format,
            "provider": self.provider,
            "frame_seq": self.frame_seq,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "truncated": self.truncated,
            "parse_error": self.parse_error,
            "elements": [el.to_dict() for el in self.elements],
            "rejected_elements": list(self.rejected_elements),
            "raw_response": self.raw_response,
        }


def recommended_visual_max_tokens(expected_controls: int = 12, *, requested: int | None = None) -> int:
    """Choose a compact-JSON output budget large enough to avoid truncating control lists."""
    count = max(1, int(expected_controls))
    computed = 160 + count * 48
    if requested is not None:
        computed = max(computed, int(requested))
    return max(VISUAL_INVENTORY_MIN_MAX_TOKENS, min(VISUAL_INVENTORY_MAX_MAX_TOKENS, computed))


def build_visual_inventory_prompt(
    user_question: str,
    *,
    provider: Any = None,
    max_elements: int = 40,
) -> str:
    """Build a compact JSON prompt matching the target provider's native box order."""
    order = resolve_provider_box_order(provider)
    if order == "yxyx":
        box_key, box_spec, fmt = "box_2d", "[y1,x1,y2,x2]", "norm1000_yxyx"
    elif order == "xyxy":
        box_key, box_spec, fmt = "box", "[x1,y1,x2,y2]", "norm1000_xyxy"
    else:
        box_key, box_spec, fmt = "box", "[x1,y1,x2,y2]", "norm1000_xyxy"
    limit = max(1, int(max_elements))
    question = (user_question or "List all visible controls.").strip()[:400]
    return (
        "Return ONLY compact valid JSON (no markdown, no code fences, no extra prose) with schema:\n"
        f'{{"summary":"short sentence","coordinate_format":"{fmt}",'
        f'"controls":[{{"label":"exact visible text","type":"button|input|checkbox|link|text|other",'
        f'"{box_key}":{box_spec},"confidence":0.95}}]}}\n'
        f"Rules: coordinates are numbers in 0..1000; include every clearly visible control (up to {limit}); "
        "do not invent hidden controls; do not authorize or claim actions.\n"
        f"Question: {question}"
    )


def _strip_json_fence(text: str) -> str:
    m = _FENCE_RE.match(text)
    return m.group(1).strip() if m else text.strip()


def parse_visual_analysis(
    raw_text: str,
    *,
    provider: Any = None,
    truncated: bool = False,
    frame_seq: int | None = None,
    frame_width: int | None = None,
    frame_height: int | None = None,
) -> VisualAnalysisResult:
    """Parse structured JSON visual output into canonical ``VisualAnalysisResult``.

    Preserves ``raw_text`` verbatim for diagnostics (never screenshots). Rejects
    truncated or malformed JSON completely so partial output cannot mislead
    downstream consumers.
    """
    provider_label = provider if isinstance(provider, str) else getattr(provider, "name", "") or ""
    raw = str(raw_text or "")

    def _fail(reason: str, summary: str = "") -> VisualAnalysisResult:
        return VisualAnalysisResult(
            summary=summary,
            elements=(),
            coordinate_format="norm1000_xyxy",
            raw_response=raw,
            provider=provider_label,
            frame_seq=frame_seq,
            frame_width=frame_width,
            frame_height=frame_height,
            truncated=bool(truncated),
            parse_error=reason,
        )

    if truncated:
        return _fail("truncated_response")
    cleaned = _strip_json_fence(raw)
    if not cleaned:
        return _fail("empty_response")
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        return _fail("malformed_json")
    if not isinstance(payload, dict):
        return _fail("invalid_schema")

    summary = payload.get("summary")
    if not isinstance(summary, str):
        return _fail("invalid_summary")
    summary = " ".join(summary.split())[:500]
    declared_fmt = payload.get("coordinate_format")
    if declared_fmt is not None and not isinstance(declared_fmt, str):
        return _fail("invalid_coordinate_format", summary=summary)

    items = payload.get("controls")
    if items is None:
        items = payload.get("elements")
    if not isinstance(items, list):
        return _fail("missing_controls_list", summary=summary)

    accepted: list[DetectedElement] = []
    rejected: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            rejected.append({"index": idx, "reason": "item_not_object"})
            continue
        label = item.get("label")
        etype = item.get("type")
        if not isinstance(label, str) or not label.strip():
            rejected.append({"index": idx, "reason": "missing_label"})
            continue
        if not isinstance(etype, str) or not etype.strip():
            rejected.append({"index": idx, "reason": "missing_type"})
            continue
        raw_box = next(
            (item[k] for k in ("box_2d", "box", "bounding_box", "bbox") if k in item),
            None,
        )
        if raw_box is None:
            rejected.append({"index": idx, "label": label.strip()[:80], "reason": "missing_box"})
            continue
        item_fmt = item.get("coordinate_format")
        use_fmt = item_fmt if isinstance(item_fmt, str) else declared_fmt
        try:
            canon_box, raw_quad, raw_fmt = parse_provider_box(raw_box, provider=provider, declared_format=use_fmt)
            el = DetectedElement(
                label=" ".join(label.split())[:160],
                element_type=" ".join(etype.split()).lower()[:64],
                box=canon_box,
                confidence=_require_finite_number(item.get("confidence"), "confidence"),
                raw_box=raw_quad,
                raw_format=raw_fmt,
            )
            accepted.append(el)
        except CoordinateError as exc:
            rejected.append({"index": idx, "label": label.strip()[:80], "reason": str(exc)})

    return VisualAnalysisResult(
        summary=summary,
        elements=tuple(accepted),
        coordinate_format="norm1000_xyxy",
        raw_response=raw,
        provider=provider_label,
        frame_seq=frame_seq,
        frame_width=frame_width,
        frame_height=frame_height,
        truncated=False,
        rejected_elements=tuple(rejected),
        parse_error="",
    )


def _ax_rect_box(el: dict[str, Any]) -> BoundingBox | None:
    x, y, w, h = el.get("x"), el.get("y"), el.get("w"), el.get("h")
    if not all(type(v) is int for v in (x, y, w, h)) or w <= 0 or h <= 0:
        return None
    return BoundingBox(x1=float(x), y1=float(y), x2=float(x + w), y2=float(y + h), coord_format="display_px_xyxy")


def _normalize_label(text: Any) -> str:
    if not isinstance(text, str):
        return ""
    return " ".join(_LABEL_NORM_RE.sub(" ", text.lower()).split())


def _ax_primary_label(el: dict[str, Any]) -> str:
    for key in ("title", "label", "placeholder", "value"):
        val = el.get(key)
        if isinstance(val, str) and val.strip():
            return " ".join(val.split())
    return ""


def _ax_dedupe_key(el: dict[str, Any]) -> tuple[str, str, tuple[int, int, int, int]] | None:
    x, y, w, h = el.get("x"), el.get("y"), el.get("w"), el.get("h")
    if not all(type(v) is int for v in (x, y, w, h)) or w <= 0 or h <= 0:
        return None
    role = str(el.get("role") or "")
    label = _normalize_label(_ax_primary_label(el))
    return (role, label, (x, y, w, h))


def _dedupe_ax_elements(elements: dict[int, dict[str, Any]]) -> list[tuple[int, dict[str, Any]]]:
    """Deduplicate exact `(role, normalized_label, rect)` duplicates only.

    Prefers enabled over disabled, open-layer elements, richer metadata, then
    lowest element id. Never merges controls with different roles, labels, or rects.
    """
    best_by_key: dict[
        tuple[str, str, tuple[int, int, int, int]], tuple[tuple[bool, bool, bool, int], int, dict[str, Any]]
    ] = {}
    for ax_id, el in elements.items():
        key = _ax_dedupe_key(el)
        if key is None:
            continue
        rank = (
            el.get("enabled") is not False,
            bool(el.get("layer")),
            bool(el.get("title") or el.get("label")),
            -ax_id,
        )
        prev = best_by_key.get(key)
        if prev is None or rank > prev[0]:
            best_by_key[key] = (rank, ax_id, el)
    winners = [(ax_id, el) for _, ax_id, el in best_by_key.values()]
    winners.sort(key=lambda item: item[0])
    return winners


def _toggle_labels_match(visual_label: str, ax_el: dict[str, Any]) -> bool:
    target = _normalize_label(visual_label)
    if not target:
        return False
    for key in ("title", "label", "help", "ancestor"):
        if _normalize_label(ax_el.get(key)) == target:
            return True
    return False


def _expected_toggle_role(element_type: str) -> str | None:
    norm = " ".join((element_type or "").lower().split())
    for ax_role, aliases in _TOGGLE_VISUAL_TYPES.items():
        if norm in aliases:
            return ax_role
    return None


def _is_valid_toggle_containment(display_box: BoundingBox, ax_box: BoundingBox) -> bool:
    ix1 = max(display_box.x1, ax_box.x1)
    iy1 = max(display_box.y1, ax_box.y1)
    ix2 = min(display_box.x2, ax_box.x2)
    iy2 = min(display_box.y2, ax_box.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = ax_box.area()
    if area <= 0.0 or (inter / area) < MIN_TOGGLE_CONTAINMENT:
        return False
    cx, cy = ax_box.center()
    if not (display_box.x1 <= cx <= display_box.x2 and display_box.y1 <= cy <= display_box.y2):
        return False
    row_h = display_box.height()
    ax_h = ax_box.height()
    if row_h <= 0.0 or row_h > max(MAX_TOGGLE_ROW_HEIGHT_PX, ax_h * MAX_TOGGLE_ROW_HEIGHT_RATIO):
        return False
    if (ax_h / row_h) < MIN_TOGGLE_HEIGHT_FRACTION:
        return False
    return True


def _ax_matches(
    display_box: BoundingBox,
    ax_table: ElementTable,
    *,
    min_ax_iou: float,
    element_type: str = "",
    visual_label: str = "",
) -> tuple[list[tuple[float, int, dict[str, Any]]], str]:
    """Return `(sorted_hits, match_kind)` using exact-deduped AX elements.

    Primary path keeps `min_ax_iou` strictly enforced. Role-aware containment
    runs ONLY when no IoU hit exists AND the visual control is a checkbox or
    radio button whose label matches the contained AX toggle element.
    """
    deduped = _dedupe_ax_elements(ax_table.elements)
    hits: list[tuple[float, int, dict[str, Any]]] = []
    for ax_id, el in deduped:
        ax_box = _ax_rect_box(el)
        if ax_box is None:
            continue
        score = display_box.iou(ax_box)
        if score >= min_ax_iou:
            hits.append((score, ax_id, el))
    if hits:
        hits.sort(key=lambda item: (-item[0], item[1]))
        return hits, "iou"

    toggle_role = _expected_toggle_role(element_type)
    if toggle_role is not None and visual_label.strip():
        toggle_hits: list[tuple[float, int, dict[str, Any]]] = []
        for ax_id, el in deduped:
            if el.get("role") != toggle_role:
                continue
            if not _toggle_labels_match(visual_label, el):
                continue
            ax_box = _ax_rect_box(el)
            if ax_box is None:
                continue
            if _is_valid_toggle_containment(display_box, ax_box):
                # Record the true measured IoU (never fabricate overlap).
                toggle_hits.append((display_box.iou(ax_box), ax_id, el))
        if toggle_hits:
            toggle_hits.sort(key=lambda item: (-item[0], item[1]))
            return toggle_hits, "toggle_containment"

    return [], ""


def match_elements_to_ax(
    analysis: VisualAnalysisResult,
    ax_table: ElementTable | None,
    *,
    frame_width: int,
    frame_height: int,
    max_seq_lag: int = 0,
    min_ax_iou: float = MIN_AX_IOU,
    ambiguity_margin: float = AMBIGUITY_IOU_MARGIN,
) -> VisualAnalysisResult:
    """Attach unique, fresh, non-secure AX element matches to detected controls (read-only)."""
    if ax_table is None or not ax_table.fits(frame_width, frame_height) or analysis.truncated:
        return analysis
    if type(analysis.frame_seq) is int and abs(analysis.frame_seq - ax_table.frame_seq) > max(0, int(max_seq_lag)):
        return analysis
    enriched: list[DetectedElement] = []
    for el in analysis.elements:
        try:
            disp_box = (
                norm1000_to_display_px(el.box, frame_width=frame_width, frame_height=frame_height)
                if el.box.coord_format == "norm1000_xyxy"
                else el.box
            )
        except CoordinateError:
            enriched.append(el)
            continue
        if disp_box.coord_format != "display_px_xyxy":
            enriched.append(el)
            continue
        hits, match_kind = _ax_matches(
            disp_box,
            ax_table,
            min_ax_iou=min_ax_iou,
            element_type=el.element_type,
            visual_label=el.label,
        )
        if not hits:
            enriched.append(el)
            continue
        if match_kind == "toggle_containment" and len(hits) > 1:
            enriched.append(el)
            continue
        if len(hits) > 1 and (hits[0][0] - hits[1][0]) < ambiguity_margin:
            enriched.append(el)
            continue
        best_iou, best_id, ax_el = hits[0]
        if ax_el.get("role") in SECURE_ROLES:
            enriched.append(el)
            continue
        if match_kind == "toggle_containment" and ax_el.get("enabled") is False:
            enriched.append(el)
            continue
        enriched.append(
            DetectedElement(
                label=el.label,
                element_type=el.element_type,
                box=el.box,
                confidence=el.confidence,
                raw_box=el.raw_box,
                raw_format=el.raw_format,
                ax_element_id=best_id,
                ax_iou=best_iou,
            )
        )
    return VisualAnalysisResult(
        summary=analysis.summary,
        elements=tuple(enriched),
        coordinate_format=analysis.coordinate_format,
        raw_response=analysis.raw_response,
        provider=analysis.provider,
        frame_seq=analysis.frame_seq,
        frame_width=analysis.frame_width,
        frame_height=analysis.frame_height,
        truncated=analysis.truncated,
        rejected_elements=analysis.rejected_elements,
        parse_error=analysis.parse_error,
    )


@dataclass(frozen=True)
class VisualGroundingResult:
    """Fail-closed AX grounding result for a model-detected element.

    ``can_authorize_click`` is unconditionally ``False``: model visual
    coordinates are advisory only and must pass ``SafetyGate`` and ``WireGate``.
    """

    approved: bool
    reason: str
    can_authorize_click: Literal[False] = False
    requires_safety_gate: Literal[True] = True
    requires_wire_gate: Literal[True] = True
    screen_box: BoundingBox | None = None
    ax_element_id: int | None = None
    ax_role: str = ""
    ax_label: str = ""
    ax_iou: float = 0.0
    match_kind: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "reason": self.reason,
            "can_authorize_click": False,
            "requires_safety_gate": True,
            "requires_wire_gate": True,
            "screen_box": self.screen_box.as_list() if self.screen_box is not None else None,
            "ax_element_id": self.ax_element_id,
            "ax_role": self.ax_role,
            "ax_label": self.ax_label,
            "ax_iou": round(float(self.ax_iou), 4),
            "match_kind": self.match_kind,
        }


def ground_visual_analysis(
    analysis: VisualAnalysisResult,
    *,
    current_frame_seq: int | None,
    frame_width: int,
    frame_height: int,
    display: DisplayGeometry | None,
    ax_table: ElementTable | None = None,
    max_seq_lag: int = 0,
    min_confidence: float = MIN_GROUNDING_CONFIDENCE,
    min_ax_iou: float = MIN_AX_IOU,
    ambiguity_margin: float = AMBIGUITY_IOU_MARGIN,
) -> tuple[VisualAnalysisResult, tuple[VisualGroundingResult, ...]]:
    """Ground every element in ``analysis`` against fresh AX + measured display geometry.

    Enriches ``DetectedElement`` with ``ax_element_id`` / ``ax_iou`` ONLY when
    ``ground_visual_element()`` approves it. Every returned result keeps
    ``can_authorize_click=False`` because SafetyGate and WireGate stay authoritative.
    """
    enriched: list[DetectedElement] = []
    results: list[VisualGroundingResult] = []
    for el in analysis.elements:
        gr = ground_visual_element(
            el,
            analysis_truncated=analysis.truncated,
            analysis_frame_seq=analysis.frame_seq,
            current_frame_seq=current_frame_seq,
            frame_width=frame_width,
            frame_height=frame_height,
            display=display,
            ax_table=ax_table,
            max_seq_lag=max_seq_lag,
            min_confidence=min_confidence,
            min_ax_iou=min_ax_iou,
            ambiguity_margin=ambiguity_margin,
        )
        results.append(gr)
        if gr.approved and gr.ax_element_id is not None:
            enriched.append(
                DetectedElement(
                    label=el.label,
                    element_type=el.element_type,
                    box=el.box,
                    confidence=el.confidence,
                    raw_box=el.raw_box,
                    raw_format=el.raw_format,
                    ax_element_id=gr.ax_element_id,
                    ax_iou=gr.ax_iou,
                )
            )
        else:
            enriched.append(
                DetectedElement(
                    label=el.label,
                    element_type=el.element_type,
                    box=el.box,
                    confidence=el.confidence,
                    raw_box=el.raw_box,
                    raw_format=el.raw_format,
                    ax_element_id=None,
                    ax_iou=None,
                )
            )
    updated = VisualAnalysisResult(
        summary=analysis.summary,
        elements=tuple(enriched),
        coordinate_format=analysis.coordinate_format,
        raw_response=analysis.raw_response,
        provider=analysis.provider,
        frame_seq=analysis.frame_seq,
        frame_width=analysis.frame_width,
        frame_height=analysis.frame_height,
        truncated=analysis.truncated,
        rejected_elements=analysis.rejected_elements,
        parse_error=analysis.parse_error,
    )
    return updated, tuple(results)


def ground_visual_element(
    element: DetectedElement,
    *,
    analysis_truncated: bool = False,
    analysis_frame_seq: int | None,
    current_frame_seq: int | None,
    frame_width: int,
    frame_height: int,
    display: DisplayGeometry | None,
    ax_table: ElementTable | None = None,
    max_seq_lag: int = 0,
    min_confidence: float = MIN_GROUNDING_CONFIDENCE,
    min_ax_iou: float = MIN_AX_IOU,
    ambiguity_margin: float = AMBIGUITY_IOU_MARGIN,
) -> VisualGroundingResult:
    """Validate freshness, confidence, measured screen mapping, and unambiguous AX match.

    Always returns ``can_authorize_click=False`` because SafetyGate and WireGate
    remain the sole authority for any desktop action.
    """
    if analysis_truncated:
        return VisualGroundingResult(approved=False, reason="truncated_response")
    if type(analysis_frame_seq) is not int or type(current_frame_seq) is not int:
        return VisualGroundingResult(approved=False, reason="missing_frame_seq")
    if analysis_frame_seq < 0 or current_frame_seq < 0:
        return VisualGroundingResult(approved=False, reason="missing_frame_seq")
    if analysis_frame_seq > current_frame_seq or (current_frame_seq - analysis_frame_seq) > max(0, int(max_seq_lag)):
        return VisualGroundingResult(approved=False, reason="stale_frame_seq")
    if not _is_finite_number(element.confidence) or element.confidence < min_confidence:
        return VisualGroundingResult(approved=False, reason="low_confidence")
    try:
        if element.box.coord_format == "norm1000_xyxy":
            disp_box = norm1000_to_display_px(element.box, frame_width=frame_width, frame_height=frame_height)
        elif element.box.coord_format == "display_px_xyxy":
            disp_box = element.box
        else:
            return VisualGroundingResult(approved=False, reason="invalid_target")
        screen_box = display_px_to_screen_pt(
            disp_box, frame_width=frame_width, frame_height=frame_height, display=display
        )
    except CoordinateTransformError:
        return VisualGroundingResult(approved=False, reason="missing_display_geometry")
    except CoordinateError:
        return VisualGroundingResult(approved=False, reason="invalid_target")

    if ax_table is None:
        return VisualGroundingResult(approved=False, reason="no_ax_table", screen_box=screen_box)
    if not ax_table.fits(frame_width, frame_height):
        return VisualGroundingResult(approved=False, reason="ax_frame_mismatch", screen_box=screen_box)
    if (
        ax_table.frame_seq < analysis_frame_seq
        or ax_table.frame_seq > current_frame_seq
        or (current_frame_seq - ax_table.frame_seq) > max(0, int(max_seq_lag))
    ):
        return VisualGroundingResult(approved=False, reason="stale_ax_table", screen_box=screen_box)

    hits, match_kind = _ax_matches(
        disp_box,
        ax_table,
        min_ax_iou=min_ax_iou,
        element_type=element.element_type,
        visual_label=element.label,
    )
    if not hits:
        return VisualGroundingResult(approved=False, reason="no_ax_match", screen_box=screen_box)
    if match_kind == "toggle_containment" and len(hits) > 1:
        return VisualGroundingResult(
            approved=False, reason="ambiguous_ax_match", screen_box=screen_box, match_kind=match_kind
        )
    if len(hits) > 1 and (hits[0][0] - hits[1][0]) < ambiguity_margin:
        return VisualGroundingResult(
            approved=False, reason="ambiguous_ax_match", screen_box=screen_box, match_kind=match_kind
        )

    best_iou, best_id, ax_el = hits[0]
    role = str(ax_el.get("role") or "")
    if role in SECURE_ROLES:
        return VisualGroundingResult(approved=False, reason="ax_secure_field", screen_box=screen_box)
    if ax_el.get("enabled") is False:
        return VisualGroundingResult(approved=False, reason="ax_disabled", screen_box=screen_box)
    label = str(ax_el.get("title") or ax_el.get("label") or ax_el.get("placeholder") or "")
    return VisualGroundingResult(
        approved=True,
        reason="grounded_ax_candidate",
        can_authorize_click=False,
        requires_safety_gate=True,
        requires_wire_gate=True,
        screen_box=screen_box,
        ax_element_id=best_id,
        ax_role=role,
        ax_label=label,
        ax_iou=round(best_iou, 4),
        match_kind=match_kind,
    )
