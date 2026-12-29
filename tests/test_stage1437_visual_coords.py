"""Stage 14.3.7 offline regression tests for visual coordinate intelligence.

Covers:
- Provider-specific coordinate parsing (Gemini ``[y1,x1,y2,x2]`` -> canonical ``[x1,y1,x2,y2]``)
- Never assuming every provider shares Gemini's box order (unknown providers fail closed)
- Strict numeric/bounds validation (0..1000, bool/NaN/inf/string/reversed/incomplete rejected)
- Original model response preserved verbatim with zero screenshot bytes stored
- Coordinate transformations: norm1000 <-> display px <-> viewport px <-> macOS screen pt
- Retina backing-scale math and secondary-display offsets
- Fail-closed behavior when measured viewport or DisplayGeometry metadata is missing
- Compact structured inventory covering ALL 8 Stage 14.3 test controls (no truncation)
- Actual Stage 14.3.6 Gemini outputs (3 exact swapped boxes + exact truncated markdown reply)
- Truncated and malformed model responses rejected cleanly
- Safety: model coordinates NEVER directly authorize clicks; frame freshness, low-confidence,
  ambiguous AX match, disabled AX control, secure field, missing/stale AX table fail closed
- Single monotonic timing origin (`headers_ms <= first_token_ms <= elapsed_ms`, inversion detection)
- End-to-end offline `ConversationResponder.inspect_screen_structured()` + `build_safe_visual_result()`

Strictly offline: zero API calls, zero screenshots, zero microphone/TTS, zero desktop actions.
"""

from __future__ import annotations

import asyncio
import json
import math

import pytest

from freefall.conversation import (
    ConversationResponder,
    ConversationResponse,
    build_safe_visual_result,
    extract_stream_timing_summary,
)
from freefall.elements import ElementTable
from freefall.providers.base import Frame, StreamTiming
from freefall.providers.gemini import GeminiProvider
from freefall.types import DisplayGeometry
from freefall.visual_coords import (
    BoundingBox,
    CoordinateError,
    CoordinateTransformError,
    DetectedElement,
    ViewportGeometry,
    build_visual_inventory_prompt,
    display_px_to_screen_pt,
    display_px_to_viewport_px,
    ground_visual_element,
    norm1000_to_display_px,
    norm1000_to_screen_pt,
    parse_gemini_box_2d,
    parse_provider_box,
    parse_visual_analysis,
    parse_xyxy_norm1000,
    recommended_visual_max_tokens,
    resolve_provider_box_order,
    screen_pt_to_backing_px,
    screen_pt_to_display_px,
    viewport_px_to_display_px,
)

# Ground-truth viewport boxes (norm1000 [x1, y1, x2, y2]) matching stage143_test_page.html CSS.
STAGE143_CONTROLS_VIEWPORT_NORM1000: list[tuple[str, str, list[float]]] = [
    ("Back", "button", [40, 50, 160, 130]),
    ("Home", "button", [440, 50, 560, 130]),
    ("Settings", "button", [840, 50, 960, 130]),
    ("Search", "input", [240, 460, 620, 540]),
    ("Search", "button", [640, 460, 760, 540]),
    ("Enable notifications", "checkbox", [40, 720, 380, 790]),
    ("Cancel", "button", [40, 870, 180, 950]),
    ("Save", "button", [820, 870, 960, 950]),
]

# Verbatim Stage 14.3.6 truncated markdown reply from Gemini 3.5 Flash-Lite.
STAGE1436_VERBATIM_TRUNCATED = """Here is the analysis of the visible interface in the screenshot:

### Summary of the Page
The screenshot shows Google Chrome displaying a local HTML page titled "DROP Stage 14.3 Safe Test Page" with a search box, navigation buttons, a notification checkbox, and action buttons ("Cancel" and "Save").

### Controls List

1. **Back Button**
   - **Type:** Button
   - **Label:** Back
   - **Bounding Box:** `[203, 40, 271, 160]`

2. **Home Button**
   - **Type:** Button
   - **Label:** Home
   - **Bounding Box:** `[203, 440, 271, 560]`

3. **Settings Button**
   - **Type:** Button
   - **Label:** Settings
   - **Bounding Box:** `[203, 840, 271, 960]`

4. **Search Input Field**
   - **Type:** Input Field
   - **Label:** Type search query...
   - **Bounding Box:** `[548"""


def _frame(*, seq: int = 10, w: int = 1280, h: int = 832, display: DisplayGeometry | None = None) -> Frame:
    return Frame(
        jpeg=b"\xff\xd8\xff\xe0MOCKJPEGDATA\xff\xd9",
        width=w,
        height=h,
        t=1.0,
        seq=seq,
        display=display,
        meta={"mime": "image/jpeg", "secure_field_verdict": "allow", "secure_field_verdict_seq": seq},
    )


def _display_retina_main() -> DisplayGeometry:
    # 1280x832 captured frame mapped onto a 1470x956pt Retina 2x display (2940x1912 backing px).
    return DisplayGeometry(display_id=1, x=0.0, y=0.0, width_pt=1470.0, height_pt=956.0, scale=2.0, is_main=True)


def _display_secondary() -> DisplayGeometry:
    return DisplayGeometry(
        display_id=2, x=-1920.0, y=100.0, width_pt=1920.0, height_pt=1080.0, scale=2.0, is_main=False
    )


def _measured_chrome_viewport() -> ViewportGeometry:
    # Synthetic measured viewport for unit tests (134px top browser chrome on 1280x832 frame).
    return ViewportGeometry.from_chrome_offsets(1280, 832, top_chrome_px=134.0, measured=True, source="dom")


def _stage143_gemini_yxyx_payload(viewport: ViewportGeometry) -> str:
    controls = []
    for label, etype, (vx1, vy1, vx2, vy2) in STAGE143_CONTROLS_VIEWPORT_NORM1000:
        vp_px = BoundingBox(
            x1=vx1 * viewport.width_px / 1000.0,
            y1=vy1 * viewport.height_px / 1000.0,
            x2=vx2 * viewport.width_px / 1000.0,
            y2=vy2 * viewport.height_px / 1000.0,
            coord_format="viewport_px_xyxy",
        )
        disp_px = viewport_px_to_display_px(vp_px, viewport=viewport)
        nx1 = round(disp_px.x1 * 1000.0 / 1280.0, 2)
        ny1 = round(disp_px.y1 * 1000.0 / 832.0, 2)
        nx2 = round(disp_px.x2 * 1000.0 / 1280.0, 2)
        ny2 = round(disp_px.y2 * 1000.0 / 832.0, 2)
        controls.append(
            {
                "label": label,
                "type": etype,
                # Native Gemini [y1, x1, y2, x2] order.
                "box_2d": [ny1, nx1, ny2, nx2],
                "confidence": 0.94,
            }
        )
    return json.dumps(
        {
            "summary": "Chrome displaying DROP Stage 14.3 Safe Test Page with 8 controls.",
            "coordinate_format": "norm1000_yxyx",
            "controls": controls,
        }
    )


def _ax_table_from_norm_box(
    box: BoundingBox,
    *,
    frame_seq: int = 10,
    frame_w: int = 1280,
    frame_h: int = 832,
    role: str = "AXButton",
    label: str = "Back",
    enabled: bool = True,
    extra: dict[int, dict] | None = None,
) -> ElementTable:
    disp = norm1000_to_display_px(box, frame_width=frame_w, frame_height=frame_h)
    els: dict[int, dict] = {
        1: {
            "role": role,
            "title": label,
            "x": round(disp.x1),
            "y": round(disp.y1),
            "w": max(1, round(disp.width())),
            "h": max(1, round(disp.height())),
            "enabled": enabled,
        }
    }
    if extra:
        els.update(extra)
    return ElementTable(table="t1", frame_seq=frame_seq, width=frame_w, height=frame_h, elements=els)


class _StructuredMockProvider:
    name = "gemini:gemini-3.5-flash-lite"
    vendor = "gemini"
    box_order = "yxyx"
    supports_images = True
    supports_audio_in = False

    def __init__(self, reply: str, *, truncated: bool = False) -> None:
        self._reply = reply
        self._truncated = truncated
        self.timing = StreamTiming()
        self.last_max_tokens: int | None = None
        self.last_prompt: str = ""

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        self.last_max_tokens = max_tokens
        self.last_prompt = messages[-1].content
        t = StreamTiming()
        t.headers_at = t.request_start + 0.12
        t.first_token_at = t.request_start + 0.15
        t.input_tokens = 1100
        t.output_tokens = 320
        t.truncated = self._truncated
        t.done_at = t.request_start + 0.40
        self.timing = t
        yield self._reply


def test_gemini_yxyx_conversion_matches_stage1436_real_boxes() -> None:
    assert GeminiProvider.box_order == "yxyx"
    assert resolve_provider_box_order("gemini:gemini-3.5-flash-lite") == "yxyx"
    assert resolve_provider_box_order("google:gemini-3.5-flash-lite") == "yxyx"
    # Never assume unknown/other providers share Gemini's axis order.
    assert resolve_provider_box_order("nvidia:qwen/qwen4-35b-a3b") is None
    assert resolve_provider_box_order("openai:gpt-6-luna") is None
    assert resolve_provider_box_order(None) is None

    # Exact Stage 14.3.6 Gemini outputs converted from [y1, x1, y2, x2] -> [x1, y1, x2, y2].
    real_cases = [
        ([203, 40, 271, 160], [40.0, 203.0, 160.0, 271.0]),
        ([203, 440, 271, 560], [440.0, 203.0, 560.0, 271.0]),
        ([203, 840, 271, 960], [840.0, 203.0, 960.0, 271.0]),
    ]
    for raw_yxyx, expected_xyxy in real_cases:
        box = parse_gemini_box_2d(raw_yxyx)
        assert box.coord_format == "norm1000_xyxy"
        assert box.as_list() == expected_xyxy
        canon, raw_quad, raw_fmt = parse_provider_box(raw_yxyx, provider="gemini:gemini-3.5-flash-lite")
        assert canon == box
        assert raw_quad == tuple(float(v) for v in raw_yxyx)
        assert raw_fmt == "norm1000_yxyx"


def test_canonical_xyxy_and_provider_separation() -> None:
    # Canonical parser must NOT swap axes.
    canon = parse_xyxy_norm1000([40, 203, 160, 271])
    assert canon.as_list() == [40.0, 203.0, 160.0, 271.0]
    assert canon.center() == (100.0, 237.0)

    # Explicit format works for non-Gemini providers.
    box, raw_q, raw_fmt = parse_provider_box(
        [40, 203, 160, 271], provider="nvidia:qwen/qwen4-35b-a3b", declared_format="norm1000_xyxy"
    )
    assert box.as_list() == [40.0, 203.0, 160.0, 271.0]
    assert raw_q == (40.0, 203.0, 160.0, 271.0)
    assert raw_fmt == "norm1000_xyxy"

    # Unknown provider without explicit format MUST fail closed.
    with pytest.raises(CoordinateError, match="unknown coordinate order"):
        parse_provider_box([40, 203, 160, 271], provider="nvidia:qwen/qwen4-35b-a3b")

    # Contradictory Gemini claim (norm1000_xyxy) fails closed rather than mis-clicking.
    with pytest.raises(CoordinateError, match="conflicting coordinate_format"):
        parse_provider_box(
            [203, 40, 271, 160], provider="gemini:gemini-3.5-flash-lite", declared_format="norm1000_xyxy"
        )


@pytest.mark.parametrize(
    "bad_box",
    [
        [],
        [10, 20, 30],  # incomplete
        [10, 20, 30, 40, 50],  # too many values
        "203,40,271,160",  # string
        [True, 40, 271, 160],  # bool
        [10, "40", 271, 160],  # string element
        [math.nan, 40, 271, 160],  # NaN
        [10, 40, math.inf, 160],  # inf
        [-1, 40, 271, 160],  # negative
        [203, 40, 1001, 160],  # > 1000
        [271, 40, 203, 160],  # reversed y
        [203, 160, 271, 40],  # reversed x
        [203, 40, 203, 160],  # zero height
        [203, 40, 271, 40],  # zero width
    ],
)
def test_invalid_out_of_range_and_reversed_boxes_rejected(bad_box) -> None:
    with pytest.raises(CoordinateError):
        parse_gemini_box_2d(bad_box)
    with pytest.raises(CoordinateError):
        parse_xyxy_norm1000(bad_box)


def test_coordinate_transforms_retina_and_secondary_display() -> None:
    d_main = _display_retina_main()
    norm = parse_gemini_box_2d([203, 40, 271, 160])  # Back button -> [40, 203, 160, 271]

    disp_px = norm1000_to_display_px(norm, frame_width=1280, frame_height=832)
    assert disp_px.coord_format == "display_px_xyxy"
    assert disp_px.as_list() == pytest.approx([51.2, 168.896, 204.8, 225.472], abs=0.01)

    screen_pt = display_px_to_screen_pt(disp_px, frame_width=1280, frame_height=832, display=d_main)
    assert screen_pt.coord_format == "screen_pt_xyxy"
    assert screen_pt.x1 == pytest.approx(51.2 * (1470.0 / 1280.0), abs=0.01)
    assert screen_pt.y1 == pytest.approx(168.896 * (956.0 / 832.0), abs=0.01)
    assert screen_pt == norm1000_to_screen_pt(norm, frame_width=1280, frame_height=832, display=d_main)

    # Round-trip back to display pixels.
    roundtrip = screen_pt_to_display_px(screen_pt, frame_width=1280, frame_height=832, display=d_main)
    assert roundtrip.as_list() == pytest.approx(disp_px.as_list(), abs=0.01)

    # Retina 2x backing pixels are strictly 2x Quartz points.
    bx1, by1, bx2, by2 = screen_pt_to_backing_px(screen_pt, display=d_main)
    assert (bx1, by1, bx2, by2) == pytest.approx(
        (screen_pt.x1 * 2.0, screen_pt.y1 * 2.0, screen_pt.x2 * 2.0, screen_pt.y2 * 2.0), abs=0.01
    )

    # Secondary display with negative X and positive Y offset.
    d_sec = _display_secondary()
    sec_pt = display_px_to_screen_pt(
        BoundingBox(x1=128.0, y1=83.2, x2=256.0, y2=166.4, coord_format="display_px_xyxy"),
        frame_width=1280,
        frame_height=832,
        display=d_sec,
    )
    assert sec_pt.x1 == pytest.approx(-1920.0 + 192.0, abs=0.01)
    assert sec_pt.y1 == pytest.approx(100.0 + 108.0, abs=0.01)
    assert screen_pt_to_backing_px(sec_pt, display=d_sec) == pytest.approx((384.0, 216.0, 768.0, 432.0), abs=0.01)

    # Reject cross-space confusion (cannot skip norm1000 -> display_px).
    with pytest.raises(CoordinateTransformError):
        display_px_to_screen_pt(norm, frame_width=1280, frame_height=832, display=d_main)
    with pytest.raises(CoordinateTransformError):
        display_px_to_viewport_px(norm, viewport=_measured_chrome_viewport())


def test_missing_or_unmeasured_viewport_and_display_fail_closed() -> None:
    disp_px = BoundingBox(x1=51.2, y1=168.9, x2=204.8, y2=225.5, coord_format="display_px_xyxy")

    # Never guess browser chrome offset when viewport metadata is absent or unmeasured.
    with pytest.raises(CoordinateTransformError, match="measured viewport"):
        display_px_to_viewport_px(disp_px, viewport=None)
    with pytest.raises(CoordinateTransformError, match="guessed offsets are disallowed"):
        ViewportGeometry.from_chrome_offsets(1280, 832, top_chrome_px=134.0, measured=False, source="guess")
    with pytest.raises(CoordinateTransformError, match="non-empty measurement source"):
        ViewportGeometry(origin_x_px=0.0, origin_y_px=134.0, width_px=1280.0, height_px=698.0, measured=True, source="")

    # Measured viewport converts cleanly back and forth and rejects out-of-viewport boxes (chrome click).
    vp = _measured_chrome_viewport()
    vp_box = display_px_to_viewport_px(disp_px, viewport=vp)
    assert vp_box.coord_format == "viewport_px_xyxy"
    assert viewport_px_to_display_px(vp_box, viewport=vp).as_list() == pytest.approx(disp_px.as_list(), abs=0.01)

    chrome_box = BoundingBox(x1=50.0, y1=20.0, x2=150.0, y2=60.0, coord_format="display_px_xyxy")
    with pytest.raises(CoordinateTransformError, match="outside measured viewport"):
        display_px_to_viewport_px(chrome_box, viewport=vp)

    # Never guess DisplayGeometry (scale=1.0 fallback is forbidden here).
    with pytest.raises(CoordinateTransformError, match="DisplayGeometry is required"):
        display_px_to_screen_pt(disp_px, frame_width=1280, frame_height=832, display=None)


def test_structured_inventory_parses_all_eight_stage143_controls() -> None:
    vp = _measured_chrome_viewport()
    raw_json = _stage143_gemini_yxyx_payload(vp)
    prompt = build_visual_inventory_prompt("List all visible controls.", provider="gemini:gemini-3.5-flash-lite")
    assert '"box_2d":[y1,x1,y2,x2]' in prompt
    assert '"coordinate_format":"norm1000_yxyx"' in prompt
    assert recommended_visual_max_tokens(8) >= 512

    analysis = parse_visual_analysis(
        raw_json,
        provider="gemini:gemini-3.5-flash-lite",
        frame_seq=10,
        frame_width=1280,
        frame_height=832,
    )
    assert analysis.parse_error == ""
    assert analysis.truncated is False
    assert analysis.coordinate_format == "norm1000_xyxy"
    assert analysis.raw_response == raw_json
    assert len(analysis.elements) == 8
    assert analysis.rejected_elements == ()

    # Verify every single one of the 8 controls round-trips back to its exact ground-truth viewport box!
    for idx, (exp_label, exp_type, exp_vp_norm) in enumerate(STAGE143_CONTROLS_VIEWPORT_NORM1000):
        el = analysis.elements[idx]
        assert el.label == exp_label
        assert el.element_type == exp_type
        assert el.box.coord_format == "norm1000_xyxy"
        assert el.raw_format == "norm1000_yxyx"
        assert el.confidence == pytest.approx(0.94)
        disp = norm1000_to_display_px(el.box, frame_width=1280, frame_height=832)
        actual_vp = display_px_to_viewport_px(disp, viewport=vp)
        got_vp_norm = [
            actual_vp.x1 * 1000.0 / vp.width_px,
            actual_vp.y1 * 1000.0 / vp.height_px,
            actual_vp.x2 * 1000.0 / vp.width_px,
            actual_vp.y2 * 1000.0 / vp.height_px,
        ]
        assert got_vp_norm == pytest.approx(exp_vp_norm, abs=0.25)

    # Compact serialized structure has required fields and zero image bytes.
    d = analysis.to_dict()
    assert set(d["elements"][0].keys()) >= {"label", "type", "box", "confidence", "coordinate_format"}
    assert "MOCKJPEG" not in json.dumps(d)


def test_truncated_and_malformed_responses_rejected_with_raw_preserved() -> None:
    # Exact Stage 14.3.6 truncated markdown reply -> 0 elements, verbatim raw preserved.
    res_trunc = parse_visual_analysis(
        STAGE1436_VERBATIM_TRUNCATED,
        provider="gemini:gemini-3.5-flash-lite",
        truncated=True,
        frame_seq=10,
        frame_width=1280,
        frame_height=832,
    )
    assert res_trunc.truncated is True
    assert res_trunc.parse_error == "truncated_response"
    assert res_trunc.elements == ()
    assert res_trunc.raw_response == STAGE1436_VERBATIM_TRUNCATED

    # Malformed / incomplete JSON even when truncated flag wasn't set.
    bad_json = '{"summary":"ok","controls":[{"label":"Back","type":"button","box_2d":[203,40'
    res_bad = parse_visual_analysis(bad_json, provider="gemini:gemini-3.5-flash-lite")
    assert res_bad.parse_error == "malformed_json"
    assert res_bad.elements == ()
    assert res_bad.raw_response == bad_json

    # Valid JSON with one valid control and several invalid entries isolates only bad ones.
    mixed = json.dumps(
        {
            "summary": "Mixed controls.",
            "coordinate_format": "norm1000_yxyx",
            "controls": [
                {"label": "Back", "type": "button", "box_2d": [203, 40, 271, 160], "confidence": 0.9},
                {"label": "BadReversed", "type": "button", "box_2d": [271, 40, 203, 160], "confidence": 0.9},
                {"label": "BadRange", "type": "button", "box_2d": [203, 40, 1200, 160], "confidence": 0.9},
                {"label": "BadConf", "type": "button", "box_2d": [203, 40, 271, 160], "confidence": 1.5},
                {"label": "MissingBox", "type": "button", "confidence": 0.8},
            ],
        }
    )
    res_mixed = parse_visual_analysis(mixed, provider="gemini:gemini-3.5-flash-lite")
    assert res_mixed.parse_error == ""
    assert len(res_mixed.elements) == 1 and res_mixed.elements[0].label == "Back"
    assert len(res_mixed.rejected_elements) == 4


def test_grounding_safety_never_authorizes_clicks_and_fails_closed() -> None:
    d_main = _display_retina_main()
    back_box = parse_gemini_box_2d([203, 40, 271, 160])
    el = DetectedElement(label="Back", element_type="button", box=back_box, confidence=0.95)
    ax_ok = _ax_table_from_norm_box(back_box, frame_seq=10, role="AXButton", label="Back")

    # Happy path: AX-grounded candidate STILL has can_authorize_click == False!
    ok = ground_visual_element(
        el,
        analysis_frame_seq=10,
        current_frame_seq=10,
        frame_width=1280,
        frame_height=832,
        display=d_main,
        ax_table=ax_ok,
    )
    assert ok.approved is True
    assert ok.reason == "grounded_ax_candidate"
    assert ok.can_authorize_click is False
    assert ok.requires_safety_gate is True
    assert ok.requires_wire_gate is True
    assert ok.ax_element_id == 1
    assert ok.ax_iou > 0.9

    # Fail closed on truncated output.
    assert (
        ground_visual_element(
            el,
            analysis_truncated=True,
            analysis_frame_seq=10,
            current_frame_seq=10,
            frame_width=1280,
            frame_height=832,
            display=d_main,
            ax_table=ax_ok,
        ).reason
        == "truncated_response"
    )
    # Fail closed on stale frame seq.
    assert (
        ground_visual_element(
            el,
            analysis_frame_seq=9,
            current_frame_seq=10,
            frame_width=1280,
            frame_height=832,
            display=d_main,
            ax_table=ax_ok,
        ).reason
        == "stale_frame_seq"
    )
    # Fail closed on missing frame seq.
    assert (
        ground_visual_element(
            el,
            analysis_frame_seq=None,
            current_frame_seq=10,
            frame_width=1280,
            frame_height=832,
            display=d_main,
            ax_table=ax_ok,
        ).reason
        == "missing_frame_seq"
    )
    # Fail closed on low confidence.
    low_el = DetectedElement(label="Back", element_type="button", box=back_box, confidence=0.45)
    assert (
        ground_visual_element(
            low_el,
            analysis_frame_seq=10,
            current_frame_seq=10,
            frame_width=1280,
            frame_height=832,
            display=d_main,
            ax_table=ax_ok,
        ).reason
        == "low_confidence"
    )
    # Fail closed when DisplayGeometry missing.
    assert (
        ground_visual_element(
            el,
            analysis_frame_seq=10,
            current_frame_seq=10,
            frame_width=1280,
            frame_height=832,
            display=None,
            ax_table=ax_ok,
        ).reason
        == "missing_display_geometry"
    )
    # Fail closed when AX table missing or stale.
    assert (
        ground_visual_element(
            el,
            analysis_frame_seq=10,
            current_frame_seq=10,
            frame_width=1280,
            frame_height=832,
            display=d_main,
            ax_table=None,
        ).reason
        == "no_ax_table"
    )
    ax_stale = _ax_table_from_norm_box(back_box, frame_seq=8)
    assert (
        ground_visual_element(
            el,
            analysis_frame_seq=10,
            current_frame_seq=10,
            frame_width=1280,
            frame_height=832,
            display=d_main,
            ax_table=ax_stale,
        ).reason
        == "stale_ax_table"
    )
    # Fail closed on ambiguous overlapping AX elements.
    disp = norm1000_to_display_px(back_box, frame_width=1280, frame_height=832)
    ax_ambig = _ax_table_from_norm_box(
        back_box,
        frame_seq=10,
        extra={
            2: {
                "role": "AXButton",
                "title": "BackOverlay",
                "x": round(disp.x1) + 2,
                "y": round(disp.y1),
                "w": round(disp.width()),
                "h": round(disp.height()),
                "enabled": True,
            }
        },
    )
    assert (
        ground_visual_element(
            el,
            analysis_frame_seq=10,
            current_frame_seq=10,
            frame_width=1280,
            frame_height=832,
            display=d_main,
            ax_table=ax_ambig,
        ).reason
        == "ambiguous_ax_match"
    )
    # Fail closed on disabled control and secure password field.
    ax_disabled = _ax_table_from_norm_box(back_box, frame_seq=10, enabled=False)
    assert (
        ground_visual_element(
            el,
            analysis_frame_seq=10,
            current_frame_seq=10,
            frame_width=1280,
            frame_height=832,
            display=d_main,
            ax_table=ax_disabled,
        ).reason
        == "ax_disabled"
    )
    ax_secure = _ax_table_from_norm_box(back_box, frame_seq=10, role="AXSecureTextField", label="")
    assert (
        ground_visual_element(
            el,
            analysis_frame_seq=10,
            current_frame_seq=10,
            frame_width=1280,
            frame_height=832,
            display=d_main,
            ax_table=ax_secure,
        ).reason
        == "ax_secure_field"
    )


def test_single_monotonic_timing_origin_and_inversion_detection() -> None:
    t = StreamTiming(request_start=100.0)
    t.headers_at = 104.9875
    t.first_token_at = 104.9890
    t.done_at = 105.7459
    snap = t.monotonic_snapshot()
    assert snap["timing_origin"] == "stream_timing"
    assert snap["timing_monotonic"] is True
    assert snap["headers_ms"] == 4987.5
    assert snap["first_token_ms"] == 4989.0
    assert snap["elapsed_ms"] == 5745.9
    assert snap["headers_ms"] <= snap["first_token_ms"] <= snap["elapsed_ms"]

    # Simulate the Stage 14.3.6 mixed-origin inversion (first_token_ms < headers_ms) -> flagged explicitly!
    inv = StreamTiming(request_start=100.0)
    inv.headers_at = 104.9875
    inv.first_token_at = 104.9852
    inv.done_at = 105.7459
    inv_snap = inv.monotonic_snapshot()
    assert inv_snap["timing_monotonic"] is False

    # extract_stream_timing_summary uses StreamTiming.request_start even if caller started_at differs.
    class _P:
        timing = t

    summary = extract_stream_timing_summary(_P(), started_at=99.9977)
    assert summary["timing_origin"] == "stream_timing"
    assert summary["timing_monotonic"] is True
    assert summary["headers_ms"] == 4987.5
    assert summary["first_token_ms"] == 4989.0
    assert summary["elapsed_ms"] == 5745.9


def test_inspect_screen_structured_end_to_end_offline() -> None:
    vp = _measured_chrome_viewport()
    raw_json = _stage143_gemini_yxyx_payload(vp)
    provider = _StructuredMockProvider(raw_json)
    frame = _frame(seq=10, display=_display_retina_main())
    back_box = parse_visual_analysis(raw_json, provider=provider).elements[0].box
    ax = _ax_table_from_norm_box(back_box, frame_seq=10, role="AXButton", label="Back")

    resp, analysis = asyncio.run(
        ConversationResponder(provider).inspect_screen_structured(
            "List every visible control.",
            frame=frame,
            ax_table=ax,
            expected_controls=8,
        )
    )
    assert resp.mode == "ai"
    assert provider.last_max_tokens is not None and provider.last_max_tokens >= 512
    assert len(analysis.elements) == 8
    assert analysis.elements[0].ax_element_id == 1
    assert analysis.raw_response == raw_json

    safe = build_safe_visual_result(
        ConversationResponse(text=resp.text, mode=resp.mode, language=resp.language, diagnostic=resp.diagnostic),
        provider,
        frame=frame,
        request_count=1,
        retry_count=0,
        http_status=200,
        visual_analysis=analysis,
    )
    assert safe["timing_origin"] == "stream_timing"
    assert safe["timing_monotonic"] is True
    assert safe["headers_ms"] <= safe["first_token_ms"] <= safe["elapsed_ms"]
    assert safe["visual_analysis"]["coordinate_format"] == "norm1000_xyxy"
    assert len(safe["visual_analysis"]["elements"]) == 8
    assert "MOCKJPEGDATA" not in json.dumps(safe)
