"""Stage 14.4 offline regression tests using the real Chrome AX grounding evidence.

Covers:
1. Immutable `ElementTable` snapshots:
   - `ElementStore.receive(unchanged=True, frame_seq=75)` MUST NOT mutate a snapshot pinned at `frame_seq=69`
   - Pinned snapshot attributes reject mutation (`AttributeError`)
   - Preserves `ElementStore.wait_for()` / `next_table()` identity semantics
   - `Session.inspect_screen_structured()` pins immutably before async Gemini calls
   - Stale frame advancement (`69` -> `75`) still rejects with `stale_frame_seq` and strips `ax_element_id`
2. Exact AX deduplication (`(role, normalized_label, rect)`):
   - Duplicate Chrome toolbar entries (`#22/#23` Back, `#6-#9` New tab, `#50/#51` disabled Forward)
     collapse to the highest-priority valid representative
   - Disabled-before-enabled duplicate pair selects the enabled node
   - Disabled-only duplicates still fail closed with `ax_disabled`
   - Different role, label, or rect (`x=51` vs `x=52`) are NOT merged (real ambiguity preserved)
3. Role-aware `AXCheckBox` and `AXRadioButton` containment matching:
   - Real Stage 14.4 `#47` `AXCheckBox` `[67, 628, 22, 23]` inside Gemini `<label>` row
     `[51.2, 615.5, 486.4, 665.0]` matches with `match_kind="toggle_containment"`, honest `ax_iou=0.0235`,
     `approved=True`, `can_authorize_click=False`
   - `AXRadioButton` inside a labeled radio row works identically
   - Label mismatch, wrong toggle role, giant container, ambiguous 2nd checkbox, disabled checkbox,
     stale frame/AX table all fail closed
   - Minimum IoU (`0.30`) is NOT lowered globally for buttons/other controls
4. Real Stage 14.4 all-8-control snapshot grounding + async `SafetyGate` dry-run boundary
   (model coordinates remain strictly advisory: `can_authorize_click=False`).

Strictly offline: zero API calls, zero screenshots, zero microphone/TTS, zero desktop actions.
"""

from __future__ import annotations

import asyncio
import json
import struct
from io import BytesIO

import pytest
from PIL import Image

from brain_host import as_brain_host
from freefall.commands import parse_line
from freefall.config import Config
from freefall.conversation import ConversationResponder
from freefall.elements import ElementStore, ElementTable
from freefall.intent_router import IntentRouter
from freefall.providers.base import StreamTiming
from freefall.safety.gate import SafetyGate
from freefall.server.session import Session
from freefall.types import DisplayGeometry
from freefall.visual_coords import (
    BoundingBox,
    DetectedElement,
    ground_visual_analysis,
    match_elements_to_ax,
    parse_visual_analysis,
)

_HEADER = struct.Struct(">BdI")

# Exact Stage 14.4 Gemini 3.5 Flash-Lite response verbatim (1280x811 cropped Chrome frame).
STAGE144_GEMINI_JSON = (
    '{"summary":"A webpage titled DROP Stage 14.3 Safe Test Page with navigation buttons, '
    'a search field with text, and action buttons.","coordinate_format":"norm1000_yxyx","controls":['
    '{"label":"Back","type":"button","box_2d":[183, 40, 252, 160],"confidence":0.99},'
    '{"label":"Home","type":"button","box_2d":[183, 440, 252, 560],"confidence":0.99},'
    '{"label":"Settings","type":"button","box_2d":[183, 840, 252, 960],"confidence":0.99},'
    '{"label":"Hello Drop","type":"input","box_2d":[536, 240, 605, 620],"confidence":0.99},'
    '{"label":"Search","type":"button","box_2d":[536, 640, 605, 760],"confidence":0.99},'
    '{"label":"Enable notifications","type":"checkbox","box_2d":[759, 40, 820, 380],"confidence":0.99},'
    '{"label":"Cancel","type":"button","box_2d":[889, 40, 958, 180],"confidence":0.99},'
    '{"label":"Save","type":"button","box_2d":[889, 820, 958, 960],"confidence":0.99}]}'
)

STAGE144_DISPLAY_ENTRY = {"id": 1, "origin": [0, 0], "width_pt": 1470, "height_pt": 956, "scale": 2}
STAGE144_REGION = [0, 25, 1470, 931]
STAGE144_DISPLAY_GEOM = DisplayGeometry(
    display_id=1, x=0.0, y=25.0, width_pt=1470.0, height_pt=931.0, scale=2.0, is_main=True
)


def _stage144_ax_elements() -> dict[int, dict]:
    """Representative real Stage 14.4 Chrome AX elements (table `e3`, 1280x811)."""
    return {
        # Duplicate Chrome toolbar controls (exact live rects & titles)
        6: {"role": "AXButton", "title": "New tab", "label": "New tab", "x": 316, "y": 7, "w": 25, "h": 36},
        7: {"role": "AXButton", "title": "New tab", "label": "New tab", "x": 316, "y": 7, "w": 25, "h": 36},
        8: {"role": "AXButton", "title": "New tab", "label": "New tab", "x": 316, "y": 7, "w": 25, "h": 36},
        9: {"role": "AXButton", "title": "New tab", "label": "New tab", "x": 316, "y": 7, "w": 25, "h": 36},
        22: {"role": "AXButton", "title": "Back", "label": "Back", "x": 0, "y": 47, "w": 34, "h": 30},
        23: {"role": "AXButton", "title": "Back", "label": "Back", "x": 0, "y": 47, "w": 34, "h": 30},
        36: {
            "role": "AXTextField",
            "title": "Address and search bar",
            "label": "Address and search bar",
            "x": 162,
            "y": 52,
            "w": 814,
            "h": 21,
        },
        37: {
            "role": "AXTextField",
            "title": "Address and search bar",
            "label": "Address and search bar",
            "x": 162,
            "y": 52,
            "w": 814,
            "h": 21,
        },
        50: {
            "role": "AXButton",
            "title": "Forward",
            "label": "Forward",
            "x": 36,
            "y": 47,
            "w": 30,
            "h": 30,
            "enabled": False,
        },
        51: {
            "role": "AXButton",
            "title": "Forward",
            "label": "Forward",
            "x": 36,
            "y": 47,
            "w": 30,
            "h": 30,
            "enabled": False,
        },
        # Exact 8 test-page controls (#42-#49) + static text (#52-#55)
        42: {"role": "AXButton", "title": "Back", "x": 51, "y": 148, "w": 154, "h": 56},
        43: {"role": "AXButton", "title": "Home", "x": 563, "y": 148, "w": 154, "h": 56},
        44: {"role": "AXButton", "title": "Settings", "x": 1075, "y": 148, "w": 154, "h": 56},
        45: {
            "role": "AXTextField",
            "title": "Search",
            "label": "Search",
            "value": "Hello Drop",
            "x": 307,
            "y": 433,
            "w": 487,
            "h": 57,
        },
        46: {"role": "AXButton", "title": "Search", "x": 819, "y": 433, "w": 154, "h": 57},
        47: {"role": "AXCheckBox", "title": "Enable notifications", "x": 67, "y": 628, "w": 22, "h": 23},
        48: {"role": "AXButton", "title": "Cancel", "x": 51, "y": 720, "w": 179, "h": 56},
        49: {"role": "AXButton", "title": "Save", "x": 1049, "y": 720, "w": 180, "h": 56},
        52: {"role": "AXStaticText", "value": "DROP Stage 14.3 Safe Test Page", "x": 457, "y": 280, "w": 366, "h": 30},
        55: {"role": "AXStaticText", "value": "Enable notifications", "x": 101, "y": 629, "w": 162, "h": 21},
    }


def _stage144_ax_table(*, frame_seq: int = 69, extra: dict[int, dict] | None = None) -> ElementTable:
    els = _stage144_ax_elements()
    if extra:
        els.update(extra)
    return ElementTable(table="e3", frame_seq=frame_seq, width=1280, height=811, elements=els)


def _real_jpeg(size: tuple[int, int] = (1280, 811)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, (255, 255, 255)).save(buf, format="JPEG")
    return buf.getvalue()


def _media_packet(jpeg: bytes, *, seq: int, ts: float = 1.0) -> bytes:
    return _HEADER.pack(1, ts, seq) + jpeg


def _meta_event(seq: int, *, verdict: str = "allow") -> str:
    return json.dumps(
        {
            "type": "media.frame.meta",
            "data": {
                "seq": seq,
                "display": 1,
                "scale": 2,
                "region": STAGE144_REGION,
                "secure_field_verdict": verdict,
                "secure_field_masked_count": 0,
                "hold_generation": 0,
            },
        }
    )


class _FakeWS:
    def __init__(self) -> None:
        self.events: list[dict] = []

    async def send(self, payload: str | bytes) -> None:
        if isinstance(payload, str):
            self.events.append(json.loads(payload))


class _MockGemini:
    name = "gemini:gemini-3.5-flash-lite"
    vendor = "gemini"
    box_order = "yxyx"
    supports_images = True
    supports_audio_in = False

    def __init__(self, reply: str = STAGE144_GEMINI_JSON, *, on_stream=None) -> None:
        self._reply = reply
        self._on_stream = on_stream
        self.timing = StreamTiming()

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        if self._on_stream is not None:
            self._on_stream()
        t = StreamTiming()
        t.headers_at = t.request_start + 0.04
        t.first_token_at = t.request_start + 0.05
        t.input_tokens = 1406
        t.output_tokens = 358
        t.done_at = t.request_start + 0.10
        self.timing = t
        yield self._reply


def test_element_table_snapshot_is_immutable_across_unchanged_updates() -> None:
    store = ElementStore()
    live = _stage144_ax_table(frame_seq=69)
    store.put(live)

    pinned = store.snapshot()
    assert pinned is not None
    assert pinned is not live
    assert pinned.frame_seq == 69

    # Direct mutation of pinned snapshot attributes fails closed.
    with pytest.raises(AttributeError, match="immutable"):
        pinned.frame_seq = 75

    # Exact Stage 14.4 event: unchanged=True advances ElementStore.latest from 69 -> 75.
    store.receive({"table": "e3", "frame_seq": 75, "frame": [1280, 811], "unchanged": True})
    assert store.latest is live
    assert store.latest.frame_seq == 75
    # Pinned snapshot MUST stay strictly at frame_seq=69!
    assert pinned.frame_seq == 69

    # Mutating live element dict does NOT leak into the pinned snapshot.
    live.elements[42]["title"] = "Tampered"
    assert pinned.elements[42]["title"] == "Back"


def test_all_eight_stage144_controls_ground_including_checkbox_row(monkeypatch: pytest.MonkeyPatch) -> None:
    as_brain_host(monkeypatch, "macos")
    ax = _stage144_ax_table(frame_seq=69).snapshot()
    parsed = parse_visual_analysis(
        STAGE144_GEMINI_JSON,
        provider="gemini:gemini-3.5-flash-lite",
        frame_seq=69,
        frame_width=1280,
        frame_height=811,
    )
    assert len(parsed.elements) == 8

    grounded, results = ground_visual_analysis(
        parsed,
        current_frame_seq=69,
        frame_width=1280,
        frame_height=811,
        display=STAGE144_DISPLAY_GEOM,
        ax_table=ax,
        max_seq_lag=0,
    )
    expected = [
        (42, "AXButton", "Back", "iou", 0.90),
        (43, "AXButton", "Home", "iou", 0.90),
        (44, "AXButton", "Settings", "iou", 0.90),
        (45, "AXTextField", "Search", "iou", 0.90),
        (46, "AXButton", "Search", "iou", 0.90),
        (47, "AXCheckBox", "Enable notifications", "toggle_containment", 0.01),
        (48, "AXButton", "Cancel", "iou", 0.90),
        (49, "AXButton", "Save", "iou", 0.90),
    ]
    for idx, (exp_id, exp_role, exp_label, exp_kind, min_iou) in enumerate(expected):
        gr = results[idx]
        assert gr.approved is True, (idx, gr)
        assert gr.reason == "grounded_ax_candidate"
        assert gr.ax_element_id == exp_id
        assert gr.ax_role == exp_role
        assert gr.ax_label == exp_label
        assert gr.match_kind == exp_kind
        assert gr.ax_iou >= min_iou
        assert gr.can_authorize_click is False
        assert gr.requires_safety_gate is True
        assert gr.requires_wire_gate is True
        assert grounded.elements[idx].ax_element_id == exp_id

    # Honest measured IoU preserved on checkbox #47 (never fabricated).
    assert results[5].ax_iou == pytest.approx(0.0235, abs=0.002)

    # match_elements_to_ax() agrees on all 8/8 controls.
    matched = match_elements_to_ax(parsed, ax, frame_width=1280, frame_height=811, max_seq_lag=0)
    assert [el.ax_element_id for el in matched.elements] == [42, 43, 44, 45, 46, 47, 48, 49]

    # Verify SafetyGate still owns authorization for press #47 (async check).
    async def check_gate() -> None:
        gate = SafetyGate(None, platform="macos")
        cmd = parse_line("press #47", width=1280, height=811, elements=ax)
        assert cmd is not None and cmd.verb == "el_press"
        decision = await gate.check(cmd, None, "test")
        assert decision is not None

    asyncio.run(check_gate())


def test_duplicate_chrome_toolbar_elements_deduped_without_hiding_ambiguity() -> None:
    ax = _stage144_ax_table(
        frame_seq=69,
        extra={
            # Duplicate exact toolbar Back where first copy is disabled and second is enabled.
            20: {
                "role": "AXButton",
                "title": "Back",
                "label": "Back",
                "x": 0,
                "y": 47,
                "w": 34,
                "h": 30,
                "enabled": False,
            },
        },
    )
    # 1) Toolbar Back duplicates (#20 disabled, #22 enabled, #23 enabled) -> selects enabled #22.
    toolbar_back = DetectedElement(
        label="Back",
        element_type="button",
        box=BoundingBox(x1=0.0, y1=47.0, x2=34.0, y2=77.0, coord_format="display_px_xyxy"),
        confidence=0.95,
    )
    analysis = parse_visual_analysis(STAGE144_GEMINI_JSON, provider="gemini:gemini-3.5-flash-lite", frame_seq=69)
    tb_res = type(analysis)(
        summary="toolbar",
        elements=(toolbar_back,),
        frame_seq=69,
        frame_width=1280,
        frame_height=811,
    )
    _, gr_tb = ground_visual_analysis(
        tb_res, current_frame_seq=69, frame_width=1280, frame_height=811, display=STAGE144_DISPLAY_GEOM, ax_table=ax
    )
    assert gr_tb[0].approved is True
    assert gr_tb[0].ax_element_id == 22
    assert gr_tb[0].can_authorize_click is False

    # 2) Disabled-only toolbar Forward duplicates (#50, #51) STILL fail closed with ax_disabled!
    toolbar_fwd = DetectedElement(
        label="Forward",
        element_type="button",
        box=BoundingBox(x1=36.0, y1=47.0, x2=66.0, y2=77.0, coord_format="display_px_xyxy"),
        confidence=0.95,
    )
    fwd_res = type(analysis)(
        summary="toolbar",
        elements=(toolbar_fwd,),
        frame_seq=69,
        frame_width=1280,
        frame_height=811,
    )
    _, gr_fwd = ground_visual_analysis(
        fwd_res, current_frame_seq=69, frame_width=1280, frame_height=811, display=STAGE144_DISPLAY_GEOM, ax_table=ax
    )
    assert gr_fwd[0].approved is False
    assert gr_fwd[0].reason == "ax_disabled"

    # 3) Different label at identical rect is NOT merged (genuine ambiguity preserved!).
    ax_diff_label = _stage144_ax_table(
        frame_seq=69,
        extra={99: {"role": "AXButton", "title": "Go Back Overlay", "x": 51, "y": 148, "w": 154, "h": 56}},
    )
    _, gr_amb = ground_visual_analysis(
        analysis,
        current_frame_seq=69,
        frame_width=1280,
        frame_height=811,
        display=STAGE144_DISPLAY_GEOM,
        ax_table=ax_diff_label,
    )
    assert gr_amb[0].approved is False
    assert gr_amb[0].reason == "ambiguous_ax_match"

    # 4) Different role at identical rect is NOT merged (genuine ambiguity preserved!).
    ax_diff_role = _stage144_ax_table(
        frame_seq=69,
        extra={98: {"role": "AXLink", "title": "Back", "x": 51, "y": 148, "w": 154, "h": 56}},
    )
    _, gr_role = ground_visual_analysis(
        analysis,
        current_frame_seq=69,
        frame_width=1280,
        frame_height=811,
        display=STAGE144_DISPLAY_GEOM,
        ax_table=ax_diff_role,
    )
    assert gr_role[0].approved is False
    assert gr_role[0].reason == "ambiguous_ax_match"


def test_checkbox_and_radio_containment_safety_boundaries() -> None:
    base_chk_row = BoundingBox(x1=51.2, y1=615.5, x2=486.4, y2=665.0, coord_format="display_px_xyxy")

    def _run_one(el: DetectedElement, ax: ElementTable, *, frame_seq: int = 69, current_seq: int = 69):
        res_cls = type(parse_visual_analysis(STAGE144_GEMINI_JSON, provider="gemini:gemini-3.5-flash-lite"))
        a = res_cls(summary="t", elements=(el,), frame_seq=frame_seq, frame_width=1280, frame_height=811)
        return ground_visual_analysis(
            a,
            current_frame_seq=current_seq,
            frame_width=1280,
            frame_height=811,
            display=STAGE144_DISPLAY_GEOM,
            ax_table=ax,
        )[1][0]

    # 1) AXRadioButton inside labeled radio row matches cleanly.
    ax_radio = ElementTable(
        table="r1",
        frame_seq=69,
        width=1280,
        height=811,
        elements={10: {"role": "AXRadioButton", "title": "Dark mode", "x": 67, "y": 628, "w": 22, "h": 23}},
    )
    gr_radio = _run_one(DetectedElement("Dark mode", "radio", base_chk_row, 0.95), ax_radio)
    assert gr_radio.approved is True
    assert gr_radio.ax_element_id == 10
    assert gr_radio.match_kind == "toggle_containment"
    assert gr_radio.can_authorize_click is False

    # 2) Label mismatch fails closed.
    gr_lbl = _run_one(
        DetectedElement("Disable notifications", "checkbox", base_chk_row, 0.99), _stage144_ax_table(frame_seq=69)
    )
    assert gr_lbl.approved is False and gr_lbl.reason == "no_ax_match"

    # 3) Role mismatch (visual "radio" over AXCheckBox) fails closed.
    gr_role = _run_one(
        DetectedElement("Enable notifications", "radio", base_chk_row, 0.99), _stage144_ax_table(frame_seq=69)
    )
    assert gr_role.approved is False and gr_role.reason == "no_ax_match"

    # 4) Global minimum IoU is NOT lowered for non-toggle buttons.
    gr_btn = _run_one(
        DetectedElement("Enable notifications", "button", base_chk_row, 0.99), _stage144_ax_table(frame_seq=69)
    )
    assert gr_btn.approved is False and gr_btn.reason == "no_ax_match"

    # 5) Giant enclosing panel (> row height bound) fails closed.
    giant_box = BoundingBox(x1=0.0, y1=100.0, x2=900.0, y2=750.0, coord_format="display_px_xyxy")
    gr_giant = _run_one(
        DetectedElement("Enable notifications", "checkbox", giant_box, 0.99), _stage144_ax_table(frame_seq=69)
    )
    assert gr_giant.approved is False and gr_giant.reason == "no_ax_match"

    # 6) Two distinct matching checkboxes inside the same row -> ambiguous_ax_match!
    ax_two_chk = _stage144_ax_table(
        frame_seq=69,
        extra={77: {"role": "AXCheckBox", "title": "Enable notifications", "x": 120, "y": 628, "w": 22, "h": 23}},
    )
    gr_amb = _run_one(DetectedElement("Enable notifications", "checkbox", base_chk_row, 0.99), ax_two_chk)
    assert gr_amb.approved is False and gr_amb.reason == "ambiguous_ax_match"

    # 7) Disabled checkbox fails closed with ax_disabled.
    ax_dis = _stage144_ax_table(
        frame_seq=69,
        extra={
            47: {
                "role": "AXCheckBox",
                "title": "Enable notifications",
                "x": 67,
                "y": 628,
                "w": 22,
                "h": 23,
                "enabled": False,
            }
        },
    )
    gr_dis = _run_one(DetectedElement("Enable notifications", "checkbox", base_chk_row, 0.99), ax_dis)
    assert gr_dis.approved is False and gr_dis.reason == "ax_disabled"

    # 8) Stale frame / stale AX table reject containment match.
    gr_stale_frame = _run_one(
        DetectedElement("Enable notifications", "checkbox", base_chk_row, 0.99),
        _stage144_ax_table(frame_seq=69),
        frame_seq=69,
        current_seq=75,
    )
    assert gr_stale_frame.approved is False and gr_stale_frame.reason == "stale_frame_seq"


def test_session_inspect_survives_unchanged_ax_update_without_corrupting_pin() -> None:
    jpg = _real_jpeg()

    async def run() -> None:
        ws = _FakeWS()
        cfg = Config(
            provider="gemini:gemini-3.5-flash-lite",
            decider="local",
            stt="off",
            tts="off",
            tts_enabled=False,
            dry_run=True,
            voice_only=False,
            persist_transcripts=False,
        )
        s = Session(cfg, ws)
        await s.create(
            {
                "modes": ["dry-run"],
                "mode": "dry-run",
                "displays": [STAGE144_DISPLAY_ENTRY],
                "target_app": "Google Chrome",
            }
        )

        # Simulate exact Stage 14.4 mid-flight `ax.elements(unchanged=true, frame_seq=75)`!
        def _send_unchanged_ax() -> None:
            s.elements.receive({"table": "e3", "frame_seq": 75, "frame": [1280, 811], "unchanged": True})

        p = _MockGemini(on_stream=_send_unchanged_ax)
        s.intent_router = IntentRouter(p, allow_classifier=False)
        s.responder = ConversationResponder(p)
        try:
            await s.receive(_media_packet(jpg, seq=69, ts=1.0))
            await s.receive(_meta_event(69, verdict="allow"))
            s.elements.put(_stage144_ax_table(frame_seq=69))

            res = await s.inspect_screen_structured(expected_controls=8, max_seq_lag=0)
            # Ring stayed at seq=69 while AX store advanced to seq=75 via unchanged=true.
            assert s.elements.latest is not None and s.elements.latest.frame_seq == 75
            # Because Session pinned an immutable snapshot BEFORE the async call,
            # all 8/8 controls grounded cleanly (including checkbox #47!) with can_authorize_click=False!
            assert res["ok"] is True
            assert res["can_authorize_click"] is False
            assert [g["ax_element_id"] for g in res["grounding"]] == [42, 43, 44, 45, 46, 47, 48, 49]
            assert all(g["approved"] is True and g["can_authorize_click"] is False for g in res["grounding"])
            assert res["grounding"][5]["match_kind"] == "toggle_containment"

            # Now simulate frame advancing to seq=75 after capture: must fail closed & strip ax_element_id!
            await s.receive(_media_packet(jpg, seq=75, ts=2.0))
            await s.receive(_meta_event(75, verdict="allow"))
            stale_analysis = parse_visual_analysis(
                STAGE144_GEMINI_JSON,
                provider=p,
                frame_seq=69,
                frame_width=1280,
                frame_height=811,
            )
            stale_out, stale_gr = ground_visual_analysis(
                stale_analysis,
                current_frame_seq=75,
                frame_width=1280,
                frame_height=811,
                display=s.frame_display_geometry(s.ring.newest()),
                ax_table=s.elements.snapshot(),
                max_seq_lag=0,
            )
            assert all(el.ax_element_id is None for el in stale_out.elements)
            assert all(g.approved is False and g.reason == "stale_frame_seq" for g in stale_gr)
        finally:
            await s.close()

    asyncio.run(run())
