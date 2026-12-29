"""Stage 14.3.9 offline regression tests for Stage 14.3.8 integration fixes.

Covers:
1. IntentRouter classification:
   - Read-only visual control-list queries (including exact Stage 14.3.8 prompt
     naming Back, Home, Settings, Search input, Search button, Cancel, Save)
   - Genuine action commands and visual+imperative prompts keep routing to action/compound
   - Telugu / Tenglish visual inventory prompts
2. Fail-closed DisplayGeometry resolution from `session.displays` + `frame.meta`
   (including cropped `region`, Retina `scale=2`, secondary display offsets, scale mismatch)
3. End-to-end `Session.inspect_screen_structured()` + AX element grounding:
   - Fresh exact match enriches `ax_element_id` & `screen_box`, ALWAYS `can_authorize_click=False`
   - Stale frame advancing mid-stream strips `ax_element_id` and fails closed (`stale_frame_seq`)
   - Missing geometry, stale AX table, low confidence, ambiguous overlap, disabled & secure fields
   - `voice_only=True` and missing/denied `secure_field_verdict` make zero provider calls
4. Capability registry accuracy (`live_verification.vision == "verified"` while
   `structured_json`, `tools`, and click authorization stay unverified / False).

Strictly offline: zero API calls, zero screenshots, zero microphone/TTS, zero desktop actions.
"""

from __future__ import annotations

import asyncio
import json
import struct
from io import BytesIO

import pytest
from PIL import Image

from freefall.config import Config
from freefall.conversation import ConversationResponder
from freefall.elements import ElementTable
from freefall.intent_router import IntentRouter, is_visual_screen_question
from freefall.providers.base import StreamTiming
from freefall.providers.fallback import CAPABILITY_REGISTRY
from freefall.server.session import Session
from freefall.types import DisplayGeometry, Frame
from freefall.visual_coords import (
    DetectedElement,
    ground_visual_analysis,
    parse_gemini_box_2d,
    parse_visual_analysis,
    resolve_frame_display_geometry,
)

_HEADER = struct.Struct(">BdI")

STAGE1438_EXACT_PROMPT = (
    "List all visible controls on my screen including Back, Home, Settings, "
    "Search input, Search button, Enable notifications checkbox, Cancel, and Save."
)

STAGE1438_GEMINI_JSON = json.dumps(
    {
        "summary": "Screenshot of Google Chrome showing DROP Stage 14.3 Safe Test Page.",
        "coordinate_format": "norm1000_yxyx",
        "controls": [
            {"label": "Back", "type": "button", "box_2d": [204, 40, 272, 160], "confidence": 0.99},
            {"label": "Home", "type": "button", "box_2d": [204, 440, 272, 560], "confidence": 0.99},
            {"label": "Settings", "type": "button", "box_2d": [204, 840, 272, 960], "confidence": 0.99},
            {"label": "Hello Drop", "type": "input", "box_2d": [548, 240, 615, 620], "confidence": 0.99},
            {"label": "Search", "type": "button", "box_2d": [548, 640, 615, 760], "confidence": 0.99},
            {"label": "Enable notifications", "type": "checkbox", "box_2d": [765, 40, 825, 380], "confidence": 0.99},
            {"label": "Cancel", "type": "button", "box_2d": [891, 40, 959, 180], "confidence": 0.99},
            {"label": "Save", "type": "button", "box_2d": [891, 820, 959, 960], "confidence": 0.99},
        ],
    }
)

MAC_DISPLAYS = {
    1: {"id": 1, "origin": [0, 0], "width_pt": 1470, "height_pt": 956, "scale": 2},
    2: {"id": 2, "origin": [-1920, 80], "width_pt": 1920, "height_pt": 1080, "scale": 2},
}


def _real_jpeg(size: tuple[int, int] = (1280, 832)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, (255, 255, 255)).save(buf, format="JPEG")
    return buf.getvalue()


def _media_packet(jpeg: bytes, *, seq: int, ts: float = 1.0) -> bytes:
    return _HEADER.pack(1, ts, seq) + jpeg


def _meta_event(seq: int, *, verdict: str = "allow", display: int = 1, scale: int = 2) -> str:
    return json.dumps(
        {
            "type": "media.frame.meta",
            "data": {
                "seq": seq,
                "display": display,
                "scale": scale,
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


class _StructuredGeminiMock:
    name = "gemini:gemini-3.5-flash-lite"
    vendor = "gemini"
    box_order = "yxyx"
    supports_images = True
    supports_audio_in = False

    def __init__(self, reply: str = STAGE1438_GEMINI_JSON, *, on_stream=None) -> None:
        self._reply = reply
        self._on_stream = on_stream
        self.timing = StreamTiming()
        self.calls: int = 0

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        self.calls += 1
        if self._on_stream is not None:
            self._on_stream()
        t = StreamTiming()
        t.headers_at = t.request_start + 0.05
        t.first_token_at = t.request_start + 0.06
        t.input_tokens = 1378
        t.output_tokens = 425
        t.done_at = t.request_start + 0.12
        self.timing = t
        yield self._reply


def _ax_back_table(*, frame_seq: int = 71, role: str = "AXButton", enabled: bool = True, extra=None) -> ElementTable:
    # Back button canonical norm1000 [40, 204, 160, 272] on 1280x832 -> [51, 170, 205, 226]
    els = {
        1: {
            "role": role,
            "title": "" if role == "AXSecureTextField" else "Back",
            "x": 51,
            "y": 170,
            "w": 154,
            "h": 56,
            "enabled": enabled,
        }
    }
    if extra:
        els.update(extra)
    return ElementTable(table="t1", frame_seq=frame_seq, width=1280, height=832, elements=els)


@pytest.mark.parametrize(
    "text",
    [
        STAGE1438_EXACT_PROMPT,
        "List all visible controls on my screen.",
        "Show the buttons on this screen: Back, Home, Settings, Search, Save.",
        "Identify all visible elements including Search input and Cancel button.",
        "What controls are currently visible on my screen?",
        "screen meeda unna controls list cheyi",
        "స్క్రీన్ మీద కనిపించే బటన్లు చెప్పు",
    ],
)
def test_intent_router_keeps_read_only_control_lists_visual(text: str) -> None:
    assert is_visual_screen_question(text) is True
    decision = asyncio.run(IntentRouter(allow_classifier=False).route(text))
    assert decision.category == "conversation", decision
    assert decision.visual_query is True, decision


@pytest.mark.parametrize(
    "text",
    [
        "Search Python tutorials",
        "Click the Save button",
        "Open Settings",
        "Press Back",
        "Save this document",
        "List all visible controls and click Save.",
        "List all visible controls and open Settings.",
        "List all visible controls and search for Python tutorials.",
        "Where is the Save button and click it?",
        "What does the result label say?",  # benchmark exclusion preserved
    ],
)
def test_intent_router_preserves_genuine_actions_and_imperatives(text: str) -> None:
    assert is_visual_screen_question(text) is False
    if text != "What does the result label say?":
        decision = asyncio.run(IntentRouter(allow_classifier=False).route(text))
        assert decision.category == "desktop_action", decision
        assert decision.visual_query is False, decision


def test_intent_router_splits_visual_question_plus_action_compound() -> None:
    text = "List all visible controls on my screen and then click Save"
    decision = asyncio.run(IntentRouter(allow_classifier=False).route(text))
    assert decision.category == "compound_conversation_action", decision
    assert "List all visible controls" in decision.conversation_text
    assert decision.action_text.lower() == "click save"


def test_resolve_frame_display_geometry_and_fail_closed_cases() -> None:
    # Live wire layout: frame.display is None, geometry comes from session.displays + frame.meta.
    frame = Frame(jpeg=b"x", width=1280, height=832, t=1.0, seq=71, meta={"display": 1, "scale": 2})
    g = resolve_frame_display_geometry(frame, MAC_DISPLAYS, main_display_id=1)
    assert g == DisplayGeometry(display_id=1, x=0.0, y=0.0, width_pt=1470.0, height_pt=956.0, scale=2.0, is_main=True)

    # Secondary display offset preserved.
    f2 = Frame(jpeg=b"x", width=1280, height=720, t=1.0, seq=1, meta={"display": 2, "scale": 2})
    g2 = resolve_frame_display_geometry(f2, MAC_DISPLAYS, main_display_id=1)
    assert g2 == DisplayGeometry(
        display_id=2, x=-1920.0, y=80.0, width_pt=1920.0, height_pt=1080.0, scale=2.0, is_main=False
    )

    # Cropped target-app capture respects `region` Quartz point rect.
    fc = Frame(
        jpeg=b"x",
        width=800,
        height=600,
        t=1.0,
        seq=2,
        meta={"display": 1, "scale": 2, "region": [100, 120, 800, 600]},
    )
    gc = resolve_frame_display_geometry(fc, MAC_DISPLAYS, main_display_id=1)
    assert gc is not None and (gc.x, gc.y, gc.width_pt, gc.height_pt, gc.scale) == (100.0, 120.0, 800.0, 600.0, 2.0)

    # Explicit frame.display takes precedence when valid.
    exp = DisplayGeometry(display_id=9, x=10.0, y=20.0, width_pt=1000.0, height_pt=700.0, scale=2.0, is_main=False)
    fe = Frame(jpeg=b"x", width=1000, height=700, t=1.0, seq=3, display=exp, meta={})
    assert resolve_frame_display_geometry(fe, None) == exp

    # Fail-closed cases: never fabricate scale=1.0, origins, or chrome offsets.
    assert resolve_frame_display_geometry(None, MAC_DISPLAYS) is None
    assert resolve_frame_display_geometry(frame, None) is None
    assert resolve_frame_display_geometry(frame, {}) is None
    assert (
        resolve_frame_display_geometry(
            Frame(jpeg=b"x", width=1280, height=832, t=1.0, seq=4, meta={"display": 1, "scale": 1}),
            MAC_DISPLAYS,  # disagrees with display scale=2
        )
        is None
    )
    assert (
        resolve_frame_display_geometry(
            Frame(jpeg=b"x", width=1280, height=832, t=1.0, seq=5, meta={"display": True}),
            MAC_DISPLAYS,
        )
        is None
    )
    assert (
        resolve_frame_display_geometry(
            Frame(jpeg=b"x", width=1280, height=832, t=1.0, seq=6, meta={"display": 1, "region": [0, 0, -5, 100]}),
            MAC_DISPLAYS,
        )
        is None
    )
    assert (
        resolve_frame_display_geometry(
            Frame(jpeg=b"x", width=1280, height=832, t=1.0, seq=7, meta={"display": 1}),
            {1: {"id": 1, "origin": [0, 0], "width_pt": 0, "height_pt": 956, "scale": 2}},
        )
        is None
    )


def test_session_inspect_screen_structured_geometry_ax_and_stale_frame() -> None:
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
        p = _StructuredGeminiMock()
        s = Session(cfg, ws)
        await s.create(
            {
                "modes": ["dry-run"],
                "mode": "dry-run",
                "displays": [MAC_DISPLAYS[1]],
                "target_app": "Google Chrome",
            }
        )
        s.intent_router = IntentRouter(p, allow_classifier=False)
        s.responder = ConversationResponder(p)
        try:
            # 1) Fresh frame + live session.displays (frame.display is None) + fresh AX match.
            await s.receive(_media_packet(jpg, seq=71, ts=1.0))
            await s.receive(_meta_event(71, verdict="allow", display=1, scale=2))
            s.elements.put(_ax_back_table(frame_seq=71))
            res = await s.inspect_screen_structured(expected_controls=8)
            assert res["ok"] is True
            assert res["display_geometry_available"] is True
            assert res["ax_table_present"] is True
            assert res["can_authorize_click"] is False
            assert len(res["visual_analysis"]["elements"]) == 8
            g0 = res["grounding"][0]
            assert g0["approved"] is True
            assert g0["reason"] == "grounded_ax_candidate"
            assert g0["ax_element_id"] == 1
            assert g0["can_authorize_click"] is False
            assert g0["requires_safety_gate"] is True
            assert g0["requires_wire_gate"] is True
            assert g0["screen_box"] == pytest.approx([58.8, 195.024, 235.2, 260.032], abs=0.05)
            # Non-AX-matched controls remain unapproved with can_authorize_click=False.
            assert res["grounding"][1]["approved"] is False
            assert res["grounding"][1]["reason"] == "no_ax_match"
            assert res["grounding"][1]["can_authorize_click"] is False

            # 2) Frame advances mid-stream -> MUST strip ax_element_id & fail closed!
            pushed = False

            async def push_newer() -> None:
                await s.receive(_media_packet(jpg, seq=76, ts=2.0))
                await s.receive(_meta_event(76, verdict="allow", display=1, scale=2))

            def _once_push() -> None:
                nonlocal pushed
                if not pushed:
                    pushed = True
                    asyncio.get_running_loop().create_task(push_newer())

            p2 = _StructuredGeminiMock(on_stream=_once_push)
            s.responder = ConversationResponder(p2)
            res_stale = await s.inspect_screen_structured(expected_controls=8, max_seq_lag=0)
            await asyncio.sleep(0)
            assert res_stale["can_authorize_click"] is False
            assert res_stale["frame_seq"] == 71
            # Reset responder to non-mutating mock for subsequent steps.
            s.responder = ConversationResponder(p)

            # Deterministic stale-frame check via ground_visual_analysis.
            analysis = parse_visual_analysis(
                STAGE1438_GEMINI_JSON,
                provider=p,
                frame_seq=71,
                frame_width=1280,
                frame_height=832,
            )
            fresh_disp = s.frame_display_geometry(s.ring.newest())
            updated, g_fresh = ground_visual_analysis(
                analysis,
                current_frame_seq=71,
                frame_width=1280,
                frame_height=832,
                display=fresh_disp,
                ax_table=_ax_back_table(frame_seq=71),
            )
            assert updated.elements[0].ax_element_id == 1
            assert g_fresh[0].can_authorize_click is False
            # Now advance current_frame_seq to 76 -> ax_element_id MUST be stripped!
            stale_updated, g_stale = ground_visual_analysis(
                updated,
                current_frame_seq=76,
                frame_width=1280,
                frame_height=832,
                display=fresh_disp,
                ax_table=_ax_back_table(frame_seq=71),
            )
            assert stale_updated.elements[0].ax_element_id is None
            assert stale_updated.elements[0].ax_iou is None
            assert g_stale[0].approved is False
            assert g_stale[0].reason == "stale_frame_seq"
            assert g_stale[0].can_authorize_click is False

            # 3) Missing display metadata fails closed cleanly.
            s.displays.clear()
            res_nodisp = await s.inspect_screen_structured(expected_controls=8)
            assert res_nodisp["display_geometry_available"] is False
            assert res_nodisp["grounding"][0]["approved"] is False
            assert res_nodisp["grounding"][0]["reason"] == "missing_display_geometry"
            assert res_nodisp["can_authorize_click"] is False

            # 4) Privacy denial prevents provider call completely.
            calls_before = p.calls
            await s.receive(_media_packet(jpg, seq=80, ts=3.0))
            await s.receive(_meta_event(80, verdict="deny", display=1, scale=2))
            res_denied = await s.inspect_screen_structured(expected_controls=8)
            assert res_denied["ok"] is False
            assert res_denied["error_code"] == "secure_mask_denied"
            assert p.calls == calls_before
        finally:
            await s.close()

        # 5) Voice-only mode fails closed with zero provider calls.
        vo_cfg = Config(
            provider="gemini:gemini-3.5-flash-lite",
            decider="local",
            stt="off",
            tts="off",
            tts_enabled=False,
            dry_run=True,
            voice_only=True,
            persist_transcripts=False,
        )
        s_vo = Session(vo_cfg, _FakeWS())
        s_vo.responder = ConversationResponder(p)
        try:
            res_vo = await s_vo.inspect_screen_structured(expected_controls=8)
            assert res_vo["ok"] is False
            assert res_vo["error_code"] == "voice_only"
            assert res_vo["can_authorize_click"] is False
        finally:
            await s_vo.close()

    asyncio.run(run())


def test_ax_grounding_low_conf_stale_ax_ambiguous_disabled_secure_fail_closed() -> None:
    disp = DisplayGeometry(display_id=1, x=0.0, y=0.0, width_pt=1470.0, height_pt=956.0, scale=2.0, is_main=True)
    back = parse_gemini_box_2d([204, 40, 272, 160])
    analysis = parse_visual_analysis(
        STAGE1438_GEMINI_JSON,
        provider="gemini:gemini-3.5-flash-lite",
        frame_seq=71,
        frame_width=1280,
        frame_height=832,
    )
    # Low confidence rejected.
    low_analysis = type(analysis)(
        summary=analysis.summary,
        elements=(DetectedElement(label="Back", element_type="button", box=back, confidence=0.5),),
        frame_seq=71,
        frame_width=1280,
        frame_height=832,
    )
    _, g_low = ground_visual_analysis(
        low_analysis,
        current_frame_seq=71,
        frame_width=1280,
        frame_height=832,
        display=disp,
        ax_table=_ax_back_table(frame_seq=71),
    )
    assert g_low[0].reason == "low_confidence" and g_low[0].can_authorize_click is False

    # Stale AX table rejected.
    _, g_old_ax = ground_visual_analysis(
        low_analysis.__class__(
            summary="",
            elements=(analysis.elements[0],),
            frame_seq=71,
            frame_width=1280,
            frame_height=832,
        ),
        current_frame_seq=71,
        frame_width=1280,
        frame_height=832,
        display=disp,
        ax_table=_ax_back_table(frame_seq=69),
    )
    assert g_old_ax[0].reason == "stale_ax_table" and g_old_ax[0].can_authorize_click is False

    # Ambiguous overlapping AX elements rejected.
    _, g_ambig = ground_visual_analysis(
        analysis,
        current_frame_seq=71,
        frame_width=1280,
        frame_height=832,
        display=disp,
        ax_table=_ax_back_table(
            frame_seq=71,
            extra={2: {"role": "AXButton", "title": "Back2", "x": 52, "y": 170, "w": 154, "h": 56, "enabled": True}},
        ),
    )
    assert g_ambig[0].reason == "ambiguous_ax_match" and g_ambig[0].can_authorize_click is False

    # Disabled and secure password controls rejected.
    _, g_dis = ground_visual_analysis(
        analysis,
        current_frame_seq=71,
        frame_width=1280,
        frame_height=832,
        display=disp,
        ax_table=_ax_back_table(frame_seq=71, enabled=False),
    )
    assert g_dis[0].reason == "ax_disabled" and g_dis[0].can_authorize_click is False

    _, g_sec = ground_visual_analysis(
        analysis,
        current_frame_seq=71,
        frame_width=1280,
        frame_height=832,
        display=disp,
        ax_table=_ax_back_table(frame_seq=71, role="AXSecureTextField"),
    )
    assert g_sec[0].reason == "ax_secure_field" and g_sec[0].can_authorize_click is False


def test_capability_registry_records_only_read_only_vision_verified() -> None:
    gem = CAPABILITY_REGISTRY["gemini:gemini-3.5-flash-lite"]
    assert gem.live_verification.text == "verified"
    assert gem.live_verification.streaming == "verified"
    assert gem.live_verification.vision == "verified"
    assert gem.structured_json is False and gem.live_verification.structured_json == "unverified"
    assert gem.tools is False and gem.live_verification.tools == "unverified"
    assert "desktop automation" in gem.notes.lower()
    assert "not live-verified" in gem.notes.lower()
