"""Stage 14.3.1 offline regression tests for:
- Typed-text routing (`input.text.append` -> `Session.handle_turn()`) when `voice_only=False`
- `IntentRouter` visual-screen detection (`Analyze the visible interface.`)
- `StreamTiming.request_start` and result-preservation on diagnostic/timing failures
- Fail-closed `evaluate_frame_privacy()` / `FrameGuard` / `SecureFieldMask` verdicts
- `Frame.mime` JPEG/PNG handling without breaking ScreenCaptureKit JPEG frames

Strictly offline: zero API calls, zero screenshots, zero app launches.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from freefall.config import Config
from freefall.conversation import (
    ConversationResponder,
    ConversationResponse,
    build_safe_visual_result,
    extract_stream_timing_summary,
)
from freefall.intent_router import IntentRouter, is_visual_screen_question
from freefall.privacy import FrameGuard, evaluate_frame_privacy
from freefall.providers.base import Frame, Message, StreamTiming
from freefall.server.session import Session


class _FakeWS:
    def __init__(self) -> None:
        self.events: list[dict] = []

    async def send(self, payload: str | bytes) -> None:
        if isinstance(payload, str):
            self.events.append(json.loads(payload))


class _VisualMockProvider:
    def __init__(self, reply: str = "Visible: Back button.", *, key: str = "SECRET_KEY_ABC") -> None:
        self.name = "gemini:gemini-3.5-flash-lite"
        self.supports_images = True
        self.supports_audio_in = False
        self._key = key
        self._reply = reply
        self.timing = StreamTiming()
        self.calls: list[tuple[list[Message], tuple[Frame, ...]]] = []

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        self.calls.append((list(messages), tuple(images)))
        t = StreamTiming()
        t.headers_at = t.request_start + 0.12
        t.first_token_at = t.request_start + 0.18
        t.input_tokens = 200
        t.output_tokens = 24
        t.done_at = t.request_start + 0.45
        self.timing = t
        yield self._reply


class _ExplodingTimingProvider:
    name = "gemini:gemini-3.5-flash-lite"
    supports_images = True
    supports_audio_in = False

    def __init__(self, reply: str = "Kept reply despite timing crash.") -> None:
        self._reply = reply
        self.calls = 0

    @property
    def timing(self):
        raise AttributeError("'StreamTiming' object has no attribute 'started_at'")

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        self.calls += 1
        yield self._reply


def _jpeg_frame(*, seq: int = 1, meta: dict | None = None) -> Frame:
    return Frame(
        jpeg=b"\xff\xd8\xff\xe0MOCKJPEG\xff\xd9", width=1280, height=832, t=1.0, seq=seq, meta=dict(meta or {})
    )


def _make_session(cfg: Config, provider, ws: _FakeWS) -> Session:
    s = Session(cfg, ws)
    s.intent_router = IntentRouter(provider, allow_classifier=False)
    s.responder = ConversationResponder(provider)
    return s


def test_visual_query_detects_analyze_visible_interface_without_false_positive() -> None:
    assert is_visual_screen_question("Analyze the visible interface.") is True
    assert is_visual_screen_question("Inspect the visible screen and list buttons.") is True
    assert is_visual_screen_question("What is currently visible on my screen?") is True
    # Preserve existing bench exclusion.
    assert is_visual_screen_question("What does the result label say?") is False
    assert is_visual_screen_question("Tell me a joke about databases.") is False


def test_typed_text_routes_through_handle_turn_when_full_mode() -> None:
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
        p = _VisualMockProvider("I see the Back and Save buttons.")
        s = _make_session(cfg, p, ws)
        s.ring.push(_jpeg_frame(meta={"secure_field_verdict": "mask"}), seq=1)

        started: list[tuple[str, bool, object]] = []

        async def fake_start(text: str, user: bool = True):
            started.append((text, user, s.request_pointer))
            return {"task_id": 999, "status": "dry-run"}

        s.start = fake_start  # type: ignore[method-assign]
        try:
            # 1) Typed conversation turn -> responder.respond(), 0 tasks, 0 start() calls.
            await s.receive(json.dumps({"type": "input.text.append", "data": {"text": "Explain recursion simply."}}))
            assert started == []
            assert s.tasks.list() == []
            assert len(p.calls) == 1 and p.calls[0][1] == ()

            # 2) Typed visual question -> responder.respond_visual() with frame attached, 0 start() calls.
            await s.receive(
                json.dumps({"type": "input.text.append", "data": {"text": "Analyze the visible interface."}})
            )
            assert started == []
            assert len(p.calls) == 2 and len(p.calls[1][1]) == 1
            assert "Back and Save" in [e for e in ws.events if e["type"] == "say"][-1]["data"]["text"]

            # 3) Typed desktop action -> routed via IntentRouter to start() with pointer preserved.
            await s.receive(
                json.dumps(
                    {
                        "type": "input.text.append",
                        "data": {"text": "Open Safari and search for kites", "pointer": {"x": 120, "y": 240}},
                    }
                )
            )
            assert len(started) == 1
            assert started[0][1] is True
            assert started[0][2] == {"x": 120.0, "y": 240.0}

            # 4) Replayed History entry bypasses chat routing (user=False).
            await s.receive(json.dumps({"type": "input.text.append", "data": {"text": "hi", "replay": True}}))
            assert len(started) == 2 and started[1] == ("hi", False, None)
        finally:
            await s.close()

    asyncio.run(run())


def test_stream_timing_uses_request_start_and_preserves_reply_on_diag_error() -> None:
    p = _VisualMockProvider("All clear.")
    asyncio.run(
        ConversationResponder(p).respond_visual(
            "What is visible?", frame=_jpeg_frame(meta={"secure_field_verdict": "allow"})
        )
    )
    summary = extract_stream_timing_summary(p)
    assert summary["phase"] == "done"
    assert summary["headers_ms"] == pytest.approx(120.0, abs=1.0)
    assert summary["first_token_ms"] == pytest.approx(180.0, abs=1.0)
    assert summary["elapsed_ms"] == pytest.approx(450.0, abs=1.0)
    assert summary["input_tokens"] == 200
    assert summary["output_tokens"] == 24

    # Diagnostic/timing property raising AttributeError must NEVER erase the successful reply!
    boom = _ExplodingTimingProvider("Successful visual description.")
    frame = _jpeg_frame(seq=42, meta={"secure_field_verdict": "allow"})
    resp = asyncio.run(ConversationResponder(boom).respond_visual("What is visible?", frame=frame))
    assert resp.mode == "ai"
    assert resp.text == "Successful visual description."
    assert "diag_err=AttributeError" in resp.diagnostic

    # Same guarantee in build_safe_visual_result() with zero image/key/prompt leaks.
    rec = build_safe_visual_result(
        ConversationResponse(text="Saved answer.", mode="ai", language="en", diagnostic=resp.diagnostic),
        boom,
        frame=frame,
        request_count=1,
        retry_count=0,
        http_status=200,
    )
    assert rec["ok"] is True
    assert rec["response_text"] == "Saved answer."
    assert rec["diagnostic_error"] == "AttributeError"
    assert rec["frame_seq"] == 42 and rec["frame_mime"] == "image/jpeg"
    assert "MOCKJPEG" not in repr(rec) and "SECRET_KEY_ABC" not in repr(rec)


def test_evaluate_frame_privacy_fail_closed_matrix() -> None:
    # 1) Explicit positive verdicts pass.
    assert evaluate_frame_privacy(
        _jpeg_frame(meta={"secure_field_verdict": "allow"}), require_explicit_verdict=True
    ) == (
        True,
        "allowed",
    )
    assert evaluate_frame_privacy(
        _jpeg_frame(meta={"secure_field_verdict": "mask"}), require_explicit_verdict=True
    ) == (
        True,
        "allowed",
    )

    # 2) Denied, held, secure-field, or unknown verdicts FAIL CLOSED.
    for bad in ("hold", "deny", "secure_field", "unknown", "", None, 123):
        ok, reason = evaluate_frame_privacy(_jpeg_frame(meta={"secure_field_verdict": bad}))
        expected = "secure_mask_denied" if bad == "deny" else "secure_mask_unknown"
        assert ok is False and reason == expected

    # 3) Missing verdict fails closed when explicit verdict is required (frame_hold=None is NOT enough!).
    assert evaluate_frame_privacy(_jpeg_frame(meta={}), frame_hold=None, require_explicit_verdict=True) == (
        False,
        "secure_mask_verdict_missing",
    )

    # 4) Active FrameGuard requires positive frame_guard_verdict == "allow".
    guard = FrameGuard(rects=[[0, 0, 100, 100]], size=(1280, 832))
    assert evaluate_frame_privacy(_jpeg_frame(meta={}), frame_hold=None, frame_guard=guard) == (
        False,
        "frame_guard_unverified",
    )
    assert evaluate_frame_privacy(
        _jpeg_frame(meta={"frame_guard_verdict": "allow"}), frame_hold=None, frame_guard=guard
    ) == (True, "allowed")
    guard.tripped = "lit outside target"
    assert evaluate_frame_privacy(
        _jpeg_frame(meta={"frame_guard_verdict": "allow"}), frame_hold=None, frame_guard=guard
    ) == (False, "frame_guard_tripped")

    # 5) Hold state fails closed.
    assert evaluate_frame_privacy(
        _jpeg_frame(meta={"secure_field_verdict": "allow"}), frame_hold=("noAccess", 1.0)
    ) == (
        False,
        "frame_hold_active",
    )

    # 6) Denied frame never reaches Gemini provider through ConversationResponder.respond_visual().
    p = _VisualMockProvider("must not run")
    denied_frame = _jpeg_frame(meta={"secure_field_verdict": "deny"})
    resp = asyncio.run(ConversationResponder(p).respond_visual("What is visible?", frame=denied_frame))
    assert resp.mode == "ai_fallback_deterministic"
    assert resp.error_code == "secure_mask_denied"
    assert p.calls == []

    # 7) Session.handle_turn() blocks stale pre-hold frame and denied frame before provider call.
    async def run_session_gate() -> None:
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
        p2 = _VisualMockProvider("must not run")
        s = _make_session(cfg, p2, ws)
        try:
            s.ring.push(_jpeg_frame(meta={"secure_field_verdict": "allow"}), seq=1)
            s.note_frames_held("noAccess")
            s.note_frames_held(None)  # cleared, but seq=1 still has hold_generation=0 != 1!
            await s.handle_turn("Analyze the visible interface.")
            assert p2.calls == []
        finally:
            await s.close()

    asyncio.run(run_session_gate())


def test_frame_mime_supports_jpeg_and_png_safely() -> None:
    jpg = Frame(jpeg=b"\xff\xd8\xff\xe0DATA", width=10, height=10, t=0.0)
    assert jpg.mime == "image/jpeg"
    assert jpg.data_url().startswith("data:image/jpeg;base64,")

    png_magic = Frame(jpeg=b"\x89PNG\r\n\x1a\nDATA", width=10, height=10, t=0.0)
    assert png_magic.mime == "image/png"
    assert png_magic.data_url().startswith("data:image/png;base64,")

    png_meta = Frame(jpeg=b"RAWBYTES", width=10, height=10, t=0.0, meta={"mime": "image/png"})
    assert png_meta.mime == "image/png"
    assert png_meta.data_url().startswith("data:image/png;base64,")

    # Untrusted/unsupported MIME values are ignored and fall back safely.
    bad_meta = Frame(jpeg=b"\xff\xd8\xff\xe0DATA", width=10, height=10, t=0.0, meta={"mime": "image/svg+xml"})
    assert bad_meta.mime == "image/jpeg"
