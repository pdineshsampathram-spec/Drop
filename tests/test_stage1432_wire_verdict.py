"""Stage 14.3.2 offline tests for end-to-end SecureFieldMask wire-verdict propagation.

Covers:
- Explicit allow, mask, deny
- Missing verdict (fail closed for remote visual inference)
- Unknown/malformed verdict & contradictory masked_count
- Verdict/frame sequence mismatch
- Monotonic client hold_generation & stale-generation rejection
- Frame replacement after approval (pinned validated frame)
- WebSocket `media.frame.meta` serialization/deserialization in `Session.receive()`
- Zero Gemini calls when denied/unapproved; exactly 1 call when approved
- Zero screenshot bytes in events, SQLite task store, or visual results
"""

from __future__ import annotations

import asyncio
import json
import struct
from io import BytesIO

import pytest
from PIL import Image

from freefall.config import Config
from freefall.conversation import ConversationResponder, build_safe_visual_result
from freefall.intent_router import IntentRouter
from freefall.privacy import FrameGuard, evaluate_frame_privacy
from freefall.providers.base import Frame, StreamTiming
from freefall.server.session import Session

_HEADER = struct.Struct(">BdI")


def _real_jpeg(color: tuple[int, int, int] = (255, 255, 255), size: tuple[int, int] = (32, 24)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _media_packet(jpeg: bytes, *, seq: int, ts: float = 1.0) -> bytes:
    return _HEADER.pack(1, ts, seq) + jpeg


def _meta_event(seq: int, **extra) -> str:
    return json.dumps({"type": "media.frame.meta", "data": {"seq": seq, "display": 1, "scale": 2, **extra}})


class _FakeWS:
    def __init__(self) -> None:
        self.events: list[dict] = []

    async def send(self, payload: str | bytes) -> None:
        if isinstance(payload, str):
            self.events.append(json.loads(payload))


class _CountingGeminiMock:
    name = "gemini:gemini-3.5-flash-lite"
    supports_images = True
    supports_audio_in = False

    def __init__(self, reply: str = "Approved visual reply.", *, on_stream=None) -> None:
        self._reply = reply
        self._on_stream = on_stream
        self.timing = StreamTiming()
        self.calls: list[tuple[int, bytes]] = []

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        frame = images[0]
        self.calls.append((frame.seq, frame.jpeg))
        if self._on_stream is not None:
            self._on_stream()
        t = StreamTiming()
        t.headers_at = t.request_start + 0.05
        t.first_token_at = t.request_start + 0.08
        t.input_tokens = 150
        t.output_tokens = 12
        t.done_at = t.request_start + 0.20
        self.timing = t
        yield self._reply


def _make_remote_session(provider, ws: _FakeWS) -> Session:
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
    s.intent_router = IntentRouter(provider, allow_classifier=False)
    s.responder = ConversationResponder(provider)
    return s


def test_wire_verdict_allow_mask_deny_missing_unknown_and_count() -> None:
    jpg = _real_jpeg()

    async def run() -> None:
        ws = _FakeWS()
        p = _CountingGeminiMock()
        s = _make_remote_session(p, ws)
        try:
            # 1) Missing verdict on remote model -> FAIL CLOSED (0 Gemini calls).
            await s.receive(_media_packet(jpg, seq=1, ts=1.0))
            await s.receive(_meta_event(1))
            await s.handle_turn("Analyze the visible interface.")
            assert p.calls == []

            # 2) Explicit "deny" -> FAIL CLOSED (0 Gemini calls).
            await s.receive(_media_packet(jpg, seq=2, ts=2.0))
            await s.receive(_meta_event(2, secure_field_verdict="deny", secure_field_masked_count=0, hold_generation=0))
            await s.handle_turn("Analyze the visible interface.")
            assert p.calls == []

            # 3) Unknown verdict string -> FAIL CLOSED (0 Gemini calls).
            await s.receive(_media_packet(jpg, seq=3, ts=3.0))
            await s.receive(_meta_event(3, secure_field_verdict="bypass", hold_generation=0))
            await s.handle_turn("Analyze the visible interface.")
            assert p.calls == []

            # 4) Contradictory "mask" with masked_count=0 -> FAIL CLOSED (0 Gemini calls).
            await s.receive(_media_packet(jpg, seq=4, ts=4.0))
            await s.receive(_meta_event(4, secure_field_verdict="mask", secure_field_masked_count=0, hold_generation=0))
            await s.handle_turn("Analyze the visible interface.")
            assert p.calls == []

            # 5) Explicit "allow" -> ALLOWED (exactly 1 Gemini call).
            await s.receive(_media_packet(jpg, seq=5, ts=5.0))
            await s.receive(
                _meta_event(5, secure_field_verdict="allow", secure_field_masked_count=0, hold_generation=0)
            )
            res5 = await s.handle_turn("Analyze the visible interface.")
            assert len(p.calls) == 1 and p.calls[0][0] == 5
            assert res5["reply"] == "Approved visual reply."

            # 6) Explicit "mask" with masked_count=2 -> ALLOWED (2nd call total, seq=6).
            await s.receive(_media_packet(jpg, seq=6, ts=6.0))
            await s.receive(_meta_event(6, secure_field_verdict="mask", secure_field_masked_count=2, hold_generation=0))
            await s.handle_turn("Analyze the visible interface.")
            assert len(p.calls) == 2 and p.calls[1][0] == 6

            # 7) Malformed wire metadata types rejected cleanly.
            with pytest.raises(ValueError, match="invalid frame metadata"):
                await s.receive(_meta_event(7, secure_field_verdict=123))
            with pytest.raises(ValueError, match="invalid frame metadata"):
                await s.receive(_meta_event(7, secure_field_masked_count=True))
            with pytest.raises(ValueError, match="invalid frame metadata"):
                await s.receive(_meta_event(7, hold_generation=-1))

            # 8) No raw JPEG bytes leaked to WS events, safe result record, or task store.
            safe = build_safe_visual_result(
                await s.responder.respond_visual("Analyze?", frame=s.ring.newest()),
                p,
                frame=s.ring.newest(),
                request_count=1,
            )
            assert jpg not in json.dumps(ws.events).encode("latin1")
            assert jpg[:8].hex() not in json.dumps(safe)
            assert s.tasks.list() == []
        finally:
            await s.close()

    asyncio.run(run())


def test_seq_mismatch_stale_generation_and_frame_replacement() -> None:
    jpg_a = _real_jpeg((255, 0, 0))
    jpg_b = _real_jpeg((0, 0, 255))

    # Direct seq mismatch check: verdict bound to seq=1 copied onto frame seq=2 MUST fail closed.
    mismatched = Frame(
        jpeg=jpg_a,
        width=32,
        height=24,
        t=1.0,
        seq=2,
        meta={"secure_field_verdict": "allow", "secure_field_verdict_seq": 1, "client_hold_generation": 2},
    )
    assert evaluate_frame_privacy(mismatched, require_explicit_verdict=True, expected_client_hold_generation=2) == (
        False,
        "secure_mask_seq_mismatch",
    )

    async def run() -> None:
        ws = _FakeWS()
        s_ref: dict[str, Session] = {}

        def inject_unapproved_frame() -> None:
            # Simulate a new unapproved frame arriving in the ring mid-request.
            s_ref["s"].ring.push(Frame(jpeg=jpg_b, width=32, height=24, t=9.0, meta={}), seq=12)

        p = _CountingGeminiMock(on_stream=inject_unapproved_frame)
        s = _make_remote_session(p, ws)
        s_ref["s"] = s
        try:
            # Advance client hold_generation to 2 via frame seq=10.
            await s.receive(_media_packet(jpg_a, seq=10, ts=1.0))
            await s.receive(
                _meta_event(10, secure_field_verdict="allow", secure_field_masked_count=0, hold_generation=2)
            )
            assert s._client_hold_generation == 2

            # Delayed/stale frame seq=11 with hold_generation=1 MUST fail closed (0 Gemini calls).
            await s.receive(_media_packet(jpg_b, seq=11, ts=2.0))
            await s.receive(
                _meta_event(11, secure_field_verdict="allow", secure_field_masked_count=0, hold_generation=1)
            )
            assert s._client_hold_generation == 2  # monotonic: never regresses!
            await s.handle_turn("Analyze the visible interface.")
            assert p.calls == []

            # Approved frame seq=10 re-pushed as seq=11? No, push seq=12 unapproved mid-flight during seq=11?
            # Replace newest with approved seq=11b -> here send seq=12? Start with fresh seq=11 approved at gen=2.
            s.ring.push(
                Frame(
                    jpeg=jpg_a,
                    width=32,
                    height=24,
                    t=3.0,
                    meta={
                        "secure_field_verdict": "allow",
                        "secure_field_verdict_seq": 11,
                        "secure_field_masked_count": 0,
                        "client_hold_generation": 2,
                    },
                ),
                seq=11,
            )
            await s.handle_turn("Analyze the visible interface.")
            # Provider saw ONLY pinned approved frame 11 (jpg_a), NOT jpg_b injected mid-request.
            assert len(p.calls) == 1 and p.calls[0] == (11, jpg_a)

            # Next turn sees newly replaced unapproved frame seq=12 -> MUST fail closed (0 extra calls).
            await s.handle_turn("Analyze the visible interface.")
            assert len(p.calls) == 1
        finally:
            await s.close()

    asyncio.run(run())


def test_local_provider_keeps_local_compat_while_rejecting_explicit_deny() -> None:
    jpg = _real_jpeg()

    class _LocalMock:
        name = "fake:demo"
        supports_images = True
        supports_audio_in = False
        timing = StreamTiming()

        def __init__(self) -> None:
            self.calls = 0

        async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
            self.calls += 1
            yield "local ok"

    local = _LocalMock()
    responder = ConversationResponder(local)
    # Missing verdict allowed for genuinely local fake:demo provider (no cloud egress).
    r1 = asyncio.run(responder.respond_visual("What is visible?", frame=Frame(jpeg=jpg, width=32, height=24, t=1.0)))
    assert r1.mode == "ai" and local.calls == 1
    # Explicit "deny" still blocked even locally!
    r2 = asyncio.run(
        responder.respond_visual(
            "What is visible?",
            frame=Frame(jpeg=jpg, width=32, height=24, t=1.0, meta={"secure_field_verdict": "deny"}),
        )
    )
    assert r2.error_code == "secure_mask_denied" and local.calls == 1
    # Active FrameGuard still enforced regardless of client verdict.
    guard = FrameGuard(rects=[[0, 0, 10, 10]], size=(32, 24))
    assert evaluate_frame_privacy(
        Frame(jpeg=jpg, width=32, height=24, t=1.0, seq=1, meta={"secure_field_verdict": "allow"}),
        frame_guard=guard,
    ) == (False, "frame_guard_unverified")
