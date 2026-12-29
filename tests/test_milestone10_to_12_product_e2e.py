"""Milestones 10-12 offline E2E verification:
- M10: Persistent SQLite memory, restart recovery, privacy defaults, summaries, deletion.
- M11: Four Freefall operating modes (dry-run, guide, background, drive consent) + SafetyGate.
- M12: Gemini multimodal synthetic-image vision + SecureFieldMask frame_hold enforcement.
Zero live API calls, zero real screenshots, zero desktop mutations.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path

import httpx
import pytest
from PIL import Image, ImageDraw

from freefall.config import Config
from freefall.conversation import ConversationResponder
from freefall.decide.local import risky
from freefall.intent_router import IntentRouter
from freefall.providers import _http
from freefall.providers.gemini import DEFAULT_BASE_URL, GeminiProvider
from freefall.server import Hub
from freefall.server.session import Session
from freefall.types import Frame

MODEL = "gemini-3.5-flash-lite"
FAKE_KEY = "AIza" + "M10to12OfflineGeminiKey0123456789"


def _synthetic_jpeg() -> bytes:
    img = Image.new("RGB", (64, 64), (250, 250, 250))
    d = ImageDraw.Draw(img)
    d.rectangle((12, 12, 52, 52), fill=(25, 130, 75))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


class _FakeWS:
    def __init__(self) -> None:
        self.events: list[dict] = []

    async def send(self, payload: str | bytes) -> None:
        if isinstance(payload, str):
            self.events.append(json.loads(payload))


def test_m10_persistent_sqlite_privacy_summary_recovery_and_deletion(tmp_path: Path) -> None:
    db_path = tmp_path / "tasks.sqlite"
    cfg = Config(persist_transcripts=False, persist_goals=True)

    hub1 = Hub(cfg, task_db_path=db_path)
    assert hub1.task_store is not None
    t = hub1.task_store.add("Draft release checklist", activate=True, session_id="s1")
    hub1.task_store.ensure_conversation("c1", session_id="s1")
    # With persist_transcripts=False, full user/assistant transcripts must NOT be saved verbatim.
    hub1.task_store.append_message("c1", role="user", content="SENSITIVE_TRANSCRIPT_SHOULD_NOT_SAVE")
    hub1.task_store.save_session_summary("s1", "Completed checklist draft safely.")
    rows = hub1.task_store.messages("c1")
    assert all(m.content == "" for m in rows)
    assert "SENSITIVE_TRANSCRIPT_SHOULD_NOT_SAVE" not in repr(rows)
    with pytest.raises((TypeError, ValueError)):
        hub1.task_store.append_message("c1", role="user", content=b"raw-audio-bytes")  # type: ignore[arg-type]
    hub1.close()

    # Restart recovery: active task from s1 becomes honestly `partial`; summary preserved.
    hub2 = Hub(cfg, task_db_path=db_path)
    assert hub2.task_store is not None
    recovered = hub2.task_store.get(t.id)
    assert recovered is not None and recovered.status == "partial"
    summaries = hub2.task_store.session_summaries(session_id="s1")
    assert summaries and "checklist draft" in summaries[0].summary
    assert hub2.task_store.delete_conversation("c1") is True
    hub2.task_store.delete_session("s1")
    assert hub2.task_store.session_summaries(session_id="s1") == []
    assert hub2.task_store.list(session_id="s1") == []
    hub2.task_store.clear_all_history()
    assert hub2.task_store.list() == []
    hub2.close()

    # Explicit opt-in transcript persistence preserves conversation history across restart.
    cfg_opt = Config(persist_transcripts=True, persist_goals=True)
    db_opt = tmp_path / "opt_in.sqlite"
    h_opt = Hub(cfg_opt, task_db_path=db_opt)
    assert h_opt.task_store is not None
    h_opt.task_store.ensure_conversation("c_opt", session_id="s_opt")
    h_opt.task_store.append_message("c_opt", role="user", content="Hello in Telugu-English")
    h_opt.close()

    h_opt2 = Hub(cfg_opt, task_db_path=db_opt)
    assert h_opt2.task_store is not None
    msgs = h_opt2.task_store.messages("c_opt")
    assert len(msgs) == 1 and msgs[0].content == "Hello in Telugu-English"
    h_opt2.close()


def test_m11_four_modes_drive_consent_and_multilingual_safety() -> None:
    async def go() -> None:
        cfg = Config(dry_run=True, voice_only=False)
        s = Session(cfg, _FakeWS())
        try:
            await s.create({"mode": "dry-run", "modes": ["dry-run", "guide", "background", "drive"], "displays": []})
            assert s.mode == "dry-run"
            s.validate_mode("guide")
            s.validate_mode("background")
            # Scripted models may NOT run background mode without an explicit target_app on non-local sessions.
            assert s.scripted_ok("dry-run") is True
            assert s.scripted_ok("guide") is True
            assert s.scripted_ok("background") is False
            # Drive mode MUST be refused without explicit consent.
            with pytest.raises(ValueError, match="consent"):
                s.validate_mode("drive")
            # Multilingual destructive cues always trigger SafetyGate risk floor.
            assert risky("Delete this file") is True
            assert risky("ee file delete cheyi") is True
            assert risky("ఈ ఫైల్ తొలగించండి") is True
            assert risky("Open Notes") is False
            # Honest cancellation: stop() leaves no running task.
            await s.stop()
            assert s.current is None
        finally:
            await s.close()

    asyncio.run(go())


def test_m12_gemini_vision_respects_frame_hold_and_attaches_synthetic_jpeg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        sse = 'data: {"candidates":[{"content":{"parts":[{"text":"A green square is visible."}]}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)

    async def go() -> None:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(_http, "client", lambda _url="": client)
        ws = _FakeWS()
        cfg = Config(
            provider=f"gemini:{MODEL}",
            decider="local",
            stt="off",
            tts="off",
            tts_enabled=False,
            dry_run=True,
            voice_only=False,
            intent_router_ai=False,
            persist_transcripts=False,
        )
        s = Session(cfg, ws)
        gem = GeminiProvider(MODEL, api_key=FAKE_KEY, base_url=DEFAULT_BASE_URL)
        s.intent_router = IntentRouter(gem, allow_classifier=False)
        s.responder = ConversationResponder(gem, timeout_s=5.0, max_tokens=256)
        jpeg = _synthetic_jpeg()
        try:
            # 1) When frame_hold is active (SecureFieldMask / missing Accessibility), ZERO upload occurs.
            s.ring.push(Frame(jpeg=jpeg, width=64, height=64, t=1.0, seq=1))
            s.note_frames_held("no_access")
            await s.handle_turn("What is currently visible on my screen?")
            assert len(seen) == 0
            assert s.tasks.list() == []
            assert "hold" in ws.events[-1]["data"]["text"].lower() or "privacy" in ws.events[-1]["data"]["text"].lower()

            # 2) Once hold clears and a fresh post-hold frame arrives, Gemini receives inline_data; zero desktop tasks created.
            s.note_frames_held(None)
            s.ring.push(
                Frame(
                    jpeg=jpeg,
                    width=64,
                    height=64,
                    t=2.0,
                    seq=2,
                    meta={
                        "hold_generation": s._frame_generation,
                        "secure_field_verdict": "allow",
                        "secure_field_masked_count": 0,
                    },
                )
            )
            await s.handle_turn("What is currently visible on my screen?")
            assert len(seen) == 1
            parts = seen[0]["contents"][-1]["parts"]
            assert parts[0] == {
                "inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(jpeg).decode("ascii")}
            }
            assert s.tasks.list() == []
            assert ws.events[-1]["data"]["text"] == "A green square is visible."
        finally:
            await s.close()
            await client.aclose()

    asyncio.run(go())
