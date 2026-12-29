"""Phase C offline regression tests — sentence-level streaming & server-side PTT barge-in.

Covers:
- Incremental sentence buffering (`SentenceStreamBuffer`): ordering, 1-char splits,
  unpunctuated tail flush, empty stream, abbreviations, decimals, URLs, Markdown links,
  inline/fenced code blocks, `<think>...</think>` reasoning suppression, Telugu/Tenglish.
- `ConversationResponder` streaming: first sentence emitted before full completion,
  interrupted/failed stream discards incomplete tail without provider switching,
  strict script hygiene (`fallback`/`regenerate_once`) disables premature streaming,
  existing non-streaming callers remain unchanged.
- `Session` streaming + server-side push-to-talk barge-in (first `kind=2` PCM frame):
  active/queued old-turn speech cancelled, stale chunks rejected, cancelled Gemini
  stream stopped cleanly, new turn unaffected, rapid starts leave zero orphaned tasks,
  two sessions stay isolated, background desktop task (`self.job`) is NOT cancelled,
  zero double speech on final `emit("say")`, `say` wire keys strictly `{"text"}`,
  privacy-safe `streaming_diagnostics()` (no transcripts/keys/audio), and
  `persist_transcripts=False` default with `*_interrupted` route distinction.

Strictly offline: zero live API calls, zero microphone/TTS playback, zero desktop actions.
"""

from __future__ import annotations

import asyncio
import json
import struct

from freefall.audio import SentenceStreamBuffer
from freefall.audio.sarvam_tts import FakeTTS
from freefall.audio.speech_coordinator import SpeechCoordinator, SpeechPriority
from freefall.config import Config
from freefall.conversation import ConversationResponder
from freefall.intent_router import IntentRouter
from freefall.providers.base import StreamTiming
from freefall.providers.fallback import FallbackCoordinator
from freefall.server.session import HEADER, Session

PCM_24K = b"\x00\x12\x00\xee" * 600  # 50 ms @ 24 kHz mono PCM16LE


class _FakeWS:
    def __init__(self) -> None:
        self.events: list[dict] = []
        self.binary: list[bytes] = []

    async def send(self, payload: str | bytes) -> None:
        if isinstance(payload, bytes):
            self.binary.append(payload)
        else:
            self.events.append(json.loads(payload))

    def says(self) -> list[str]:
        return [ev["data"]["text"] for ev in self.events if ev["type"] == "say"]


class _GatedStreamProvider:
    """Streams controlled deltas with optional gates and failure injection."""

    name = "gemini:gemini-3.5-flash-lite"
    supports_images = True
    supports_audio_in = False

    def __init__(
        self,
        deltas: list[str],
        *,
        gate_after_first: asyncio.Event | None = None,
        first_emitted: asyncio.Event | None = None,
        fail_after: int | None = None,
    ) -> None:
        self.deltas = list(deltas)
        self.gate_after_first = gate_after_first
        self.first_emitted = first_emitted
        self.fail_after = fail_after
        self.cancelled = False
        self.calls = 0
        self.timing = StreamTiming()

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        self.calls += 1
        t = StreamTiming()
        t.headers_at = t.request_start + 0.005
        self.timing = t
        try:
            for idx, d in enumerate(self.deltas):
                if self.fail_after is not None and idx == self.fail_after:
                    raise RuntimeError("simulated mid-stream disconnect")
                yield d
                if t.first_token_at is None:
                    t.first_token_at = t.request_start + 0.01
                if idx == 0:
                    if self.first_emitted is not None:
                        self.first_emitted.set()
                    if self.gate_after_first is not None:
                        await self.gate_after_first.wait()
            t.done_at = t.request_start + 0.02
        except asyncio.CancelledError:
            self.cancelled = True
            raise


class _SwitchingBackupProvider:
    name = "ollama:llama3"
    supports_images = False
    supports_audio_in = False

    def __init__(self, reply: str = "Backup reply.") -> None:
        self.reply = reply
        self.calls = 0
        self.timing = StreamTiming()

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        self.calls += 1
        yield self.reply


class _RecordingTTS:
    name = "recording-fake"

    def __init__(self, *, block_first: asyncio.Event | None = None, started: asyncio.Event | None = None) -> None:
        self.calls: list[tuple[str, str | None, str | None]] = []
        self.block_first = block_first
        self.started = started
        self.cancelled_calls = 0

    async def stream_pcm(self, text: str, *, language_code=None, speaker=None, cancel_event=None):
        self.calls.append((text, language_code, speaker))
        if self.started is not None:
            self.started.set()
        if self.block_first is not None and len(self.calls) == 1:
            try:
                await self.block_first.wait()
            except asyncio.CancelledError:
                self.cancelled_calls += 1
                raise
        yield struct.pack("<2h", 1, -1)


def _make_session(provider, ws: _FakeWS, **cfg_overrides) -> Session:
    base = dict(
        provider="gemini:gemini-3.5-flash-lite",
        decider="local",
        stt="off",
        tts="fake",
        tts_enabled=True,
        tts_language="te-IN",
        tts_sentence_streaming=True,
        dry_run=True,
        voice_only=True,
        persist_transcripts=False,
    )
    base.update(cfg_overrides)
    cfg = Config(**base)
    s = Session(cfg, ws)
    s.intent_router = IntentRouter(provider, allow_classifier=False)
    s.responder = ConversationResponder(
        provider,
        script_hygiene_enabled=cfg.script_hygiene_enabled,
        script_hygiene_mode=cfg.script_hygiene_mode,
    )
    return s


# ------------------------------------------------------------------ 1. SentenceStreamBuffer unit suite


def test_sentence_buffer_char_by_char_abbrevs_urls_code_think_and_languages() -> None:
    # Single-character feeding preserves abbreviations, versions, Telugu, and final unpunctuated tail.
    sample = (
        "Dr. Rao tested v4.6 on https://api.github.com/repos/org/drop?tab=readme today. "
        "ఇది తెలుగు sentence మరియు English mix! "
        "Check `foo_bar.py` and [docs](https://example.com/a.b). "
        "```python\nprint('hi. bye.')\n``` "
        "Final unpunctuated tail"
    )
    buf = SentenceStreamBuffer()
    got: list[str] = []
    for ch in sample:
        got.extend(buf.feed(ch))
    got.extend(buf.flush())
    assert buf.flush() == []  # idempotent, zero duplicate emission
    assert got[0] == "Dr. Rao tested v4.6 on https://api.github.com/repos/org/drop?tab=readme today."
    assert got[1] == "ఇది తెలుగు sentence మరియు English mix!"
    assert got[2] == "Check `foo_bar.py` and [docs](https://example.com/a.b)."
    assert got[3] == "```python\nprint('hi. bye.')\n```"
    assert got[-1] == "Final unpunctuated tail"
    assert len(got) == 5
    assert " ".join(" ".join(got).split()) == " ".join(sample.split())

    # Hidden `<think>...</think>` blocks spanning delta boundaries are never emitted.
    tb = SentenceStreamBuffer()
    out: list[str] = []
    for d in ("<thi", "nk>secret internal ", "reasoning.</th", "ink>Real answer. ", "<think>unclosed"):
        out.extend(tb.feed(d))
    out.extend(tb.flush())
    assert out == ["Real answer."]
    assert "secret" not in " ".join(out)
    assert "unclosed" not in " ".join(out)

    # Empty and punctuation-only inputs yield nothing.
    eb = SentenceStreamBuffer()
    assert eb.feed("") == []
    assert eb.feed("   ... !!!  ") == []
    assert eb.flush() == []

    # Indic danda boundary splits cleanly.
    db = SentenceStreamBuffer()
    assert db.feed("ఇది మొదటి వాక్యం। రెండవ వాక్యం.") == ["ఇది మొదటి వాక్యం।"]
    assert db.flush() == ["రెండవ వాక్యం."]

    # Long sentence splits cleanly at clause boundary without breaking words mid-token.
    long_sent = ("word " * 40).strip() + ", " + ("more " * 20).strip() + "."
    lb = SentenceStreamBuffer(clause_split_at=120, max_chunk_chars=260)
    lchunks = lb.feed(long_sent) + lb.flush()
    assert len(lchunks) >= 2
    assert " ".join(lchunks) == long_sent

    # Discard drops incomplete buffered content.
    xb = SentenceStreamBuffer()
    assert xb.feed("Half sentence without") == []
    xb.discard()
    assert xb.flush() == []


# ------------------------------------------------------------------ 2. ConversationResponder streaming


def test_first_sentence_emits_before_stream_finishes_and_order_preserved() -> None:
    async def go() -> None:
        gate = asyncio.Event()
        first_seen = asyncio.Event()
        provider = _GatedStreamProvider(
            ["First sentence done. ", "Second sentence follows! ", "Trailing without punctuation"],
            gate_after_first=gate,
            first_emitted=first_seen,
        )
        emitted: list[str] = []
        metrics: dict[str, object] = {}

        async def on_sentence(chunk: str) -> bool:
            emitted.append(chunk)
            return True

        responder = ConversationResponder(provider)
        task = asyncio.create_task(
            responder.respond(
                "Explain streaming simply.",
                language="en",
                on_sentence=on_sentence,
                stream_metrics=metrics,
            )
        )
        await asyncio.wait_for(first_seen.wait(), timeout=2.0)
        # Wait one tick so handle_delta finishes feeding sentence 1 while stream is still blocked on gate.
        await asyncio.sleep(0.01)
        assert emitted == ["First sentence done."]
        assert not task.done()

        gate.set()
        resp = await task
        assert resp.mode == "ai"
        assert emitted == [
            "First sentence done.",
            "Second sentence follows!",
            "Trailing without punctuation",
        ]
        assert resp.text == "First sentence done. Second sentence follows! Trailing without punctuation"
        assert metrics["stream_status"] == "completed"
        assert metrics["chunks_emitted"] == 3
        assert isinstance(metrics["first_text_ms"], float)
        assert isinstance(metrics["first_chunk_ms"], float)

    asyncio.run(go())


def test_interrupted_stream_never_switches_providers_or_flushes_fragment() -> None:
    async def go() -> None:
        primary = _GatedStreamProvider(
            ["First complete sentence. ", "Half broken frag", "never"],
            fail_after=2,
        )
        # Use local backup spec so cloud egress is bypassed; FallbackCoordinator STILL must never switch!
        backup = _SwitchingBackupProvider("Should never appear.")
        cfg = Config(provider="gemini:gemini-3.5-flash-lite", fallback_providers=["ollama:llama3"])
        coord = FallbackCoordinator("gemini:gemini-3.5-flash-lite", ["ollama:llama3"], cfg)
        coord.register_provider("gemini:gemini-3.5-flash-lite", primary)
        coord.register_provider("ollama:llama3", backup)

        emitted: list[str] = []
        metrics: dict[str, object] = {}
        responder = ConversationResponder(primary, fallback_coordinator=coord)
        resp = await responder.respond(
            "Explain AI simply.",
            language="en",
            on_sentence=lambda c: emitted.append(c) or True,
            stream_metrics=metrics,
        )
        assert resp.error_code == "interrupted_stream"
        assert backup.calls == 0  # never switched or stitched after partial output
        assert emitted == ["First complete sentence."]  # incomplete tail discarded, never spoken
        assert metrics["stream_status"] == "interrupted"

    asyncio.run(go())


def test_strict_script_hygiene_disables_premature_streaming() -> None:
    async def go() -> None:
        bad = "ఇది తెలుగు. కానీ മലയാളം అక్షరాలు వచ్చాయి."
        p = _GatedStreamProvider([bad[:15], bad[15:]])
        emitted: list[str] = []
        r = ConversationResponder(p, script_hygiene_mode="fallback")
        resp = await r.respond("Explain AI simply.", language="te", on_sentence=lambda c: emitted.append(c) or True)
        assert emitted == []  # never spoke unvalidated wrong-script draft
        assert resp.error_code == "unexpected_script"

    asyncio.run(go())


# ------------------------------------------------------------------ 3. Session streaming, double-speech & diagnostics


def test_session_streams_sentences_with_language_no_double_speech_and_clean_protocol() -> None:
    async def go() -> None:
        ws = _FakeWS()
        p = _GatedStreamProvider(
            [
                "Hello! ",
                "ఇది తెలుగు వివరణ. ",
                "Visit https://www.youtube.com/watch?v=abc",
            ]
        )
        s = _make_session(p, ws, tts_mixed_language_policy="auto")
        rec = _RecordingTTS()
        s._tts = rec
        try:
            res = await s.handle_turn("Explain this in Tenglish.")
            assert s.speech is not None
            await s.speech.wait_idle(timeout=2.0)

            full_text = "Hello! ఇది తెలుగు వివరణ. Visit https://www.youtube.com/watch?v=abc"
            assert res["reply"] == full_text
            assert ws.says() == [full_text]
            # Wire schema preserved strictly (`{"text"}` only)
            say_events = [ev for ev in ws.events if ev["type"] == "say"]
            assert len(say_events) == 1 and set(say_events[0]["data"].keys()) == {"text"}

            # 3 streamed chunks spoken ONCE each — NO fourth duplicate full-reply TTS call!
            assert len(rec.calls) == 3
            assert rec.calls[0][0] == "Hello!" and rec.calls[0][1] == "en-IN"
            assert "తెలుగు" in rec.calls[1][0] and rec.calls[1][1] == "te-IN"
            assert "youtube.com" in rec.calls[2][0] and "https://" not in rec.calls[2][0]
            assert rec.calls[2][1] == "en-IN"

            # Diagnostics contain numeric/enum fields only — no transcript text or secrets.
            diag = s.streaming_diagnostics()
            assert diag["turns_streamed"] == 1
            assert diag["last_chunks_enqueued"] == 3
            assert diag["last_stream_status"] == "completed"
            assert "youtube" not in json.dumps(diag)
            assert "తెలుగు" not in json.dumps(diag)
            # Default transcript privacy intact.
            assert s.cfg.persist_transcripts is False
            stored = s.tasks.messages(s.conversation_id)
            assert all(m.content == "" for m in stored)
        finally:
            await s.close()

    asyncio.run(go())


# ------------------------------------------------------------------ 4. Server-side push-to-talk barge-in & isolation


def test_ptt_barge_in_cancels_old_turn_speech_and_stream_without_touching_bg_task() -> None:
    async def go() -> None:
        ws = _FakeWS()
        gate = asyncio.Event()
        first_seen = asyncio.Event()
        p = _GatedStreamProvider(
            ["First sentence plays now. ", "Second sentence must never enqueue. ", "Third never."],
            gate_after_first=gate,
            first_emitted=first_seen,
        )
        s = _make_session(p, ws, tts_language="en-IN")
        tts_gate = asyncio.Event()
        tts_started = asyncio.Event()
        rec = _RecordingTTS(block_first=tts_gate, started=tts_started)
        s._tts = rec

        # Simulate an unrelated background desktop task (`self.job`).
        bg_finished = False

        async def bg_job():
            nonlocal bg_finished
            await asyncio.sleep(0.15)
            bg_finished = True

        s.job = asyncio.create_task(bg_job())
        try:
            turn1 = asyncio.create_task(s.handle_turn("Explain caching simply."))
            await asyncio.wait_for(first_seen.wait(), timeout=2.0)
            await asyncio.wait_for(tts_started.wait(), timeout=2.0)
            old_turn_id = s._active_response_turn_id

            # First binary PCM16 frame (kind=2) of a NEW push-to-talk recording triggers barge-in!
            await s.receive(HEADER.pack(2, 0.1, 1) + PCM_24K)
            # Repeated frame during the same recording must NOT trigger a second barge-in.
            await s.receive(HEADER.pack(2, 0.2, 2) + PCM_24K)

            gate.set()
            r1 = await turn1
            assert r1.get("cancelled") is True
            assert p.cancelled is True
            assert rec.cancelled_calls == 1
            assert len(rec.calls) == 1  # second & third sentences never reached TTS
            assert ws.says() == []  # cancelled turn did not emit final `say`

            # Late stale chunk from old_turn_id MUST be rejected.
            assert await s.speak("Late stale chunk.", language="en-IN", chunked=False, turn_id=old_turn_id) == 0

            # New turn speaks immediately (coordinator is NOT globally paused!).
            p2 = _GatedStreamProvider(["New turn answer works."])
            s.responder = ConversationResponder(p2)
            tts_gate.set()
            r2 = await s.handle_turn("Explain queues simply.")
            assert s.speech is not None
            await s.speech.wait_idle(timeout=2.0)
            assert r2.get("cancelled") is None
            assert "New turn answer works." in [c[0] for c in rec.calls]

            # Unrelated background desktop task was NOT cancelled by conversational barge-in!
            await s.job
            assert bg_finished is True

            diag = s.streaming_diagnostics()
            assert diag["barge_in_requests"] == 1
            assert diag["barge_in_acks"] == 1
            assert int(diag["stale_chunks_rejected"]) >= 1
        finally:
            gate.set()
            tts_gate.set()
            await s.close()

    asyncio.run(go())


def test_barge_in_sessions_isolated_and_rapid_repeats_idempotent() -> None:
    async def go() -> None:
        ws_a, ws_b = _FakeWS(), _FakeWS()
        block_a = asyncio.Event()
        started_a = asyncio.Event()
        rec_a = _RecordingTTS(block_first=block_a, started=started_a)
        rec_b = _RecordingTTS()

        s_a = _make_session(_GatedStreamProvider(["Session A first. ", "Session A second."]), ws_a)
        s_b = _make_session(_GatedStreamProvider(["Session B stays intact."]), ws_b)
        s_a._tts = rec_a
        s_b._tts = rec_b
        try:
            t_a = s_a._begin_response_turn()
            t_b = s_b._begin_response_turn()
            assert await s_a.speak("Alpha speaking.", language="en-IN", chunked=False, turn_id=t_a) == 1
            assert await s_a.speak("Alpha queued.", language="en-IN", chunked=False, turn_id=t_a) == 1
            assert await s_b.speak("Beta speaking.", language="te-IN", chunked=False, turn_id=t_b) == 1
            await asyncio.wait_for(started_a.wait(), timeout=2.0)
            assert s_b.speech is not None
            await s_b.speech.wait_idle(timeout=2.0)

            # Rapid repeated PTT starts on Session A only.
            for seq in range(1, 5):
                await s_a.receive(HEADER.pack(2, seq * 0.05, seq) + PCM_24K)
                await s_a.receive(json.dumps({"type": "input.audio.end", "data": {}}))
            assert s_a.speech is not None
            assert await s_a.speech.cancel_turn(t_a) == 0  # idempotent repeat
            assert s_a.speech.pending_count == 0
            assert s_a.speech.is_speaking is False
            # Session B completely untouched!
            assert rec_b.calls == [("Beta speaking.", "te-IN", "kavitha_te_conversation")]
            assert s_b.streaming_diagnostics()["barge_in_requests"] == 0
            # No stale queued task remains on Session A.
            assert s_a._active_response_task is None
        finally:
            block_a.set()
            await s_a.close()
            await s_b.close()

    asyncio.run(go())


def test_coordinator_turn_cancel_vs_completion_preservation_and_races() -> None:
    async def go() -> None:
        played: list[tuple[str, str]] = []
        started = asyncio.Event()

        async def speak_fn(text: str, language: str, cancel: asyncio.Event) -> bool:
            if text == "Old turn active":
                started.set()
                await asyncio.sleep(5.0)
            played.append((text, language))
            return True

        coord = SpeechCoordinator(speak_fn)
        try:
            # Queue old turn active + old turn queued + unrelated COMPLETION.
            assert coord.enqueue("Old turn active", priority=SpeechPriority.USER_RESPONSE, turn_id=1, language="en-IN")
            assert coord.enqueue("Old turn queued", priority=SpeechPriority.USER_RESPONSE, turn_id=1, language="en-IN")
            assert coord.enqueue("Task done!", priority=SpeechPriority.COMPLETION, task_id="bg1", language="te-IN")
            await asyncio.wait_for(started.wait(), timeout=2.0)

            dropped = await coord.cancel_turn(1, "ptt_barge_in")
            assert dropped == 2
            assert coord.is_turn_cancelled(1) is True
            assert coord.enqueue("Late old chunk", priority=SpeechPriority.USER_RESPONSE, turn_id=1) is False
            assert coord.stale_chunks_rejected == 1

            # Completion from unrelated background task STILL plays with its te-IN language!
            await coord.wait_idle(timeout=2.0)
            assert played == [("Task done!", "te-IN")]

            # Race test: pre-cancelled turn chunk pushed directly onto heap is skipped by worker.
            coord._cancelled_turns.append(42)
            assert coord.enqueue("Stale 42", priority=SpeechPriority.USER_RESPONSE, turn_id=42) is False
            assert coord.stale_chunks_rejected == 2
            # Repeating cancel_turn is safe and idempotent.
            assert await coord.cancel_turn(1) == 0
        finally:
            await coord.close()

    asyncio.run(go())


def test_non_streaming_toggle_legacy_speak_and_interrupted_route_marker() -> None:
    async def go() -> None:
        # 1) tts_sentence_streaming=False keeps single-shot TTS call.
        ws1 = _FakeWS()
        p1 = _GatedStreamProvider(["One. ", "Two."])
        s1 = _make_session(p1, ws1, tts_sentence_streaming=False)
        fake1 = FakeTTS(samples=100)
        s1._tts = fake1
        try:
            await s1.handle_turn("Explain gravity simply.")
            assert s1.speech is not None
            await s1.speech.wait_idle(timeout=2.0)
            assert len(fake1.calls) == 1
            assert fake1.calls[0][0] == "One. Two."
        finally:
            await s1.close()

        # 2) Legacy 2-arg monkeypatched speak() skips streaming cleanly.
        ws2 = _FakeWS()
        p2 = _GatedStreamProvider(["Alpha. ", "Beta."])
        s2 = _make_session(p2, ws2)
        legacy_calls: list[str] = []

        async def legacy_speak(text: str, *, priority=None) -> None:
            legacy_calls.append(text)

        s2.speak = legacy_speak  # type: ignore[method-assign]
        try:
            await s2.handle_turn("Explain orbits simply.")
            assert legacy_calls == ["Alpha. Beta."]
        finally:
            await s2.close()

        # 3) Interrupted stream marks assistant route `conversation_interrupted`.
        ws3 = _FakeWS()
        p3 = _GatedStreamProvider(["First sentence. ", "broken"], fail_after=1)
        s3 = _make_session(p3, ws3, persist_transcripts=True)
        s3._tts = FakeTTS(samples=100)
        try:
            res3 = await s3.handle_turn("Explain lasers simply.")
            assert s3.speech is not None
            await s3.speech.wait_idle(timeout=2.0)
            assert res3["decision"]["category"] == "conversation"
            msgs = s3.tasks.messages(s3.conversation_id)
            assert msgs[-1].role == "assistant" and msgs[-1].route == "conversation_interrupted"
        finally:
            await s3.close()

    asyncio.run(go())
