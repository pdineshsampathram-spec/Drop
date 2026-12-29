"""Phase D offline regression tests — Preferred Reply Language & Guided Translation.

Covers:
1. Language settings: Telugu (`te`), English (`en`), Tenglish (`mixed`), legacy default
   (`auto`), config persistence/restoration, legacy alias migration, invalid value errors,
   `CWD_CONFIG_UNTRUSTED` protection, and CLI `--reply-language` parsing.
2. Guided translation policy & response generation: English input + Telugu pref,
   Telugu input + English pref, Tenglish input + Telugu pref, natural Telugu style
   rules (dates, years, numbers, times, app/file names, no forced literal translation),
   Tenglish Roman-script policy, and script-hygiene compatibility.
3. Priority & overrides: explicit one-turn override beats persisted preference without
   mutating saved config; next turn and contextual follow-ups revert to persisted preference;
   input language never overwrites output preference; clarifications honor preferred language.
4. Sarvam voice mapping & Phase C compatibility: `te-IN` / `en-IN` / mixed policy across
   streamed sentences, zero double speech, barge-in cancellation, and `say` wire purity.

Strictly offline: zero live API calls, zero microphone/TTS playback, zero desktop actions.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import struct
from pathlib import Path

import pytest

from freefall import cli
from freefall.audio.sarvam_tts import DEFAULT_SARVAM_SPEAKER
from freefall.audio.stt import language_name
from freefall.config import CWD_CONFIG_UNTRUSTED, Config, ConfigError, load_config
from freefall.conversation import ConversationResponder, build_session_summary
from freefall.intent_router import IntentRouter, resolve_reply_language, resolve_tts_language
from freefall.language_policy import (
    REPLY_LANGUAGE_OPTIONS,
    build_reply_language_instruction,
    get_reply_language_option,
    get_reply_language_options,
    normalize_preferred_reply_language,
)
from freefall.providers.base import Message, StreamTiming
from freefall.script_hygiene import inspect_response_scripts
from freefall.server.session import HEADER, Session
from freefall.tasks import Task

PCM_24K = b"\x00\x12\x00\xee" * 600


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


class _CapturingStreamProvider:
    name = "gemini:gemini-3.5-flash-lite"
    supports_images = True
    supports_audio_in = False

    def __init__(
        self,
        turns: list[list[str]],
        *,
        gate_after_first: asyncio.Event | None = None,
        first_emitted: asyncio.Event | None = None,
    ) -> None:
        self.turns = [list(t) for t in turns]
        self.gate_after_first = gate_after_first
        self.first_emitted = first_emitted
        self.calls: list[list[Message]] = []
        self.cancelled = False
        self.timing = StreamTiming()

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        idx = len(self.calls)
        self.calls.append(list(messages))
        deltas = self.turns[idx] if idx < len(self.turns) else self.turns[-1]
        t = StreamTiming()
        t.headers_at = t.request_start + 0.005
        self.timing = t
        try:
            for d_i, delta in enumerate(deltas):
                yield delta
                if t.first_token_at is None:
                    t.first_token_at = t.request_start + 0.01
                if d_i == 0:
                    if self.first_emitted is not None:
                        self.first_emitted.set()
                    if self.gate_after_first is not None:
                        await self.gate_after_first.wait()
            t.done_at = t.request_start + 0.02
        except asyncio.CancelledError:
            self.cancelled = True
            raise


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
    s.responder = ConversationResponder(provider)
    return s


# ------------------------------------------------------------------ 1. Settings, persistence & migration


def test_reply_language_options_validation_and_config_persistence(tmp_path: Path, monkeypatch) -> None:
    opts = get_reply_language_options()
    assert len(opts) == 3
    assert [o.code for o in opts] == ["te", "en", "mixed"]
    assert [o.label for o in opts] == [
        "Telugu — Natural Telugu",
        "English",
        "Tenglish — Telugu + English",
    ]
    assert all(o.description and o.preview for o in REPLY_LANGUAGE_OPTIONS)
    assert get_reply_language_option("te") is opts[0]
    assert get_reply_language_option("unknown") is None
    assert language_name("te") == "Telugu"
    assert "preferred_reply_language" in CWD_CONFIG_UNTRUSTED

    # Legacy default keeps automatic resolution when unconfigured.
    assert Config().preferred_reply_language == "auto"
    assert normalize_preferred_reply_language(None) == "auto"
    assert normalize_preferred_reply_language("") == "auto"
    assert normalize_preferred_reply_language("telugu") == "te"
    assert normalize_preferred_reply_language("te-IN") == "te"
    assert normalize_preferred_reply_language("English") == "en"
    assert normalize_preferred_reply_language("en_in") == "en"
    assert normalize_preferred_reply_language("Tenglish") == "mixed"
    assert normalize_preferred_reply_language("telugu-english") == "mixed"
    with pytest.raises(ValueError, match="preferred_reply_language"):
        normalize_preferred_reply_language("french")

    # Config TOML save/restore & legacy alias migration.
    for raw, expected in (("te", "te"), ("en", "en"), ("mixed", "mixed"), ("tenglish", "mixed"), ("Telugu", "te")):
        cfg_file = tmp_path / f"cfg_{raw}.toml"
        cfg_file.write_text(f'preferred_reply_language = "{raw}"\n', encoding="utf-8")
        monkeypatch.delenv("FREEFALL_PREFERRED_REPLY_LANGUAGE", raising=False)
        loaded = load_config(cfg_file)
        assert loaded.preferred_reply_language == expected

    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text('preferred_reply_language = "klingon"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="preferred_reply_language"):
        load_config(bad_cfg)

    # CLI --reply-language override + serve_notes reporting
    empty_cfg = tmp_path / "empty.toml"
    empty_cfg.write_text("", encoding="utf-8")
    args = argparse.Namespace(
        provider="fake:demo",
        decider="local",
        max_turns=None,
        fps=None,
        display=None,
        stt="off",
        stt_language="te",
        reply_language="tenglish",
        runs_dir=None,
        pointer=None,
        config=str(empty_cfg),
        app_provider=None,
        exclude_app=None,
        key_env=None,
    )
    parsed = cli._config_from_args(args)
    assert parsed.preferred_reply_language == "mixed"
    assert parsed.stt_language == "te"
    notes = cli.serve_notes(parsed)
    assert any("Telugu (te)" in n for n in notes)
    assert any("preferred reply language: mixed" in n for n in notes)

    # Invalid env var fails closed via ConfigError
    monkeypatch.setenv("FREEFALL_PREFERRED_REPLY_LANGUAGE", "invalid-lang")
    with pytest.raises(ConfigError, match="preferred_reply_language"):
        load_config(empty_cfg)


# ------------------------------------------------------------------ 2. Guided translation policy


def test_guided_translation_policies_preserve_english_terms_dates_and_script_style() -> None:
    te_inst = build_reply_language_instruction("te")
    for required in (
        "everyday conversational Telugu",
        "meaning, not word-for-word",
        "Sanskrit-heavy",
        "year",
        "date",
        "time",
        "meeting",
        "file",
        "folder",
        "download",
        "update",
        "settings",
        "browser",
        "app",
        "Arabic numerals",
        "December 27, 2026",
        "3 PM",
        "Machine Learning అంటే computer కి data నుంచి patterns నేర్చుకునేలా చేయడం",
        "Malayalam",
        "Tamil",
        "Kannada",
    ):
        assert required in te_inst, required

    mix_inst = build_reply_language_instruction("mixed")
    for required in (
        "Tenglish",
        "Roman/English script",
        "natural Telugu grammar",
        "disconnected English sentences",
        "Machine Learning ante computer ki data nunchi patterns nerchukune la cheyyadam",
    ):
        assert required in mix_inst, required

    en_inst = build_reply_language_instruction("en")
    assert "strictly in clear, natural English" in en_inst and "URLs" in en_inst

    # Example replies themselves pass Phase B unexpected-script hygiene cleanly.
    te_sample = (
        "ఈ రోజు December 27, 2026. Meeting 3 PM కి schedule అయింది. "
        "Download చేసిన report.pdf file ని Chrome browser లో open చేయండి."
    )
    assert inspect_response_scripts(te_sample).ok is True
    mix_sample = (
        "Ee roju December 27, 2026. Meeting 3 PM ki schedule ayindi. "
        "Machine Learning ante computer ki data nunchi patterns nerchukune la cheyyadam."
    )
    assert inspect_response_scripts(mix_sample).ok is True
    assert resolve_tts_language("mixed", mix_sample, mixed_policy="auto") == "te-IN"


# ------------------------------------------------------------------ 3. Priority, overrides & follow-ups


def test_resolution_priority_explicit_override_then_preference_then_auto() -> None:
    # 1) Explicit instruction wins over saved preference.
    assert resolve_reply_language("en", "te", preferred_lang="en") == "te"
    assert resolve_reply_language("te", "en", preferred_lang="te") == "en"
    assert resolve_reply_language("en", "mixed", preferred_lang="te") == "mixed"
    # 2) Persisted preference wins over input language when no explicit instruction is present.
    assert resolve_reply_language("en", "auto", preferred_lang="te") == "te"
    assert resolve_reply_language("te", "auto", preferred_lang="en") == "en"
    assert resolve_reply_language("mixed", "auto", preferred_lang="te") == "te"
    assert resolve_reply_language("en", "auto", preferred_lang="mixed") == "mixed"
    # 3) Legacy auto falls back to input language.
    assert resolve_reply_language("en", "auto", preferred_lang="auto") == "en"
    assert resolve_reply_language("te", "auto", preferred_lang="auto") == "te"
    assert resolve_reply_language("mixed", "auto", preferred_lang="auto") == "mixed"


def test_session_overrides_revert_followups_preserve_pref_and_tts_streams() -> None:
    async def go() -> None:
        ws = _FakeWS()
        provider = _CapturingStreamProvider(
            [
                # Turn 1: English input + persisted Telugu pref -> Natural Telugu
                [
                    "ఈ రోజు December 27, 2026. ",
                    "Meeting 3 PM కి schedule అయింది.",
                ],
                # Turn 2: Explicit English override -> English ONLY for this turn
                ["Machine Learning teaches computers to learn patterns from data."],
                # Turn 3: Contextual follow-up (no override) -> reverts to Telugu!
                ["ఉదాహరణకు Chrome లో report.pdf file search చేయడం."],
                # Turn 4: Ambiguous clarification honors preferred language (`te`)
            ]
        )
        s = _make_session(provider, ws, preferred_reply_language="te")
        rec = _RecordingTTS()
        s._tts = rec
        try:
            # 1) English input, Telugu preference
            r1 = await s.handle_turn("Explain today's schedule simply.")
            assert s.speech is not None
            await s.speech.wait_idle(timeout=2.0)
            assert r1["input_language"] == "en"
            assert r1["target_language"] == "auto"
            assert r1["preferred_reply_language"] == "te"
            assert r1["reply_language"] == "te"
            assert r1["tts_language"] == "te-IN"
            assert "everyday conversational Telugu" in provider.calls[0][0].content
            assert "December 27, 2026" in r1["reply"] and "3 PM" in r1["reply"]
            assert rec.calls[0][1] == "te-IN" and rec.calls[1][1] == "te-IN"
            assert rec.calls[0][2] == DEFAULT_SARVAM_SPEAKER
            say_events = [e for e in ws.events if e["type"] == "say"]
            assert len(say_events) == 1 and set(say_events[-1]["data"].keys()) == {"text"}

            # 2) One-turn explicit override to English MUST NOT mutate saved preference
            r2 = await s.handle_turn("Explain Machine Learning in English.")
            await s.speech.wait_idle(timeout=2.0)
            assert r2["target_language"] == "en"
            assert r2["reply_language"] == "en"
            assert r2["tts_language"] == "en-IN"
            assert s.cfg.preferred_reply_language == "te"
            assert "strictly in clear, natural English" in provider.calls[1][0].content
            assert rec.calls[-1][1] == "en-IN"

            # 3) Follow-up returns automatically to saved Telugu preference
            r3 = await s.handle_turn("Can you explain with a simple example?")
            await s.speech.wait_idle(timeout=2.0)
            assert r3["input_language"] == "en"
            assert r3["target_language"] == "auto"
            assert r3["reply_language"] == "te"
            assert r3["tts_language"] == "te-IN"
            assert "everyday conversational Telugu" in provider.calls[2][0].content
            assert rec.calls[-1][1] == "te-IN"

            # 4) Clarification inherits preferred Telugu reply language even for ASCII noise
            r4 = await s.handle_turn("?")
            await s.speech.wait_idle(timeout=2.0)
            assert r4["decision"]["category"] == "clarification_required"
            assert r4["reply_language"] == "te"
            assert any(0x0C00 <= ord(ch) <= 0x0C7F for ch in r4["reply"])
            assert rec.calls[-1][1] == "te-IN"

            # Verify no duplicate speech: 2 chunks (T1) + 1 (T2) + 1 (T3) + 1 (T4) = 5 total
            assert len(rec.calls) == 5
        finally:
            await s.close()

    asyncio.run(go())


def test_tenglish_and_english_preferences_with_cross_language_inputs_and_summary() -> None:
    async def go() -> None:
        # Tenglish preference with English & Telugu inputs
        ws_m = _FakeWS()
        pm = _CapturingStreamProvider(
            [
                ["Machine Learning ante computer ki data nunchi patterns nerchukune la cheyyadam."],
                ["Meeru browser lo Downloads folder open cheyyochu."],
            ]
        )
        sm = _make_session(pm, ws_m, preferred_reply_language="mixed", tts_mixed_language_policy="reply")
        recm = _RecordingTTS()
        sm._tts = recm
        try:
            rm1 = await sm.handle_turn("Explain Machine Learning simply.")
            assert sm.speech is not None
            await sm.speech.wait_idle(timeout=2.0)
            assert rm1["input_language"] == "en" and rm1["reply_language"] == "mixed"
            assert rm1["tts_language"] == "te-IN"
            assert "Roman/English script" in pm.calls[0][0].content
            assert recm.calls[-1][1] == "te-IN"

            rm2 = await sm.handle_turn("ఈరోజు వాతావరణం ఎలా ఉంది?")
            await sm.speech.wait_idle(timeout=2.0)
            assert rm2["input_language"] == "te" and rm2["reply_language"] == "mixed"
            assert sm.cfg.preferred_reply_language == "mixed"
            assert recm.calls[-1][1] == "te-IN"
        finally:
            await sm.close()

        # English preference with Telugu input
        ws_e = _FakeWS()
        pe = _CapturingStreamProvider([["Today looks clear and sunny."]])
        se = _make_session(pe, ws_e, preferred_reply_language="en")
        rece = _RecordingTTS()
        se._tts = rece
        try:
            re1 = await se.handle_turn("ఈరోజు వాతావరణం ఎలా ఉంది?")
            assert se.speech is not None
            await se.speech.wait_idle(timeout=2.0)
            assert re1["input_language"] == "te" and re1["reply_language"] == "en"
            assert re1["tts_language"] == "en-IN"
            assert "strictly in clear, natural English" in pe.calls[0][0].content
            assert rece.calls[-1][1] == "en-IN"
        finally:
            await se.close()

        # Session summary prompt carries guided translation instruction too
        ps = _CapturingStreamProvider([["Summary ready."]])
        summary = await build_session_summary(
            [Task(id=1, title="Check Chrome", status="done")], provider=ps, language="te"
        )
        assert summary == "Summary ready."
        assert "everyday conversational Telugu" in ps.calls[0][0].content

    asyncio.run(go())


def test_barge_in_preserves_preferred_language_across_turns() -> None:
    async def go() -> None:
        ws = _FakeWS()
        gate = asyncio.Event()
        first_seen = asyncio.Event()
        p1 = _CapturingStreamProvider(
            [["మొదటి వాక్యం. ", "రెండవ వాక్యం రాకూడదు."]],
            gate_after_first=gate,
            first_emitted=first_seen,
        )
        s = _make_session(p1, ws, preferred_reply_language="te")
        tts_gate = asyncio.Event()
        tts_started = asyncio.Event()
        rec = _RecordingTTS(block_first=tts_gate, started=tts_started)
        s._tts = rec
        try:
            t1 = asyncio.create_task(s.handle_turn("Explain caching simply."))
            await asyncio.wait_for(first_seen.wait(), timeout=2.0)
            await asyncio.wait_for(tts_started.wait(), timeout=2.0)
            await s.receive(HEADER.pack(2, 0.1, 1) + PCM_24K)
            gate.set()
            r1 = await t1
            assert r1.get("cancelled") is True
            assert p1.cancelled is True and rec.cancelled_calls == 1
            assert len(rec.calls) == 1 and rec.calls[0][1] == "te-IN"

            # Next turn still honors preferred_reply_language="te"
            tts_gate.set()
            p2 = _CapturingStreamProvider([["కొత్త సమాధానం సిద్ధం."]])
            s.responder = ConversationResponder(p2)
            r2 = await s.handle_turn("Explain queues simply.")
            assert s.speech is not None
            await s.speech.wait_idle(timeout=2.0)
            assert r2["reply_language"] == "te" and r2["tts_language"] == "te-IN"
            assert rec.calls[-1][1] == "te-IN"
        finally:
            gate.set()
            tts_gate.set()
            await s.close()

    asyncio.run(go())
