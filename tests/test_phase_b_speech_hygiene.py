"""Phase B offline regression tests — dynamic TTS language/speakers, script hygiene,
pre-TTS normalization, Sarvam keyterms, and streaming queue compatibility.

Strictly offline: zero live API calls, zero microphone/TTS playback, zero desktop actions.
"""

from __future__ import annotations

import asyncio
import json
import struct
from pathlib import Path

import httpx
import pytest

from freefall.audio import normalize_for_tts, speaker_for_language
from freefall.audio.sarvam_stt import (
    DEFAULT_SARVAM_KEYTERMS,
    SARVAM_MAX_KEYTERM_CHARS,
    SARVAM_MAX_KEYTERMS,
    SarvamASRError,
    SarvamTranscription,
)
from freefall.audio.sarvam_tts import DEFAULT_SARVAM_SPEAKER, VOICE_OUT_RATE, FakeTTS
from freefall.audio.speech_coordinator import SpeechCoordinator, SpeechPriority
from freefall.audio.stt import make_stt
from freefall.config import CWD_CONFIG_UNTRUSTED, Config, ConfigError, load_config
from freefall.conversation import ConversationResponder
from freefall.intent_router import IntentRouter, infer_speech_language, resolve_tts_language
from freefall.providers import _http
from freefall.providers.base import Message, StreamTiming
from freefall.script_hygiene import (
    classify_unexpected_script,
    inspect_response_scripts,
    regeneration_instruction,
    script_fallback_message,
)
from freefall.server.session import Session

DUMMY_SV = "sk_sarvam_phaseb_" + "abcdef0123456789"
PCM_24K = b"\x00\x12\x00\xee" * 1200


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


class _ScriptedSequenceProvider:
    name = "gemini:gemini-3.5-flash-lite"
    supports_images = True
    supports_audio_in = False

    def __init__(self, replies: list[str] | None = None, *, fail_after_first: bool = False) -> None:
        self.replies = list(replies or ["OK"])
        self.fail_after_first = fail_after_first
        self.calls: list[list[Message]] = []
        self.timing = StreamTiming()

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        idx = len(self.calls)
        self.calls.append(list(messages))
        if self.fail_after_first and idx >= 1:
            raise RuntimeError("simulated retry failure")
        reply = self.replies[idx] if idx < len(self.replies) else self.replies[-1]
        t = StreamTiming()
        t.headers_at = t.request_start + 0.01
        t.first_token_at = t.request_start + 0.02
        t.done_at = t.request_start + 0.03
        self.timing = t
        yield reply


def _make_session(provider, ws: _FakeWS, **cfg_overrides) -> Session:
    base = dict(
        provider="gemini:gemini-3.5-flash-lite",
        decider="local",
        stt="off",
        tts="fake",
        tts_enabled=True,
        tts_language="te-IN",
        dry_run=True,
        voice_only=True,
        persist_transcripts=True,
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


# ------------------------------------------------------------------ 1–5: TTS language & speakers


@pytest.mark.parametrize(
    ("reply_lang", "text", "mixed_policy", "expected"),
    [
        ("te", "ఇది తెలుగు సమాధానం.", "reply", "te-IN"),
        ("en", "This is an English answer.", "reply", "en-IN"),
        ("mixed", "Idi simple Telugu-English mix.", "reply", "te-IN"),
        ("mixed", "Pure English reply here.", "te-IN", "te-IN"),
        ("mixed", "ఇది తెలుగు సమాధానం.", "en-IN", "en-IN"),
        ("mixed", "Pure English explanation here.", "auto", "en-IN"),
        ("mixed", "AI agents గురించి explain చేస్తాను.", "auto", "te-IN"),
        ("mixed", "Ippudu next step idi.", "auto", "te-IN"),
        ("auto", "Your Chrome download finished.", "reply", "en-IN"),
        ("auto", "మీ Chrome download పూర్తయింది.", "reply", "te-IN"),
        ("auto", "12345 !!!", "reply", "te-IN"),
    ],
)
def test_dynamic_tts_language_selection(reply_lang: str, text: str, mixed_policy: str, expected: str) -> None:
    assert resolve_tts_language(reply_lang, text, mixed_policy=mixed_policy, fallback="te-IN") == expected


def test_infer_speech_language_never_hardcodes_telugu_for_english() -> None:
    assert infer_speech_language("Opened Chrome and refreshed the page.") == "en-IN"
    assert infer_speech_language("Chrome ఓపెన్ చేసి రిఫ్రెష్ చేశాను.") == "te-IN"
    assert infer_speech_language("Ippudu Chrome open chesanu.") == "te-IN"
    assert infer_speech_language("   ", fallback="en-IN") == "en-IN"


def test_separate_speaker_configuration_and_fallback() -> None:
    cfg_default = Config(tts_speaker=DEFAULT_SARVAM_SPEAKER, tts_speaker_te="", tts_speaker_en="")
    assert speaker_for_language("te-IN", cfg_default) == DEFAULT_SARVAM_SPEAKER
    assert speaker_for_language("en-IN", cfg_default) == DEFAULT_SARVAM_SPEAKER
    assert speaker_for_language("unknown", cfg_default) == DEFAULT_SARVAM_SPEAKER

    cfg_split = Config(
        tts_speaker="base_voice",
        tts_speaker_te="te_voice_custom",
        tts_speaker_en="en_voice_custom",
    )
    assert speaker_for_language("te-IN", cfg_split) == "te_voice_custom"
    assert speaker_for_language("en-IN", cfg_split) == "en_voice_custom"
    assert speaker_for_language("en-US", cfg_split) == "en_voice_custom"
    assert speaker_for_language("", cfg_split) == "base_voice"


def test_session_dynamic_language_speakers_and_display_preservation() -> None:
    async def go() -> None:
        ws = _FakeWS()
        display_reply = "Check https://www.youtube.com/watch?v=abc123 and `/Users/dinesh/Desktop/report.pdf` (95%)."
        provider = _ScriptedSequenceProvider(
            [
                "సమాధానం ఇక్కడ ఉంది.",
                display_reply,
                "Pure English reply for Tenglish request.",
            ]
        )
        s = _make_session(
            provider,
            ws,
            tts_speaker="fallback_sp",
            tts_speaker_te="te_sp",
            tts_speaker_en="en_sp",
            tts_mixed_language_policy="auto",
        )
        fake_tts = FakeTTS(samples=200)
        s._tts = fake_tts
        try:
            # 1) Telugu response -> te-IN + te_sp
            r1 = await s.handle_turn("Explain this in Telugu.")
            await s.speech.wait_idle(timeout=2.0)  # type: ignore[union-attr]
            assert r1["tts_language"] == "te-IN"
            assert fake_tts.calls[-1][1] == "te-IN"
            assert fake_tts.calls[-1][2] == "te_sp"

            # 2) English response -> en-IN + en_sp, normalized ONLY for speech (display & history untouched!)
            r2 = await s.handle_turn("Explain this in English.")
            await s.speech.wait_idle(timeout=2.0)  # type: ignore[union-attr]
            assert r2["tts_language"] == "en-IN"
            assert r2["reply"] == display_reply
            say_events = [e for e in ws.events if e["type"] == "say"]
            assert say_events and say_events[-1]["data"]["text"] == display_reply
            assert set(say_events[-1]["data"].keys()) == {"text"}  # exact protocol v1 wire keys
            label_events = [e for e in ws.events if e["type"] == "computer.label.updated"]
            assert label_events and label_events[-1]["data"] == {"label": "Listening"}
            msgs = s.tasks.messages(s.conversation_id)
            assert msgs[-1].content == display_reply
            spoken_text, spoken_lang, spoken_speaker = fake_tts.calls[-1]
            assert spoken_lang == "en-IN"
            assert spoken_speaker == "en_sp"
            assert "https://" not in spoken_text and "youtube.com" in spoken_text
            assert "/Users/dinesh/" not in spoken_text and "report.pdf" in spoken_text
            assert "95 percent" in spoken_text

            # 3) Mixed target with policy="auto" and English-only generated reply -> en-IN + en_sp
            r3 = await s.handle_turn("Explain this in Tenglish.")
            await s.speech.wait_idle(timeout=2.0)  # type: ignore[union-attr]
            assert r3["reply_language"] == "mixed"
            assert r3["tts_language"] == "en-IN"
            assert fake_tts.calls[-1][1] == "en-IN"
            assert fake_tts.calls[-1][2] == "en_sp"

            # 4) Direct emit("say") without _pending_tts_language infers English safely
            await s.emit("say", text="Task finished cleanly.")
            await s.speech.wait_idle(timeout=2.0)  # type: ignore[union-attr]
            assert fake_tts.calls[-1][1] == "en-IN"
            assert fake_tts.calls[-1][2] == "en_sp"
        finally:
            await s.close()

    asyncio.run(go())


def test_backward_compat_two_arg_speak_caller_and_disable_normalize() -> None:
    async def go() -> None:
        ws = _FakeWS()
        provider = _ScriptedSequenceProvider(["Visit https://example.com/a/b"])
        s = _make_session(provider, ws, tts_normalize_enabled=False)
        calls: list[str] = []

        async def legacy_speak(text: str, *, priority=None) -> None:
            calls.append(text)

        s.speak = legacy_speak  # type: ignore[method-assign]
        try:
            await s.handle_turn("Explain this in English.")
            assert calls == ["Visit https://example.com/a/b"]
        finally:
            await s.close()

        # With tts_normalize_enabled=False on real speak(), raw URL reaches FakeTTS untouched.
        ws2 = _FakeWS()
        s2 = _make_session(_ScriptedSequenceProvider(["OK"]), ws2, tts_normalize_enabled=False)
        fake = FakeTTS(samples=100)
        s2._tts = fake
        try:
            await s2.speak("Open https://example.com/foo now.")
            await s2.speech.wait_idle(timeout=2.0)  # type: ignore[union-attr]
            assert fake.calls[-1][0] == "Open https://example.com/foo now."
            assert fake.calls[-1][1] == "en-IN"
        finally:
            await s2.close()

    asyncio.run(go())


# ------------------------------------------------------------------ 6–11: Script hygiene Unicode suite


@pytest.mark.parametrize(
    ("sample", "expected_script"),
    [
        ("ఇది తెలుగు మరియు മലയാളം mix.", "malayalam"),
        ("ఇది తెలుగు మరియు हिन्दी mix.", "devanagari"),
        ("ఇది తెలుగు మరియు தமிழ் mix.", "tamil"),
        ("ఇది తెలుగు మరియు ಕನ್ನಡ mix.", "kannada"),
    ],
)
def test_unexpected_script_detection_all_four_blocks(sample: str, expected_script: str) -> None:
    rep = inspect_response_scripts(sample)
    assert rep.ok is False
    assert rep.unexpected_scripts == (expected_script,)
    assert rep.run_count == 1
    assert rep.total_unexpected_chars > 0
    diag = rep.to_diagnostic()
    # Diagnostic never leaks raw response text.
    dumped = json.dumps(diag, ensure_ascii=False)
    for word in ("తెలుగు", "മലയാളം", "हिन्दी", "தமிழ்", "ಕನ್ನಡ"):
        assert word not in dumped
    assert diag["action"] == "warn_preserved"


def test_unicode_block_boundaries_telugu_preserved_and_danda_allowed() -> None:
    # Telugu block U+0C00..U+0C7F is permitted; Kannada starts immediately at U+0C80.
    assert classify_unexpected_script("\u0c00") is None
    assert classify_unexpected_script("\u0c7f") is None
    assert classify_unexpected_script("\u0c80") == "kannada"
    assert classify_unexpected_script("\u0cff") == "kannada"
    # Tamil U+0B80..U+0BFF
    assert classify_unexpected_script("\u0b80") == "tamil"
    assert classify_unexpected_script("\u0bff") == "tamil"
    # Devanagari U+0900..U+097F excluding danda (U+0964) and double danda (U+0965)
    assert classify_unexpected_script("\u0900") == "devanagari"
    assert classify_unexpected_script("\u0964") is None
    assert classify_unexpected_script("\u0965") is None
    assert classify_unexpected_script("\u097f") == "devanagari"
    # Malayalam U+0D00..U+0D7F
    assert classify_unexpected_script("\u0d00") == "malayalam"
    assert classify_unexpected_script("\u0d7f") == "malayalam"

    # Full legitimate Telugu + English + numbers + punctuation + ZWJ/ZWNJ + URLs preserved cleanly.
    legit_te = (
        "నమస్కారం! DROP 100% తెలుగులో పనిచేస్తుంది — vowels అ ఆ ఇ ఈ, ottulu క్ష త్ర జ్ఞ, "
        "digits ౦౧౨౩, joiners క\u200dష మ\u200cరి, danda। "
        "URLs like https://api.github.com/repos/example/drop?tab=readme work cleanly!"
    )
    rep = inspect_response_scripts(legit_te)
    assert rep.ok is True
    assert rep.unexpected_scripts == ()
    assert rep.run_count == 0
    assert rep.action == "pass"

    # Mixed Telugu-English with URL skipped even if path contains foreign letters.
    mixed = "Chrome లో https://example.com/தமிழ் చూడండి; ఇది safe."
    assert inspect_response_scripts(mixed).ok is True


def test_script_hygiene_policies_warn_fallback_and_bounded_regenerate_once() -> None:
    async def go() -> None:
        bad = "ఇది తెలుగు కానీ മലയാളം అక్షరాలు వచ్చాయి."
        good = "ఇది పూర్తిగా సరైన తెలుగు సమాధానం."

        # warn (default): preserves original reply verbatim, ZERO extra provider calls.
        p_warn = _ScriptedSequenceProvider([bad])
        r_warn = ConversationResponder(p_warn, script_hygiene_mode="warn")
        resp_warn = await r_warn.respond("Explain AI simply.", language="te")
        assert resp_warn.mode == "ai"
        assert resp_warn.text == bad  # zero destructive character deletion
        assert len(p_warn.calls) == 1
        assert resp_warn.script_hygiene is not None and resp_warn.script_hygiene["ok"] is False
        assert resp_warn.script_hygiene["unexpected_scripts"] == ["malayalam"]

        # fallback: zero extra provider calls, safe localized fallback.
        p_fb = _ScriptedSequenceProvider([bad])
        r_fb = ConversationResponder(p_fb, script_hygiene_mode="fallback")
        resp_fb = await r_fb.respond("Explain AI simply.", language="te")
        assert resp_fb.mode == "ai_fallback_deterministic"
        assert resp_fb.error_code == "unexpected_script"
        assert "Malayalam" in resp_fb.text and len(p_fb.calls) == 1

        # regenerate_once: succeeds on single bounded retry (2 calls total).
        p_ok = _ScriptedSequenceProvider([bad, good])
        r_ok = ConversationResponder(p_ok, script_hygiene_mode="regenerate_once", max_script_regenerations=99)
        assert r_ok.max_script_regenerations == 1  # hard-capped!
        resp_ok = await r_ok.respond("Explain AI simply.", language="te")
        assert resp_ok.mode == "ai" and resp_ok.text == good
        assert len(p_ok.calls) == 2
        assert "Malayalam" in p_ok.calls[1][0].content
        assert resp_ok.script_hygiene is not None and resp_ok.script_hygiene["regeneration_count"] == 1

        # regenerate_once: still bad after 1 retry -> stops immediately with fallback (<= 2 calls, no loop).
        p_still = _ScriptedSequenceProvider([bad, bad, good])
        r_still = ConversationResponder(p_still, script_hygiene_mode="regenerate_once")
        resp_still = await r_still.respond("Explain AI simply.", language="mixed")
        assert len(p_still.calls) == 2
        assert resp_still.error_code == "unexpected_script"
        assert "unexpected script" in resp_still.text.lower()

        # regenerate_once: retry raises -> stops cleanly with fallback.
        p_err = _ScriptedSequenceProvider([bad], fail_after_first=True)
        r_err = ConversationResponder(p_err, script_hygiene_mode="regenerate_once")
        resp_err = await r_err.respond("Explain AI simply.", language="en")
        assert len(p_err.calls) == 2
        assert resp_err.error_code == "unexpected_script"
        assert "Malayalam" in resp_err.text

        # Helpers sanity
        assert "Tamil" in script_fallback_message("en", ("tamil",))
        assert "Kannada" in regeneration_instruction("mixed", ("kannada",))

    asyncio.run(go())


# ------------------------------------------------------------------ 12–13: Pre-TTS normalization


def test_tts_normalize_urls_paths_code_symbols_and_idempotency() -> None:
    # Existing DROP e2e sentence stays completely natural and unchanged!
    e2e = "AI agents goals reach cheyyadaniki tools వాడతాయి. They observe, plan, and act safely."
    assert normalize_for_tts(e2e, language="te-IN") == e2e

    # URLs & markdown links simplified without losing surrounding punctuation or English terms.
    url_text = "Check [YouTube docs](https://docs.google.com/a/b) and https://www.youtube.com/watch?v=xyz&t=10."
    out_url = normalize_for_tts(url_text, language="en-IN")
    assert "YouTube docs" in out_url and "youtube.com." in out_url
    assert "https://" not in out_url and "watch?v=" not in out_url

    # File paths shortened to basename while keeping Telugu/English & prose slashes intact.
    path_text = "Open /Users/dinesh/Desktop/Antigravity/report.pdf or ~/Downloads/notes.md (Telugu/English, and/or)."
    out_path = normalize_for_tts(path_text, language="en-IN")
    assert "report.pdf" in out_path and "/Users/dinesh/" not in out_path
    assert "notes.md" in out_path and "~/Downloads/" not in out_path
    assert "Telugu/English" in out_path and "and/or" in out_path

    # Code spans & fenced blocks (including single-line collapsed fences from emit("say")).
    code_en = "Run `my_script.py` now. ```python print('hi') ```"
    assert normalize_for_tts(code_en, language="en-IN") == "Run my script.py now. code block"
    code_te = "ఇది ```python x = 1 ``` ఉదాహరణ."
    assert "కోడ్ బ్లాక్" in normalize_for_tts(code_te, language="te-IN")

    # Technical acronyms preserved naturally; slashed uppercase acronyms spaced; abbreviations smoothed.
    tech = "DROP uses Gemini API, Sarvam ASR/TTS, CI/CD, e.g. Chrome & Safari at 98.5% for ₹500 or $10 -> ready."
    out_tech = normalize_for_tts(tech, language="en-IN")
    for keep in ("DROP", "Gemini", "API", "Sarvam", "ASR TTS", "CI CD", "for example", "Chrome and Safari"):
        assert keep in out_tech
    assert "98.5 percent" in out_tech and "500 rupees" in out_tech and "10 dollars" in out_tech
    assert " to ready." in out_tech
    # Telugu context "&" -> మరియు
    assert "మరియు" in normalize_for_tts("తెలుగు & English", language="te-IN")
    # Markdown noise stripped, symbol-only input yields ""
    assert normalize_for_tts("**Hello** *world*!", language="en-IN") == "Hello world!"
    assert normalize_for_tts("   ... !!!  ", language="en-IN") == ""
    # Idempotency
    once = normalize_for_tts(tech, language="en-IN")
    assert normalize_for_tts(once, language="en-IN") == once


# ------------------------------------------------------------------ 14–15: Sarvam keyterms & ASR metadata


def test_sarvam_default_keyterms_limits_dedup_and_secret_guard(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SARVAM_API_KEY", DUMMY_SV)
    # Default vocabulary includes all requested DROP domain terms within Sarvam caps.
    required = {
        "DROP",
        "Chrome",
        "YouTube",
        "WhatsApp",
        "Downloads",
        "Finder",
        "Settings",
        "Antigravity",
        "Gemini",
        "Sarvam",
    }
    assert required <= set(DEFAULT_SARVAM_KEYTERMS)
    assert len(DEFAULT_SARVAM_KEYTERMS) <= SARVAM_MAX_KEYTERMS
    assert len({t.lower() for t in DEFAULT_SARVAM_KEYTERMS}) == len(DEFAULT_SARVAM_KEYTERMS)
    assert all(1 <= len(t) <= SARVAM_MAX_KEYTERM_CHARS for t in DEFAULT_SARVAM_KEYTERMS)

    # New Phase B keys are blocked from untrusted ./freefall.toml
    for key in (
        "sarvam_keyterms",
        "tts_speaker_te",
        "tts_speaker_en",
        "tts_mixed_language_policy",
        "tts_normalize_enabled",
        "script_hygiene_enabled",
        "script_hygiene_mode",
    ):
        assert key in CWD_CONFIG_UNTRUSTED

    # load_config deduplicates case-insensitively and enforces count/length caps.
    cfg_file = tmp_path / "cfg.toml"
    cfg_file.write_text(
        'sarvam_keyterms = ["DROP", "drop", "  Chrome ", ""]\n'
        'tts_mixed_language_policy = "en-in"\n'
        'script_hygiene_mode = "fallback"\n',
        encoding="utf-8",
    )
    loaded = load_config(cfg_file)
    assert loaded.sarvam_keyterms == ["DROP", "Chrome"]
    assert loaded.tts_mixed_language_policy == "en-IN"
    assert loaded.script_hygiene_mode == "fallback"

    bad_count = tmp_path / "bad_count.toml"
    bad_count.write_text("sarvam_keyterms = [" + ", ".join(f'"k{i}"' for i in range(51)) + "]\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="max 50"):
        load_config(bad_count)

    bad_len = tmp_path / "bad_len.toml"
    bad_len.write_text(f'sarvam_keyterms = ["{"x" * 65}"]\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="64 chars"):
        load_config(bad_len)

    # make_stt wires defaults, honors empty opt-out, and preserves SarvamTranscript metadata.
    seen_forms: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_forms.append(request.content)
        return httpx.Response(
            200,
            json={
                "request_id": "req_pb",
                "transcript": "DROP, Chrome open cheyyi.",
                "language_code": "te-IN",
                "language_probability": 0.96,
            },
        )

    async def go() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as shared:
            monkeypatch.setattr(_http, "client", lambda base_url="": shared)
            stt_default = make_stt("sarvam:saaras:v4", Config(stt="sarvam:saaras:v4"))
            assert isinstance(stt_default, SarvamTranscription)
            assert stt_default.keyterms == DEFAULT_SARVAM_KEYTERMS
            text = await stt_default.transcribe(PCM_24K, 24000)
            assert text == "DROP, Chrome open cheyyi."
            sent = json.loads(stt_default.last_request["keyterms"])
            assert sent == list(DEFAULT_SARVAM_KEYTERMS)
            res = stt_default.last_result
            assert res is not None and res.raw_preserved is True
            assert res.language_code == "te-IN" and res.language_probability == pytest.approx(0.96)
            assert res.detected_languages == ("en",) and res.script_hint == "latin"
            assert res.request_id == "req_pb" and res.sent_rate_hz == 16000

            # Empty list explicitly disables keyterm prompting.
            stt_empty = make_stt("sarvam:saaras:v4", Config(stt="sarvam:saaras:v4", sarvam_keyterms=[]))
            assert stt_empty.keyterms == ()
            await stt_empty.transcribe(PCM_24K, 24000)
            assert "keyterms" not in stt_empty.last_request

            # Reject accidental API credential inside keyterms without leaking it.
            with pytest.raises(SarvamASRError, match="credentials") as cred_exc:
                await stt_default.transcribe(PCM_24K, 24000, keyterms=(DUMMY_SV,))
            assert DUMMY_SV not in str(cred_exc.value)

    asyncio.run(go())


# ------------------------------------------------------------------ 16–17: Protocol & streaming queue compatibility


def test_chunked_queue_preserves_language_across_interrupt_and_resume() -> None:
    async def go() -> None:
        started = asyncio.Event()
        played: list[tuple[str, str]] = []
        attempts = 0

        async def speak_fn(text: str, language: str, cancel: asyncio.Event) -> bool:
            nonlocal attempts
            if text.startswith("Task finished"):
                attempts += 1
                if attempts == 1:
                    started.set()
                    await asyncio.sleep(5.0)
            played.append((text, language))
            return True

        coord = SpeechCoordinator(speak_fn)
        try:
            # Multi-chunk English response preserves en-IN on every queued chunk.
            n = coord.enqueue_chunked(
                "First sentence is spoken in English. Second sentence stays in English too. Third sentence ends cleanly.",
                priority=SpeechPriority.USER_RESPONSE,
                language="en-IN",
                max_chunk_chars=60,
            )
            assert n >= 2
            await coord.wait_idle(timeout=2.0)
            assert len(played) == n
            assert all(lang == "en-IN" for _, lang in played)

            # Interrupt preserves Telugu COMPLETION item with its exact te-IN language metadata.
            played.clear()
            coord.enqueue("Task finished.", priority=SpeechPriority.COMPLETION, task_id="t1", language="te-IN")
            await asyncio.wait_for(started.wait(), timeout=2.0)
            assert await coord.interrupt("barge_in") == 1
            assert coord.resume_queue() == 1
            await coord.wait_idle(timeout=2.0)
            assert played == [("Task finished.", "te-IN")]
        finally:
            await coord.close()

    asyncio.run(go())


def test_session_stop_cancels_queued_tts_without_corrupting_protocol() -> None:
    async def go() -> None:
        ws = _FakeWS()
        s = _make_session(_ScriptedSequenceProvider(["OK"]), ws, tts_language="te-IN")
        gate = asyncio.Event()
        started = asyncio.Event()

        async def blocking_stream(text: str, *, language_code=None, speaker=None, cancel_event=None):
            started.set()
            await gate.wait()
            yield struct.pack("<2h", 1, -1)

        fake = FakeTTS()
        fake.stream_pcm = blocking_stream  # type: ignore[method-assign]
        s._tts = fake
        try:
            queued = await s.speak("First sentence. Second sentence.", language="en-IN", chunked=True)
            assert queued == 1
            await asyncio.wait_for(started.wait(), timeout=2.0)
            await s.stop(notify=False)
            assert s.speech is not None and s.speech.is_speaking is False
            # Confirm binary output rate constant unchanged.
            assert VOICE_OUT_RATE == 24000
        finally:
            gate.set()
            await s.close()

    asyncio.run(go())
