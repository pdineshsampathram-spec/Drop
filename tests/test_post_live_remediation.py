"""Offline regression tests for defects discovered in the first supervised live voice test.

Covers:
1. Strict Telugu + Latin allowlist script hygiene catching real live leakage samples:
   Kannada (`ಪ್ರತಿಯొక`, `దీన్నೇ`), Malayalam, Bengali (`কোনো`), Myanmar (`သ`),
   plus Devanagari, Tamil, Arabic, Cyrillic, and CJK — while preserving legitimate
   Telugu, Latin, numbers, dates, currency, math, emoji, URLs, ZWJ/ZWNJ, and danda.
2. English output enforcement (Test D fix):
   - Telugu input + English preference
   - Tenglish input + English preference
   - Telugu conversation history followed by English override (language-lock reminder)
   - One-turn English override reverting automatically to saved Telugu preference
   - Unquoted Telugu caught in `warn`, `fallback`, and bounded `regenerate_once`
   - Quoted Telugu, URLs, inline code, and fenced code preserved when `allow_telugu=False`
3. Bare app-name action guard (`"Google."` false-positive fix):
   - Bare app names never route to `desktop_action`
   - Explicit actions (`"Open Google Chrome."`, `"Chrome open cheyyi."`, `"Search Google..."`)
     continue routing to `desktop_action`
4. Spoken-response conciseness & numbered-list sentence streaming:
   - Concise 2–4 sentence guidance enabled only for ordinary voice turns
   - Detailed explanations preserve full detail
   - SentenceStreamBuffer never emits standalone `"1."` / `"2."` list markers

Strictly offline: zero live API calls, zero microphone/TTS playback, zero desktop actions.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from freefall.audio import SentenceStreamBuffer
from freefall.config import Config
from freefall.conversation import ConversationResponder
from freefall.intent_router import IntentRouter
from freefall.language_policy import build_reply_language_instruction
from freefall.providers.base import Message, StreamTiming
from freefall.script_hygiene import classify_unexpected_script, inspect_response_scripts
from freefall.server.session import Session


class _FakeWS:
    def __init__(self) -> None:
        self.events: list[dict] = []

    async def send(self, payload: str | bytes) -> None:
        if isinstance(payload, str):
            self.events.append(json.loads(payload))


class _SeqProvider:
    name = "gemini:gemini-3.5-flash-lite"
    supports_images = True
    supports_audio_in = False

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls: list[list[Message]] = []
        self.timing = StreamTiming()

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        idx = len(self.calls)
        self.calls.append(list(messages))
        t = StreamTiming()
        t.headers_at = t.request_start + 0.005
        t.first_token_at = t.request_start + 0.01
        t.done_at = t.request_start + 0.02
        self.timing = t
        yield self.replies[idx] if idx < len(self.replies) else self.replies[-1]


# ------------------------------------------------------------------ 1. Strict Telugu + Latin allowlist


@pytest.mark.parametrize(
    ("sample", "expected_script"),
    [
        ("మనం computer కి ఏది ఎలా చేయాలో ಪ್ರತಿಯొక step కోడ్ రాస్తాం.", "kannada"),
        ("దీన్నೇ Machine Learning అంటారు!", "kannada"),
        ("భూమి సూర్యుని చుట్టూ తిరగడం മലയാളം.", "malayalam"),
        ("2024 ÷ 4 = কোনো remainder లేకుండా పోతుంది.", "bengali"),
        ("ఆ variable పేరును వాడి మనంသုံးకోవచ్చు!", "myanmar"),
        ("ఇది हिन्दी పదం.", "devanagari"),
        ("ఇది தமிழ் పదం.", "tamil"),
        ("ఇది مرحبا test.", "arabic"),
        ("ఇది Привет test.", "cyrillic"),
        ("ఇది 你好 test.", "cjk"),
    ],
)
def test_allowlist_catches_real_live_and_unsupported_scripts(sample: str, expected_script: str) -> None:
    rep = inspect_response_scripts(sample)
    assert rep.ok is False
    assert expected_script in rep.unexpected_scripts
    assert rep.total_unexpected_chars >= 1
    # Privacy-safe diagnostic must never echo raw text.
    dumped = json.dumps(rep.to_diagnostic(), ensure_ascii=False)
    assert "computer" not in dumped
    assert sample[:6] not in dumped


def test_allowlist_preserves_telugu_latin_diacritics_symbols_emoji_and_urls() -> None:
    clean = (
        "ఈ రోజు December 27, 2026! Meeting 3 PM కి café లో ₹500 ($6), 98.5%, "
        "2024 ÷ 4 = 506, temperature 25°C, v2², ½ cup, danda। "
        "Joiners క\u200dష మ\u200cరి 😊 🚀 — https://example.com/தமிழ்/file?a=1."
    )
    rep = inspect_response_scripts(clean)
    assert rep.ok is True
    assert rep.unexpected_scripts == ()
    assert classify_unexpected_script("é") is None
    assert classify_unexpected_script("ం") is None
    assert classify_unexpected_script("\u0995") == "bengali"
    assert classify_unexpected_script("\u101e") == "myanmar"


# ------------------------------------------------------------------ 2. English output enforcement (Test D fix)


def test_english_policy_and_telugu_history_lock_and_script_validation() -> None:
    en_inst = build_reply_language_instruction("en")
    assert "MANDATORY OUTPUT LANGUAGE" in en_inst
    assert "Latin script ONLY" in en_inst
    assert "Telugu or Tenglish" in en_inst
    assert "conversation history" in en_inst

    # Unquoted Telugu violates strict English check; quoted/code/URL Telugu is preserved.
    bad_en = "సూర్యుడు తూర్పున ఉదయిస్తాడు."
    r_bad = inspect_response_scripts(bad_en, allow_telugu=False)
    assert r_bad.ok is False and r_bad.unexpected_scripts == ("telugu",)

    ok_en = (
        'In Telugu, "సూర్యుడు" means the sun. '
        "See `label = 'తెలుగు'` or ```text\nనమస్కారం\n``` or https://example.com/తెలుగు."
    )
    assert inspect_response_scripts(ok_en, allow_telugu=False).ok is True

    async def go() -> None:
        # 1) Telugu input + prior Telugu history + reply_language="en" injects language lock.
        p_lock = _SeqProvider(["The sun appears to rise because Earth rotates."])
        r_lock = ConversationResponder(p_lock, script_hygiene_mode="warn")
        resp = await r_lock.respond(
            "సూర్యుడు ఎందుకు ఉదయిస్తాడు? Simple ga explain cheyyi.",
            prior_history=[
                ("user", "What is ML?"),
                ("assistant", "Machine Learning అంటే computer నేర్చుకోవడం."),
            ],
            language="en",
        )
        assert resp.mode == "ai"
        assert resp.script_hygiene is not None and resp.script_hygiene["ok"] is True
        # Final system lock immediately precedes latest user message.
        sent = p_lock.calls[0]
        assert sent[-2].role == "system" and "strictly in English" in sent[-2].content
        assert sent[-1].role == "user"

        # 2) Tenglish input + warn mode flags unquoted Telugu without corrupting display text.
        p_warn = _SeqProvider([bad_en])
        r_warn = ConversationResponder(p_warn, script_hygiene_mode="warn")
        rw = await r_warn.respond("Suryudu enduku udayistadu? Simple ga explain cheyyi.", language="en")
        assert rw.text == bad_en
        assert rw.script_hygiene is not None and rw.script_hygiene["unexpected_scripts"] == ["telugu"]

        # 3) regenerate_once corrects leaked Telugu in exactly 1 bounded retry (2 calls total).
        good_en = "Earth spins from west to east, so the sun appears to rise in the east."
        p_retry = _SeqProvider([bad_en, good_en])
        r_retry = ConversationResponder(p_retry, script_hygiene_mode="regenerate_once", max_script_regenerations=5)
        rr = await r_retry.respond("సూర్యుడు ఎందుకు ఉదయిస్తాడు?", language="en")
        assert rr.mode == "ai" and rr.text == good_en
        assert len(p_retry.calls) == 2
        assert "Telugu" in p_retry.calls[1][0].content and "strictly English" in p_retry.calls[1][0].content

        # 4) Fallback mode blocks Telugu in English mode with 0 extra LLM calls.
        p_fb = _SeqProvider([bad_en])
        r_fb = ConversationResponder(p_fb, script_hygiene_mode="fallback")
        rf = await r_fb.respond("సూర్యుడు ఎందుకు ఉదయిస్తాడు?", language="en")
        assert rf.error_code == "unexpected_script" and len(p_fb.calls) == 1

        # 5) Session: one-turn English override reverts cleanly to saved Telugu preference.
        ws = _FakeWS()
        ps = _SeqProvider(
            [
                "Recursion calls itself with a base case.",
                "Variable అంటే data store చేసే box లాంటిది.",
            ]
        )
        cfg = Config(
            provider="gemini:gemini-3.5-flash-lite",
            decider="local",
            stt="off",
            tts="off",
            preferred_reply_language="te",
            voice_only=True,
            persist_transcripts=False,
        )
        s = Session(cfg, ws)
        s.intent_router = IntentRouter(ps, allow_classifier=False)
        s.responder = ConversationResponder(ps)
        try:
            res1 = await s.handle_turn("Explain recursion in English.")
            assert res1["reply_language"] == "en" and s.cfg.preferred_reply_language == "te"
            res2 = await s.handle_turn("What is a variable?")
            assert res2["reply_language"] == "te" and s.cfg.preferred_reply_language == "te"
        finally:
            await s.close()

    asyncio.run(go())


# ------------------------------------------------------------------ 3. Bare app-name guard


@pytest.mark.parametrize(
    "text",
    [
        "Google.",
        "google",
        "Chrome.",
        "YouTube?",
        "WhatsApp",
        "Settings",
        "Finder.",
        "Safari",
        "Google Chrome.",
        "Hey DROP, Google.",
        "క్రోమ్.",
        "యూట్యూబ్",
    ],
)
def test_bare_app_names_do_not_trigger_desktop_action(text: str) -> None:
    dec = asyncio.run(IntentRouter(allow_classifier=False).route(text))
    assert dec.category != "desktop_action", (text, dec)


@pytest.mark.parametrize(
    "text",
    [
        "Open Google Chrome.",
        "Launch Chrome.",
        "Chrome open cheyyi.",
        "Search Google for Python tutorials.",
        "Google weather in Hyderabad",
        "క్రోమ్ ఓపెన్ చేయి.",
    ],
)
def test_explicit_app_commands_still_route_to_desktop_action(text: str) -> None:
    dec = asyncio.run(IntentRouter(allow_classifier=False).route(text))
    assert dec.category == "desktop_action", (text, dec)


# ------------------------------------------------------------------ 4. Concise voice & numbered-list streaming


def test_concise_voice_hint_and_numbered_list_stream_boundaries() -> None:
    class _Meta:
        script_hint = "latin"
        language_code = "te-IN"

    async def go() -> None:
        ws = _FakeWS()
        p = _SeqProvider(["Short one. Short two.", "Step one. Step two. Step three. Step four.", "Written answer."])
        s = Session(
            Config(
                provider="gemini:gemini-3.5-flash-lite",
                decider="local",
                stt="off",
                tts="off",
                preferred_reply_language="te",
                voice_only=True,
                persist_transcripts=False,
            ),
            ws,
        )
        s.intent_router = IntentRouter(p, allow_classifier=False)
        s.responder = ConversationResponder(p)
        try:
            # Spoken ordinary question -> concise 2-4 sentence hint included.
            await s.handle_turn("What is caching?", transcript_meta=_Meta())
            assert "usually 2–4 short sentences" in p.calls[0][0].content

            # Spoken explicit detailed request -> concise hint omitted so full steps are preserved.
            await s.handle_turn("Explain how the internet works in several short steps.", transcript_meta=_Meta())
            assert "usually 2–4 short sentences" not in p.calls[1][0].content

            # Typed non-voice turn -> concise hint omitted.
            await s.handle_turn("What is DNS?")
            assert "usually 2–4 short sentences" not in p.calls[2][0].content
        finally:
            await s.close()

    asyncio.run(go())

    # Numbered-list streaming never attaches `1.` onto the intro sentence or emits standalone `1.`.
    sample = (
        "Internet ఎలా పనిచేస్తుందో కొన్ని steps లో చూద్దాం:\n\n"
        "1. Devices router కి connect అవుతాయి.\n\n"
        "2. ISP global network కి link చేస్తుంది.\n\n"
        "3. DNS domain names ని IP addresses గా మారుస్తుంది."
    )
    buf = SentenceStreamBuffer()
    got: list[str] = []
    for ch in sample:
        got.extend(buf.feed(ch))
    got.extend(buf.flush())
    assert got == [
        "Internet ఎలా పనిచేస్తుందో కొన్ని steps లో చూద్దాం:",
        "1. Devices router కి connect అవుతాయి.",
        "2. ISP global network కి link చేస్తుంది.",
        "3. DNS domain names ని IP addresses గా మారుస్తుంది.",
    ]
    assert not any(c.strip() in {"1.", "2.", "3."} for c in got)

    # Inline `intro: 1. First. 2. Second.` also splits before `1.`.
    inline = "Here are the steps: 1. First step done. 2. Second step done."
    ibuf = SentenceStreamBuffer()
    igot = ibuf.feed(inline) + ibuf.flush()
    assert igot == ["Here are the steps:", "1. First step done.", "2. Second step done."]
