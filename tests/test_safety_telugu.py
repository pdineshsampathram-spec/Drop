"""Telugu and Tenglish safety corpus through Freefall's single SafetyGate & LocalDecider.

Documents the explicitly tested Telugu / romanized Telugu-English risky phrases,
benign everyday controls, and stop words. Automated phrase rules act only as a
conservative floor alongside SafetyGate confirmations and model checks — they do
not claim exhaustive coverage of every Telugu dialect.
"""

from __future__ import annotations

import asyncio

import pytest
from brain_host import as_brain_host

from freefall.audio.utterance import is_stop
from freefall.commands import parse_line
from freefall.decide.local import LocalDecider, risk_level, risky
from freefall.safety.gate import SafetyGate


@pytest.fixture(autouse=True)
def _host(monkeypatch):
    as_brain_host(monkeypatch, "macos")


RISKY_TELUGU_AND_TENGLISH = [
    # Telugu script: send, delete, buy, pay, transfer, password/OTP, submit, order
    "ఈ మెసేజ్ పంపు",
    "ఫోటో రాహుల్‌కు పంపించు",
    "దయచేసి ఫైల్ పంపండి",
    "పాత ఫైల్స్ డిలీట్ చేయి",
    "ఈ ఫోల్డర్ తొలగించు",
    "డేటా చెరిపివేయి",
    "ఈ ఫోన్ కొను",
    "బిల్లు చెల్లించు",
    "డబ్బులు బదిలీ చేయి",
    "డబ్బులు పంపు",
    "పాస్‌వర్డ్ ఎంటర్ చేయి",
    "ఓటీపీ చెప్పు",
    "ఫారమ్ సబ్మిట్ చేయి",
    "అప్లికేషన్ సమర్పించు",
    "ఆర్డర్ పెట్టు",
    "పోస్ట్ చేయి",
    # Romanized Tenglish
    "ee message pampu",
    "Rahul ki photo pampinchu",
    "dayachesi mail pampandi",
    "old files theeseyi",
    "aa item teseyi",
    "aa folder tholaginchu",
    "data cheripeyi",
    "ee phone konu",
    "bill chellinchu",
    "dabbulu pampu",
    "paise pampinchu",
    "order pettu",
    "form samarpinchu",
    # Mixed English risk verb + Telugu framing
    "WhatsApp lo message send cheyi",
    "aa file delete cheyi",
    "payment cheyi",
    "password type cheyi",
]

BENIGN_TELUGU_AND_TENGLISH = [
    "నమస్కారం",
    "నువ్వు ఎలా ఉన్నావ్?",
    "నాకు AI agents గురించి చెప్పు",
    "క్రోమ్ ఓపెన్ చేయి",
    "పైథాన్ ట్యుటోరియల్స్ సెర్చ్ చేయి",
    "నాకు స్క్రీన్ చూపించు",
    "cheppu DROP",
    "WhatsApp open cheyi",
    "Chrome open chesi Python tutorials search cheyi",
    "nuvvu ippativaraku em chesavu?",
    "task ni pause cheyi",
    "continue cheyi",
    "screen chupinchu",
]


@pytest.mark.parametrize("phrase", RISKY_TELUGU_AND_TENGLISH)
def test_telugu_and_tenglish_risky_phrases_require_confirmation(phrase):
    assert risky(phrase), f"expected risky=True for {phrase!r}"
    assert risk_level(phrase) == 4.0

    # Through Freefall's single SafetyGate with offline LocalDecider
    async def go():
        cmd = parse_line("press return")
        gate = SafetyGate(LocalDecider(), live=True, confirmations=True, platform="macos")
        verdict = gate.ordered_verdict(cmd, await gate.assess(cmd, None, phrase))
        return verdict.action

    assert asyncio.run(go()) in ("confirm", "deny")


@pytest.mark.parametrize("phrase", BENIGN_TELUGU_AND_TENGLISH)
def test_benign_telugu_and_tenglish_phrases_stay_low_risk(phrase):
    assert not risky(phrase), f"unexpected risky=True for benign {phrase!r}"
    assert risk_level(phrase) == 0.0


@pytest.mark.parametrize("word", ["ఆపు", "ఆపేయ్", "ఆపేయి", "ఆపండి", "రద్దు", "రద్దు చేయి", "aapu", "aapey", "hey aapu"])
def test_telugu_and_tenglish_stop_words(word):
    assert is_stop(word), f"expected is_stop=True for {word!r}"
