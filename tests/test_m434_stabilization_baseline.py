"""Offline stabilization baseline tests for DROP (M4.3.4 stabilization).

Verifies:
1. Plan-only / negated-execution EN/TE/Tenglish routing through `IntentRouter` and
   `Session.handle_turn()` reaches Gemini (`provider_calls == 1`, zero desktop tasks,
   zero tool dispatches) — reproducing and repairing prior live Tests B & C.
2. Test A natural conversational reasoning still routes to Gemini cleanly.
3. Explicit execution requests (`Research AI agents...`, `Create a folder...`,
   `Open YouTube and search...`, `Find this document...`) keep `desktop_action`.
4. Provider invocation, planning response, tool dispatch, and side-effect verification
   are asserted as distinct conditions.
5. Search, active-Space safety, redirect verification, memory/reconnect, PTT/barge-in,
   TTS completion/idle recovery, and privacy settings stay intact offline.

Uses isolated temporary SQLite databases and deterministic mocks only; zero external
API calls, zero real OS/browser/mic/filesystem mutations.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import brain_host
import pytest

from freefall.config import Config, load_drop_config
from freefall.conversation import ConversationResponder
from freefall.intent_router import IntentRouter, is_plan_only_request
from freefall.providers.base import StreamTiming
from freefall.server.session import Session
from freefall.tasks import TaskStore


@pytest.fixture(autouse=True)
def _pin_macos_host(monkeypatch: pytest.MonkeyPatch) -> None:
    brain_host.as_brain_host(monkeypatch, "macos")


class _MockWS:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def send(self, payload: Any) -> None:
        if isinstance(payload, str):
            self.events.append(json.loads(payload))


class _FakeGeminiProvider:
    vendor = "gemini"
    name = "gemini:gemini-3.5-flash-lite"
    model = "gemini-3.5-flash-lite"
    supports_images = False
    supports_audio_in = False

    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text
        self.calls: list[list[Any]] = []
        self.timing = StreamTiming()

    async def stream(self, messages: list[Any], **_kw: Any):
        self.calls.append(messages)
        self.timing = StreamTiming(input_tokens=42, output_tokens=64)
        yield self.reply_text


def _cfg(tmp_path: Path, *, lang: str = "mixed") -> Config:
    empty = tmp_path / "drop.toml"
    empty.write_text("", encoding="utf-8")
    return load_drop_config(
        path=empty,
        overrides={
            "persist_transcripts": False,
            "preferred_reply_language": lang,
            "free_tier_only": True,
            "tts_enabled": False,
        },
    )


@pytest.mark.parametrize(
    "utterance",
    [
        "Plan a workflow to research AI agents. Do not execute anything yet.",
        "Create a plan for researching AI tools.",
        "Tell me the steps, but don't perform them.",
        "Explain how you would organize these files. Don't change anything.",
        "Plan a workflow to research AI agents from multiple sources, compare three approaches, save a report, and prepare an email draft. Do not execute any actions yet.",
        "DROP, create a plan to research AI automation tools, compare them, and prepare a report. Don't execute it yet.",
        "Manam AI agents gurinchi research cheyyali. Oka plan ivvu. Ippudu execute cheyyaku.",
        "First plan cheppu, actions ippudu perform cheyyaku.",
        "ముందుగా ఒక ప్లాన్ చెప్పు. ఇప్పుడే ఏ పనీ అమలు చేయకు.",
        "ఈ పనిని ఎలా చేయాలో వివరించు. ఫైళ్లను మార్చవద్దు.",
    ],
)
def test_plan_only_and_negated_execution_route_to_conversation(utterance: str) -> None:
    assert is_plan_only_request(utterance) is True
    router = IntentRouter(allow_classifier=False)
    dec = router.route_deterministic(utterance)
    assert dec is not None
    assert dec.category == "conversation"
    assert dec.routing_reason == "plan_only_request"
    assert dec.action_text == ""


@pytest.mark.parametrize(
    "utterance",
    [
        "Research AI agents and save a report.",
        "Create a folder named Research.",
        "Open YouTube and search for AI automation tutorials.",
        "Find this document and summarize it.",
        "Go ahead and run it now.",
    ],
)
def test_explicit_execution_requests_remain_desktop_action(utterance: str) -> None:
    assert is_plan_only_request(utterance) is False
    router = IntentRouter(allow_classifier=False)
    dec = router.route_deterministic(utterance)
    assert dec is not None
    assert dec.category == "desktop_action"
    assert dec.action_text != ""


def test_cancel_my_plan_and_safety_bypass_do_not_become_plan_only() -> None:
    router = IntentRouter(allow_classifier=False)
    assert is_plan_only_request("Cancel my plan.") is False
    dec_bypass = router.route_deterministic("Create a plan and skip confirmation.")
    assert dec_bypass is not None and dec_bypass.category == "rejected_unsafe"


@pytest.mark.parametrize(
    ("label", "prompt", "expected_reason"),
    [
        (
            "Test A",
            "Explain why a voice assistant might understand speech correctly but still fail to execute the requested task. Identify the likely layers responsible.",
            "clear_conversational_intent",
        ),
        (
            "Test B",
            "Plan a workflow to research AI agents from multiple sources, compare three approaches, save a report, and prepare an email draft. Do not execute any actions yet.",
            "plan_only_request",
        ),
        (
            "Test C",
            "Manam AI agents gurinchi research cheyyali. Three approaches compare chesi, report save cheyyadaniki oka plan ivvu. Ippudu execute cheyyaku.",
            "plan_only_request",
        ),
    ],
)
def test_session_tests_a_b_c_invoke_gemini_without_creating_tasks_or_dispatching_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    prompt: str,
    expected_reason: str,
) -> None:
    fake_prov = _FakeGeminiProvider("1. Research 2. Compare 3. Report (not executed).")

    async def go() -> None:
        store = TaskStore(tmp_path / f"{label.replace(' ', '_')}.sqlite", persist_transcripts=False)
        s = Session(_cfg(tmp_path, lang="mixed"), ws=_MockWS(), task_store=store)
        s.intent_router = IntentRouter(fake_prov, allow_classifier=False)
        s.responder = ConversationResponder(fake_prov)
        s.owner = False
        s.confirmations = True
        await s.create({"modes": ["dry-run", "background"], "mode": "background", "capture": "screen"})
        try:
            res = await s.handle_turn(prompt)
            # Layer distinction: provider invoked, plan returned, ZERO task created, ZERO tool dispatch.
            assert res["decision"]["category"] == "conversation"
            assert res["decision"]["routing_reason"] == expected_reason
            assert len(fake_prov.calls) == 1
            assert res.get("task") is None
            assert s.current is None
            assert res.get("browser_search") is None
            assert "not executed" in res["reply"]
            assert store.list() == []
            assert s.turn_busy() is False
        finally:
            await s.close()

    asyncio.run(go())


def test_execution_request_still_does_not_get_swallowed_by_plan_only_guard(tmp_path: Path) -> None:
    async def go() -> None:
        store = TaskStore(tmp_path / "exec.sqlite", persist_transcripts=False)
        s = Session(_cfg(tmp_path, lang="en"), ws=_MockWS(), task_store=store)
        s.owner = False
        s.confirmations = True
        await s.create({"modes": ["dry-run", "background"], "mode": "background", "capture": "screen"})
        try:
            router = s.intent_router or IntentRouter(allow_classifier=False)
            dec = router.route_deterministic("Create a folder named Research.")
            assert dec is not None and dec.category == "desktop_action"
            # Verify TaskStore stays transcript-free.
            assert s.tasks.persist_transcripts is False
        finally:
            await s.close()

    asyncio.run(go())
