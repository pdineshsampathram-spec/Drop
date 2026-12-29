"""Offline M3.2.3 production brain startup configuration verification tests.

Verifies the real `freefall.cli` -> `load_drop_config()` / `load_config()` ->
`Session` -> `get_provider()` / `get_decider()` / `FallbackCoordinator` path
without launching `Freefall.app`, binding a live port, or calling any API.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from freefall import cli, server
from freefall.config import DEFAULT_DROP_DECIDER, DEFAULT_DROP_PROVIDER, ConfigError, load_drop_config
from freefall.providers.base import Frame, Message, ProviderError, StreamTiming
from freefall.providers.fallback import FallbackCoordinator
from freefall.server.session import Session


class _StubProvider:
    def __init__(self, spec: str, outcomes: list[Any]) -> None:
        self.spec = spec
        self._outcomes = list(outcomes)
        self.calls = 0

    async def stream(
        self,
        messages: list[Message],
        images: list[Frame] = (),
        *,
        max_tokens: int = 360,
        timing: StreamTiming | None = None,
    ):
        self.calls += 1
        item = self._outcomes.pop(0) if self._outcomes else "ok"
        if isinstance(item, Exception):
            raise item
        yield str(item)


def _clear_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for env in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "NVIDIA_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "FREEFALL_FREE_TIER_ONLY",
        "DROP_RUNTIME",
    ):
        monkeypatch.delenv(env, raising=False)


def test_serve_free_tier_only_uses_drop_defaults_and_logs_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_keys(monkeypatch)
    empty = tmp_path / "empty.toml"
    empty.write_text("", encoding="utf-8")
    seen: list[Any] = []

    async def fake_serve(_host: str, _port: int, cfg: Any) -> None:
        seen.append(cfg)

    monkeypatch.setattr(server, "serve", fake_serve)
    rc = cli.main(["serve", "--config", str(empty), "--port", "0", "--free-tier-only"])
    assert rc == 0
    assert len(seen) == 1
    cfg = seen[0]
    assert cfg.free_tier_only is True
    assert cfg.provider == DEFAULT_DROP_PROVIDER == "gemini:gemini-3.5-flash-lite"
    assert cfg.decider == DEFAULT_DROP_DECIDER == "local"
    assert cfg.fallback_providers == []
    out = capsys.readouterr().out
    assert "provider=gemini:gemini-3.5-flash-lite decider=local free_tier_only=True" in out


def test_env_var_free_tier_only_and_generic_freefall_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_keys(monkeypatch)
    empty = tmp_path / "empty.toml"
    empty.write_text("", encoding="utf-8")
    seen: list[Any] = []

    async def fake_serve(_host: str, _port: int, cfg: Any) -> None:
        seen.append(cfg)

    monkeypatch.setattr(server, "serve", fake_serve)
    # Generic Freefall without flag/env retains upstream defaults (serve_notes downgrades missing-key decider to local).
    assert cli.main(["serve", "--config", str(empty), "--port", "0"]) == 0
    assert seen[-1].free_tier_only is False
    assert seen[-1].provider == "openrouter:anthropic/claude-haiku-5.5"
    assert seen[-1].decider == "local"

    # Env flag forces DROP policy even when CLI flag is absent (app launch compatibility).
    monkeypatch.setenv("FREEFALL_FREE_TIER_ONLY", "1")
    assert cli.main(["serve", "--config", str(empty), "--port", "0"]) == 0
    assert seen[-1].free_tier_only is True
    assert seen[-1].provider == "gemini:gemini-3.5-flash-lite"
    assert seen[-1].decider == "local"


def test_serve_free_tier_only_rejects_unapproved_providers_and_deciders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_keys(monkeypatch)
    empty = tmp_path / "empty.toml"
    empty.write_text("", encoding="utf-8")
    started = False

    async def fake_serve(_host: str, _port: int, _cfg: Any) -> None:
        nonlocal started
        started = True

    monkeypatch.setattr(server, "serve", fake_serve)
    for extra in (
        ["--provider", "openrouter:anthropic/claude-haiku-5.5"],
        ["--app-provider", "openrouter:anthropic/claude-haiku-5.5"],
        ["--decider", "openai:gpt-6-luna"],
    ):
        rc = cli.main(["serve", "--config", str(empty), "--port", "0", "--free-tier-only", *extra])
        assert rc == 2
        assert started is False
        assert "free_tier_only" in capsys.readouterr().err

    # Approved NVIDIA selection works cleanly.
    assert (
        cli.main(
            [
                "serve",
                "--config",
                str(empty),
                "--port",
                "0",
                "--free-tier-only",
                "--provider",
                "nvidia:qwen/qwen4-35b-a3b",
            ]
        )
        == 0
    )
    assert started is True


def test_missing_gemini_key_never_substitutes_openrouter_or_leaks_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _clear_keys(monkeypatch)
    monkeypatch.setenv("OPENROUTER_API_KEY", "SENTINEL_OR_SECRET_NEVER_PRINT")
    empty = tmp_path / "empty.toml"
    empty.write_text("", encoding="utf-8")
    seen: list[Any] = []

    async def fake_serve(_host: str, _port: int, cfg: Any) -> None:
        seen.append(cfg)

    monkeypatch.setattr(server, "serve", fake_serve)
    assert cli.main(["serve", "--config", str(empty), "--port", "0", "--free-tier-only"]) == 0
    captured = capsys.readouterr()
    assert seen[0].provider == "gemini:gemini-3.5-flash-lite"
    assert "GEMINI_API_KEY" in captured.out
    assert "SENTINEL_OR_SECRET_NEVER_PRINT" not in (captured.out + captured.err)
    assert "openrouter" not in captured.out.lower()


def test_session_with_drop_config_enforces_approved_fallback_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_keys(monkeypatch)
    empty = tmp_path / "empty.toml"
    empty.write_text("", encoding="utf-8")
    cfg = load_drop_config(
        path=empty,
        overrides={
            "provider": "gemini:gemini-3.5-flash-lite",
            "fallback_providers": ["nvidia:qwen/qwen4-35b-a3b"],
            "allowed_providers": ["nvidia:qwen/qwen4-35b-a3b"],
        },
    )
    sess = Session(cfg)
    assert sess.cfg.free_tier_only is True
    assert sess.cfg.decider == "local"
    assert sess.cfg.persist_transcripts is False

    # Unapproved fallback in TOML/override fails immediately before Session runs.
    with pytest.raises(ConfigError, match="free_tier_only"):
        load_drop_config(
            path=empty,
            overrides={"fallback_providers": ["openrouter:anthropic/claude-haiku-5.5"]},
        )

    # Approved Gemini -> NVIDIA fallback stays functional through FallbackCoordinator.
    fb = FallbackCoordinator(cfg.provider, list(cfg.fallback_providers), cfg, base_backoff_s=0.0)
    fb.register_provider(
        "gemini:gemini-3.5-flash-lite",
        _StubProvider("gemini:gemini-3.5-flash-lite", [ProviderError("HTTP 429 RESOURCE_EXHAUSTED daily", status=429)]),
    )
    fb.register_provider("nvidia:qwen/qwen4-35b-a3b", _StubProvider("nvidia:qwen/qwen4-35b-a3b", ["nvidia ok"]))
    res = asyncio.run(fb.generate([Message("user", "hello")]))
    assert res.ok is True and res.provider_spec == "nvidia:qwen/qwen4-35b-a3b"
