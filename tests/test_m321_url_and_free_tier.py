"""Offline regression tests for DROP M3.2.1 URL normalization and free-tier-only policy."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from freefall.automation import ActionRequest, AuthorizationContext, ToolRegistry
from freefall.automation.tools import (
    AppIdentity,
    MockAppBackend,
    MockBrowserCommandRunner,
    MockWindowAXBackend,
    WindowInfo,
    register_browser_tools,
)
from freefall.automation.tools.browser import BrowserCommandOutcome
from freefall.automation.tools.browser_wire import (
    extract_url_from_element_table,
    normalize_omnibox_url,
    redact_url_origin,
)
from freefall.config import (
    CWD_CONFIG_UNTRUSTED,
    DEFAULT_DROP_DECIDER,
    DEFAULT_DROP_PROVIDER,
    Config,
    ConfigError,
    enforce_drop_policy,
    load_config,
    load_drop_config,
)
from freefall.decide import get_decider
from freefall.elements import ElementStore, parse_table
from freefall.providers import get_provider
from freefall.providers.base import Frame, Message, ProviderError, StreamTiming
from freefall.providers.fallback import FallbackCoordinator

_CHROME = "com.google.chrome"
_PID = 847


class _MockProvider:
    def __init__(self, spec: str, outcomes: list[Any]) -> None:
        self.spec = spec
        self._outcomes = list(outcomes)
        self.calls: list[list[Message]] = []

    async def stream(
        self,
        messages: list[Message],
        images: list[Frame] = (),
        *,
        max_tokens: int = 360,
        timing: StreamTiming | None = None,
    ):
        self.calls.append(list(messages))
        item = self._outcomes.pop(0) if self._outcomes else "ok"
        if isinstance(item, Exception):
            raise item
        yield str(item)


# ------------------------------------------------------------------ A. Scheme-less URL Normalization


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("youtube.com", "https://youtube.com"),
        ("www.youtube.com", "https://www.youtube.com"),
        ("youtube.com/results?search_query=ai+agents", "https://youtube.com/results?search_query=ai+agents"),
        ("https://www.youtube.com/results?search_query=ai", "https://www.youtube.com/results?search_query=ai"),
        ("http://example.com/page", "http://example.com/page"),
    ],
)
def test_scheme_less_and_explicit_urls_normalize_safely(raw: str, expected: str) -> None:
    assert normalize_omnibox_url(raw) == expected


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "AI agents",
        "search youtube for tutorials",
        "Search Brave or type a URL",
        "localhost",
        "localhost/admin",
        "127.0.0.1",
        "10.0.0.1/status",
        "100.64.0.1",
        "javascript:alert(1)",
        "file:///etc/passwd",
        "data:text/html,hi",
        "chrome://settings",
        "mailto:user@example.com",
        "user:pass@youtube.com",
        "https://user:pass@youtube.com",
        "youtube.com:8443/path",
        "not_a_real_tld.invalidtldxyz",
        "xn--pple-43d.com",
        "youtube.com\\evil",
        "bad..youtube.com",
    ],
)
def test_arbitrary_text_and_unsafe_omnibox_values_rejected(bad: str) -> None:
    assert normalize_omnibox_url(bad) == ""


def test_origin_redaction_strips_path_query_and_fragment() -> None:
    assert redact_url_origin("https://www.youtube.com/results?search_query=secret#top") == "https://www.youtube.com"
    assert redact_url_origin("http://example.com:80/a/b?c=1") == "http://example.com:80"
    assert redact_url_origin("youtube.com/results?x=1") == ""


def test_duplicate_omnibox_collapses_and_conflicting_omnibox_fails_closed() -> None:
    dup_tbl = parse_table(
        {
            "table": "e1",
            "frame_seq": 1,
            "frame": [1470, 900],
            "elements": [
                {
                    "n": 1,
                    "role": "AXTextField",
                    "title": "Address and search bar",
                    "value": "www.youtube.com/results?search_query=ai",
                    "x": 100,
                    "y": 10,
                    "w": 600,
                    "h": 30,
                },
                {
                    "n": 2,
                    "role": "AXTextField",
                    "title": "Address and search bar",
                    "value": "www.youtube.com/results?search_query=ai",
                    "x": 100,
                    "y": 50,
                    "w": 600,
                    "h": 30,
                },
            ],
        }
    )
    assert extract_url_from_element_table(dup_tbl) == "https://www.youtube.com/results?search_query=ai"

    conflict_tbl = parse_table(
        {
            "table": "e1",
            "frame_seq": 1,
            "frame": [1470, 900],
            "elements": [
                {
                    "n": 1,
                    "role": "AXTextField",
                    "title": "Address and search bar",
                    "value": "www.youtube.com",
                    "x": 100,
                    "y": 10,
                    "w": 600,
                    "h": 30,
                },
                {
                    "n": 2,
                    "role": "AXTextField",
                    "title": "Address and search bar",
                    "value": "example.org",
                    "x": 100,
                    "y": 50,
                    "w": 600,
                    "h": 30,
                },
            ],
        }
    )
    assert extract_url_from_element_table(conflict_tbl) == ""


def test_host_verification_succeeds_and_fails_with_scheme_less_urls() -> None:
    app = AppIdentity(_CHROME, "Google Chrome", pid=_PID, running=True, active=True, activation_policy="regular")
    win = WindowInfo(
        f"{_CHROME}:{_PID}:0",
        _CHROME,
        "Google Chrome",
        "YouTube",
        0,
        33,
        1440,
        850,
        pid=_PID,
        ax_role="AXWindow",
        ax_subrole="AXStandardWindow",
        surface_category="standard_window",
    )
    auth = AuthorizationContext(mode="background", dry_run=False, permissions=frozenset({"accessibility"}))

    def _run_nav(observed_raw: str) -> Any:
        store = ElementStore()
        runner = MockBrowserCommandRunner(
            enabled=True,
            element_store=store,
            on_command=lambda cmd, _b, _w: (
                BrowserCommandOutcome(
                    ok=True,
                    observed={"open": "url"},
                    current_url=normalize_omnibox_url(observed_raw),
                )
                if cmd.verb == "open"
                else None
            ),
        )
        reg = ToolRegistry()
        register_browser_tools(
            reg,
            app_backend=MockAppBackend([app]),
            window_backend=MockWindowAXBackend([win]),
            element_store=store,
            command_runner=runner,
            settle_timeout_s=0.1,
        )
        return asyncio.run(
            reg.dispatch(
                ActionRequest(
                    tool_id="browser.navigate",
                    arguments={"url": "https://www.youtube.com"},
                    auth=auth,
                )
            )
        )

    assert _run_nav("www.youtube.com").status == "succeeded"
    bad = _run_nav("example.org")
    assert bad.status == "verification_failed" and bad.error is not None and bad.error.code == "nav_host_mismatch"
    empty = _run_nav("AI agents")
    assert (
        empty.status == "verification_failed"
        and empty.error is not None
        and empty.error.code == "nav_verification_timeout"
    )


# ------------------------------------------------------------------ B. Free-Tier-Only Provider Policy


def test_generic_freefall_preserved_and_drop_config_enforces_free_tier(tmp_path: Any) -> None:
    # 1) Generic upstream Freefall defaults stay untouched for compatibility.
    generic = Config()
    assert generic.free_tier_only is False
    assert generic.provider == "openrouter:anthropic/claude-haiku-5.5"
    assert generic.decider == "openai:gpt-6-luna"

    # 2) DROP runtime config defaults strictly to approved free-tier providers and locks CWD.
    empty_toml = tmp_path / "drop.toml"
    empty_toml.write_text("", encoding="utf-8")
    drop_cfg = load_drop_config(path=empty_toml)
    assert drop_cfg.free_tier_only is True
    assert drop_cfg.provider == DEFAULT_DROP_PROVIDER == "gemini:gemini-3.5-flash-lite"
    assert drop_cfg.decider == DEFAULT_DROP_DECIDER == "local"
    assert "openrouter" not in drop_cfg.provider.lower()
    assert "free_tier_only" in CWD_CONFIG_UNTRUSTED

    # 3) Trying to disable free_tier_only or bypass with generic Config fails closed!
    with pytest.raises(ConfigError, match="free_tier_only"):
        load_drop_config(path=empty_toml, overrides={"free_tier_only": False})
    with pytest.raises(ConfigError, match="free_tier_only"):
        enforce_drop_policy(generic)
    with pytest.raises(ConfigError, match="free_tier_only"):
        load_drop_config(path=empty_toml, overrides={"provider": "openrouter:anthropic/claude-haiku-5.5"})
    with pytest.raises(ConfigError, match="free_tier_only"):
        load_drop_config(path=empty_toml, overrides={"fallback_providers": ["openrouter:anthropic/claude-haiku-5.5"]})
    with pytest.raises(ConfigError, match="free_tier_only"):
        load_drop_config(path=empty_toml, overrides={"decider": "openai:gpt-6-luna"})
    # Generic load_config() ALSO enforces when free_tier_only=True is set.
    with pytest.raises(ConfigError, match="free_tier_only"):
        load_config(
            path=empty_toml,
            overrides={"free_tier_only": True, "provider": "openrouter:anthropic/claude-haiku-5.5"},
        )
    # enforce_drop_policy with explicit default-upgrade swaps untouched upstream defaults only.
    upgraded = enforce_drop_policy(generic, allow_replace_upstream_defaults=True)
    assert upgraded.free_tier_only is True
    assert upgraded.provider == DEFAULT_DROP_PROVIDER
    assert upgraded.decider == DEFAULT_DROP_DECIDER
    # Untrusted CWD freefall.toml cannot disable free_tier_only.
    with pytest.raises(ConfigError, match="free_tier_only"):
        enforce_drop_policy(Config(provider="openrouter:google/gemini-2.5-flash"), allow_replace_upstream_defaults=True)


def test_get_provider_and_get_decider_enforce_free_tier_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-not-real")
    monkeypatch.setenv("NVIDIA_API_KEY", "test-nv-not-real")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-not-real")

    cfg = Config(provider=DEFAULT_DROP_PROVIDER, decider=DEFAULT_DROP_DECIDER, free_tier_only=True)
    # Approved Gemini and NVIDIA providers construct cleanly.
    p_gem = get_provider("gemini:gemini-3.5-flash-lite", cfg)
    p_nv = get_provider("nvidia:qwen/qwen4-35b-a3b", cfg)
    assert p_gem is not None and p_nv is not None

    # Approved deciders pass.
    assert get_decider("local", cfg) is not None
    assert get_decider("structured:gemini:gemini-3.5-flash-lite", cfg) is not None

    # Unapproved providers & deciders rejected at invocation boundary.
    for bad_spec in (
        "openrouter:anthropic/claude-haiku-5.5",
        "openai:gpt-4o",
        "anthropic:claude-haiku-5-5",
        "deepseek:deepseek-chat",
    ):
        with pytest.raises(ConfigError, match="free_tier_only"):
            get_provider(bad_spec, cfg)
    for bad_dec in ("openai:gpt-6-luna", "jev:openrouter:typesafe/jev-1.14", "structured:openrouter:x/y"):
        with pytest.raises(ConfigError, match="free_tier_only"):
            get_decider(bad_dec, cfg)


def test_missing_approved_credentials_fails_closed_without_revealing_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "NVIDIA_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "SENTINEL_SECRET_VALUE_SHOULD_NOT_APPEAR")

    cfg = Config()
    p_gem = get_provider("gemini:gemini-3.5-flash-lite", cfg)
    with pytest.raises(Exception) as exc_gem:
        asyncio.run(_drain(p_gem.stream([Message("user", "hi")])))
    assert "SENTINEL_SECRET_VALUE_SHOULD_NOT_APPEAR" not in str(exc_gem.value)
    assert "gemini" in str(exc_gem.value).lower()

    p_nv = get_provider("nvidia:qwen/qwen4-35b-a3b", cfg)
    with pytest.raises(Exception) as exc_nv:
        asyncio.run(_drain(p_nv.stream([Message("user", "hi")])))
    assert "SENTINEL_SECRET_VALUE_SHOULD_NOT_APPEAR" not in str(exc_nv.value)


async def _drain(agen: Any) -> list[Any]:
    return [chunk async for chunk in agen]


def test_fallback_blocks_unapproved_primary_and_allows_approved_gemini_to_nvidia() -> None:
    # Even if OpenRouter is supplied as PRIMARY, free_tier_only=True MUST refuse it!
    cfg_bad = Config(
        provider="openrouter:anthropic/claude-haiku-5.5",
        allowed_providers=["openrouter:anthropic/claude-haiku-5.5"],
        free_tier_only=True,
    )
    fb_bad = FallbackCoordinator(
        "openrouter:anthropic/claude-haiku-5.5",
        [],
        cfg_bad,
        free_tier_only=True,
        base_backoff_s=0.0,
    )
    paid_primary = _MockProvider("openrouter:anthropic/claude-haiku-5.5", ["must never run"])
    fb_bad.register_provider("openrouter:anthropic/claude-haiku-5.5", paid_primary)
    res_bad = asyncio.run(fb_bad.generate([Message("user", "hi")]))
    assert res_bad.ok is False and paid_primary.calls == []
    assert "openrouter:anthropic/claude-haiku-5.5" in res_bad.blocked_paid_providers

    # Approved Gemini -> approved NVIDIA fallback works on 429 hard quota.
    cfg_ok = Config(
        provider="gemini:gemini-3.5-flash-lite",
        allowed_providers=["nvidia:qwen/qwen4-35b-a3b"],
        free_tier_only=True,
    )
    fb_ok = FallbackCoordinator(
        "gemini:gemini-3.5-flash-lite",
        ["nvidia:qwen/qwen4-35b-a3b"],
        cfg_ok,
        free_tier_only=True,
        base_backoff_s=0.0,
    )
    p_gem = _MockProvider(
        "gemini:gemini-3.5-flash-lite",
        [ProviderError("HTTP 429 RESOURCE_EXHAUSTED daily quota", status=429)],
    )
    p_nv = _MockProvider("nvidia:qwen/qwen4-35b-a3b", ["approved fallback ok"])
    fb_ok.register_provider("gemini:gemini-3.5-flash-lite", p_gem)
    fb_ok.register_provider("nvidia:qwen/qwen4-35b-a3b", p_nv)
    res_ok = asyncio.run(fb_ok.generate([Message("user", "hello")]))
    assert res_ok.ok is True and res_ok.provider_spec == "nvidia:qwen/qwen4-35b-a3b"
    assert res_ok.fallback_used is True
    assert res_ok.fallback_notice != ""
