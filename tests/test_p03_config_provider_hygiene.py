"""Offline P0.3 regression tests: config security locks, provider mappings, and Gemini defaults."""

from __future__ import annotations

from pathlib import Path

import pytest

from freefall import cli
from freefall.config import (
    CWD_CONFIG_UNTRUSTED,
    DEFAULT_DROP_DECIDER,
    DEFAULT_DROP_PROVIDER,
    Config,
    ConfigError,
    load_config,
    load_drop_config,
)
from freefall.redact import redact
from freefall.server.dispatch import VENDOR_NAMES, MissingKey


def test_cwd_config_security_lock_blocks_drop_safety_fields(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert "automation_dry_run_bridge" in CWD_CONFIG_UNTRUSTED
    assert "require_explicit_mask_verdict" in CWD_CONFIG_UNTRUSTED
    assert "browser_runner_enabled" in CWD_CONFIG_UNTRUSTED
    assert "browser_native_discovery_enabled" in CWD_CONFIG_UNTRUSTED
    assert "free_tier_only" in CWD_CONFIG_UNTRUSTED

    # Drop an untrusted repo-local freefall.toml attempting to weaken safety/privacy flags.
    (tmp_path / "freefall.toml").write_text(
        "\n".join(
            [
                "automation_dry_run_bridge = true",
                "require_explicit_mask_verdict = true",
                "browser_runner_enabled = true",
                "browser_native_discovery_enabled = true",
                "free_tier_only = false",
                'provider = "openrouter:anthropic/claude-haiku-5.5"',
                'decider = "openai:gpt-6-luna"',
                'fallback_providers = ["openai:gpt-6-luna"]',
                "persist_transcripts = true",
                "",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    # Point HOME away from any user ~/.freefall/config.toml.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FREEFALL_CONFIG", raising=False)
    monkeypatch.delenv("FREEFALL_PROVIDER", raising=False)
    monkeypatch.delenv("FREEFALL_DECIDER", raising=False)

    cfg_drop = load_drop_config()
    assert cfg_drop.automation_dry_run_bridge is False
    assert cfg_drop.require_explicit_mask_verdict is False
    assert cfg_drop.browser_runner_enabled is False
    assert cfg_drop.browser_native_discovery_enabled is False
    assert cfg_drop.free_tier_only is True
    assert cfg_drop.provider == DEFAULT_DROP_PROVIDER
    assert cfg_drop.decider == DEFAULT_DROP_DECIDER
    assert cfg_drop.fallback_providers == []
    assert cfg_drop.persist_transcripts is False


def test_require_explicit_mask_verdict_declared_and_trusted_config_works(tmp_path: Path) -> None:
    cfg = Config()
    assert cfg.require_explicit_mask_verdict is False
    assert "require_explicit_mask_verdict" in Config.__dataclass_fields__

    trusted = tmp_path / "trusted.toml"
    trusted.write_text("require_explicit_mask_verdict = true\n", encoding="utf-8")
    loaded = load_drop_config(path=trusted)
    assert loaded.require_explicit_mask_verdict is True
    assert loaded.free_tier_only is True


def test_sarvam_and_nvidia_env_mappings_and_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    assert cli.KEY_ENV_FOR["sarvam"] == "SARVAM_API_KEY"
    assert cli.KEY_ENV_FOR["nvidia"] == "NVIDIA_API_KEY"
    assert VENDOR_NAMES["sarvam"] == "Sarvam"
    assert VENDOR_NAMES["nvidia"] == "NVIDIA"

    # Adding KEY_ENV_FOR entries does NOT add Sarvam as an LLM app/ping provider.
    assert "sarvam" not in cli.APP_PROVIDERS.values()
    assert "sarvam" not in cli.DEFAULT_PING_MODELS
    assert "nvidia" not in cli.DEFAULT_PING_MODELS

    # Missing-key messages name the vendor and env var without leaking secrets.
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("FREEFALL_APP_KEYS", raising=False)

    sarvam_err = str(MissingKey("sarvam", cli.KEY_ENV_FOR["sarvam"]))
    nvidia_err = str(MissingKey("nvidia", cli.KEY_ENV_FOR["nvidia"]))
    assert "No key for Sarvam." in sarvam_err and "SARVAM_API_KEY" in sarvam_err
    assert "No key for NVIDIA." in nvidia_err and "NVIDIA_API_KEY" in nvidia_err

    # CLI voice_check names SARVAM_API_KEY cleanly when missing.
    cfg_stt = Config(stt="sarvam:saaras:v4", key_envs={"sarvam": ["SARVAM_API_KEY"]})
    line, fix = cli.voice_check(cfg_stt)
    assert "key missing" in line
    assert fix is not None and "SARVAM_API_KEY" in fix

    # Secret redaction still scrubs Sarvam header and NVIDIA key values.
    fake_nv = "nvapi-" + "X" * 32
    fake_sarvam = "sk_sarvam_test_secret_1234567890"
    assert fake_nv not in redact(f"Authorization: Bearer {fake_nv}")
    assert fake_sarvam not in redact(f"api-subscription-key: {fake_sarvam}")


def test_doctor_does_not_treat_sarvam_key_as_llm_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SARVAM_API_KEY", "dummy-sarvam-not-an-llm-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)

    cfg = Config(provider=DEFAULT_DROP_PROVIDER, free_tier_only=True)
    # Mirror doctor's LLM key_vendors filter.
    llm_keys = {v for v in cli.KEY_ENV_FOR if v != "sarvam" and cfg.api_key(v)}
    assert llm_keys == set()

    fixes: list[str] = []
    cli._model_fixes(fixes, llm_keys, set(), cfg, (None, None))
    assert any("No model is reachable" in f for f in fixes)
    assert "dummy-sarvam-not-an-llm-key" not in " ".join(fixes)


def test_gemini_default_consistency_and_generic_vs_drop_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # DROP's verified default constant matches cli.DEFAULT_PING_MODELS["gemini"].
    assert DEFAULT_DROP_PROVIDER == "gemini:gemini-3.5-flash-lite"
    assert cli.DEFAULT_PING_MODELS["gemini"] == DEFAULT_DROP_PROVIDER
    assert DEFAULT_DROP_DECIDER == "local"

    # Generic Freefall defaults remain preserved.
    generic = Config()
    assert generic.provider == "openrouter:anthropic/claude-haiku-5.5"
    assert generic.decider == "openai:gpt-6-luna"
    assert generic.free_tier_only is False

    empty = tmp_path / "empty.toml"
    empty.write_text("", encoding="utf-8")
    monkeypatch.delenv("FREEFALL_PROVIDER", raising=False)
    monkeypatch.delenv("FREEFALL_DECIDER", raising=False)
    monkeypatch.delenv("FREEFALL_FREE_TIER_ONLY", raising=False)

    loaded_generic = load_config(path=empty)
    assert loaded_generic.provider == "openrouter:anthropic/claude-haiku-5.5"
    assert loaded_generic.free_tier_only is False

    loaded_drop = load_drop_config(path=empty)
    assert loaded_drop.provider == DEFAULT_DROP_PROVIDER
    assert loaded_drop.decider == "local"
    assert loaded_drop.free_tier_only is True

    # DROP policy forbids disabling free_tier_only or selecting paid providers/fallbacks.
    with pytest.raises(ConfigError):
        load_drop_config(path=empty, overrides={"free_tier_only": False})
    with pytest.raises(ConfigError):
        load_drop_config(path=empty, overrides={"provider": "openrouter:anthropic/claude-haiku-5.5"})
    with pytest.raises(ConfigError):
        load_drop_config(path=empty, overrides={"fallback_providers": ["openai:gpt-6-luna"]})
    # Approved Gemini and NVIDIA providers pass DROP policy checks.
    assert load_drop_config(path=empty, overrides={"provider": "nvidia:qwen/qwen4-35b-a3b"}).free_tier_only is True
