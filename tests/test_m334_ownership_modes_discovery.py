"""Offline M3.3.4 tests: owner handshake, mode availability, and read-only native discovery."""

from __future__ import annotations

import asyncio
import secrets
from typing import Any

import brain_host
import pytest

from freefall import cli
from freefall.automation import AuthorizationContext
from freefall.automation.tools import AppIdentity, MockAppBackend, MockWindowAXBackend, WindowInfo
from freefall.automation.tools.native_macos import NativeMacAppBackend, NativeMacWindowAXBackend
from freefall.automation.window_identity import NativeCGWindowListProvider
from freefall.config import CWD_CONFIG_UNTRUSTED, Config, load_drop_config
from freefall.elements import parse_table
from freefall.server import OWNER_APP_ROLE, OWNER_BRAIN_ROLE, Hub, owner_proof
from freefall.server.session import Session
from freefall.types import Frame

_CHROME = "com.google.chrome"
_PID = 4402


@pytest.fixture(autouse=True)
def _pin_macos_host(monkeypatch: pytest.MonkeyPatch) -> None:
    brain_host.as_brain_host(monkeypatch, "macos")


class _MockWS:
    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send(self, payload: str) -> None:
        self.sent.append(payload)


def _cfg(tmp_path: Any, **overrides: Any) -> Config:
    empty = tmp_path / "drop.toml"
    if not empty.exists():
        empty.write_text("", encoding="utf-8")
    return load_drop_config(path=empty, overrides={"persist_transcripts": False, **overrides})


def _session(tmp_path: Any, *, owner: bool = False, **cfg_overrides: Any) -> Session:
    s = Session(_cfg(tmp_path, **cfg_overrides), ws=_MockWS())
    s.owner = owner
    return s


def test_1_2_3_owner_handshake_and_unauthorized_client(tmp_path: Any) -> None:
    tok = secrets.token_hex(32)
    hub = Hub(_cfg(tmp_path), owner_token=tok)
    nonce = secrets.token_hex(24)
    payload = {
        "owner_nonce": nonce,
        "owner_proof": owner_proof(tok, OWNER_APP_ROLE, nonce),
    }
    brain_sig = hub.owner_proof(payload)
    assert brain_sig == owner_proof(tok, OWNER_BRAIN_ROLE, nonce)
    assert "owner_nonce" not in payload and "owner_proof" not in payload

    # Replaying the same nonce is rejected.
    replay = {"owner_nonce": nonce, "owner_proof": owner_proof(tok, OWNER_APP_ROLE, nonce)}
    assert hub.owner_proof(replay) is None

    # Wrong proof stays non-owner.
    nonce2 = secrets.token_hex(24)
    bad = {"owner_nonce": nonce2, "owner_proof": "0" * 64}
    assert hub.owner_proof(bad) is None

    # Owner can disable confirmations; non-owner cannot and cannot gain drive_consent.
    s_owner = _session(tmp_path, owner=True)
    asyncio.run(
        s_owner.create(
            {
                "modes": ["dry-run", "background", "drive"],
                "mode": "dry-run",
                "confirmations": False,
                "drive_consent": True,
            }
        )
    )
    assert s_owner.confirmations is False and s_owner.consent is True
    assert s_owner.runtime_status()["owner"] is True
    assert tok not in str(s_owner.runtime_status())

    s_guest = _session(tmp_path, owner=False)
    asyncio.run(
        s_guest.create(
            {
                "modes": ["dry-run", "background", "drive"],
                "mode": "dry-run",
                "confirmations": False,
                "drive_consent": True,
            }
        )
    )
    assert s_guest.confirmations is True and s_guest.consent is False
    assert s_guest.runtime_status()["owner"] is False


def test_4_5_6_7_mode_availability_default_consent_and_history(tmp_path: Any) -> None:
    s = _session(tmp_path, owner=False)
    # 5. Default is dry-run when session.create omits mode.
    asyncio.run(s.create({"modes": ["dry-run"]}))
    st = s.runtime_status()
    assert st["mode"] == "dry-run" and st["available_modes"] == ["dry-run"]
    assert st["mode_source"] == "in_memory_session"

    # 4. Entering background fails when not advertised in available_modes.
    with pytest.raises(ValueError, match="unavailable"):
        asyncio.run(s.call("set_mode", mode="background"))

    # 6. Entering drive without drive_consent fails even when advertised in modes.
    s2 = _session(tmp_path, owner=False)
    asyncio.run(s2.create({"modes": ["dry-run", "background", "drive"], "mode": "dry-run", "drive_consent": True}))
    with pytest.raises(ValueError, match="drive requires explicit app consent"):
        asyncio.run(s2.call("set_mode", mode="drive"))

    # 7. Valid mode change is recorded in mode_history.
    asyncio.run(s2.call("set_mode", mode="background"))
    hist = s2.runtime_status()["mode_history"]
    assert [h["mode"] for h in hist] == ["dry-run", "background"]
    assert hist[-1]["reason"] == "control_call"


def test_8_9_10_11_native_discovery_opt_in_mutations_off_and_wiregate(tmp_path: Any) -> None:
    # 8. Defaults disabled and locked against untrusted CWD config.
    assert Config().browser_native_discovery_enabled is False
    assert Config().browser_runner_enabled is False
    assert "browser_native_discovery_enabled" in CWD_CONFIG_UNTRUSTED
    assert NativeMacAppBackend().enabled is False
    assert NativeMacWindowAXBackend().enabled is False
    assert NativeMacWindowAXBackend().allow_mutations is False
    assert NativeCGWindowListProvider().enabled is False

    # Enabling discovery alone does NOT enable browser execution!
    s_only_disc = _session(tmp_path, browser_runner_enabled=False, browser_native_discovery_enabled=True)
    asyncio.run(s_only_disc.create({"modes": ["dry-run", "background"], "mode": "background"}))
    st_only = s_only_disc.runtime_status()
    assert st_only["browser_runner_attached"] is False
    assert st_only["browser_runner_enabled"] is False
    assert st_only["native_browser_discovery_enabled"] is False
    assert st_only["window_mutations_allowed"] is False

    # 9 & 10. Supervised opt-in enables read-only native discovery while keeping mutations False.
    s_sup = _session(tmp_path, browser_runner_enabled=True, browser_native_discovery_enabled=True)
    asyncio.run(s_sup.create({"modes": ["dry-run", "background"], "mode": "background", "target_app": "Google Chrome"}))
    st_sup = s_sup.runtime_status()
    assert st_sup["browser_runner_attached"] is True
    assert st_sup["browser_runner_enabled"] is True
    assert st_sup["native_browser_discovery_enabled"] is True
    assert st_sup["window_mutations_allowed"] is False
    assert st_sup["live_interaction_gate_enabled"] is False
    assert st_sup["wire_sink_attached"] is True
    assert st_sup["wire_gate_attached"] is True

    # 11. WireGate remains authoritative (declining confirmation on risky command blocks execution).
    s_wg = _session(tmp_path, browser_runner_enabled=True)
    asyncio.run(s_wg.create({"modes": ["dry-run", "background"], "mode": "background", "target_app": "Google Chrome"}))
    s_wg.ring.push(Frame(b"jpeg", 1440, 850, 1.0, seq=10, meta={"display": 1}))
    s_wg.elements.put(
        parse_table(
            {
                "table": "e1",
                "frame_seq": 10,
                "frame": [1440, 850],
                "elements": [{"n": 1, "role": "AXButton", "title": "Delete", "x": 10, "y": 10, "w": 80, "h": 30}],
            }
        )
    )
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
    s_wg.attach_browser_runner(
        enabled=True,
        enable_native_discovery=False,
        app_backend=MockAppBackend([app]),
        window_backend=MockWindowAXBackend([win]),
    )

    async def deny_confirm(_k: str, kind: str, _t: float, **_d: Any) -> Any:
        return False if kind == "confirm.request" else {"ok": True}

    s_wg.request = deny_confirm  # type: ignore[method-assign]
    res = asyncio.run(
        s_wg.dispatch_browser_tool(
            "browser.command",
            {"command_line": "click #1"},
            auth=AuthorizationContext(
                mode="background", dry_run=False, approved_by_user=True, permissions=frozenset({"accessibility"})
            ),
        )
    )
    assert res.ok is False and res.error is not None and res.error.code == "wire_gate_denied"


def test_12_13_14_disconnect_isolation_cli_flag_and_free_tier(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    s1 = _session(tmp_path, browser_runner_enabled=True, browser_native_discovery_enabled=True)
    s2 = _session(tmp_path, browser_runner_enabled=False, browser_native_discovery_enabled=False)
    asyncio.run(s1.create({"modes": ["dry-run", "background"], "mode": "background"}))
    asyncio.run(s2.create({"modes": ["dry-run"]}))
    r1 = s1._browser_runner
    assert s1.runtime_status()["native_browser_discovery_enabled"] is True
    assert s2.runtime_status()["native_browser_discovery_enabled"] is False
    assert s1.runtime_status()["free_tier_only"] is True

    # 12. Disconnect clears & invalidates runner and discovery flags.
    asyncio.run(s1.close())
    assert r1 is not None and r1.invalidated is True and r1.enabled is False
    st_closed = s1.runtime_status()
    assert st_closed["browser_runner_attached"] is False
    assert st_closed["native_browser_discovery_enabled"] is False
    assert st_closed["wire_sink_attached"] is False
    assert st_closed["wire_gate_attached"] is False

    # 14. CLI opt-in flag stays disabled by default and keeps free-tier-only enforced.
    empty = tmp_path / "cli.toml"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("FREEFALL_FREE_TIER_ONLY", "1")
    a_off = cli.build_parser().parse_args(["serve", "--config", str(empty), "--free-tier-only"])
    c_off = cli._config_from_args(a_off)
    assert c_off.browser_native_discovery_enabled is False and c_off.free_tier_only is True
    a_on = cli.build_parser().parse_args(
        [
            "serve",
            "--config",
            str(empty),
            "--free-tier-only",
            "--enable-browser-runner",
            "--enable-native-browser-discovery",
        ]
    )
    c_on = cli._config_from_args(a_on)
    assert c_on.browser_native_discovery_enabled is True and c_on.browser_runner_enabled is True
    assert c_on.provider == "gemini:gemini-3.5-flash-lite" and c_on.free_tier_only is True
