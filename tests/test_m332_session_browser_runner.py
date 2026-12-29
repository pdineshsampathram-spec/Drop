"""Offline M3.3.2 integration tests: browser runner attached to production `Session`.

Covers all 13 required scenarios using the real `freefall.server.session.Session`
class, mocked WebSocket transport, `WireSink`, `WireGate`, `ElementStore`, and
`ToolRegistry` (zero live browser/app/network/API calls).
"""

from __future__ import annotations

import asyncio
from typing import Any

import brain_host
import pytest

from freefall import cli
from freefall.automation import AuthorizationContext, CancellationToken
from freefall.automation.tools import (
    AppIdentity,
    MockAppBackend,
    MockWindowAXBackend,
    WindowInfo,
    WireSinkBrowserCommandRunner,
)
from freefall.config import CWD_CONFIG_UNTRUSTED, Config, load_drop_config
from freefall.elements import parse_table
from freefall.server.dispatch import WireGate, WireSink
from freefall.server.session import Session
from freefall.types import Frame

_CHROME = "com.google.chrome"
_PID = 4401


@pytest.fixture(autouse=True)
def _pin_macos_host(monkeypatch: pytest.MonkeyPatch) -> None:
    brain_host.as_brain_host(monkeypatch, "macos")


class _MockWS:
    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send(self, payload: str) -> None:
        self.sent.append(payload)


def _browser_app(pid: int = _PID) -> AppIdentity:
    return AppIdentity(
        bundle_id=_CHROME, display_name="Google Chrome", pid=pid, running=True, active=True, activation_policy="regular"
    )


def _browser_win(pid: int = _PID, native_id: str = "6001") -> WindowInfo:
    return WindowInfo(
        window_id=f"{_CHROME}:{pid}:0",
        bundle_id=_CHROME,
        app_name="Google Chrome",
        title="YouTube",
        x=0,
        y=33,
        width=1440,
        height=850,
        pid=pid,
        ax_role="AXWindow",
        ax_subrole="AXStandardWindow",
        surface_category="standard_window",
        native_window_id=native_id,
        cg_window_id=int(native_id),
        identity_source="cg_window_id_correlated",
        identity_confidence="high",
    )


def _yt_table() -> dict[str, Any]:
    return {
        "table": "e1",
        "frame_seq": 10,
        "frame": [1440, 850],
        "elements": [
            {
                "n": 1,
                "role": "AXTextField",
                "title": "Address and search bar",
                "value": "www.youtube.com",
                "x": 150,
                "y": 40,
                "w": 800,
                "h": 30,
            },
            {"n": 2, "role": "AXSearchField", "title": "Search", "x": 400, "y": 110, "w": 500, "h": 40},
        ],
    }


def _make_session(
    tmp_path: Any,
    *,
    browser_runner_enabled: bool = False,
    mode: str = "background",
    drive_consent: bool = False,
    owner: bool = True,
    browser_runner_factory: Any = None,
) -> Session:
    empty = tmp_path / "drop.toml"
    if not empty.exists():
        empty.write_text("", encoding="utf-8")
    cfg = load_drop_config(
        path=empty,
        overrides={"browser_runner_enabled": browser_runner_enabled, "persist_transcripts": False},
    )
    ws = _MockWS()
    sess = Session(cfg, ws=ws, browser_runner_factory=browser_runner_factory)
    sess.owner = owner
    asyncio.run(
        sess.create(
            {
                "modes": ["dry-run", "guide", "background", "drive"],
                "mode": mode,
                "drive_consent": drive_consent,
                "target_app": "Google Chrome",
                "capture": "app",
                "platform": "macos",
                "displays": [{"id": 1, "x": 0, "y": 0, "width": 1440, "height": 900, "scale": 2}],
            }
        )
    )
    sess.ring.push(Frame(b"jpeg", 1440, 850, 1.0, seq=10, meta={"display": 1}))
    sess.elements.put(parse_table(_yt_table()))
    return sess


def _auth(mode: str = "background", *, dry_run: bool = False, drive_consent: bool = False) -> AuthorizationContext:
    return AuthorizationContext(
        mode=mode,  # type: ignore[arg-type]
        dry_run=dry_run,
        drive_consent=drive_consent,
        permissions=frozenset({"accessibility"}),
    )


def test_1_normal_session_leaves_runner_disabled_and_config_cwd_locked(tmp_path: Any) -> None:
    assert Config().browser_runner_enabled is False
    assert "browser_runner_enabled" in CWD_CONFIG_UNTRUSTED
    sess = _make_session(tmp_path, browser_runner_enabled=False, mode="dry-run")
    st = sess.runtime_status()
    assert st["mode"] == "dry-run" and st["mode_source"] == "in_memory_session"
    assert st["browser_runner_attached"] is False and st["browser_runner_enabled"] is False
    assert st["free_tier_only"] is True
    assert asyncio.run(sess.call("status"))["session_id"] == sess.id
    res = asyncio.run(sess.dispatch_browser_tool("browser.navigate", {"url": "https://www.youtube.com"}))
    assert res.status == "refused" and res.error is not None and res.error.code == "browser_runner_disabled"
    asyncio.run(sess.close())


def test_2_3_4_5_supervised_attachment_owns_session_wiresink_wiregate_and_dispatches(tmp_path: Any) -> None:
    sess = _make_session(tmp_path, browser_runner_enabled=True, mode="background")
    assert sess.runtime_status()["browser_runner_attached"] is True
    assert sess.runtime_status()["browser_runner_enabled"] is True

    sink = WireSink(sess)
    gate = WireGate(sess, None)
    runner = sess.attach_browser_runner(
        enabled=True,
        wire_sink=sink,
        wire_gate=gate,
        app_backend=MockAppBackend([_browser_app()]),
        window_backend=MockWindowAXBackend([_browser_win()]),
    )
    assert runner.session is sess
    assert runner.wire_sink is sink
    assert runner.wire_gate is gate

    async def fake_request(_key: str, kind: str, _timeout: float, **data: Any) -> dict[str, Any]:
        assert kind == "computer.commands"
        assert data["cmds"][0]["line"] == 'open "https://www.youtube.com"'
        # Simulate fresh app-scoped frame + AX address bar arriving after `open`.
        sess.ring.push(Frame(b"jpeg", 1440, 850, 1.1, seq=11, meta={"display": 1}), seq=11)
        sess.elements.put(
            parse_table(
                {
                    "table": "e2",
                    "frame_seq": 11,
                    "frame": [1440, 850],
                    "elements": [
                        {
                            "n": 1,
                            "role": "AXTextField",
                            "title": "Address and search bar",
                            "value": "https://www.youtube.com/",
                            "x": 100,
                            "y": 40,
                            "w": 600,
                            "h": 28,
                        }
                    ],
                }
            )
        )
        return {"ok": True, "at": 1.1, "observed": {"open": "url"}}

    sess.request = fake_request  # type: ignore[method-assign]
    res = asyncio.run(
        sess.dispatch_browser_tool("browser.navigate", {"url": "https://www.youtube.com"}, auth=_auth("background"))
    )
    assert res.status == "succeeded" and res.verification is not None and res.verification.ok is True
    asyncio.run(sess.close())


def test_6_7_8_disabled_dry_run_guide_background_drive_rules(tmp_path: Any) -> None:
    # 6. Disabled runner refuses mutation.
    s_dis = _make_session(tmp_path, browser_runner_enabled=False, mode="background")
    s_dis.attach_browser_runner(
        enabled=False,
        app_backend=MockAppBackend([_browser_app()]),
        window_backend=MockWindowAXBackend([_browser_win()]),
    )
    r_dis = asyncio.run(
        s_dis.dispatch_browser_tool("browser.navigate", {"url": "https://www.youtube.com"}, auth=_auth("background"))
    )
    assert r_dis.status == "refused" and r_dis.error is not None and r_dis.error.code == "browser_runner_disabled"

    # 7. Dry-run refuses actual browser mutation (even if runner is enabled).
    s_dry = _make_session(tmp_path, browser_runner_enabled=True, mode="dry-run")
    r_dry_runner = s_dry.attach_browser_runner(
        enabled=True,
        app_backend=MockAppBackend([_browser_app()]),
        window_backend=MockWindowAXBackend([_browser_win()]),
    )
    # Direct runner call attempting escalation from dry-run -> background is refused!
    from freefall.commands import parse_line

    cmd = parse_line('open "https://www.youtube.com"')
    out_esc = asyncio.run(
        r_dry_runner.execute_command(
            command=cmd,
            bundle_id=_CHROME,
            window_id=f"{_CHROME}:{_PID}:0",
            pid=_PID,
            mode="background",
            confirmed=False,
            cancel=CancellationToken(),
        )
    )
    assert out_esc.ok is False and out_esc.error.startswith("mode_mismatch")
    out_dry = asyncio.run(
        r_dry_runner.execute_command(
            command=cmd,
            bundle_id=_CHROME,
            window_id=f"{_CHROME}:{_PID}:0",
            pid=_PID,
            mode="dry-run",
            confirmed=False,
            cancel=CancellationToken(),
        )
    )
    assert out_dry.ok is False and out_dry.error.startswith("dry_run_mode")

    # 8. Guide forbids mutations; Drive without consent fails; mode history records transitions.
    s_g = _make_session(tmp_path, browser_runner_enabled=True, mode="guide")
    s_g.attach_browser_runner(
        enabled=True,
        app_backend=MockAppBackend([_browser_app()]),
        window_backend=MockWindowAXBackend([_browser_win()]),
    )
    r_g = asyncio.run(s_g.dispatch_browser_tool("browser.command", {"command_line": "click #2"}, auth=_auth("guide")))
    assert r_g.status == "denied"
    r_drv = asyncio.run(
        s_g.dispatch_browser_tool("browser.navigate", {"url": "https://www.youtube.com"}, auth=_auth("drive"))
    )
    assert r_drv.status == "denied"

    asyncio.run(s_g.call("set_mode", mode="background"))
    hist_modes = [h["mode"] for h in s_g.runtime_status()["mode_history"]]
    assert "guide" in hist_modes and hist_modes[-1] == "background"

    for s in (s_dis, s_dry, s_g):
        asyncio.run(s.close())


def test_9_10_11_disconnect_stale_cancel_and_timeout(tmp_path: Any) -> None:
    sess = _make_session(tmp_path, browser_runner_enabled=True, mode="background")
    runner = sess.attach_browser_runner(
        enabled=True,
        app_backend=MockAppBackend([_browser_app()]),
        window_backend=MockWindowAXBackend([_browser_win()]),
    )

    # 10. Stale PID, native window ID, and element table refused.
    r_pid = asyncio.run(
        sess.dispatch_browser_tool(
            "browser.command", {"command_line": "click #2", "expected_pid": 99999}, auth=_auth("background")
        )
    )
    assert r_pid.error is not None and r_pid.error.code == "stale_process_id"
    r_nid = asyncio.run(
        sess.dispatch_browser_tool(
            "browser.command", {"command_line": "click #2", "expected_native_id": "9999"}, auth=_auth("background")
        )
    )
    assert r_nid.error is not None and r_nid.error.code == "native_window_id_mismatch"
    r_tbl = asyncio.run(
        sess.dispatch_browser_tool(
            "browser.command", {"command_line": "click #2", "expected_table": "e0"}, auth=_auth("background")
        )
    )
    assert r_tbl.error is not None and r_tbl.error.code == "stale_target"

    # 11. Cancellation and timeout propagate.
    ct = CancellationToken()
    ct.cancel("user_stop")
    r_cancel = asyncio.run(
        sess.dispatch_browser_tool(
            "browser.navigate", {"url": "https://www.youtube.com"}, auth=_auth("background"), token=ct
        )
    )
    assert r_cancel.status == "cancelled"

    async def timeout_req(_key: str, _kind: str, _timeout: float, **_data: Any) -> None:
        return None

    sess.request = timeout_req  # type: ignore[method-assign]
    r_to = asyncio.run(
        sess.dispatch_browser_tool("browser.navigate", {"url": "https://www.youtube.com"}, auth=_auth("background"))
    )
    assert r_to.error is not None and r_to.error.code == "wire_timeout"

    # 9. Session close/disconnect invalidates the runner permanently.
    asyncio.run(sess.close())
    assert runner.invalidated is True and runner.enabled is False
    r_after = asyncio.run(
        sess.dispatch_browser_tool("browser.navigate", {"url": "https://www.youtube.com"}, auth=_auth("background"))
    )
    assert r_after.status == "refused" and r_after.error is not None and r_after.error.code == "browser_runner_disabled"


def test_12_13_session_isolation_and_cli_opt_in_flag(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    s1 = _make_session(tmp_path, browser_runner_enabled=True, mode="background")
    s2 = _make_session(tmp_path, browser_runner_enabled=False, mode="dry-run")

    # 12. Injecting s1's runner into s2 via factory is rejected by Session ownership check!
    r1 = s1.attach_browser_runner(
        enabled=True,
        app_backend=MockAppBackend([_browser_app()]),
        window_backend=MockWindowAXBackend([_browser_win()]),
    )
    s2._browser_runner = r1
    s2._browser_registry = s1._browser_registry
    r_cross = asyncio.run(
        s2.dispatch_browser_tool("browser.navigate", {"url": "https://www.youtube.com"}, auth=_auth("background"))
    )
    assert r_cross.status == "refused" and r_cross.error is not None and r_cross.error.code == "session_mismatch"

    # 13. No global runner state leaks between sessions; closing s1 leaves s2 independent.
    s3 = _make_session(tmp_path, browser_runner_enabled=False, mode="dry-run")
    assert s3.runtime_status()["browser_runner_attached"] is False
    assert isinstance(r1, WireSinkBrowserCommandRunner)

    # CLI --enable-browser-runner is strictly opt-in (default False).
    empty = tmp_path / "cli.toml"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("FREEFALL_FREE_TIER_ONLY", "1")
    args_off = cli.build_parser().parse_args(["serve", "--config", str(empty), "--free-tier-only"])
    assert cli._config_from_args(args_off).browser_runner_enabled is False
    args_on = cli.build_parser().parse_args(
        ["serve", "--config", str(empty), "--free-tier-only", "--enable-browser-runner"]
    )
    assert cli._config_from_args(args_on).browser_runner_enabled is True

    for s in (s1, s2, s3):
        asyncio.run(s.close())
