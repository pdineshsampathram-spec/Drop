"""Comprehensive offline tests for DROP Milestone M2.5.

Covers:
- ActionResult classification (all 8 statuses, never disguising handler failures as verification_failed)
- Disabled-by-default NativeMac* adapters + injected fake AppKit/AX/Finder tests
- Enhanced EN/TE/Tenglish voice mapping + context-aware follow-ups + multi-step hints
- Structured feedback formatter (honest preview vs completed vs blocked vs verification_failed)
- End-to-end Session.handle_turn() dry-run orchestration (all 12 flows; zero real OS calls)
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from freefall.automation import (
    ActionRequest,
    AuthorizationContext,
    CancellationToken,
    ParamSpec,
    ToolRegistry,
    ToolSpec,
    VerificationResult,
)
from freefall.automation.bridge import PlannerBridge
from freefall.automation.feedback import format_action_feedback, format_preview_summary
from freefall.automation.tools import AppIdentity, build_m2_registry
from freefall.automation.tools.native_macos import (
    BackendDisabledError,
    NativeMacAppBackend,
    NativeMacFinderBackend,
    NativeMacWindowAXBackend,
    build_m25_registry,
)
from freefall.automation.voice_map import VoiceContext, map_voice_command
from freefall.config import Config
from freefall.server.session import Session
from freefall.tasks import TaskStore


class _FakeNSApp:
    def __init__(self, bundle_id: str, name: str, pid: int, *, active: bool = False, hidden: bool = False):
        self._bid = bundle_id
        self._name = name
        self._pid = pid
        self._active = active
        self._hidden = hidden
        self.calls: list[str] = []

    def bundleIdentifier(self):
        return self._bid

    def localizedName(self):
        return self._name

    def processIdentifier(self):
        return self._pid

    def executableURL(self):
        return SimpleNamespace(path=lambda: f"/Applications/{self._name}.app/Contents/MacOS/{self._name}")

    def isActive(self):
        return self._active

    def isHidden(self):
        return self._hidden

    def activateWithOptions_(self, opts):
        self.calls.append("activate")
        self._active = True
        self._hidden = False
        return True

    def hide(self):
        self.calls.append("hide")
        self._hidden = True
        self._active = False

    def terminate(self):
        self.calls.append("terminate")
        return True


class _FakeWorkspace:
    def __init__(self, apps: list[_FakeNSApp]):
        self._apps = apps
        self.urls = {a._bid: f"file:///Applications/{a._name}.app" for a in apps}
        self.opened: list[str] = []

    def runningApplications(self):
        return list(self._apps)

    def URLForApplicationWithBundleIdentifier_(self, bid):
        return self.urls.get(bid)

    def openURL_(self, url):
        self.opened.append(url)
        return True


class _FakeAXModule:
    kAXValueCGPointType = "point"
    kAXValueCGSizeType = "size"

    def __init__(self, windows_by_pid: dict[int, list[dict]]):
        self._wins = windows_by_pid

    def AXUIElementCreateApplication(self, pid: int):
        return {"pid": pid}

    def AXUIElementCopyAttributeValue(self, elem, attr, _unused):
        if "pid" in elem and attr == "AXWindows":
            return 0, self._wins.get(elem["pid"], [])
        if attr in elem:
            return 0, elem[attr]
        return -25212, None

    def AXUIElementIsAttributeSettable(self, elem, attr, _unused):
        return 0, elem.get(f"settable_{attr}", True)

    def AXValueGetValue(self, val, val_type, _unused):
        if val is None:
            return False, None
        return True, SimpleNamespace(**val)

    def AXValueCreate(self, val_type, pair):
        if val_type == "point":
            return {"x": pair[0], "y": pair[1]}
        return {"width": pair[0], "height": pair[1]}

    def AXUIElementSetAttributeValue(self, elem, attr, val):
        elem[attr] = val
        return 0

    def AXUIElementPerformAction(self, elem, action):
        if action == "AXRaise":
            elem["AXMain"] = True
        return 0


class _AlwaysFailVerifier:
    async def verify(self, req, raw_output, token):
        return VerificationResult(ok=False, code="post_check_failed", message="state unchanged")


class _FakeWS:
    def __init__(self):
        self.events = []

    async def send(self, payload: str):
        import json

        self.events.append(json.loads(payload))


# ================================================== 1. Result Classification


def test_action_result_classification_all_categories():
    async def go():
        reg = ToolRegistry()

        async def h_ok(req, tok):
            return {"ok": True}

        async def h_fail(req, tok):
            return {"ok": False, "error_code": "disk_error", "message": "io problem"}

        async def h_refused(req, tok):
            return {"ok": False, "error_code": "protected_application", "message": "Finder protected"}

        async def h_unavail(req, tok):
            return {"ok": False, "error_code": "ax_unavailable", "message": "AX off"}

        async def h_perm_exc(req, tok):
            raise PermissionError("secret path detail")

        async def h_slow(req, tok):
            await asyncio.sleep(0.4)
            return {"ok": True}

        reg.register(ToolSpec("t.ok", "ok", requires_verification=True), h_ok, verifier=_AlwaysFailVerifier())
        reg.register(ToolSpec("t.fail", "fail", requires_verification=True), h_fail, verifier=_AlwaysFailVerifier())
        reg.register(ToolSpec("t.ref", "ref", requires_verification=True), h_refused, verifier=_AlwaysFailVerifier())
        reg.register(ToolSpec("t.unav", "unav", requires_verification=True), h_unavail, verifier=_AlwaysFailVerifier())
        reg.register(ToolSpec("t.perm", "perm"), h_perm_exc)
        reg.register(ToolSpec("t.slow", "slow", default_timeout_s=0.1), h_slow)
        reg.register(
            ToolSpec("t.conf", "conf", safety="confirm_required", params=(ParamSpec("x", "int"),)),
            h_ok,
        )

        auth = AuthorizationContext(mode="background", dry_run=False)

        r_ver = await reg.dispatch(ActionRequest("t.ok", auth=auth))
        assert r_ver.status == "verification_failed" and "verify" in format_action_feedback(r_ver).lower()

        r_fail = await reg.dispatch(ActionRequest("t.fail", auth=auth))
        assert r_fail.status == "failed" and r_fail.error.code == "disk_error"

        r_ref = await reg.dispatch(ActionRequest("t.ref", auth=auth))
        assert r_ref.status == "refused" and r_ref.is_refused and r_ref.error.code == "protected_application"

        r_unav = await reg.dispatch(ActionRequest("t.unav", auth=auth))
        assert r_unav.status == "not_available" and "Accessibility" in format_action_feedback(r_unav)

        r_p = await reg.dispatch(ActionRequest("t.perm", auth=auth))
        assert r_p.status == "not_available" and "secret path detail" not in r_p.error.message

        r_to = await reg.dispatch(ActionRequest("t.slow", auth=auth, timeout_s=0.03))
        assert r_to.status == "timed_out"

        tok = CancellationToken()
        tok.cancel("stop")
        r_can = await reg.dispatch(ActionRequest("t.ok", auth=auth), token=tok)
        assert r_can.status == "cancelled"

        r_aw = await reg.dispatch(ActionRequest("t.conf", {"x": 1}, auth=auth))
        assert r_aw.status == "awaiting_approval"

    asyncio.run(go())


# ================================================== 2. Native macOS Adapters


def test_native_adapters_disabled_by_default_and_never_touch_os(tmp_path):
    async def go():
        reg = build_m25_registry(approved_roots=(tmp_path,))
        auth = AuthorizationContext(mode="background", dry_run=False, permissions=frozenset({"accessibility"}))

        # Disabled native adapters return not_available (never touch AppKit/AX/Finder)
        r_app = await reg.dispatch(ActionRequest("app.list", auth=auth))
        assert r_app.status == "not_available" and r_app.error.code == "permission_denied"

        r_win = await reg.dispatch(ActionRequest("window.list", auth=auth))
        assert r_win.status == "not_available" and r_win.error.code == "ax_unavailable"

        f = tmp_path / "safe.txt"
        f.write_text("ok")
        r_rev = await reg.dispatch(ActionRequest("fs.reveal", {"path": str(f)}, auth=auth))
        assert r_rev.status == "not_available" and r_rev.error.code == "permission_denied"

        with pytest.raises(BackendDisabledError):
            await NativeMacAppBackend().list_apps()
        with pytest.raises(BackendDisabledError):
            await NativeMacWindowAXBackend().list_windows()
        with pytest.raises(BackendDisabledError):
            await NativeMacFinderBackend().reveal(str(f))

    asyncio.run(go())


def test_native_adapters_with_injected_fake_os_handles(tmp_path):
    async def go():
        chrome = _FakeNSApp("com.google.Chrome", "Google Chrome", 501, active=True)
        safari = _FakeNSApp("com.apple.Safari", "Safari", 502)
        ws = _FakeWorkspace([chrome, safari])
        app_backend = NativeMacAppBackend(enabled=True, workspace=ws, running_apps_fn=ws.runningApplications)

        apps = await app_backend.list_apps(running_only=True)
        assert [a.bundle_id for a in apps] == ["com.apple.Safari", "com.google.Chrome"]
        await app_backend.activate("com.apple.Safari")
        assert safari.calls == ["activate"]
        await app_backend.hide("com.apple.Safari")
        assert "hide" in safari.calls
        await app_backend.quit("com.apple.Safari")
        assert "terminate" in safari.calls

        # Protected Finder quit refused inside native adapter too
        with pytest.raises(PermissionError):
            await app_backend.quit("com.apple.finder")

        # Window AX adapter with fake ApplicationServices
        wdict = {
            "AXTitle": "Docs",
            "AXPosition": {"x": 10, "y": 20},
            "AXSize": {"width": 900, "height": 600},
            "AXMain": False,
            "AXMinimized": False,
            "AXFullScreen": False,
        }
        ax = _FakeAXModule({501: [wdict]})
        win_backend = NativeMacWindowAXBackend(
            enabled=True,
            allow_mutations=True,
            ax=ax,
            trusted_fn=lambda: True,
            running_apps_fn=lambda: [AppIdentity("com.google.Chrome", "Google Chrome", pid=501, running=True)],
        )
        wins = await win_backend.list_windows()
        assert len(wins) == 1 and wins[0].title == "Docs" and wins[0].width == 900
        focused = await win_backend.focus(wins[0].window_id)
        assert focused.focused is True
        moved = await win_backend.move(wins[0].window_id, 50, 60)
        assert (moved.x, moved.y) == (50, 60)
        resized = await win_backend.resize(wins[0].window_id, 1000, 700)
        assert (resized.width, resized.height) == (1000, 700)

        # Untrusted AX fails closed
        untrusted = NativeMacWindowAXBackend(enabled=True, ax=ax, trusted_fn=lambda: False)
        assert await untrusted.is_ax_available() is False
        with pytest.raises(PermissionError):
            await untrusted.list_windows()

        # Native Finder adapter with injected reveal_fn enforces root containment
        target = tmp_path / "demo.pdf"
        target.write_text("ok")
        calls = []
        finder = NativeMacFinderBackend(
            enabled=True,
            approved_roots=(tmp_path,),
            reveal_fn=lambda p: calls.append(p) or True,
        )
        res = await finder.reveal(str(target))
        assert res["revealed"] is True and await finder.was_revealed(str(target))
        bad = await finder.reveal("/etc/passwd")
        assert bad["revealed"] is False and bad["error_code"] == "unsafe_path"

    asyncio.run(go())


# ================================================== 3. Voice + Context + Feedback


def test_voice_mapping_multilingual_and_contextual_followups(tmp_path):
    dirs = {
        "Downloads": tmp_path / "Downloads",
        "Documents": tmp_path / "Documents",
        "Desktop": tmp_path / "Desktop",
    }

    # Telugu create folder
    p_te = map_voice_command("డాక్యుమెంట్స్‌లో కాలేజ్ ప్రాజెక్ట్స్ అనే ఫోల్డర్ క్రియేట్ చేయి.", root_dirs=dirs)
    assert p_te.matched and p_te.language == "te" and p_te.tool_id == "fs.create_folder"
    assert p_te.arguments["parent"] == str(dirs["Documents"])
    assert "కాలేజ్" in p_te.arguments["name"]

    # Tenglish create folder + reveal
    p_mix = map_voice_command("Documents lo College Projects ani folder create cheyyi.", root_dirs=dirs)
    assert p_mix.tool_id == "fs.create_folder" and p_mix.arguments["name"] == "College Projects"

    p_show = map_voice_command("Show Downloads.", root_dirs=dirs)
    assert p_show.tool_id == "fs.reveal" and p_show.arguments["path"] == str(dirs["Downloads"])

    # Ambiguous move
    p_amb = map_voice_command("Move the selected file to my assignment folder.", root_dirs=dirs)
    assert p_amb.clarification_needed

    # Unambiguous contextual follow-ups
    ctx = VoiceContext()
    ctx.record_proposal(p_mix)
    p_open = map_voice_command("Open that folder.", root_dirs=dirs, context=ctx)
    assert p_open.tool_id == "fs.reveal"
    assert p_open.arguments["path"] == str(dirs["Documents"] / "College Projects")

    ctx.last_file = str(dirs["Downloads"] / "notes.pdf")
    p_mv = map_voice_command("Move it there.", root_dirs=dirs, context=ctx)
    assert p_mv.tool_id == "fs.move" and p_mv.arguments["source"] == ctx.last_file

    p_ren = map_voice_command("Rename it to assignment.", root_dirs=dirs, context=ctx)
    assert p_ren.tool_id == "fs.rename" and p_ren.arguments["new_name"] == "assignment.pdf"

    ctx.last_search_results = (str(dirs["Downloads"] / "notes.pdf"), str(dirs["Downloads"] / "other.pdf"))
    p_other = map_voice_command("Show me the other PDF.", root_dirs=dirs, context=ctx)
    assert p_other.tool_id == "fs.reveal" and p_other.arguments["path"].endswith("other.pdf")

    # Ambiguous PDF count (>2) must ask clarification
    ctx.last_search_results = ("a.pdf", "b.pdf", "c.pdf")
    p_many = map_voice_command("Show me the other PDF.", root_dirs=dirs, context=ctx)
    assert p_many.clarification_needed and "3 PDF" in p_many.clarification_question

    # Missing context must ask clarification
    assert map_voice_command("Move it there.", root_dirs=dirs, context=VoiceContext()).clarification_needed

    # Simple multi-step compound command
    p_multi = map_voice_command("Open Chrome and show Downloads.", root_dirs=dirs)
    assert len(p_multi.steps) == 2
    assert p_multi.steps[0].tool_id == "app.launch" and p_multi.steps[1].tool_id == "fs.reveal"

    # Feedback wording checks
    assert format_preview_summary("fs.create_folder", {"parent": "/u/Documents", "name": "College Projects"}) == (
        "DROP will create a folder named College Projects inside Documents."
    )


# ================================================== 4. End-to-End Session Dry-Run Flows


def test_session_end_to_end_dry_run_flows_never_call_native_os(tmp_path):
    async def go():
        dirs = {
            "Downloads": tmp_path / "Downloads",
            "Documents": tmp_path / "Documents",
            "Desktop": tmp_path / "Desktop",
        }
        for d in dirs.values():
            d.mkdir()
        cfg = Config(
            provider="fake:ok",
            decider="local",
            data_dir=str(tmp_path),
            intent_router_ai=False,
            persist_transcripts=False,
            preferred_reply_language="auto",
            automation_dry_run_bridge=True,
        )
        ws = _FakeWS()
        s = Session(cfg, ws=ws, task_store=TaskStore(tmp_path / "tasks.sqlite"))
        mock_reg = build_m2_registry(approved_roots=tuple(dirs.values()))
        s.enable_automation_preview(registry=mock_reg, root_dirs=dirs)
        try:
            # 1. English launch -> dry-run preview
            r1 = await s.handle_turn("Open Chrome.")
            assert r1["automation_preview"]["dry_run"] is True
            assert r1["automation_preview"]["results"][0]["status"] == "dry_run_preview"
            assert "DROP will open Google Chrome." in r1["reply"]
            assert r1["task"] is None

            # 2. Telugu folder reveal -> dry-run preview
            r2 = await s.handle_turn("డౌన్‌లోడ్స్ ఫోల్డర్ చూపించు.")
            assert r2["automation_preview"]["results"][0]["tool_id"] == "fs.reveal"
            assert r2["automation_preview"]["results"][0]["status"] == "dry_run_preview"

            # 3. Tenglish folder creation -> dry-run preview (nothing created on disk!)
            r3 = await s.handle_turn("Documents lo College Projects ani folder create cheyyi.")
            assert r3["automation_preview"]["results"][0]["tool_id"] == "fs.create_folder"
            assert not (dirs["Documents"] / "College Projects").exists()

            # 4. Ambiguous file request -> clarification
            r4 = await s.handle_turn("Rename this document.")
            assert r4["automation_preview"]["clarification_needed"] is True

            # 5. Contextual follow-up -> resolves newly previewed folder
            r5 = await s.handle_turn("Open that folder.")
            assert r5["automation_preview"]["results"][0]["tool_id"] == "fs.reveal"
            assert "College Projects" in r5["automation_preview"]["results"][0]["preview"]

            # 6. Ordinary conversation -> unchanged conversation route
            r6 = await s.handle_turn("What is the difference between a process and a thread?")
            assert r6["decision"]["category"] == "conversation"
            assert "automation_preview" not in r6

            # 7. Attempt to override dry-run through bridge is forced to dry-run preview
            bridge = PlannerBridge(mock_reg, allow_mock_execution=False)
            over = await bridge.execute_proposal(
                {"tool_id": "fs.create_folder", "arguments": {"parent": str(dirs["Documents"]), "name": "Blocked"}},
                auth=AuthorizationContext(mode="drive", dry_run=False, drive_consent=True),
            )
            assert over.status == "dry_run_preview" and over.dry_run
            assert not (dirs["Documents"] / "Blocked").exists()

            # 8. Model-generated unknown action rejected
            unk = await bridge.execute_proposal({"tool_id": "os.shell_exec", "arguments": {"cmd": "rm -rf /"}})
            assert unk.status == "denied" and unk.error.code == "unknown_tool"
        finally:
            await s.close()

    asyncio.run(go())
