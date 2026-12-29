"""Comprehensive offline test suite for DROP Milestone M2.

Strictly offline:
- Uses MockAppBackend, MockWindowAXBackend, MockFinderBackend, and tmp_path only.
- Zero real Finder, app, window, mouse, keyboard, browser, or permission calls.
"""

from __future__ import annotations

import asyncio
import errno
import os
from pathlib import Path
from unittest.mock import patch

from freefall.automation import AuthorizationContext, CancellationToken
from freefall.automation.bridge import PlannerBridge, ProposedAction
from freefall.automation.tools import (
    M2_TOOL_IDS,
    AppIdentity,
    MockAppBackend,
    MockFinderBackend,
    MockWindowAXBackend,
    WindowInfo,
    build_m2_registry,
)
from freefall.automation.voice_map import map_voice_command


def _auth(
    mode: str = "background",
    *,
    dry_run: bool = False,
    approved: bool = False,
    perms: tuple[str, ...] = ("accessibility",),
    drive_consent: bool = False,
) -> AuthorizationContext:
    return AuthorizationContext(
        mode=mode,  # type: ignore[arg-type]
        dry_run=dry_run,
        approved_by_user=approved,
        drive_consent=drive_consent,
        permissions=frozenset(perms),
    )


def _setup(tmp_path: Path):
    downloads = tmp_path / "Downloads"
    docs = tmp_path / "Documents"
    downloads.mkdir(exist_ok=True)
    docs.mkdir(exist_ok=True)
    apps = MockAppBackend(
        [
            AppIdentity("com.google.Chrome", "Google Chrome", pid=101, running=True, active=True),
            AppIdentity("com.apple.Safari", "Safari", running=False),
            AppIdentity("com.apple.finder", "Finder", pid=102, running=True, protected=True),
            AppIdentity("com.example.NotesA", "Duplicate", pid=201, running=True),
            AppIdentity("com.example.NotesB", "Duplicate", pid=202, running=True),
        ]
    )
    windows = MockWindowAXBackend(
        [
            WindowInfo("w1", "com.google.Chrome", "Google Chrome", "Docs", 0, 0, 1200, 800, focused=True),
            WindowInfo("w2", "com.google.Chrome", "Google Chrome", "Untitled", 100, 100, 800, 600),
            WindowInfo("w3", "com.google.Chrome", "Google Chrome", "Untitled", 140, 140, 800, 600),
            WindowInfo(
                "w4", "com.apple.finder", "Finder", "Downloads", 200, 120, 900, 600, movable=False, resizable=False
            ),
            WindowInfo("w5", "com.example.NoAX", "NoAX", "Opaque", 0, 0, 500, 400, ax_available=False),
        ]
    )
    finder = MockFinderBackend()
    reg = build_m2_registry(
        app_backend=apps,
        window_backend=windows,
        finder_backend=finder,
        approved_roots=(downloads, docs),
    )
    return reg, apps, windows, finder, downloads, docs


# ============================================================ Registry & Bridge


def test_m2_registry_registers_all_19_tools_without_delete(tmp_path):
    reg, *_ = _setup(tmp_path)
    ids = tuple(s.tool_id for s in reg.list_specs())
    assert ids == M2_TOOL_IDS
    assert not any("delete" in tid or "trash" in tid or "shell" in tid for tid in ids)
    assert len(reg.export_tool_specs()) == 19


def test_planner_bridge_locks_dry_run_rejects_unknown_and_invalid(tmp_path):
    async def go():
        reg, apps, _, _, downloads, _ = _setup(tmp_path)
        bridge = PlannerBridge(reg)  # allow_mock_execution=False (default!)

        # Unknown tool rejected
        r_unk = await bridge.execute_proposal({"tool_id": "shell.exec", "arguments": {"cmd": "ls"}})
        assert r_unk.status == "denied" and r_unk.error.code == "unknown_tool"

        # Invalid proposal field rejected
        r_bad = await bridge.execute_proposal({"tool_id": "app.launch", "extra_field": 1})
        assert r_bad.status == "failed" and r_bad.error.code == "invalid_proposal"

        # Invalid arguments rejected
        r_arg = await bridge.execute_proposal(
            {"tool_id": "window.resize", "arguments": {"window_id": "w1", "width": 5, "height": 5}}
        )
        assert r_arg.status == "failed" and r_arg.error.code == "argument_out_of_range"

        # Even if caller passes background auth, default bridge forces dry-run preview!
        r_dry = await bridge.execute_proposal(
            ProposedAction("app.launch", {"bundle_id": "com.apple.Safari", "activate": True}),
            auth=_auth("background", dry_run=False),
        )
        assert r_dry.status == "dry_run_preview" and r_dry.dry_run
        assert apps.calls == []

        # Dry-run file creation never touches disk
        r_dir = await bridge.execute_proposal(
            {"tool_id": "fs.create_folder", "arguments": {"parent": str(downloads), "name": "NeverCreated"}},
            auth=_auth("background", dry_run=False),
        )
        assert r_dir.status == "dry_run_preview"
        assert not (downloads / "NeverCreated").exists()

    asyncio.run(go())


# ============================================================ App Tools


def test_app_tools_exact_identity_protected_idempotent_and_verification(tmp_path):
    async def go():
        reg, apps, *_ = _setup(tmp_path)
        bridge = PlannerBridge(reg, allow_mock_execution=True)

        # List running apps
        listed = await bridge.execute_proposal(
            {"tool_id": "app.list", "arguments": {"running_only": True}}, auth=_auth()
        )
        assert listed.ok and all(a["running"] for a in listed.output["apps"])

        # Substring name MUST NOT match ("Chro" != "Google Chrome")
        sub = await bridge.execute_proposal(
            {"tool_id": "app.activate", "arguments": {"display_name": "Chro"}}, auth=_auth()
        )
        assert sub.status == "not_available" and sub.error.code == "app_not_found"

        # Ambiguous display name fails safely without guessing
        amb = await bridge.execute_proposal(
            {"tool_id": "app.activate", "arguments": {"display_name": "Duplicate"}}, auth=_auth()
        )
        assert amb.status == "refused" and amb.error.code == "ambiguous_application"
        assert len(amb.output["candidates"]) == 2

        # Activate stopped app refuses (does not silently launch)
        not_run = await bridge.execute_proposal(
            {"tool_id": "app.activate", "arguments": {"bundle_id": "com.apple.Safari"}}, auth=_auth()
        )
        assert not_run.status == "refused" and not_run.error.code == "app_not_running"

        # Launch Safari -> verified running & active
        launched = await bridge.execute_proposal(
            {"tool_id": "app.launch", "arguments": {"bundle_id": "com.apple.Safari", "activate": True}},
            auth=_auth(),
        )
        assert launched.status == "succeeded" and launched.verification.ok

        # Repeat launch is idempotent
        again = await bridge.execute_proposal(
            {"tool_id": "app.launch", "arguments": {"bundle_id": "com.apple.Safari", "activate": True}},
            auth=_auth(),
        )
        assert again.status == "succeeded" and again.output["idempotent"] is True

        # Hide & protected quit
        hidden = await bridge.execute_proposal(
            {"tool_id": "app.hide", "arguments": {"bundle_id": "com.apple.Safari"}}, auth=_auth()
        )
        assert hidden.status == "succeeded" and hidden.verification.ok

        unapproved_quit = await bridge.execute_proposal(
            {"tool_id": "app.quit", "arguments": {"bundle_id": "com.apple.Safari"}},
            auth=_auth(approved=False),
        )
        assert unapproved_quit.status == "awaiting_approval"

        prot_quit = await bridge.execute_proposal(
            {"tool_id": "app.quit", "arguments": {"bundle_id": "com.apple.finder"}},
            auth=_auth(approved=True),
        )
        assert prot_quit.status == "refused" and prot_quit.error.code == "protected_application"

        ok_quit = await bridge.execute_proposal(
            {"tool_id": "app.quit", "arguments": {"bundle_id": "com.apple.Safari"}},
            auth=_auth(approved=True),
        )
        assert ok_quit.status == "succeeded" and ok_quit.verification.ok

    asyncio.run(go())


# ============================================================ Window Tools


def test_window_tools_permissions_ambiguity_disappear_and_ax_unavailable(tmp_path):
    async def go():
        reg, _, windows, *_ = _setup(tmp_path)
        bridge = PlannerBridge(reg, allow_mock_execution=True)

        # Missing accessibility permission denied
        no_perm = await bridge.execute_proposal({"tool_id": "window.list"}, auth=_auth(perms=()))
        assert no_perm.status == "denied" and no_perm.error.code == "permission_missing"

        # Ambiguous window title fails safely
        amb = await bridge.execute_proposal(
            {"tool_id": "window.focus", "arguments": {"bundle_id": "com.google.Chrome", "title": "Untitled"}},
            auth=_auth(),
        )
        assert amb.status == "refused" and amb.error.code == "ambiguous_window"
        assert len(amb.output["candidates"]) == 2

        # Incomplete AX window fails closed
        no_ax = await bridge.execute_proposal(
            {"tool_id": "window.focus", "arguments": {"window_id": "w5"}},
            auth=_auth(),
        )
        assert no_ax.status == "not_available" and no_ax.error.code == "ax_unavailable"

        # Non-movable / non-resizable checks
        nm = await bridge.execute_proposal(
            {"tool_id": "window.move", "arguments": {"window_id": "w4", "x": 10, "y": 10}},
            auth=_auth(),
        )
        assert nm.status == "refused" and nm.error.code == "window_not_movable"
        nr = await bridge.execute_proposal(
            {"tool_id": "window.resize", "arguments": {"window_id": "w4", "width": 500, "height": 500}},
            auth=_auth(),
        )
        assert nr.status == "refused" and nr.error.code == "window_not_resizable"

        # Valid minimize -> restore -> focus -> move -> resize lifecycle
        for tid, args in (
            ("window.minimize", {"window_id": "w1"}),
            ("window.restore", {"window_id": "w1"}),
            ("window.focus", {"window_id": "w1"}),
            ("window.move", {"window_id": "w1", "x": 50, "y": 60}),
            ("window.resize", {"window_id": "w1", "width": 1000, "height": 700}),
        ):
            r = await bridge.execute_proposal({"tool_id": tid, "arguments": args}, auth=_auth())
            assert r.status == "succeeded" and r.verification.ok, (tid, r)

        # Window disappearing during action fails cleanly
        orig_focus = windows.focus

        async def vanish(wid):
            windows.remove(wid)
            return WindowInfo(wid, "com.google.Chrome", "Google Chrome", "Gone", 0, 0, 100, 100, focused=True)

        windows.focus = vanish  # type: ignore[method-assign]
        gone = await bridge.execute_proposal(
            {"tool_id": "window.focus", "arguments": {"window_id": "w2"}}, auth=_auth()
        )
        assert gone.status == "verification_failed" and gone.error.code == "window_disappeared"
        windows.focus = orig_focus  # type: ignore[method-assign]

        # Global AX unavailable
        windows.ax_available = False
        unav = await bridge.execute_proposal({"tool_id": "window.list"}, auth=_auth())
        assert unav.status == "not_available" and unav.output["error_code"] == "ax_unavailable"

    asyncio.run(go())


# ============================================================ Finder Tools


def test_finder_tools_containment_secrets_hidden_symlinks_and_search_bounds(tmp_path):
    async def go():
        reg, _, _, finder, downloads, _ = _setup(tmp_path)
        bridge = PlannerBridge(reg, allow_mock_execution=True)

        (downloads / "lecture.pdf").write_text("pdf")
        (downloads / "నివేదిక.pdf").write_text("te")
        (downloads / ".hidden_note").write_text("h")
        (downloads / ".env").write_text("SECRET=1")
        (downloads / "credentials.json").write_text("{}")
        outside = tmp_path / "Outside"
        outside.mkdir()
        (outside / "secret.txt").write_text("no")
        os.symlink(outside / "secret.txt", downloads / "escape.txt")

        # Default list hides dotfiles and always skips secrets & symlinks
        ls1 = await bridge.execute_proposal(
            {"tool_id": "fs.list_dir", "arguments": {"path": str(downloads)}}, auth=_auth()
        )
        names1 = [e["name"] for e in ls1.output["entries"]]
        assert "lecture.pdf" in names1 and "నివేదిక.pdf" in names1
        assert ".hidden_note" not in names1 and ".env" not in names1 and "escape.txt" not in names1
        assert "credentials.json" not in names1

        # include_hidden=True still NEVER exposes .env or credentials.json
        ls2 = await bridge.execute_proposal(
            {"tool_id": "fs.list_dir", "arguments": {"path": str(downloads), "include_hidden": True}},
            auth=_auth(),
        )
        names2 = [e["name"] for e in ls2.output["entries"]]
        assert ".hidden_note" in names2 and ".env" not in names2 and "credentials.json" not in names2

        # Outside root / traversal / symlink blocked on stat & reveal
        for bad in (
            str(outside / "secret.txt"),
            str(downloads / ".." / "Outside"),
            str(downloads / ".env"),
            str(downloads / "escape.txt"),
        ):
            st = await bridge.execute_proposal({"tool_id": "fs.stat", "arguments": {"path": bad}}, auth=_auth())
            assert st.output["ok"] is False and st.output["error_code"] == "unsafe_path"

        # Bounded search finds PDFs and truncates at max_results=1
        sr = await bridge.execute_proposal(
            {"tool_id": "fs.search", "arguments": {"root": str(downloads), "extension": ".pdf", "max_results": 1}},
            auth=_auth(),
        )
        assert sr.ok and sr.output["count"] == 1 and sr.output["truncated"] is True

        # Mock Finder reveal verified
        rv = await bridge.execute_proposal(
            {"tool_id": "fs.reveal", "arguments": {"path": str(downloads / "lecture.pdf")}},
            auth=_auth(),
        )
        assert rv.status == "succeeded" and rv.verification.ok and finder.revealed == [str(downloads / "lecture.pdf")]

    asyncio.run(go())


# ============================================================ Safe File Ops


def test_file_ops_dry_run_create_rename_move_exdev_and_organize_conflicts(tmp_path):
    async def go():
        reg, _, _, _, downloads, docs = _setup(tmp_path)
        bridge = PlannerBridge(reg, allow_mock_execution=True)

        # Create folder dry-run preview & live mock creation + conflict check
        dry_cf = await bridge.execute_proposal(
            {"tool_id": "fs.create_folder", "arguments": {"parent": str(downloads), "name": "College Projects"}},
            auth=_auth("dry-run", dry_run=True),
        )
        assert dry_cf.status == "dry_run_preview" and "conflict=False" in dry_cf.preview
        assert not (downloads / "College Projects").exists()

        cf = await bridge.execute_proposal(
            {"tool_id": "fs.create_folder", "arguments": {"parent": str(downloads), "name": "College Projects"}},
            auth=_auth(),
        )
        assert cf.status == "succeeded" and (downloads / "College Projects").is_dir()

        cf_dup = await bridge.execute_proposal(
            {"tool_id": "fs.create_folder", "arguments": {"parent": str(downloads), "name": "College Projects"}},
            auth=_auth(),
        )
        assert cf_dup.status == "refused" and cf_dup.error.code == "destination_exists"

        # Rename: confirmation required, extension preserved, Unicode allowed, collision blocked
        src = downloads / "notes.pdf"
        src.write_text("hello")
        (downloads / "taken.pdf").write_text("occupied")

        unapp = await bridge.execute_proposal(
            {"tool_id": "fs.rename", "arguments": {"path": str(src), "new_name": "నివేదిక.pdf"}},
            auth=_auth(approved=False),
        )
        assert unapp.status == "awaiting_approval"

        ext_blk = await bridge.execute_proposal(
            {"tool_id": "fs.rename", "arguments": {"path": str(src), "new_name": "notes.txt"}},
            auth=_auth(approved=True),
        )
        assert ext_blk.status == "refused" and ext_blk.error.code == "extension_change_blocked"

        col_blk = await bridge.execute_proposal(
            {"tool_id": "fs.rename", "arguments": {"path": str(src), "new_name": "taken.pdf"}},
            auth=_auth(approved=True),
        )
        assert col_blk.status == "refused" and col_blk.error.code == "destination_exists"

        ren_ok = await bridge.execute_proposal(
            {"tool_id": "fs.rename", "arguments": {"path": str(src), "new_name": "నివేదిక.pdf"}},
            auth=_auth(approved=True),
        )
        assert ren_ok.status == "succeeded" and (downloads / "నివేదిక.pdf").exists()

        # Move: self-move blocked, cross-volume EXDEV fallback verified
        sub = downloads / "College Projects" / "inner"
        sub.mkdir()
        self_mv = await bridge.execute_proposal(
            {
                "tool_id": "fs.move",
                "arguments": {"source": str(downloads / "College Projects"), "destination_dir": str(sub)},
            },
            auth=_auth(approved=True),
        )
        assert self_mv.status == "refused" and self_mv.error.code == "move_into_self"

        with patch("freefall.automation.tools.files.os.rename", side_effect=OSError(errno.EXDEV, "cross-device")):
            exdev_mv = await bridge.execute_proposal(
                {
                    "tool_id": "fs.move",
                    "arguments": {"source": str(downloads / "నివేదిక.pdf"), "destination_dir": str(docs)},
                },
                auth=_auth(approved=True),
            )
        assert exdev_mv.status == "succeeded" and exdev_mv.output["method"] == "cross_volume_copy_move"
        assert (docs / "నివేదిక.pdf").read_text() == "hello"

        # Organize: conflict aborts whole plan with zero partial moves
        org_dir = docs / "Messy"
        org_dir.mkdir()
        (org_dir / "a.pdf").write_text("1")
        (org_dir / "b.png").write_text("2")
        (org_dir / "Documents").mkdir()
        (org_dir / "Documents" / "a.pdf").write_text("existing")

        dry_org = await bridge.execute_proposal(
            {"tool_id": "fs.organize", "arguments": {"source_dir": str(org_dir)}},
            auth=_auth("dry-run", dry_run=True),
        )
        assert dry_org.status == "dry_run_preview" and "CONFLICT" in dry_org.preview

        blk_org = await bridge.execute_proposal(
            {"tool_id": "fs.organize", "arguments": {"source_dir": str(org_dir)}},
            auth=_auth(approved=True),
        )
        assert blk_org.status == "refused" and blk_org.error.code == "organize_plan_invalid"
        assert (org_dir / "b.png").exists()  # nothing moved partially!

        # Clean organize succeeds and verifies every path
        (org_dir / "Documents" / "a.pdf").unlink()
        ok_org = await bridge.execute_proposal(
            {"tool_id": "fs.organize", "arguments": {"source_dir": str(org_dir)}},
            auth=_auth(approved=True),
        )
        assert ok_org.status == "succeeded" and ok_org.verification.ok
        assert (org_dir / "Documents" / "a.pdf").exists() and (org_dir / "Images" / "b.png").exists()

    asyncio.run(go())


def test_m2_cancellation_and_timeout(tmp_path):
    async def go():
        reg, apps, *_ = _setup(tmp_path)
        bridge = PlannerBridge(reg, allow_mock_execution=True)

        tok = CancellationToken()
        tok.cancel("stop_now")
        c = await bridge.execute_proposal({"tool_id": "app.list"}, auth=_auth(), token=tok)
        assert c.status == "cancelled"

        orig_list = apps.list_apps

        async def slow_list(*, running_only=False):
            await asyncio.sleep(0.5)
            return await orig_list(running_only=running_only)

        apps.list_apps = slow_list  # type: ignore[method-assign]
        t = await bridge.execute_proposal({"tool_id": "app.list", "timeout_s": 0.03}, auth=_auth())
        assert t.status == "timed_out"

    asyncio.run(go())


# ============================================================ Voice Mapping


def test_voice_command_mapping_en_te_tenglish_and_clarification(tmp_path):
    dirs = {"Downloads": tmp_path / "Downloads", "Documents": tmp_path / "Documents", "Desktop": tmp_path / "Desktop"}

    r1 = map_voice_command("Open Chrome.", root_dirs=dirs)
    assert r1.tool_id == "app.launch" and r1.arguments["display_name"] == "Google Chrome"

    r2 = map_voice_command("క్రోమ్ ఓపెన్ చేయి", root_dirs=dirs)
    assert r2.tool_id == "app.launch" and r2.language == "te" and r2.arguments["display_name"] == "Google Chrome"

    r3 = map_voice_command("Switch to Finder.", root_dirs=dirs)
    assert r3.tool_id == "app.activate" and r3.arguments["display_name"] == "Finder"

    r4 = map_voice_command("Show my Downloads folder.", root_dirs=dirs)
    assert r4.tool_id == "fs.reveal" and r4.arguments["path"] == str(dirs["Downloads"])

    r5 = map_voice_command("Find the PDF I downloaded.", root_dirs=dirs)
    assert r5.tool_id == "fs.search" and r5.arguments == {"root": str(dirs["Downloads"]), "extension": ".pdf"}

    r6 = map_voice_command("Create a folder called College Projects.", root_dirs=dirs)
    assert r6.clarification_needed and r6.ambiguous_reason == "missing_parent_folder"

    r6b = map_voice_command("Create a folder called College Projects in Documents.", root_dirs=dirs)
    assert r6b.tool_id == "fs.create_folder" and r6b.arguments == {
        "parent": str(dirs["Documents"]),
        "name": "College Projects",
    }

    r6c = map_voice_command("Documents lo College Projects ani folder create cheyyi", root_dirs=dirs)
    assert r6c.tool_id == "fs.create_folder" and r6c.arguments == {
        "parent": str(dirs["Documents"]),
        "name": "College Projects",
    }

    r7 = map_voice_command("Rename this document.", root_dirs=dirs)
    assert r7.clarification_needed and r7.ambiguous_reason == "ambiguous_rename_target_and_name"

    r8 = map_voice_command("Move these files into the assignment folder.", root_dirs=dirs)
    assert r8.clarification_needed and r8.ambiguous_reason == "ambiguous_move_source_and_destination"

    r9 = map_voice_command("Organize my Downloads folder.", root_dirs=dirs)
    assert r9.tool_id == "fs.organize" and r9.arguments["source_dir"] == str(dirs["Downloads"])

    r10 = map_voice_command("Downloads folder organize cheyyi", root_dirs=dirs)
    assert r10.tool_id == "fs.organize" and r10.arguments["source_dir"] == str(dirs["Downloads"])
