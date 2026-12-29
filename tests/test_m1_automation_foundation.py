"""Offline test suite for DROP Milestone M1:

- M1-A: Typed automation interface (`freefall.automation`)
- M1-B: Frame privacy enforcement on Brain._turn(), _decide(), _inspect(), and Session.brain()
- M1-C: Truthful pause/resume semantics and unified task-state wire mapping
- M1-D: Ported DROP safety validators, Telugu ALWAYS_ASK parity, and acting.lock hardening

Strictly offline: uses mocked handlers, synthetic frames, and tmp_path only.
"""

from __future__ import annotations

import asyncio
import math
import os
import stat
import time
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from freefall.automation import (
    ActionRequest,
    AuthorizationContext,
    CancellationToken,
    ModePolicyAuthorizer,
    ParamSpec,
    ToolRegistry,
    ToolSpec,
    VerificationResult,
)
from freefall.automation.contracts import sanitize_metadata
from freefall.brain.loop import Brain, BrainConfig
from freefall.clock import SessionClock
from freefall.config import Config
from freefall.decide.base import Answer
from freefall.providers.fake import FakeProvider
from freefall.safety import acting
from freefall.safety.acting import LockUnavailable
from freefall.safety.gate import always_ask_category
from freefall.safety.validators import (
    evaluate_confirmation_reply,
    is_explicit_denial,
    validate_open_file_extension,
    validate_safe_path,
    validate_safe_rename_name,
    validate_safe_url,
)
from freefall.server.session import Session
from freefall.tasks import WIRE_STATES, TaskStore, map_status_to_outcome, map_status_to_wire
from freefall.types import Frame


def _tiny_jpeg(color=(40, 80, 120), size=(64, 64)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=75)
    return buf.getvalue()


class _FakeVerifier:
    def __init__(
        self, result: VerificationResult | None = None, *, raise_exc: Exception | None = None, delay: float = 0
    ):
        self.result = result or VerificationResult(ok=True, code="verified", message="ok")
        self.raise_exc = raise_exc
        self.delay = delay
        self.calls = 0

    async def verify(self, request, raw_output, token):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.raise_exc is not None:
            raise self.raise_exc
        return self.result


class _RecordingProvider(FakeProvider):
    def __init__(self, script: str):
        super().__init__(script)
        self.stream_calls = 0

    async def stream(self, messages, *, images=(), tools=(), max_tokens=1024):
        self.stream_calls += 1
        async for chunk in super().stream(messages, images=images, tools=tools, max_tokens=max_tokens):
            yield chunk


class _RecordingDecider:
    name = "fake-decider"

    def __init__(self):
        self.calls = 0

    async def decide(self, questions, *, text, images=()):
        self.calls += 1
        return [Answer(name=q.name, probability=0.9, backend=self.name, latency_ms=1.0) for q in questions]


class _FakeWS:
    def __init__(self):
        self.events = []

    async def send(self, payload: str):
        import json

        self.events.append(json.loads(payload))


# ===================================================================== M1-A


def test_tool_spec_validation_and_bridge():
    spec = ToolSpec(
        tool_id="window.focus",
        description="Focus a synthetic window",
        params=(
            ParamSpec(name="title", kind="str", max_len=80),
            ParamSpec(name="exact", kind="bool", required=False, default=True),
        ),
        safety="reversible",
        allowed_modes=frozenset({"dry-run", "background", "drive"}),
        requires_permissions=("accessibility",),
        requires_verification=True,
    )
    legacy = spec.to_types_tool_spec()
    assert legacy.name == "window.focus"
    assert legacy.parameters["additionalProperties"] is False
    assert legacy.parameters["required"] == ["title"]

    with pytest.raises(ValueError, match="tool_id"):
        ToolSpec(tool_id="BadID", description="nope")
    with pytest.raises(ValueError, match="description"):
        ToolSpec(tool_id="app.open", description="   ")
    with pytest.raises(ValueError, match="duplicate parameter"):
        ToolSpec(
            tool_id="app.open",
            description="x",
            params=(ParamSpec("a", "str"), ParamSpec("a", "int")),
        )
    with pytest.raises(ValueError, match="default_timeout_s"):
        ToolSpec(tool_id="app.open", description="x", default_timeout_s=math.inf)


def test_registry_rejects_unknown_duplicate_and_invalid_arguments():
    async def go():
        reg = ToolRegistry()
        spec = ToolSpec(
            tool_id="mock.count",
            description="Count synthetic items",
            params=(
                ParamSpec("n", "int", min_value=1, max_value=10),
                ParamSpec("mode", "str", choices=("fast", "safe"), required=False, default="safe"),
                ParamSpec("ratio", "float", required=False, default=0.5),
            ),
        )

        async def handler(req, token):
            return {"count": req.arguments["n"]}

        reg.register(spec, handler)
        with pytest.raises(ValueError, match="already registered"):
            reg.register(spec, handler)

        # Unknown tool rejected without execution
        r_unk = await reg.dispatch(ActionRequest(tool_id="mock.missing"))
        assert r_unk.status == "denied" and r_unk.error.code == "unknown_tool"

        # Unknown arg, missing arg, bool-as-int, NaN float, out-of-range, invalid choice
        cases = [
            ({"n": 1, "extra": True}, "unknown_argument"),
            ({}, "missing_argument"),
            ({"n": True}, "invalid_argument_type"),
            ({"n": 1, "ratio": float("nan")}, "invalid_argument_type"),
            ({"n": 99}, "argument_out_of_range"),
            ({"n": 1, "mode": "turbo"}, "invalid_argument_choice"),
            ({"n": 1, "mode": "sa\x00fe"}, "invalid_argument_choice"),
        ]
        for args, code in cases:
            res = await reg.dispatch(
                ActionRequest(
                    tool_id="mock.count", arguments=args, auth=AuthorizationContext(mode="background", dry_run=False)
                )
            )
            assert res.status == "failed" and res.error.code == code, (args, res)

    asyncio.run(go())


def test_registry_modes_dry_run_gate_hook_and_redaction():
    async def go():
        called = 0

        async def handler(req, token):
            nonlocal called
            called += 1
            return {"done": True}

        reg = ToolRegistry()
        spec = ToolSpec(
            tool_id="files.delete",
            description="Synthetic delete",
            params=(ParamSpec("path", "str"), ParamSpec("api_key", "str", required=False, default="")),
            safety="sensitive_irreversible",
            requires_permissions=("filesystem",),
            requires_verification=True,
        )
        with pytest.raises(ValueError, match="Verifier"):
            reg.register(spec, handler)

        verifier = _FakeVerifier()
        reg.register(spec, handler, verifier=verifier)

        # Dry-run preview NEVER invokes handler and redacts secret-looking args
        dry = await reg.dispatch(
            ActionRequest(
                tool_id="files.delete",
                arguments={"path": "/tmp/a.txt", "api_key": "super-secret"},
                auth=AuthorizationContext(mode="dry-run", dry_run=True),
            )
        )
        assert dry.status == "dry_run_preview" and dry.ok and called == 0
        assert "super-secret" not in dry.preview and "[REDACTED]" in dry.preview
        assert sanitize_metadata({"nested": {"password": "pw", "ok": 1}})["nested"]["password"] == "[REDACTED]"

        # Guide mode forbids mutating tools
        g = await reg.dispatch(
            ActionRequest(
                tool_id="files.delete",
                arguments={"path": "/tmp/a.txt"},
                auth=AuthorizationContext(mode="guide", dry_run=False, permissions=frozenset({"filesystem"})),
            )
        )
        assert g.status == "denied" and g.error.code == "guide_read_only"

        # Voice-only refuses non-voice-only tools
        vo = await reg.dispatch(
            ActionRequest(
                tool_id="files.delete",
                arguments={"path": "/tmp/a.txt"},
                auth=AuthorizationContext(mode="background", dry_run=False, voice_only=True),
            )
        )
        assert vo.status == "denied" and vo.error.code == "voice_only_refused"

        # Drive requires drive_consent
        dr = await reg.dispatch(
            ActionRequest(
                tool_id="files.delete",
                arguments={"path": "/tmp/a.txt"},
                auth=AuthorizationContext(mode="drive", dry_run=False, drive_consent=False),
            )
        )
        assert dr.status == "denied" and dr.error.code == "drive_consent_required"

        # Expired authorization denied
        exp = await reg.dispatch(
            ActionRequest(
                tool_id="files.delete",
                arguments={"path": "/tmp/a.txt"},
                auth=AuthorizationContext(
                    mode="background",
                    dry_run=False,
                    expires_at=time.monotonic() - 1.0,
                    permissions=frozenset({"filesystem"}),
                ),
            )
        )
        assert exp.status == "denied" and exp.error.code == "authorization_expired"

        # Missing permission denied
        perm = await reg.dispatch(
            ActionRequest(
                tool_id="files.delete",
                arguments={"path": "/tmp/a.txt"},
                auth=AuthorizationContext(mode="background", dry_run=False, approved_by_user=True),
            )
        )
        assert perm.status == "denied" and perm.error.code == "permission_missing"

        # Sensitive action waits for explicit approval
        wait = await reg.dispatch(
            ActionRequest(
                tool_id="files.delete",
                arguments={"path": "/tmp/a.txt"},
                auth=AuthorizationContext(
                    mode="background",
                    dry_run=False,
                    confirmations_enabled=False,
                    approved_by_user=False,
                    permissions=frozenset({"filesystem"}),
                ),
            )
        )
        assert wait.status == "awaiting_approval" and called == 0

        # Gate hook delegating to SafetyGate/WireGate can block even approved requests
        blocked_auth = ModePolicyAuthorizer(gate_hook=lambda s, r: (False, "wire_gate_blocked"))
        bl = await reg.dispatch(
            ActionRequest(
                tool_id="files.delete",
                arguments={"path": "/tmp/a.txt"},
                auth=AuthorizationContext(
                    mode="background",
                    dry_run=False,
                    approved_by_user=True,
                    permissions=frozenset({"filesystem"}),
                ),
            ),
            authorizer=blocked_auth,
        )
        assert bl.status == "denied" and bl.error.code == "wire_gate_blocked" and called == 0

        # Approved + verified succeeds
        ok = await reg.dispatch(
            ActionRequest(
                tool_id="files.delete",
                arguments={"path": "/tmp/a.txt"},
                auth=AuthorizationContext(
                    mode="background",
                    dry_run=False,
                    approved_by_user=True,
                    permissions=frozenset({"filesystem"}),
                ),
            )
        )
        assert ok.status == "succeeded" and ok.ok and called == 1 and verifier.calls == 1

    asyncio.run(go())


def test_registry_cancellation_timeout_handler_error_and_verifier_failure():
    async def go():
        reg = ToolRegistry()
        spec = ToolSpec(tool_id="mock.work", description="Synthetic work", default_timeout_s=0.1)

        async def slow(req, token):
            await asyncio.sleep(0.5)
            return {"ok": True}

        reg.register(spec, slow)
        t_res = await reg.dispatch(
            ActionRequest(
                tool_id="mock.work",
                auth=AuthorizationContext(mode="background", dry_run=False),
                timeout_s=0.03,
            )
        )
        assert t_res.status == "timed_out" and t_res.error.code == "timeout"

        parent = CancellationToken()
        child = CancellationToken(parent=parent)
        seen = []
        child.on_cancel(lambda r: seen.append(r))
        parent.cancel("user_stop")
        assert child.is_cancelled and seen == ["user_stop"]

        c_res = await reg.dispatch(
            ActionRequest(tool_id="mock.work", auth=AuthorizationContext(mode="background", dry_run=False)),
            token=child,
        )
        assert c_res.status == "cancelled"

        # Handler raising exception returns structured error without leaking raw message
        async def boom(req, token):
            raise RuntimeError("secret-token-value")

        reg.register(ToolSpec(tool_id="mock.boom", description="Raises"), boom)
        b_res = await reg.dispatch(
            ActionRequest(tool_id="mock.boom", auth=AuthorizationContext(mode="background", dry_run=False))
        )
        assert b_res.status == "failed" and b_res.error.code == "handler_error"
        assert "secret-token-value" not in b_res.error.message

        # Non-dict handler output fails cleanly
        async def bad_out(req, token):
            return "not-a-dict"  # type: ignore[return-value]

        reg.register(ToolSpec(tool_id="mock.bad", description="Bad output"), bad_out)
        bad_res = await reg.dispatch(
            ActionRequest(tool_id="mock.bad", auth=AuthorizationContext(mode="background", dry_run=False))
        )
        assert bad_res.status == "failed" and bad_res.error.code == "invalid_handler_output"

        # Verifier failure & exception mark result verification_failed
        async def ok_handler(req, token):
            return {"moved": True}

        reg.register(
            ToolSpec(tool_id="mock.vfail", description="Fail verify"),
            ok_handler,
            verifier=_FakeVerifier(VerificationResult(ok=False, code="state_unchanged", message="still there")),
        )
        vf = await reg.dispatch(
            ActionRequest(tool_id="mock.vfail", auth=AuthorizationContext(mode="background", dry_run=False))
        )
        assert vf.status == "verification_failed" and vf.verification is not None and not vf.verification.ok

        reg.register(
            ToolSpec(tool_id="mock.verr", description="Raise verify"),
            ok_handler,
            verifier=_FakeVerifier(raise_exc=ValueError("boom")),
        )
        ve = await reg.dispatch(
            ActionRequest(tool_id="mock.verr", auth=AuthorizationContext(mode="background", dry_run=False))
        )
        assert ve.status == "verification_failed" and ve.error.code == "verification_error"

    asyncio.run(go())


# ===================================================================== M1-B


def _make_brain(script: str, *, privacy_check=None, decider=None, meta=None):
    from freefall.act.executor import Executor
    from freefall.act.quartz import DryRunBackend
    from freefall.capture.ring import FrameRing
    from freefall.safety.gate import SafetyGate
    from freefall.safety.killswitch import KillSwitch

    clock = SessionClock()
    ring = FrameRing(size=4)
    jpeg = _tiny_jpeg()
    ring.push(Frame(jpeg=jpeg, width=64, height=64, t=clock.now(), meta=dict(meta or {})), seq=7)
    provider = _RecordingProvider(script)
    events = []
    ks = KillSwitch()
    brain = Brain(
        provider=provider,
        decider=decider,
        ring=ring,
        executor=Executor(DryRunBackend(), clock, ks),
        gate=SafetyGate(decider),
        clock=clock,
        killswitch=ks,
        config=BrainConfig(dry_run=True, max_turns=2, app_response_timeout_s=0.01),
        printer=lambda _: None,
        frame_privacy_check=privacy_check,
    )
    orig_log = brain._log

    def _capture_log(event, **kw):
        events.append((event, kw))
        return orig_log(event, **kw)

    brain._log = _capture_log  # type: ignore[method-assign]
    return brain, provider, events, jpeg


@pytest.mark.parametrize(
    ("meta", "expected_reason"),
    [
        ({"secure_field_verdict": "deny", "secure_field_verdict_seq": 7}, "secure_mask_denied"),
        ({"secure_field_verdict": "mystery", "secure_field_verdict_seq": 7}, "secure_mask_unknown"),
        ({"secure_field_verdict": "allow", "secure_field_verdict_seq": 6}, "secure_mask_seq_mismatch"),
        ({"frame_guard_verdict": "deny"}, "frame_guard_denied"),
    ],
)
def test_brain_turn_blocks_sensitive_or_mismatched_frames_before_provider(meta, expected_reason):
    brain, provider, events, jpeg = _make_brain('done "ok"\n', meta=meta)
    result = asyncio.run(brain.run("check screen"))
    assert result.status == "stopped"
    assert expected_reason in result.error
    assert provider.stream_calls == 0
    assert result.commands == 0
    blocked = [kw for name, kw in events if name == "frame_privacy_blocked"]
    assert blocked and blocked[0]["reason"] == expected_reason
    assert jpeg not in str(events).encode("utf-8", "ignore")


def test_brain_privacy_evaluator_exceptions_and_malformed_results_fail_closed():
    def raises(frame):
        raise RuntimeError("evaluator down")

    brain1, p1, _, _ = _make_brain('done "ok"\n', privacy_check=raises)
    r1 = asyncio.run(brain1.run("look"))
    assert r1.status == "stopped" and "privacy_evaluator_error:RuntimeError" in r1.error
    assert p1.stream_calls == 0

    brain2, p2, _, _ = _make_brain('done "ok"\n', privacy_check=lambda f: "yes")  # type: ignore[return-value]
    r2 = asyncio.run(brain2.run("look"))
    assert r2.status == "stopped" and "privacy_evaluator_invalid_result" in r2.error
    assert p2.stream_calls == 0


def test_brain_decide_and_inspect_enforce_frame_privacy():
    decider = _RecordingDecider()
    brain, provider, events, _ = _make_brain(
        'done "ok"\n',
        meta={"secure_field_verdict": "allow", "secure_field_verdict_seq": 7},
        decider=decider,
    )
    # Allowed frame runs provider normally
    res_ok = asyncio.run(brain.run("look"))
    assert res_ok.status == "done" and provider.stream_calls == 1

    # Denied frame blocked in _decide() and _inspect()
    denied_frame = Frame(
        jpeg=_tiny_jpeg(),
        width=64,
        height=64,
        t=1.0,
        seq=8,
        meta={"secure_field_verdict": "deny", "secure_field_verdict_seq": 8},
    )
    calls_before = decider.calls
    ans = asyncio.run(brain._decide([SimpleNamespace(name="step_done")], text="x", images=[denied_frame]))
    assert ans is None and decider.calls == calls_before

    from freefall.commands import parse_line

    before_imgs = len(brain.extra_images)
    brain._inspect(parse_line("inspect 0 0 20 20"), denied_frame)
    assert len(brain.extra_images) == before_imgs
    assert any("privacy gate" in msg for msg in brain.feedback)


def test_session_brain_wires_privacy_check_and_frame_guard_for_remote_providers(tmp_path):
    cfg = Config(provider="gemini:gemini-3.5-flash-lite", decider="local", data_dir=str(tmp_path))
    ws = _FakeWS()
    s = Session(cfg, ws=ws, task_store=TaskStore(tmp_path / "tasks.sqlite"))
    try:
        # Attach FrameGuard through production helper
        guard = s.ensure_frame_guard(rects=[[0, 0, 64, 64]], size=(64, 64))
        assert s.frame_guard is guard
        # Remote provider missing secure_field_verdict fails closed in planner check
        f_missing = Frame(jpeg=_tiny_jpeg(), width=64, height=64, t=1.0, seq=1, meta={"frame_guard_verdict": "allow"})
        ok, reason = s._evaluate_planner_frame_privacy(f_missing)
        assert not ok and reason == "secure_mask_verdict_missing"
        # Explicit allow + matching seq + guard allow succeeds
        f_ok = Frame(
            jpeg=_tiny_jpeg(),
            width=64,
            height=64,
            t=1.0,
            seq=2,
            meta={"frame_guard_verdict": "allow", "secure_field_verdict": "allow", "secure_field_verdict_seq": 2},
        )
        ok2, reason2 = s._evaluate_planner_frame_privacy(f_ok)
        assert ok2 and reason2 == "allowed"
        # Session.brain() passes frame_privacy_check through
        b = s.brain(model=FakeProvider('done "x"\n'))
        assert b.frame_privacy_check is not None
        assert b._check_frame_privacy(f_missing)[0] is False
    finally:
        asyncio.run(s.close())


# ===================================================================== M1-C


def test_canonical_task_state_wire_and_outcome_mapping():
    expected = {
        "queued": ("queued", None),
        "active": ("active", None),
        "paused": ("queued", "paused"),
        "partial": ("stopped", "partial"),
        "done": ("done", "completed"),
        "failed": ("stopped", "stopped"),
        "cancelled": ("stopped", "cancelled"),
    }
    for internal, (wire, outcome) in expected.items():
        assert map_status_to_wire(internal) == wire
        assert wire in WIRE_STATES
        assert map_status_to_outcome(internal) == outcome
    assert map_status_to_wire("active", stopped=True) == "stopped"
    assert map_status_to_outcome("done", asked=True) == "needs_input"


def test_session_pause_and_truthful_non_resumable_resume(tmp_path):
    async def go():
        cfg = Config(
            provider="fake:ok",
            decider="local",
            data_dir=str(tmp_path),
            preferred_reply_language="en",
            persist_transcripts=False,
        )
        ws = _FakeWS()
        s = Session(cfg, ws=ws, task_store=TaskStore(tmp_path / "tasks.sqlite"))
        try:
            t = s.tasks.add("Organize downloads", activate=True, session_id=s.id)
            assert t.status == "active"

            # Pause transitions active -> paused cleanly
            r_pause = await s.handle_turn("pause task #1")
            assert s.tasks.get(t.id).status == "paused"
            assert r_pause["task_control_result"]["ok"] is True
            assert r_pause["task_control_result"]["code"] == "paused"
            assert s.describe(s.tasks.get(t.id))["state"] == "queued"
            assert s.describe_mcp(s.tasks.get(t.id))["outcome"] == "paused"

            # Resume MUST NOT fake-flip DB status to active without a checkpoint
            r_res = await s.handle_turn("resume task #1")
            assert s.tasks.get(t.id).status == "paused"
            assert r_res["task_control_result"]["ok"] is False
            assert r_res["task_control_result"]["code"] == "not_resumable"
            assert r_res["task_control_result"]["reason"] == "no_recoverable_checkpoint"
            assert "checkpoint" in r_res["reply"].lower()

            # Telugu / Tenglish truthful non-resumable replies
            r_res_te = await s.handle_turn("task #1 ni resume cheyyi Telugu lo")
            assert s.tasks.get(t.id).status == "paused"
            assert "checkpoint" in r_res_te["reply"].lower()

            # Cancelled / terminal task cannot resume
            r_cancel = await s.handle_turn("cancel task #1")
            assert s.tasks.get(t.id).status == "cancelled"
            assert r_cancel["task_control_result"]["ok"] is True
            r_after = await s.handle_turn("resume task #1")
            assert s.tasks.get(t.id).status == "cancelled"
            assert r_after["task_control_result"]["code"] == "cannot_resume"

            # Revoked drive consent surfaces authorization_revoked
            t2 = s.tasks.add("Drive job", activate=True, session_id=s.id)
            s.tasks.pause(t2.id, "paused")
            s.mode = "drive"
            s.consent = False
            ok, reason = s._check_task_resumable(s.tasks.get(t2.id))
            assert not ok and reason == "authorization_revoked"
        finally:
            await s.close()

    asyncio.run(go())


# ===================================================================== M1-D


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com",
        "https://example.com:8443/path",
        "https://user:pass@example.com",
        "https://localhost/admin",
        "https://printer.local",
        "https://svc.internal",
        "https://127.0.0.1",
        "https://10.0.0.1",
        "https://192.168.1.5",
        "https://169.254.169.254/latest/meta-data",
        "https://100.64.0.1",
        "https://[::1]",
        "https://[::ffff:127.0.0.1]",
        "https://2130706433",
        "https://0x7f000001",
        "https://0177.0.0.1",
        "https://127.1",
        "https://xn--pple-43d.com",
        "https://example.com\\evil",
        "https://example.com/a b",
    ],
)
def test_validate_safe_url_blocks_ssrf_and_malformed(url):
    assert validate_safe_url(url) is not None


def test_validate_safe_url_allows_public_https_and_optional_http():
    assert validate_safe_url("https://example.com/docs?q=1") is None
    assert validate_safe_url("http://example.com", allow_http=True) is None
    assert validate_safe_url("http://127.0.0.1", allow_http=True) is not None


def test_validate_safe_path_rename_and_open_extension(tmp_path):
    root = tmp_path / "Downloads"
    outside = tmp_path / "Outside"
    root.mkdir()
    outside.mkdir()
    ok_file = root / "report.pdf"
    ok_file.write_text("ok")
    secret_env = root / ".env"
    secret_env.write_text("x=1")
    ext_file = outside / "escape.txt"
    ext_file.write_text("x")
    link_escape = root / "link.txt"
    os.symlink(ext_file, link_escape)

    assert validate_safe_path(str(ok_file), approved_roots=(root,)) is None
    assert validate_safe_path(str(root / "sub" / ".." / "report.pdf"), approved_roots=(root,)) is not None
    assert validate_safe_path("Downloads/report.pdf", approved_roots=(root,)) is not None
    assert validate_safe_path(str(secret_env), approved_roots=(root,)) is not None
    assert validate_safe_path(str(link_escape), approved_roots=(root,)) is not None
    assert validate_safe_path(str(ext_file), approved_roots=(root,)) is not None
    assert validate_safe_path("/Users/alice/Library/Keychains/login.keychain-db", approved_roots=(root,)) is not None
    assert validate_safe_path("/System/Library/CoreServices/Finder.app", approved_roots=(root,)) is not None
    assert validate_safe_path(str(root / "bad\u200bname.txt"), approved_roots=(root,)) is not None
    assert validate_safe_path(str(root / "tasks.sqlite"), approved_roots=(root,)) is not None

    # Rename validation
    assert validate_safe_rename_name("report 2026.pdf") is None
    assert validate_safe_rename_name("నివేదిక.pdf") is None
    for bad in (
        "",
        " lead.txt",
        "../x.txt",
        "a/b.txt",
        ".env",
        ".hidden",
        "run.sh",
        "server.key",
        "x.html",
        "a\u200bb.txt",
    ):
        assert validate_safe_rename_name(bad) is not None, bad

    # Extension pairing
    assert validate_open_file_extension("/Users/d/Downloads/notes.pdf") == (None, False)
    assert validate_open_file_extension("/Users/d/Downloads/diagram.svg", app_name="Chrome")[0] is not None
    assert validate_open_file_extension("/Users/d/Downloads/diagram.svg", app_name="Preview") == (None, False)
    assert validate_open_file_extension("/Users/d/Downloads/server.key", app_name="Keynote")[0] is not None
    assert validate_open_file_extension("/Users/d/Downloads/.ssh/deck.key", app_name="Keynote")[0] is not None
    assert validate_open_file_extension("/Users/d/Downloads/deck.key", app_name="Preview")[0] is not None
    assert validate_open_file_extension("/Users/d/Downloads/deck.key", app_name="Keynote") == (None, True)
    assert validate_open_file_extension("/Users/d/Downloads/run.sh")[0] is not None


def test_multilingual_confirmation_denial_wins_and_always_ask_telugu():
    assert is_explicit_denial("vaddu")
    assert is_explicit_denial("వద్దు")
    assert is_explicit_denial("don’t do it")
    assert evaluate_confirmation_reply("yes, no wait") == "denied"
    assert evaluate_confirmation_reply("ok vaddu") == "denied"
    assert evaluate_confirmation_reply("yes cheyyoddu") == "denied"
    assert evaluate_confirmation_reply("అవును, వద్దు") == "denied"
    assert evaluate_confirmation_reply("maybe yes") == "uncertain"
    assert evaluate_confirmation_reply("ఇది చేయాలా?") == "uncertain"
    assert evaluate_confirmation_reply("yes\u200b") == "denied"
    assert evaluate_confirmation_reply("yes") == "confirmed"
    assert evaluate_confirmation_reply("yes", require_keyword=True, keywords=("delete",)) == "mismatch"
    assert evaluate_confirmation_reply("delete it", require_keyword=True, keywords=("delete",)) == "confirmed"

    # Telugu ALWAYS_ASK_NAMES parity in SafetyGate
    assert always_ask_category("పాస్‌వర్డ్ ఎంటర్ చేయండి") == "credentials"
    assert always_ask_category("ఓటీపీ") == "credentials"
    assert always_ask_category("సంతకం") == "signature"
    assert always_ask_category("కొనుగోలు") == "payment"
    assert always_ask_category("చెల్లించు") == "payment"


def test_acting_lock_hardening_rejects_symlinks_hardlinks_and_open_perms(tmp_path, monkeypatch):
    # Symlink lock file
    real = tmp_path / "real.lock"
    real.write_text("")
    os.chmod(real, 0o600)
    link = tmp_path / "link.lock"
    os.symlink(real, link)
    monkeypatch.setattr(acting, "lock_path", lambda: link)
    with pytest.raises(LockUnavailable):
        with acting.acting():
            pass

    # Hardlink lock file
    hl_dir = tmp_path / "hldir"
    hl_dir.mkdir(mode=0o700)
    orig = hl_dir / "acting.lock"
    orig.write_text("")
    os.chmod(orig, 0o600)
    os.link(orig, hl_dir / "alias.lock")
    monkeypatch.setattr(acting, "lock_path", lambda: orig)
    with pytest.raises(LockUnavailable):
        with acting.acting():
            pass

    # World/group-readable lock file
    open_dir = tmp_path / "opendir"
    open_dir.mkdir(mode=0o700)
    open_lock = open_dir / "acting.lock"
    open_lock.write_text("")
    os.chmod(open_lock, 0o644)
    monkeypatch.setattr(acting, "lock_path", lambda: open_lock)
    with pytest.raises(LockUnavailable):
        with acting.acting():
            pass

    # Group-writable lock directory
    gw_dir = tmp_path / "gwdir"
    gw_dir.mkdir(mode=0o775)
    os.chmod(gw_dir, 0o775)
    monkeypatch.setattr(acting, "lock_path", lambda: gw_dir / "acting.lock")
    with pytest.raises(LockUnavailable):
        with acting.acting():
            pass

    # Valid hardened lock writes minimal pid metadata and restricts to 0600
    good_dir = tmp_path / "gooddir"
    good_lock = good_dir / "acting.lock"
    monkeypatch.setattr(acting, "lock_path", lambda: good_lock)
    with acting.acting():
        assert stat.S_IMODE(good_lock.stat().st_mode) == 0o600
        assert stat.S_IMODE(good_dir.stat().st_mode) == 0o700
        txt = good_lock.read_text()
        assert f"pid={os.getpid()}" in txt
