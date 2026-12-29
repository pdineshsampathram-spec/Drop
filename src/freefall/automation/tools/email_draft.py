"""Draft-only email tool (`email.create_draft`) with native macOS Mail.app adapter.

Design guarantees:
- Draft-only: NO `send` parameter, NO `send` command in any AppleScript, and
  `EmailDraftVerifier` fails closed if `sent` is anything other than `False`.
- Argument-safe AppleScript: both create and verify scripts are static constants
  using `on run argv` and executed via `create_subprocess_exec("osascript", "-e", script, "--", *argv)`
  (zero string interpolation, zero shell).
- Bounded timeout and cooperative cancellation (kills & reaps subprocess).
- Duplicate-draft prevention via TTL-bounded payload SHA-256 fingerprint.
- Honest Drafts verification querying `drafts mailbox` (never infers saved
  state from creating an `outgoing message` alone).
- Live Mail.app automation stays strictly disabled by default (`enabled=False`)
  and never reads existing messages, contacts, or mailbox contents.
- Keeps recipient addresses, subjects, and email contents out of telemetry.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import plistlib
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Protocol

from ...safety.validators import DEFAULT_APPROVED_ROOTS, validate_safe_path
from ..contracts import (
    ActionRequest,
    CancellationError,
    CancellationToken,
    ParamSpec,
    ToolSpec,
    VerificationResult,
)
from ..registry import ToolRegistry

_ACTING_MODES = frozenset({"dry-run", "background", "drive"})
_EMAIL_ADDR_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
_MAIL_APP_PATH = "/System/Applications/Mail.app"
_MAIL_INFO_PLIST = Path(_MAIL_APP_PATH) / "Contents" / "Info.plist"
DEFAULT_DEDUP_TTL_S = 300.0
DEFAULT_SUBPROCESS_TIMEOUT_S = 15.0

# Static AppleScript constants verified against macOS Mail.app 16.0 Mail.sdef:
# - `outgoing message` (`bcke`, access-group `com.apple.mail.compose`) supports
#   `subject`, `content`, `visible`, `id` (r), `to recipient`, `cc recipient`,
#   `bcc recipient`, `save`, and `close`.
# - `drafts mailbox` (`drmb`, read-only) exposes persisted `message` items.
# - Deliberately contains NO `send` command anywhere.
CREATE_DRAFT_APPLESCRIPT = """on run argv
    set msgSubject to item 1 of argv
    set msgBody to item 2 of argv
    set idx to 3
    set nTo to (item idx of argv) as integer
    set idx to idx + 1
    set toList to {}
    repeat nTo times
        set end of toList to item idx of argv
        set idx to idx + 1
    end repeat
    set nCc to (item idx of argv) as integer
    set idx to idx + 1
    set ccList to {}
    repeat nCc times
        set end of ccList to item idx of argv
        set idx to idx + 1
    end repeat
    set nBcc to (item idx of argv) as integer
    set idx to idx + 1
    set bccList to {}
    repeat nBcc times
        set end of bccList to item idx of argv
        set idx to idx + 1
    end repeat
    set nAtt to (item idx of argv) as integer
    set idx to idx + 1
    set attList to {}
    repeat nAtt times
        set end of attList to item idx of argv
        set idx to idx + 1
    end repeat
    tell application "Mail"
        set newMsg to make new outgoing message with properties {subject:msgSubject, content:msgBody, visible:false}
        tell newMsg
            repeat with addr in toList
                make new to recipient at end of to recipients with properties {address:(contents of addr)}
            end repeat
            repeat with addr in ccList
                make new cc recipient at end of cc recipients with properties {address:(contents of addr)}
            end repeat
            repeat with addr in bccList
                make new bcc recipient at end of bcc recipients with properties {address:(contents of addr)}
            end repeat
            repeat with p in attList
                make new attachment with properties {file name:(POSIX file (contents of p))} at after the last paragraph
            end repeat
        end tell
        save newMsg
        return (id of newMsg) as text
    end tell
end run"""

# Strictly queries `drafts mailbox` metadata for the newly created draft only.
# Never reads message bodies, inbox, sent mailbox, or contacts.
VERIFY_DRAFT_APPLESCRIPT = """on run argv
    set targetIdStr to item 1 of argv
    set expectedSubject to item 2 of argv
    set expectedToCount to (item 3 of argv) as integer
    set expectedCcCount to (item 4 of argv) as integer
    set expectedBccCount to (item 5 of argv) as integer
    tell application "Mail"
        set dbx to drafts mailbox
        if targetIdStr is not "" then
            try
                set targetId to targetIdStr as integer
                set byId to (every message of dbx whose id is targetId)
                if (count of byId) is greater than 0 then
                    set m to item 1 of byId
                    if (subject of m) is expectedSubject then
                        if ((count of to recipients of m) is expectedToCount) and ((count of cc recipients of m) is expectedCcCount) and ((count of bcc recipients of m) is expectedBccCount) then
                            return "OK:" & ((id of m) as text) & ":id_exact"
                        end if
                    end if
                end if
            end try
        end if
        set bySubj to (every message of dbx whose subject is expectedSubject)
        repeat with m in bySubj
            if ((count of to recipients of m) is expectedToCount) and ((count of cc recipients of m) is expectedCcCount) and ((count of bcc recipients of m) is expectedBccCount) then
                return "OK:" & ((id of m) as text) & ":subject_recipients_exact"
            end if
        end repeat
        return ""
    end tell
end run"""


@dataclass(frozen=True)
class SubprocessOutcome:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    cancelled: bool = False


class SubprocessRunner(Protocol):
    async def run(
        self,
        cmd: list[str],
        *,
        timeout_s: float,
        token: CancellationToken,
    ) -> SubprocessOutcome: ...


class AsyncioSubprocessRunner:
    """Real argument-safe subprocess runner (`shell=False`) with timeout and cancel kill."""

    async def run(
        self,
        cmd: list[str],
        *,
        timeout_s: float,
        token: CancellationToken,
    ) -> SubprocessOutcome:
        token.check()
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        async def _kill_and_reap() -> None:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                try:
                    await proc.wait()
                except Exception:
                    pass

        comm_task = asyncio.create_task(proc.communicate())
        cancel_task = asyncio.create_task(token.wait())
        try:
            done, pending = await asyncio.wait(
                {comm_task, cancel_task},
                timeout=max(0.1, float(timeout_s)),
                return_when=asyncio.FIRST_COMPLETED,
            )
            for t in pending:
                t.cancel()
            if cancel_task in done:
                await _kill_and_reap()
                return SubprocessOutcome(returncode=-1, stdout="", stderr="cancelled", cancelled=True)
            if comm_task not in done:
                await _kill_and_reap()
                return SubprocessOutcome(returncode=-1, stdout="", stderr="timed out", timed_out=True)
            stdout_b, stderr_b = comm_task.result()
            return SubprocessOutcome(
                returncode=int(proc.returncode or 0),
                stdout=stdout_b.decode("utf-8", errors="replace"),
                stderr=stderr_b.decode("utf-8", errors="replace"),
            )
        except BaseException:
            if not comm_task.done():
                comm_task.cancel()
            if not cancel_task.done():
                cancel_task.cancel()
            await _kill_and_reap()
            raise


class EmailDraftBackend(Protocol):
    """Pluggable draft-only email backend (never sends)."""

    name: str

    def is_available(self) -> tuple[bool, str, str]:
        """Return `(available, error_code, detail)`."""
        ...

    async def create_draft(
        self,
        *,
        subject: str,
        body: str,
        to: list[str],
        cc: list[str],
        bcc: list[str],
        attachment_paths: list[str],
        token: CancellationToken,
    ) -> dict[str, Any]: ...

    async def verify_draft(
        self,
        draft_id: str,
        expected_subject: str,
        *,
        expected_to_count: int = 0,
        expected_cc_count: int = 0,
        expected_bcc_count: int = 0,
        token: CancellationToken | None = None,
    ) -> bool: ...


def _read_mail_bundle_metadata() -> dict[str, str]:
    if not _MAIL_INFO_PLIST.exists():
        return {"version": "", "bundle_id": "", "build": ""}
    try:
        with open(_MAIL_INFO_PLIST, "rb") as rf:
            data = plistlib.load(rf)
        return {
            "version": str(data.get("CFBundleShortVersionString") or ""),
            "bundle_id": str(data.get("CFBundleIdentifier") or ""),
            "build": str(data.get("CFBundleVersion") or ""),
        }
    except Exception:
        return {"version": "", "bundle_id": "", "build": ""}


def diagnose_email_integrations(*, env: dict[str, str] | None = None) -> dict[str, Any]:
    """Return non-sensitive boolean availability status without triggering Mail.app or TCC."""
    mapping = os.environ if env is None else env
    gmail_oauth = bool(mapping.get("GMAIL_OAUTH_TOKEN") or mapping.get("GMAIL_CLIENT_SECRET"))
    smtp_cfg = bool(mapping.get("SMTP_HOST") and (mapping.get("SMTP_USER") or mapping.get("SMTP_PASSWORD")))
    mail_app_present = os.path.exists(_MAIL_APP_PATH)
    meta = _read_mail_bundle_metadata() if mail_app_present else {"version": "", "bundle_id": "", "build": ""}
    mail_enabled = str(mapping.get("FREEFALL_MAIL_DRAFTS_ENABLED") or "").strip().lower() in ("1", "true", "yes", "on")
    blocker = ""
    if not gmail_oauth and not smtp_cfg:
        blocker = (
            "No Gmail OAuth or SMTP credentials are configured in this environment, "
            "and Mail.app draft creation is disabled by default pending explicit opt-in "
            "plus macOS Automation permission for Mail."
        )
    return {
        "gmail_oauth_configured": gmail_oauth,
        "smtp_configured": smtp_cfg,
        "mail_app_present": mail_app_present,
        "mail_app_version": meta["version"],
        "mail_bundle_id": meta["bundle_id"],
        "mail_app_build": meta["build"],
        "mail_accounts_checked": False,  # Static check only; querying accounts triggers TCC.
        "mail_drafts_enabled": mail_enabled,
        "mail_automation_authorized": False,
        "mail_automation_permission_targets": [
            "Freefall.app (ai.freefall.app) when launched standalone",
            "Host terminal / IDE process (e.g., Antigravity) when the brain is launched from it",
        ],
        "draft_backend_ready": False,
        "blocker": blocker,
    }


def _draft_fingerprint(
    *,
    subject: str,
    body: str,
    to: list[str],
    cc: list[str],
    bcc: list[str],
    attachment_paths: list[str],
) -> str:
    canonical = "\x1f".join(
        [
            subject.strip(),
            body,
            ",".join(sorted(a.lower() for a in to)),
            ",".join(sorted(a.lower() for a in cc)),
            ",".join(sorted(a.lower() for a in bcc)),
            ",".join(sorted(attachment_paths)),
        ]
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _pack_create_draft_argv(
    *,
    subject: str,
    body: str,
    to: list[str],
    cc: list[str],
    bcc: list[str],
    attachment_paths: list[str],
) -> list[str]:
    return [
        "osascript",
        "-e",
        CREATE_DRAFT_APPLESCRIPT,
        "--",
        subject,
        body,
        str(len(to)),
        *to,
        str(len(cc)),
        *cc,
        str(len(bcc)),
        *bcc,
        str(len(attachment_paths)),
        *attachment_paths,
    ]


def _pack_verify_draft_argv(
    *,
    draft_id: str,
    expected_subject: str,
    expected_to_count: int,
    expected_cc_count: int,
    expected_bcc_count: int,
) -> list[str]:
    return [
        "osascript",
        "-e",
        VERIFY_DRAFT_APPLESCRIPT,
        "--",
        str(draft_id),
        expected_subject,
        str(int(expected_to_count)),
        str(int(expected_cc_count)),
        str(int(expected_bcc_count)),
    ]


def _classify_osascript_error(stderr: str) -> tuple[str, str]:
    low = (stderr or "").lower()
    if "not authorized" in low or "-1743" in low:
        return (
            "mail_permission_required",
            "macOS Automation permission for Mail is required (System Settings > Privacy & Security > Automation).",
        )
    if "no account" in low or "doesn't have an account" in low or "can't get drafts mailbox" in low:
        return (
            "mail_account_not_configured",
            "Mail.app has no configured account or Drafts mailbox available.",
        )
    if "not running" in low or "connection is invalid" in low or "-600" in low:
        return (
            "mail_app_unavailable",
            "Mail.app could not be reached via Apple Events.",
        )
    return ("failed", "Mail.app draft AppleScript failed.")


class UnconfiguredEmailDraftBackend:
    """Honest default backend that reports missing auth/integration rather than faking drafts."""

    name = "unconfigured"

    def is_available(self) -> tuple[bool, str, str]:
        info = diagnose_email_integrations()
        return False, "email_integration_unavailable", str(info["blocker"])

    async def create_draft(
        self,
        *,
        subject: str,
        body: str,
        to: list[str],
        cc: list[str],
        bcc: list[str] | None = None,
        attachment_paths: list[str],
        token: CancellationToken,
    ) -> dict[str, Any]:
        token.check()
        _, code, detail = self.is_available()
        return {"ok": False, "error_code": code, "message": detail, "draft_saved": False, "sent": False}

    async def verify_draft(
        self,
        draft_id: str,
        expected_subject: str,
        *,
        expected_to_count: int = 0,
        expected_cc_count: int = 0,
        expected_bcc_count: int = 0,
        token: CancellationToken | None = None,
    ) -> bool:
        return False


class MailAppDraftBackend:
    """Opt-in macOS Mail.app draft-only adapter (disabled by default; never sends)."""

    name = "macos_mail_app"

    def __init__(
        self,
        *,
        enabled: bool = False,
        runner: SubprocessRunner | None = None,
        timeout_s: float = DEFAULT_SUBPROCESS_TIMEOUT_S,
        dedup_ttl_s: float = DEFAULT_DEDUP_TTL_S,
        verify_retries: int = 2,
        verify_retry_delay_s: float = 0.25,
        mail_app_path: str = _MAIL_APP_PATH,
        clock_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self._enabled = bool(enabled)
        self._runner: SubprocessRunner = runner if runner is not None else AsyncioSubprocessRunner()
        self._timeout_s = max(0.5, float(timeout_s))
        self._dedup_ttl_s = max(0.0, float(dedup_ttl_s))
        self._verify_retries = max(1, int(verify_retries))
        self._verify_retry_delay_s = max(0.0, float(verify_retry_delay_s))
        self._mail_app_path = mail_app_path
        self._clock = clock_fn or time.monotonic
        self._sleep = sleep_fn or asyncio.sleep
        self._recent_drafts: dict[str, tuple[float, str]] = {}
        self.last_verify_mode: str = ""

    def is_available(self) -> tuple[bool, str, str]:
        if not os.path.exists(self._mail_app_path):
            return False, "mail_app_unavailable", f"Mail.app is not installed at {self._mail_app_path}"
        if not self._enabled:
            return (
                False,
                "mail_integration_not_enabled",
                "Mail.app draft creation is disabled pending explicit live approval and macOS Automation TCC permission",
            )
        return True, "", "ready"

    def _prune_dedup(self, now: float) -> None:
        expired = [fp for fp, (exp, _) in self._recent_drafts.items() if now > exp]
        for fp in expired:
            self._recent_drafts.pop(fp, None)

    async def create_draft(
        self,
        *,
        subject: str,
        body: str,
        to: list[str],
        cc: list[str],
        bcc: list[str] | None = None,
        attachment_paths: list[str],
        token: CancellationToken,
    ) -> dict[str, Any]:
        token.check()
        ok, code, detail = self.is_available()
        if not ok:
            return {"ok": False, "error_code": code, "message": detail, "draft_saved": False, "sent": False}

        bcc_list = list(bcc or [])
        now = self._clock()
        self._prune_dedup(now)
        fp = _draft_fingerprint(
            subject=subject,
            body=body,
            to=to,
            cc=cc,
            bcc=bcc_list,
            attachment_paths=attachment_paths,
        )
        existing = self._recent_drafts.get(fp)
        if existing is not None:
            return {
                "ok": False,
                "error_code": "duplicate_draft",
                "message": "an identical draft was already created recently",
                "duplicate": True,
                "existing_draft_id": existing[1],
                "draft_saved": False,
                "sent": False,
            }

        cmd = _pack_create_draft_argv(
            subject=subject,
            body=body,
            to=to,
            cc=cc,
            bcc=bcc_list,
            attachment_paths=attachment_paths,
        )
        outcome = await self._runner.run(cmd, timeout_s=self._timeout_s, token=token)
        if outcome.cancelled:
            raise CancellationError("mail draft creation cancelled")
        if outcome.timed_out:
            return {
                "ok": False,
                "error_code": "timeout",
                "message": f"Mail.app draft creation timed out after {self._timeout_s:g}s",
                "draft_saved": False,
                "sent": False,
            }
        if outcome.returncode != 0:
            err_code, err_msg = _classify_osascript_error(outcome.stderr)
            return {
                "ok": False,
                "error_code": err_code,
                "message": err_msg,
                "draft_saved": False,
                "sent": False,
            }

        draft_id = outcome.stdout.strip()
        if not draft_id:
            return {
                "ok": False,
                "error_code": "draft_unconfirmed",
                "message": "Mail.app returned no draft identifier",
                "draft_saved": False,
                "sent": False,
            }
        if self._dedup_ttl_s > 0:
            self._recent_drafts[fp] = (self._clock() + self._dedup_ttl_s, draft_id)
        return {
            "ok": True,
            "backend": self.name,
            "draft_id": draft_id,
            "draft_saved": True,
            "sent": False,
            "to_count": len(to),
            "cc_count": len(cc),
            "bcc_count": len(bcc_list),
            "recipient_count": len(to) + len(cc) + len(bcc_list),
            "attachment_count": len(attachment_paths),
        }

    async def verify_draft(
        self,
        draft_id: str,
        expected_subject: str,
        *,
        expected_to_count: int = 0,
        expected_cc_count: int = 0,
        expected_bcc_count: int = 0,
        token: CancellationToken | None = None,
    ) -> bool:
        self.last_verify_mode = ""
        if not self._enabled or not draft_id:
            return False
        cancel = token or CancellationToken()
        cmd = _pack_verify_draft_argv(
            draft_id=draft_id,
            expected_subject=expected_subject,
            expected_to_count=expected_to_count,
            expected_cc_count=expected_cc_count,
            expected_bcc_count=expected_bcc_count,
        )
        for attempt in range(self._verify_retries):
            cancel.check()
            try:
                outcome = await self._runner.run(cmd, timeout_s=self._timeout_s, token=cancel)
            except CancellationError:
                raise
            except Exception:
                return False
            if outcome.cancelled:
                raise CancellationError("mail draft verification cancelled")
            if outcome.timed_out or outcome.returncode != 0:
                if attempt + 1 < self._verify_retries and self._verify_retry_delay_s > 0:
                    await self._sleep(self._verify_retry_delay_s)
                    continue
                return False
            line = outcome.stdout.strip()
            if line.startswith("OK:"):
                parts = line.split(":")
                self.last_verify_mode = parts[2] if len(parts) >= 3 else "verified"
                return True
            if attempt + 1 < self._verify_retries and self._verify_retry_delay_s > 0:
                await self._sleep(self._verify_retry_delay_s)
        return False


class EmailDraftVerifier:
    def __init__(self, backend: EmailDraftBackend) -> None:
        self._backend = backend

    async def verify(
        self,
        request: ActionRequest,
        raw_output: dict[str, Any],
        token: CancellationToken,
    ) -> VerificationResult:
        token.check()
        if not raw_output.get("ok"):
            return VerificationResult(
                ok=False,
                code=str(raw_output.get("error_code") or "draft_failed"),
                message=str(raw_output.get("message") or "email draft was not created"),
            )
        if raw_output.get("sent") is not False:
            return VerificationResult(ok=False, code="send_forbidden", message="draft tool must never send mail")
        draft_id = str(raw_output.get("draft_id") or "")
        subject = str(request.arguments.get("subject") or "")
        to_n = len(request.arguments.get("to") or [])
        cc_n = len(request.arguments.get("cc") or [])
        bcc_n = len(request.arguments.get("bcc") or [])
        ok = bool(draft_id) and await self._backend.verify_draft(
            draft_id,
            subject,
            expected_to_count=to_n,
            expected_cc_count=cc_n,
            expected_bcc_count=bcc_n,
            token=token,
        )
        v_mode = str(getattr(self._backend, "last_verify_mode", "") or "")
        return VerificationResult(
            ok=ok,
            code="draft_verified" if ok else "draft_unconfirmed",
            message="email draft saved and verified in Drafts (not sent)" if ok else "draft could not be verified in Drafts",
            observed={"draft_id": draft_id, "sent": False, "verified": ok, "verify_mode": v_mode},
        )


def _validate_recipients(raw_list: list[Any], *, field_name: str) -> tuple[list[str], str | None]:
    clean: list[str] = []
    for item in raw_list:
        if not isinstance(item, str):
            return [], f"{field_name} entries must be strings"
        if "\r" in item or "\n" in item:
            return [], "header_injection_refused"
        addr = item.strip()
        if not addr or not _EMAIL_ADDR_RE.fullmatch(addr):
            return [], f"invalid recipient address in {field_name}"
        clean.append(addr)
    return clean, None


def register_email_draft_tools(
    registry: ToolRegistry,
    *,
    backend: EmailDraftBackend | None = None,
    approved_roots: tuple[Path, ...] = DEFAULT_APPROVED_ROOTS,
) -> None:
    """Register draft-only `email.create_draft` tool (no send capability)."""
    draft_backend: EmailDraftBackend = backend if backend is not None else UnconfiguredEmailDraftBackend()
    roots = tuple(Path(r) for r in approved_roots)

    def preview_draft(spec: ToolSpec, args: dict[str, Any]) -> str:
        avail, code, _ = draft_backend.is_available()
        warnings = [] if avail else [code]
        # Keep recipient addresses and email contents out of telemetry/preview logs.
        return (
            f"[dry-run] email.create_draft | to_count={len(args.get('to') or [])} | "
            f"cc_count={len(args.get('cc') or [])} | bcc_count={len(args.get('bcc') or [])} | "
            f"attachments={len(args.get('attachment_paths') or [])} | send=False | warnings={warnings}"
        )

    async def handle_create_draft(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        subject = req.arguments["subject"]
        if "\r" in subject or "\n" in subject:
            return {
                "ok": False,
                "error_code": "header_injection_refused",
                "message": "subject cannot contain newlines",
                "draft_saved": False,
                "sent": False,
            }
        subject = subject.strip()
        if not subject:
            return {
                "ok": False,
                "error_code": "invalid_arguments",
                "message": "subject cannot be empty",
                "draft_saved": False,
                "sent": False,
            }
        body = req.arguments["body"]
        to_list, to_err = _validate_recipients(req.arguments["to"], field_name="to")
        if to_err is not None:
            code = "header_injection_refused" if to_err == "header_injection_refused" else "invalid_recipient"
            return {"ok": False, "error_code": code, "message": to_err, "draft_saved": False, "sent": False}
        cc_list, cc_err = _validate_recipients(req.arguments["cc"], field_name="cc")
        if cc_err is not None:
            code = "header_injection_refused" if cc_err == "header_injection_refused" else "invalid_recipient"
            return {"ok": False, "error_code": code, "message": cc_err, "draft_saved": False, "sent": False}
        bcc_list, bcc_err = _validate_recipients(req.arguments["bcc"], field_name="bcc")
        if bcc_err is not None:
            code = "header_injection_refused" if bcc_err == "header_injection_refused" else "invalid_recipient"
            return {"ok": False, "error_code": code, "message": bcc_err, "draft_saved": False, "sent": False}

        attachments: list[str] = []
        for raw_att in req.arguments["attachment_paths"]:
            if not isinstance(raw_att, str):
                return {
                    "ok": False,
                    "error_code": "invalid_arguments",
                    "message": "attachment_paths entries must be strings",
                    "draft_saved": False,
                    "sent": False,
                }
            perr = validate_safe_path(raw_att, approved_roots=roots)
            if perr is not None:
                return {"ok": False, "error_code": "unsafe_path", "message": perr, "draft_saved": False, "sent": False}
            att_path = Path(os.path.expanduser(raw_att))
            if not att_path.is_file() or os.path.islink(att_path):
                return {
                    "ok": False,
                    "error_code": "not_found",
                    "message": "attachment file not found or is symlink",
                    "draft_saved": False,
                    "sent": False,
                }
            attachments.append(str(att_path))

        token.check()
        return await draft_backend.create_draft(
            subject=subject,
            body=body,
            to=to_list,
            cc=cc_list,
            bcc=bcc_list,
            attachment_paths=attachments,
            token=token,
        )

    registry.register(
        ToolSpec(
            tool_id="email.create_draft",
            description="Create an unsent draft email ONLY (never sends). Fails honestly if Mail.app/auth is unavailable.",
            params=(
                ParamSpec("subject", "str", "Email subject line (single line)", max_len=200),
                ParamSpec("body", "str", "Email draft plain-text body", max_len=50_000),
                ParamSpec("to", "list", "Optional list of TO recipient emails", required=False, default=[], max_len=20),
                ParamSpec("cc", "list", "Optional list of CC recipient emails", required=False, default=[], max_len=20),
                ParamSpec("bcc", "list", "Optional list of BCC recipient emails", required=False, default=[], max_len=20),
                ParamSpec("attachment_paths", "list", "Optional approved local file attachments", required=False, default=[], max_len=10),
            ),
            safety="confirm_required",
            allowed_modes=_ACTING_MODES,
            default_timeout_s=20.0,
            requires_verification=True,
        ),
        handle_create_draft,
        verifier=EmailDraftVerifier(draft_backend),
        preview_fn=preview_draft,
    )


__all__ = [
    "AsyncioSubprocessRunner",
    "CREATE_DRAFT_APPLESCRIPT",
    "EmailDraftBackend",
    "EmailDraftVerifier",
    "MailAppDraftBackend",
    "SubprocessOutcome",
    "SubprocessRunner",
    "UnconfiguredEmailDraftBackend",
    "VERIFY_DRAFT_APPLESCRIPT",
    "diagnose_email_integrations",
    "register_email_draft_tools",
]
