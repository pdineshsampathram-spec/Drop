"""Reusable `JobPortalBackend` adapter built atop Freefall's AX, ElementStore, and WireSink.

Safety invariants:
- Reuses `BrowserCommandRunner` + `ElementStore` + `commands.parse_line()` (zero duplicate drivers).
- Verifies official government domain, active browser window, and fresh AX table before interacting.
- Maps controls semantically by AX role & label (never coordinate-only guessing).
- Skips `SECURE_ROLES` values; routes CAPTCHA/OTP/declaration controls to Guide Mode.
- Never auto-ticks legal declarations.
- `pay_fee()` and `submit_application()` remain strictly fail-closed unless an explicit
  approved live submission handler is attached (never submits real applications in prototype/demo).
"""

from __future__ import annotations

import re
from typing import Any

from ..commands import Command, parse_line, quote
from ..elements import SECURE_ROLES, ElementStore
from .contracts import CancellationToken
from .job_application import (
    DECLARATION_FIELD_RE,
    FormField,
    RecruitmentNotification,
    is_official_govt_domain,
)
from .tools.browser import BrowserCommandRunner
from .tools.browser_wire import extract_url_from_element_table

_CAPTCHA_OR_OTP_RE = re.compile(r"\b(?:captcha|otp|one[- ]time\s+password|verification\s+code|2fa)\b", re.I)
_FIELD_KEY_CLEAN_RE = re.compile(r"[^a-z0-9]+")


def _slug_field_key(label: str, fallback: str) -> str:
    s = _FIELD_KEY_CLEAN_RE.sub("_", (label or "").strip().lower()).strip("_")
    return s[:48] or fallback


def _infer_input_type(role: str, label: str) -> str:
    if _CAPTCHA_OR_OTP_RE.search(label):
        return "otp" if "otp" in label.lower() or "one-time" in label.lower() else "captcha"
    if role == "AXCheckBox":
        return "checkbox"
    if role == "AXRadioButton":
        return "radio"
    if role in ("AXPopUpButton", "AXComboBox"):
        return "dropdown"
    if role == "AXButton" and re.search(r"\b(?:upload|choose\s+file|attach|browse)\b", label, re.I):
        return "file"
    if role in ("AXTextField", "AXTextArea"):
        if re.search(r"\b(?:date\s+of\s+birth|dob|birth\s+date)\b", label, re.I):
            return "date"
        return "text"
    return "unknown"


class FreefallAXJobPortalBackend:
    """Real browser `JobPortalBackend` over Freefall's existing `BrowserCommandRunner` & `ElementStore`."""

    def __init__(
        self,
        *,
        runner: BrowserCommandRunner,
        element_store: ElementStore,
        bundle_id: str = "com.brave.Browser",
        window_id: str = "",
        pid: int | None = None,
        mode: str = "background",
        trusted_demo_domains: frozenset[str] = frozenset(),
        notifications: list[RecruitmentNotification] | None = None,
        allow_live_payment: bool = False,
        allow_live_submission: bool = False,
    ) -> None:
        self._runner = runner
        self._element_store = element_store
        self._bundle_id = bundle_id
        self._window_id = window_id
        self._pid = pid
        self._mode = mode
        self._trusted_demo_domains = frozenset(trusted_demo_domains)
        self._notifications = list(notifications or [])
        self._allow_live_payment = bool(allow_live_payment)
        self._allow_live_submission = bool(allow_live_submission)
        self._element_index: dict[str, tuple[str, int, str]] = {}  # element_id -> (table_id, n, role)

    def _verify_official_active_page(self) -> tuple[bool, str, Any]:
        snap = self._element_store.snapshot()
        if snap is None:
            return False, "element_table_missing", None
        url = extract_url_from_element_table(snap)
        if not url:
            return False, "missing_active_url", snap
        ok_dom, why_dom = is_official_govt_domain(url, trusted_demo_domains=self._trusted_demo_domains)
        if not ok_dom:
            return False, f"unofficial_domain:{why_dom}", snap
        return True, "", snap

    def search_notifications(self, preferences: dict[str, Any]) -> list[RecruitmentNotification]:
        return list(self._notifications)

    def inspect_form(self, job_id: str) -> list[FormField]:
        ok, _err, snap = self._verify_official_active_page()
        if not ok or snap is None:
            return []
        page_ver = int(getattr(self._element_store, "content_gen", 0))
        self._element_index.clear()
        fields: list[FormField] = []
        for n, el in snap.elements.items():
            if not isinstance(el, dict):
                continue
            role = str(el.get("role") or "")
            if role in SECURE_ROLES:
                continue
            if role not in ("AXTextField", "AXTextArea", "AXPopUpButton", "AXComboBox", "AXRadioButton", "AXCheckBox", "AXButton"):
                continue
            label = str(el.get("label") or el.get("title") or el.get("placeholder") or el.get("id") or "").strip()
            if not label:
                continue
            itype = _infer_input_type(role, label)
            if role == "AXButton" and itype != "file":
                continue
            eid = f"{snap.table}#{n}"
            self._element_index[eid] = (snap.table, int(n), role)
            val = "" if role in SECURE_ROLES else str(el.get("value") or "")
            if role == "AXCheckBox" and DECLARATION_FIELD_RE.search(label):
                sens: Any = "declaration"
            elif itype in ("captcha", "otp", "unknown"):
                sens = "unsupported"
            else:
                sens = "ordinary"
            fields.append(
                FormField(
                    element_id=eid,
                    field_key=_slug_field_key(label, f"field_{n}"),
                    label=label[:120],
                    role=role,
                    input_type=itype,  # type: ignore[arg-type]
                    page_id=snap.table,
                    page_version=page_ver,
                    required=True,
                    placeholder=str(el.get("placeholder") or ""),
                    value=val,
                    sensitivity=sens,
                )
            )
        return fields

    def fill_field(
        self,
        job_id: str,
        element_id: str,
        value: Any,
        *,
        expected_page_version: int,
    ) -> tuple[bool, str]:
        """Validate official page & freshness synchronously; use `fill_field_async()` to dispatch."""
        ok, err, _snap = self._verify_official_active_page()
        if not ok:
            return False, err
        cur_ver = int(getattr(self._element_store, "content_gen", 0))
        if cur_ver != expected_page_version:
            return False, "stale_page_version"
        if element_id not in self._element_index:
            return False, "unknown_element"
        return False, "async_dispatch_required"

    async def fill_field_async(
        self,
        job_id: str,
        element_id: str,
        value: Any,
        *,
        expected_page_version: int,
        scoped_approved: bool = False,
        cancel: CancellationToken | None = None,
    ) -> tuple[bool, str]:
        """Execute one approved semantic AX field fill through Freefall's `BrowserCommandRunner`."""
        ok, err, snap = self._verify_official_active_page()
        if not ok or snap is None:
            return False, err
        cur_ver = int(getattr(self._element_store, "content_gen", 0))
        if cur_ver != expected_page_version:
            return False, "stale_page_version"
        meta = self._element_index.get(element_id)
        if meta is None:
            return False, "unknown_element"
        table_id, n, role = meta
        el = snap.elements.get(n)
        if not isinstance(el, dict):
            return False, "stale_target"
        label = str(el.get("label") or el.get("title") or "")
        if role == "AXCheckBox" and DECLARATION_FIELD_RE.search(label):
            return False, "human_declaration_never_auto_ticked"
        if _CAPTCHA_OR_OTP_RE.search(label):
            return False, "manual_verification_required"
        if not scoped_approved:
            return False, "approval_required"
        if not self._runner.enabled:
            return False, "browser_runner_disabled"
        cmd = (
            parse_line(f"type #{n} {quote(str(value))}", elements=snap)
            if role in ("AXTextField", "AXTextArea", "AXComboBox")
            else parse_line(f"press #{n}", elements=snap)
        )
        if not isinstance(cmd, Command):
            return False, "invalid_command"
        tok = cancel or CancellationToken()
        outcome = await self._runner.execute_command(
            command=cmd,
            bundle_id=self._bundle_id,
            window_id=self._window_id,
            pid=self._pid,
            mode=self._mode,
            confirmed=True,
            cancel=tok,
        )
        if not outcome.ok:
            return False, outcome.error or "ax_fill_failed"
        observed = self.get_field_value(job_id, element_id)
        if table_id and role in ("AXTextField", "AXTextArea", "AXComboBox") and observed.strip() != str(value).strip():
            return False, "readback_mismatch"
        return True, ""

    def upload_document(self, job_id: str, element_id: str, file_path: str) -> tuple[bool, str]:
        return False, "live_upload_requires_supervised_file_picker"

    def get_field_value(self, job_id: str, element_id: str) -> str:
        snap = self._element_store.snapshot()
        meta = self._element_index.get(element_id)
        if snap is None or meta is None:
            return ""
        _, n, role = meta
        if role in SECURE_ROLES:
            return ""
        el = snap.elements.get(n)
        if not isinstance(el, dict):
            return ""
        return str(el.get("value") or "")

    def pay_fee(self, job_id: str, amount_inr: int) -> tuple[bool, str]:
        if not self._allow_live_payment:
            return False, "live_payment_disabled"
        return False, "payment_requires_user_checkout"

    def lookup_existing_submission(self, job_id: str) -> str:
        return ""

    def submit_application(self, job_id: str) -> tuple[bool, str]:
        if not self._allow_live_submission:
            return False, "live_submission_disabled"
        return False, "submission_requires_explicit_live_adapter"


__all__ = ["FreefallAXJobPortalBackend"]
