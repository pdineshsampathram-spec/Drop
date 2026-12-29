"""Government Job Application Assistant built on DROP's autonomous workflow engine.

Reuses:
- `workflow_engine` (`WorkflowState`, `ScopedApproval`, `ClarificationRequest`,
  `GuideModeTransition`, `AutonomousWorkflowTracker`, privacy scrubber)
- `safety.validators.validate_safe_url` and `validate_safe_path`
- `safety.risk_policy` (`make_form_fill_scope`, `classify_action`, `RiskTier`)
- `ToolRegistry` (`web.search` / `fs.write_file` / `fs.read_file` when provided)
- Existing `Provider.stream()` (Gemini or FakeProvider) with strict identity redaction

Safety & privacy invariants:
- Never infers sensitive fields (`caste_category`, `religion`, `gender`,
  `disability_status`, `nationality`, `marital_status`, `medical_declaration`,
  `criminal_history`, `income_amount`, `ews_eligibility`).
- Never sends identity numbers, passwords, OTPs, bank details, or sensitive
  declarations to Gemini (`redact_for_llm()`).
- Never persists raw applicant identity details into SQLite checkpoints or logs.
- Never bypasses CAPTCHAs, OTPs, or portal restrictions; transitions cleanly to
  `GUIDE_MODE` preserving `task_id` and progress.
- Keeps form-fill approval (Tier 2), document-upload consent, payment approval,
  and final-submission approval (Tier 3) strictly separate.
- Prevents duplicate submissions by verifying existing reference before retrying.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import urlsplit

from ..commands import Command, Rejected, parse_line, quote
from ..elements import SECURE_ROLES, ElementStore
from ..providers.base import Provider
from ..safety.risk_policy import RiskTier, TaskScope, contains_sensitive_data, make_form_fill_scope
from ..safety.validators import DEFAULT_APPROVED_ROOTS, validate_safe_path, validate_safe_url
from ..tasks import TaskStore
from ..types import Message
from .contracts import ActionRequest, AuthorizationContext, CancellationToken
from .feedback import format_rich_approval_prompt
from .registry import ToolRegistry
from .tools.browser import BrowserCommandRunner
from .tools.research import TRANSPORT_FALLBACK_ERROR_CODES, WebFetchResponse
from .workflow_engine import (
    AutonomousWorkflowTracker,
    ClarificationRequest,
    ExecutionResult,
    GuideModeTransition,
    ScopedApproval,
    WorkflowGoal,
    WorkflowPlan,
    WorkflowState,
    WorkflowStep,
)

EligibilityStatus = Literal[
    "appears_eligible",
    "appears_ineligible",
    "needs_clarification",
    "cannot_verify",
]

OFFICIAL_DOMAIN_SUFFIXES: tuple[str, ...] = (".gov.in", ".nic.in", ".gov", ".ac.in", ".edu.in")

NEVER_INFER_FIELDS: frozenset[str] = frozenset(
    {
        "caste_category",
        "reservation_category",
        "religion",
        "gender",
        "disability_status",
        "nationality",
        "marital_status",
        "medical_declaration",
        "criminal_history",
        "income_amount",
        "ews_eligibility",
    }
)

NEVER_SEND_TO_GEMINI_FIELDS: frozenset[str] = frozenset(
    {
        "aadhaar",
        "aadhaar_number",
        "pan",
        "pan_number",
        "passport",
        "passport_number",
        "bank_account",
        "ifsc",
        "password",
        "passcode",
        "otp",
        "api_key",
    }
) | NEVER_INFER_FIELDS

DECLARATION_FIELD_RE = re.compile(r"\b(?:declar\w*|certif\w*|agree|terms|undertaking|consent|affirm|swear)\b", re.I)


def is_official_govt_domain(
    url: str,
    *,
    trusted_demo_domains: frozenset[str] = frozenset(),
) -> tuple[bool, str]:
    """Verify HTTPS URL belongs to an official government recruitment domain (or explicit demo fixture)."""
    safe_err = validate_safe_url(url)
    if safe_err is not None:
        return False, safe_err
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    if not host:
        return False, "missing_host"
    if trusted_demo_domains:
        for dom in trusted_demo_domains:
            base = dom.strip().lower().removeprefix("www.")
            if base and (host == base or host.endswith("." + base)):
                return True, "trusted_demo_domain"
    if any(host.endswith(suf) for suf in OFFICIAL_DOMAIN_SUFFIXES):
        return True, "official_govt_domain"
    return False, f"unofficial_domain:{host}"


@dataclass
class ApplicantProfile:
    """Strictly separated in-memory applicant profile (never persisted raw to SQLite)."""

    preferences: dict[str, Any] = field(default_factory=dict)
    education: dict[str, Any] = field(default_factory=dict)
    contact: dict[str, Any] = field(default_factory=dict)
    identity: dict[str, Any] = field(default_factory=dict)
    sensitive_declarations: dict[str, Any] = field(default_factory=dict)
    document_refs: dict[str, str] = field(default_factory=dict)
    confirmed_sensitive_fields: set[str] = field(default_factory=set)

    def set_field(
        self,
        section: Literal["preferences", "education", "contact", "identity", "sensitive_declarations", "document_refs"],
        key: str,
        value: Any,
        *,
        user_confirmed: bool = False,
        inferred: bool = False,
    ) -> None:
        k = key.strip().lower()
        if k in NEVER_INFER_FIELDS and (inferred or not user_confirmed):
            raise ValueError(f"sensitive field {k!r} cannot be inferred and requires explicit user confirmation")
        target = getattr(self, section)
        target[k] = value
        if user_confirmed and k in NEVER_INFER_FIELDS:
            self.confirmed_sensitive_fields.add(k)

    def get_value(self, key: str) -> Any:
        k = key.strip().lower()
        for sec in (self.preferences, self.education, self.contact, self.identity, self.sensitive_declarations, self.document_refs):
            if k in sec:
                return sec[k]
        return None

    def redact_for_llm(self) -> dict[str, Any]:
        """Return non-sensitive subset safe to send to Gemini (strips identity/credentials/declarations)."""
        def _clean(d: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in d.items() if k.lower() not in NEVER_SEND_TO_GEMINI_FIELDS}

        return {
            "preferences": _clean(self.preferences),
            "education": _clean(self.education),
            "document_types_available": sorted(self.document_refs.keys()),
        }

    def completion_markers(self) -> dict[str, Any]:
        """Non-sensitive field counts/names safe for checkpoint metadata."""
        return {
            "preferences_count": len(self.preferences),
            "education_count": len(self.education),
            "contact_present": bool(self.contact),
            "identity_fields_present": sorted(self.identity.keys()),
            "document_types": sorted(self.document_refs.keys()),
        }


@dataclass(frozen=True)
class RecruitmentNotification:
    job_id: str
    title: str
    organization: str
    portal_url: str
    notification_url: str
    level: Literal["central", "state"]
    state_or_location: str
    required_qualification: str
    required_subjects: tuple[str, ...] = ()
    min_age: int = 18
    max_age: int = 35
    age_cutoff_date: str = ""  # YYYY-MM-DD
    deadline: str = ""  # YYYY-MM-DD
    application_fee_inr: int = 0
    required_documents: tuple[str, ...] = ()
    requires_domicile: bool = False
    requires_category_check: bool = False
    corrigendum_note: str = ""
    official_verified: bool = False
    publication_date: str = ""
    application_start_date: str = ""
    freshness_status: Literal["current", "outdated", "incomplete", "inaccessible", "unknown"] = "current"
    evidence_by_field: dict[str, str] = field(default_factory=dict)
    source_snippets: tuple[str, ...] = ()
    notification_number: str = ""
    retrieval_method: str = "http"
    field_status: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class EligibilityRow:
    requirement: str
    official_source: str
    applicant_value: str
    status: EligibilityStatus
    uncertainty: str = ""
    evidence: str = ""
    required_clarification: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "requirement": self.requirement,
            "official_source": self.official_source,
            "applicant_value": self.applicant_value,
            "status": self.status,
            "uncertainty": self.uncertainty,
            "evidence": self.evidence,
            "required_clarification": self.required_clarification,
            "missing_info": self.required_clarification,
        }


def _parse_iso_date(raw: str) -> date | None:
    try:
        return date.fromisoformat((raw or "").strip())
    except ValueError:
        return None


def _age_on_cutoff(dob: date, cutoff: date) -> int:
    years = cutoff.year - dob.year
    if (cutoff.month, cutoff.day) < (dob.month, dob.day):
        years -= 1
    return years


def evaluate_eligibility(
    notification: RecruitmentNotification,
    profile: ApplicantProfile,
) -> tuple[EligibilityStatus, tuple[EligibilityRow, ...]]:
    """Build a strict, evidence-backed eligibility matrix (never assumes missing data)."""
    rows: list[EligibilityRow] = []

    # 1. Official source verification.
    if not notification.official_verified:
        rows.append(
            EligibilityRow(
                requirement="Official notification verification",
                official_source=notification.notification_url,
                applicant_value="n/a",
                status="cannot_verify",
                uncertainty="Notification has not been verified on an official government domain.",
                evidence="unverified_source",
            )
        )
    else:
        rows.append(
            EligibilityRow(
                requirement="Official notification verification",
                official_source=notification.notification_url,
                applicant_value="verified",
                status="appears_eligible",
                evidence="official_domain_verified",
            )
        )

    # 2. Educational qualification.
    user_qual = str(profile.education.get("qualification") or "").strip()
    if not user_qual:
        rows.append(
            EligibilityRow(
                requirement=f"Education: {notification.required_qualification}",
                official_source=notification.notification_url,
                applicant_value="(missing)",
                status="needs_clarification",
                uncertainty="Educational qualification not provided.",
                required_clarification="qualification",
            )
        )
    else:
        req_low = notification.required_qualification.lower()
        q_low = user_qual.lower()
        match = req_low in q_low or q_low in req_low or (
            any(tok in req_low for tok in ("graduate", "bachelor", "degree"))
            and any(tok in q_low for tok in ("b.tech", "btech", "b.sc", "bsc", "b.a", "ba", "b.com", "bcom", "bachelor", "graduate", "degree", "m.tech", "m.sc"))
        )
        rows.append(
            EligibilityRow(
                requirement=f"Education: {notification.required_qualification}",
                official_source=notification.notification_url,
                applicant_value=user_qual,
                status="appears_eligible" if match else "needs_clarification",
                uncertainty="" if match else "Degree equivalence could not be confirmed automatically.",
                evidence="qualification_match" if match else "manual_equivalence_check",
                required_clarification="" if match else "qualification_equivalence",
            )
        )

    # 3. Age check using EXACT cutoff date only.
    cutoff = _parse_iso_date(notification.age_cutoff_date)
    dob = _parse_iso_date(str(profile.identity.get("date_of_birth") or ""))
    if cutoff is None:
        rows.append(
            EligibilityRow(
                requirement=f"Age limit: {notification.min_age}-{notification.max_age}",
                official_source=notification.notification_url,
                applicant_value="(redacted)" if dob else "(missing)",
                status="cannot_verify",
                uncertainty="Notification age cutoff date missing or invalid.",
            )
        )
    elif dob is None:
        rows.append(
            EligibilityRow(
                requirement=f"Age limit: {notification.min_age}-{notification.max_age} as of {notification.age_cutoff_date}",
                official_source=notification.notification_url,
                applicant_value="(missing)",
                status="needs_clarification",
                uncertainty="Exact date of birth is required to compute age on the official cutoff date.",
                required_clarification="date_of_birth",
            )
        )
    else:
        age = _age_on_cutoff(dob, cutoff)
        if notification.min_age <= age <= notification.max_age:
            rows.append(
                EligibilityRow(
                    requirement=f"Age limit: {notification.min_age}-{notification.max_age} as of {notification.age_cutoff_date}",
                    official_source=notification.notification_url,
                    applicant_value="[provided; computed on cutoff]",
                    status="appears_eligible",
                    evidence=f"age_years={age}_within_range",
                )
            )
        else:
            rows.append(
                EligibilityRow(
                    requirement=f"Age limit: {notification.min_age}-{notification.max_age} as of {notification.age_cutoff_date}",
                    official_source=notification.notification_url,
                    applicant_value="[provided; computed on cutoff]",
                    status="needs_clarification" if notification.requires_category_check else "appears_ineligible",
                    uncertainty="Age relaxation rules require user-confirmed category eligibility." if notification.requires_category_check else "",
                    evidence=f"age_years={age}_outside_general_range",
                    required_clarification="reservation_category" if notification.requires_category_check else "",
                )
            )

    # 4. Domicile / reservation only when selected notification explicitly requires them.
    if notification.requires_domicile and not profile.sensitive_declarations.get("domicile_state"):
        rows.append(
            EligibilityRow(
                requirement="State domicile requirement",
                official_source=notification.notification_url,
                applicant_value="(missing)",
                status="needs_clarification",
                uncertainty="This notification requires confirming your domicile state.",
                required_clarification="domicile_state",
            )
        )

    statuses = {r.status for r in rows}
    if "appears_ineligible" in statuses:
        overall: EligibilityStatus = "appears_ineligible"
    elif "cannot_verify" in statuses:
        overall = "cannot_verify"
    elif "needs_clarification" in statuses:
        overall = "needs_clarification"
    else:
        overall = "appears_eligible"
    return overall, tuple(rows)


@dataclass(frozen=True)
class FormField:
    """Semantically grounded form field descriptor (never coordinate-only)."""

    element_id: str
    field_key: str
    label: str
    role: str
    input_type: Literal["text", "dropdown", "radio", "checkbox", "date", "file", "captcha", "otp", "unknown"]
    page_id: str = "page_1"
    page_version: int = 1
    required: bool = True
    placeholder: str = ""
    value: str = ""
    validation_text: str = ""
    options: tuple[str, ...] = ()
    sensitivity: Literal["ordinary", "personal", "sensitive_identity", "declaration", "unsupported"] = "ordinary"


@dataclass(frozen=True)
class MappedFieldAction:
    field: FormField
    action: Literal["fill", "upload", "clarify", "guide_mode", "skip_already_filled"]
    reason: str = ""
    value: Any = None


def _classify_field_sensitivity(f: FormField) -> str:
    if f.input_type in ("captcha", "otp", "unknown"):
        return "unsupported"
    if f.input_type == "checkbox" and DECLARATION_FIELD_RE.search(f"{f.label} {f.field_key}"):
        return "declaration"
    low = f"{f.field_key} {f.label}".lower()
    if any(k in low for k in ("aadhaar", "pan", "passport", "bank", "ifsc", "caste", "reservation", "religion", "disability", "medical", "criminal", "ews", "income")):
        return "sensitive_identity"
    if any(k in low for k in ("email", "phone", "mobile", "address", "name", "dob", "birth")):
        return "personal"
    return f.sensitivity or "ordinary"


def _validate_field_value(f: FormField, value: Any) -> str | None:
    s = str(value or "").strip()
    if f.required and not s:
        return "required_value_missing"
    if f.input_type == "date" and s and _parse_iso_date(s) is None:
        return "invalid_date_format_expected_yyyy_mm_dd"
    if f.input_type in ("dropdown", "radio") and f.options and s not in f.options:
        return f"value_not_in_options:{','.join(f.options[:5])}"
    if "email" in f.field_key.lower() and s and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", s):
        return "invalid_email_format"
    if "phone" in f.field_key.lower() and s and not re.fullmatch(r"\+?\d{10,13}", s.replace(" ", "").replace("-", "")):
        return "invalid_phone_format"
    return None


def map_form_fields(
    fields: list[FormField],
    profile: ApplicantProfile,
) -> tuple[list[MappedFieldAction], list[ClarificationRequest], list[GuideModeTransition]]:
    """Deterministically map semantic form fields without inventing missing data or ticking declarations."""
    actions: list[MappedFieldAction] = []
    clarifications: list[ClarificationRequest] = []
    guides: list[GuideModeTransition] = []

    for f in fields:
        sens = _classify_field_sensitivity(f)
        if f.input_type in ("captcha", "otp"):
            actions.append(MappedFieldAction(f, "guide_mode", reason=f"{f.input_type}_manual_only"))
            guides.append(
                GuideModeTransition(
                    task_id=None,
                    blocker=f.input_type,
                    page_or_field=f"{f.page_id}:{f.label}",
                    instructions=f"Complete the {f.input_type.upper()} check on '{f.label}' manually, then say 'done'.",
                    resume_step="validate_all_fields",
                    verification_check=f"{f.input_type}_cleared_on_{f.page_id}",
                )
            )
            continue
        if f.input_type == "unknown" or sens == "unsupported":
            actions.append(MappedFieldAction(f, "guide_mode", reason="unsupported_widget"))
            guides.append(
                GuideModeTransition(
                    task_id=None,
                    blocker="unsupported_widget",
                    page_or_field=f"{f.page_id}:{f.label}",
                    instructions=f"Please complete '{f.label}' manually and confirm when finished.",
                    resume_step="validate_all_fields",
                    verification_check=f"field_nonempty:{f.element_id}",
                )
            )
            continue
        if sens == "declaration":
            actions.append(MappedFieldAction(f, "guide_mode", reason="human_declaration_never_auto_ticked"))
            guides.append(
                GuideModeTransition(
                    task_id=None,
                    blocker="human_declaration",
                    page_or_field=f"{f.page_id}:{f.label}",
                    instructions=f"Read and manually tick the legal declaration '{f.label}' yourself if you agree.",
                    resume_step="show_application_preview",
                    verification_check=f"declaration_checked:{f.element_id}",
                )
            )
            continue

        val = profile.get_value(f.field_key)
        if f.input_type == "file":
            if not val:
                actions.append(MappedFieldAction(f, "clarify", reason="missing_document"))
                clarifications.append(
                    ClarificationRequest(
                        field_name=f.field_key,
                        question=f"Please select the file path for '{f.label}'.",
                        reason="Required document upload has not been selected.",
                        sensitive=True,
                    )
                )
            else:
                actions.append(MappedFieldAction(f, "upload", reason="document_selected", value=str(val)))
            continue

        if f.value and val is not None and str(f.value).strip() == str(val).strip():
            actions.append(MappedFieldAction(f, "skip_already_filled", reason="verified_existing_value", value=val))
            continue

        if val is None or not str(val).strip():
            actions.append(MappedFieldAction(f, "clarify", reason="missing_value"))
            clarifications.append(
                ClarificationRequest(
                    field_name=f.field_key,
                    question=f"Please provide '{f.label}'.",
                    reason=(
                        f"Required sensitive field '{f.label}' must be provided explicitly by you."
                        if sens == "sensitive_identity"
                        else f"Required application field '{f.label}' is missing."
                    ),
                    sensitive=(sens == "sensitive_identity"),
                    options=f.options,
                )
            )
            continue

        verr = _validate_field_value(f, val)
        if verr is not None:
            actions.append(MappedFieldAction(f, "clarify", reason=verr))
            clarifications.append(
                ClarificationRequest(
                    field_name=f.field_key,
                    question=f"Please correct '{f.label}' ({verr}).",
                    reason=f"Validation failed locally: {verr}",
                    sensitive=(sens == "sensitive_identity"),
                    options=f.options,
                )
            )
            continue
        actions.append(MappedFieldAction(f, "fill", reason="validated_profile_value", value=val))

    return actions, clarifications, guides


class JobPortalBackend(Protocol):
    """Pluggable official recruitment portal backend (mocked in offline demo/tests)."""

    def search_notifications(self, preferences: dict[str, Any]) -> list[RecruitmentNotification]: ...

    def inspect_form(self, job_id: str) -> list[FormField]: ...

    def fill_field(self, job_id: str, element_id: str, value: Any, *, expected_page_version: int) -> tuple[bool, str]: ...

    def upload_document(self, job_id: str, element_id: str, file_path: str) -> tuple[bool, str]: ...

    def get_field_value(self, job_id: str, element_id: str) -> str: ...

    def pay_fee(self, job_id: str, amount_inr: int) -> tuple[bool, str]: ...

    def lookup_existing_submission(self, job_id: str) -> str: ...

    def submit_application(self, job_id: str) -> tuple[bool, str]: ...


class OfficialDiscoveryReport:
    """Structured result from read-only official recruitment portal discovery."""

    def __init__(
        self,
        *,
        queries_run: list[str],
        verified_notifications: list[RecruitmentNotification],
        incomplete_notifications: list[RecruitmentNotification],
        outdated_notifications: list[RecruitmentNotification],
        rejected_unofficial: list[dict[str, str]],
        inaccessible_notifications: list[dict[str, Any]],
        search_error_code: str = "",
        search_error_message: str = "",
        guide_blockers: list[dict[str, Any]] | None = None,
        pdf_notifications: list[dict[str, Any]] | None = None,
        browser_fallback_events: list[dict[str, Any]] | None = None,
    ) -> None:
        self.queries_run = queries_run
        self.verified_notifications = verified_notifications
        self.incomplete_notifications = incomplete_notifications
        self.outdated_notifications = outdated_notifications
        self.rejected_unofficial = rejected_unofficial
        self.inaccessible_notifications = inaccessible_notifications
        self.search_error_code = search_error_code
        self.search_error_message = search_error_message
        self.guide_blockers = list(guide_blockers or [])
        self.pdf_notifications = list(pdf_notifications or [])
        self.browser_fallback_events = list(browser_fallback_events or [])

    def to_dict(self) -> dict[str, Any]:
        return {
            "queries_run": list(self.queries_run),
            "verified_count": len(self.verified_notifications),
            "incomplete_count": len(self.incomplete_notifications),
            "outdated_count": len(self.outdated_notifications),
            "rejected_unofficial_count": len(self.rejected_unofficial),
            "inaccessible_count": len(self.inaccessible_notifications),
            "pdf_count": len(self.pdf_notifications),
            "guide_blocker_count": len(self.guide_blockers),
            "browser_fallback_count": len(self.browser_fallback_events),
            "rejected_unofficial": list(self.rejected_unofficial),
            "inaccessible_notifications": list(self.inaccessible_notifications),
            "pdf_notifications": list(self.pdf_notifications),
            "guide_blockers": list(self.guide_blockers),
            "browser_fallback_events": list(self.browser_fallback_events),
            "search_error_code": self.search_error_code,
            "search_error_message": self.search_error_message,
        }


@dataclass(frozen=True)
class BrowserFetchResult:
    """Structured result from `BrowserBackedRecruitmentFetcher` (no private browser APIs)."""

    response: WebFetchResponse
    links: tuple[str, ...] = ()
    table_id: str = ""
    content_seq: int = -1
    content_gen: int = 0
    regrounded: bool = False
    task_id: int | None = None
    session_id: str = ""
    title: str = ""
    tab_reused: bool = False
    browser_ref: Any = None
    clarification_question: str = ""
    tab_enumeration_limited: bool = False
    limitation_note: str = ""


_BROWSER_GATE_RE = re.compile(
    r"\b(?:captcha|verify you are human|are you a robot|cloudflare turnstile|"
    r"enter (?:the )?otp|one[- ]time password|two[- ]factor|2fa)\b",
    re.I,
)
_REF_NO_RE = re.compile(
    r"(?:advt\.?\s*no\.?|advertisement\s*no\.?|notification\s*no\.?|ref(?:erence)?\s*no\.?)\s*[:\-]?\s*([A-Z0-9][A-Z0-9/\-._]{2,40})",
    re.I,
)
_DEPT_RE = re.compile(
    r"\b((?:ministry|department|directorate|commission|board)\s+of\s+[A-Za-z][A-Za-z &,\-]{2,60}|"
    r"staff selection commission|union public service commission|public enterprises selection board)",
    re.I,
)
_REQUIRED_DOC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("degree_certificate", re.compile(r"\b(?:degree|graduation)\s+certificate\b", re.I)),
    ("marksheet", re.compile(r"\bmark\s*sheet\b", re.I)),
    ("photograph", re.compile(r"\b(?:passport[- ]size\s+)?photo(?:graph)?\b", re.I)),
    ("signature", re.compile(r"\bsignature\b", re.I)),
    ("id_proof", re.compile(r"\b(?:photo\s+)?id\s+proof\b", re.I)),
    ("category_certificate", re.compile(r"\b(?:caste|category|ews)\s+certificate\b", re.I)),
    ("domicile_certificate", re.compile(r"\bdomicile\s+certificate\b", re.I)),
)
_OFFICIAL_URL_IN_TEXT_RE = re.compile(r"https://[A-Za-z0-9._\-]+(?:/[^\s<>\"')\].,;]*)?")


class BrowserBackedRecruitmentFetcher:
    """Read-only official portal fetcher reusing Freefall's `BrowserCommandRunner` & `ElementStore`."""

    def __init__(
        self,
        *,
        runner: BrowserCommandRunner,
        element_store: ElementStore | None,
        bundle_id: str = "com.brave.Browser",
        window_id: str = "",
        pid: int | None = None,
        mode: str = "background",
        trusted_demo_domains: frozenset[str] = frozenset(),
        expected_session_id: str = "",
        max_reground_retries: int = 1,
        nav_observe_timeout_s: float = 8.0,
        nav_poll_interval_s: float = 0.05,
        context_resolver: Any = None,
    ) -> None:
        self._runner = runner
        self._element_store = element_store
        self._bundle_id = bundle_id
        self._window_id = window_id
        self._pid = pid
        self._mode = mode
        self._trusted_demo_domains = frozenset(trusted_demo_domains)
        self._expected_session_id = expected_session_id
        self._max_reground_retries = max(0, min(2, int(max_reground_retries)))
        self._nav_observe_timeout_s = max(0.05, float(nav_observe_timeout_s))
        self._nav_poll_interval_s = max(0.01, min(0.5, float(nav_poll_interval_s)))
        self._context_resolver = context_resolver

    def _extract_accessible_content(self) -> tuple[str, tuple[str, ...], str, int, int]:
        if self._element_store is None:
            return "", (), "", -1, 0
        snap = self._element_store.snapshot()
        if snap is None:
            return "", (), "", int(getattr(self._element_store, "content_seq", -1)), int(getattr(self._element_store, "content_gen", 0))
        lines: list[str] = []
        links: list[str] = []
        seen_links: set[str] = set()
        for el in snap.elements.values():
            if not isinstance(el, dict):
                continue
            role = str(el.get("role") or "")
            if role in SECURE_ROLES:
                continue
            for key in ("title", "label", "description", "value", "text"):
                val = str(el.get(key) or "").strip()
                if val and val not in lines:
                    lines.append(val[:400])
                for m in _OFFICIAL_URL_IN_TEXT_RE.finditer(val):
                    cand = m.group(0)
                    if cand not in seen_links and is_official_govt_domain(cand, trusted_demo_domains=self._trusted_demo_domains)[0]:
                        seen_links.add(cand)
                        links.append(cand)
            for lkey in ("url", "href"):
                lval = str(el.get(lkey) or "").strip()
                if lval and lval not in seen_links and is_official_govt_domain(lval, trusted_demo_domains=self._trusted_demo_domains)[0]:
                    seen_links.add(lval)
                    links.append(lval)
        return (
            "\n".join(lines)[:20_000],
            tuple(links[:25]),
            snap.table,
            int(getattr(self._element_store, "content_seq", snap.frame_seq)),
            int(getattr(self._element_store, "content_gen", 0)),
        )

    async def fetch_official_page_detailed(
        self,
        url: str,
        *,
        cancel: CancellationToken | None = None,
        task_id: int | None = None,
    ) -> BrowserFetchResult:
        tok = cancel or CancellationToken()
        tok.check()
        safe_err = validate_safe_url(url)
        if safe_err is not None:
            return BrowserFetchResult(
                response=WebFetchResponse(ok=False, final_url=url, error_code="unsafe_url", message=safe_err),
                task_id=task_id,
                session_id=self._expected_session_id,
            )
        ok_dom, why_dom = is_official_govt_domain(url, trusted_demo_domains=self._trusted_demo_domains)
        if not ok_dom:
            return BrowserFetchResult(
                response=WebFetchResponse(ok=False, final_url=url, error_code="unofficial_domain", message=why_dom),
                task_id=task_id,
                session_id=self._expected_session_id,
            )
        if not self._runner.enabled:
            return BrowserFetchResult(
                response=WebFetchResponse(
                    ok=False,
                    final_url=url,
                    error_code="browser_runner_disabled",
                    message="browser command runner is disabled",
                ),
                task_id=task_id,
                session_id=self._expected_session_id,
            )
        # Part 2: Check BrowserContextResolver BEFORE opening any URL to reuse an
        # already-open verified official tab and prevent duplicate navigation.
        if self._context_resolver is not None:
            res_tab = await self._context_resolver.resolve(
                target_url=url,
                require_official=True,
                task_id=task_id,
                session_id=self._expected_session_id,
                bundle_id=self._bundle_id,
            )
            if res_tab.decision == "refuse_inactive_space":
                return BrowserFetchResult(
                    response=WebFetchResponse(
                        ok=False,
                        final_url=url,
                        error_code="inactive_space_or_unknown_visibility",
                        message=res_tab.clarification_question or "matching official tab is on an inactive Desktop Space",
                    ),
                    task_id=task_id,
                    session_id=self._expected_session_id,
                    clarification_question=res_tab.clarification_question,
                    tab_enumeration_limited=res_tab.tab_enumeration_limited,
                    limitation_note=res_tab.limitation_note,
                )
            if res_tab.decision == "disambiguate":
                return BrowserFetchResult(
                    response=WebFetchResponse(
                        ok=False,
                        final_url=url,
                        error_code="tab_disambiguation_required",
                        message=res_tab.clarification_question or "multiple matching official tabs are open",
                    ),
                    task_id=task_id,
                    session_id=self._expected_session_id,
                    clarification_question=res_tab.clarification_question,
                    tab_enumeration_limited=res_tab.tab_enumeration_limited,
                    limitation_note=res_tab.limitation_note,
                )
            if res_tab.decision == "reuse_tab" and res_tab.selected is not None and res_tab.browser_ref is not None:
                ok_ref, _why_ref = await self._context_resolver.revalidate_browser_ref(
                    res_tab.browser_ref,
                    expected_task_id=task_id,
                    expected_session_id=self._expected_session_id,
                    require_official=True,
                )
                if ok_ref:
                    reused_url = res_tab.selected.normalized_url or url
                    r_text, r_links, r_table, r_seq, r_gen = self._extract_accessible_content()
                    min_gen = int(res_tab.browser_ref.last_verified_content_gen or 0)
                    gen_fresh = self._element_store is None or (r_gen > 0 and r_gen >= min_gen)
                    if r_text.strip() and gen_fresh and not _BROWSER_GATE_RE.search(r_text[:8000]):
                        return BrowserFetchResult(
                            response=WebFetchResponse(
                                ok=True,
                                status_code=200,
                                final_url=reused_url,
                                content_type="text/plain",
                                body=r_text.encode("utf-8"),
                            ),
                            links=r_links,
                            table_id=r_table,
                            content_seq=r_seq,
                            content_gen=r_gen,
                            regrounded=False,
                            task_id=task_id,
                            session_id=self._expected_session_id,
                            title=res_tab.selected.title[:200],
                            tab_reused=True,
                            browser_ref=res_tab.browser_ref,
                            tab_enumeration_limited=res_tab.tab_enumeration_limited,
                            limitation_note=res_tab.limitation_note,
                        )
                    if r_text.strip() and gen_fresh and _BROWSER_GATE_RE.search(r_text[:8000]):
                        gm = _BROWSER_GATE_RE.search(r_text[:8000])
                        blocker = "otp" if gm and any(k in gm.group(0).lower() for k in ("otp", "password", "2fa")) else "captcha"
                        return BrowserFetchResult(
                            response=WebFetchResponse(
                                ok=False,
                                final_url=reused_url,
                                error_code="guide_mode_required",
                                message=f"{blocker}: official portal requires manual verification; stopped without bypassing",
                            ),
                            links=r_links,
                            table_id=r_table,
                            content_seq=r_seq,
                            content_gen=r_gen,
                            task_id=task_id,
                            session_id=self._expected_session_id,
                            title=res_tab.selected.title[:200],
                            tab_reused=True,
                            browser_ref=res_tab.browser_ref,
                            tab_enumeration_limited=res_tab.tab_enumeration_limited,
                            limitation_note=res_tab.limitation_note,
                        )

        parsed = parse_line(f"open {quote(url)}")
        if not isinstance(parsed, Command) or parsed.verb != "open":
            reason = parsed.reason if isinstance(parsed, Rejected) else "failed to parse open command"
            return BrowserFetchResult(
                response=WebFetchResponse(ok=False, final_url=url, error_code="invalid_command", message=reason),
                task_id=task_id,
                session_id=self._expected_session_id,
            )

        pre_meta = await self._runner.current_page_meta(bundle_id=self._bundle_id, window_id=self._window_id)
        pre_url = str(pre_meta.get("url") or "").strip() if isinstance(pre_meta, dict) else ""
        pre_gen = int(getattr(self._element_store, "content_gen", 0)) if self._element_store is not None else 0
        expected_host = (urlsplit(url).hostname or "").lower().removeprefix("www.")
        regrounded = False
        outcome = None
        for attempt in range(self._max_reground_retries + 1):
            tok.check()
            outcome = await self._runner.execute_command(
                command=parsed,
                bundle_id=self._bundle_id,
                window_id=self._window_id,
                pid=self._pid,
                mode=self._mode,
                confirmed=False,  # Tier-0 read-only official discovery never prompts repeatedly.
                cancel=tok,
            )
            if outcome.ok:
                break
            err_low = (outcome.error or "").lower()
            if attempt < self._max_reground_retries and any(tok_s in err_low for tok_s in ("stale_target", "stale_frame", "page_changed")):
                await self._runner.current_page_meta(bundle_id=self._bundle_id, window_id=self._window_id)
                regrounded = True
                continue
            return BrowserFetchResult(
                response=WebFetchResponse(
                    ok=False,
                    final_url=url,
                    error_code=(outcome.error.split(":", 1)[0].strip() or "browser_navigation_failed"),
                    message=outcome.error or "browser navigation failed",
                ),
                regrounded=regrounded,
                task_id=task_id,
                session_id=self._expected_session_id,
            )

        assert outcome is not None
        final_url, meta, obs_err, obs_msg = await self._await_fresh_navigation(
            target_url=url,
            expected_host=expected_host,
            pre_url=pre_url,
            pre_gen=pre_gen,
            outcome_url=str(outcome.current_url or outcome.observed.get("url") or "").strip(),
            cancel=tok,
        )
        if obs_err:
            t_id = ""
            c_seq = -1
            c_gen = pre_gen
            if self._element_store is not None:
                snap_now = self._element_store.snapshot()
                t_id = snap_now.table if snap_now is not None else ""
                c_seq = int(getattr(self._element_store, "content_seq", -1))
                c_gen = int(getattr(self._element_store, "content_gen", 0))
            return BrowserFetchResult(
                response=WebFetchResponse(
                    ok=False,
                    final_url=final_url if obs_err == "stale_accessibility_snapshot" else url,
                    error_code=obs_err,
                    message=obs_msg,
                ),
                table_id=t_id,
                content_seq=c_seq,
                content_gen=c_gen,
                regrounded=regrounded,
                task_id=task_id,
                session_id=self._expected_session_id,
                title=str(outcome.page_title or (meta.get("title") if isinstance(meta, dict) else "") or "")[:200],
            )
        final_safe = validate_safe_url(final_url)
        if final_safe is not None:
            return BrowserFetchResult(
                response=WebFetchResponse(ok=False, final_url=final_url, error_code="unsafe_redirect", message=final_safe),
                regrounded=regrounded,
                task_id=task_id,
                session_id=self._expected_session_id,
            )
        ok_final, why_final = is_official_govt_domain(final_url, trusted_demo_domains=self._trusted_demo_domains)
        if not ok_final:
            return BrowserFetchResult(
                response=WebFetchResponse(
                    ok=False,
                    final_url=final_url,
                    error_code="unofficial_redirect",
                    message=why_final,
                ),
                regrounded=regrounded,
                task_id=task_id,
                session_id=self._expected_session_id,
            )

        text, links, table_id, c_seq, c_gen = self._extract_accessible_content()
        title = str(outcome.page_title or (meta.get("title") if isinstance(meta, dict) else "") or "")[:200]
        if self._element_store is not None and c_gen <= pre_gen:
            return BrowserFetchResult(
                response=WebFetchResponse(
                    ok=False,
                    final_url=final_url,
                    error_code="stale_accessibility_snapshot",
                    message="accessibility table did not refresh after navigation; refusing stale or title-only content",
                ),
                table_id=table_id,
                content_seq=c_seq,
                content_gen=c_gen,
                regrounded=regrounded,
                task_id=task_id,
                session_id=self._expected_session_id,
                title=title,
            )
        if not text.strip():
            return BrowserFetchResult(
                response=WebFetchResponse(
                    ok=False,
                    final_url=final_url,
                    error_code="empty_accessible_content",
                    message="accessible page content was empty; refusing to rely on browser title alone",
                ),
                table_id=table_id,
                content_seq=c_seq,
                content_gen=c_gen,
                regrounded=regrounded,
                task_id=task_id,
                session_id=self._expected_session_id,
                title=title,
            )
        gate_m = _BROWSER_GATE_RE.search(text[:8000])
        if gate_m:
            blocker = "otp" if "otp" in gate_m.group(0).lower() or "password" in gate_m.group(0).lower() or "2fa" in gate_m.group(0).lower() else "captcha"
            return BrowserFetchResult(
                response=WebFetchResponse(
                    ok=False,
                    final_url=final_url,
                    error_code="guide_mode_required",
                    message=f"{blocker}: official portal requires manual verification; stopped without bypassing",
                ),
                links=links,
                table_id=table_id,
                content_seq=c_seq,
                content_gen=c_gen,
                regrounded=regrounded,
                task_id=task_id,
                session_id=self._expected_session_id,
                title=title,
            )
        return BrowserFetchResult(
            response=WebFetchResponse(
                ok=True,
                status_code=200,
                final_url=final_url,
                content_type="text/plain",
                body=text.encode("utf-8"),
                redirects=(final_url,) if final_url != url else (),
            ),
            links=links,
            table_id=table_id,
            content_seq=c_seq,
            content_gen=c_gen,
            regrounded=regrounded,
            task_id=task_id,
            session_id=self._expected_session_id,
            title=title,
        )

    async def _await_fresh_navigation(
        self,
        *,
        target_url: str,
        expected_host: str,
        pre_url: str,
        pre_gen: int,
        outcome_url: str,
        cancel: CancellationToken,
    ) -> tuple[str, dict[str, Any], str, str]:
        """Wait (event-driven + bounded poll) for genuine post-navigation URL & AX update.

        Prevents treating a pre-navigation tab URL (e.g. previously open `chatgpt.com`)
        as an external redirect when `execute_command(open ...)` returns before the
        browser updates its URL and accessibility table.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._nav_observe_timeout_s
        last_meta: dict[str, Any] = {}
        last_url = ""
        url_changed_ever = False
        gen_advanced_ever = False
        wrong_window_seen = False

        while True:
            cancel.check()
            meta_raw = await self._runner.current_page_meta(bundle_id=self._bundle_id, window_id=self._window_id)
            meta = meta_raw if isinstance(meta_raw, dict) else {}
            last_meta = meta

            # Verify window/PID identity whenever the runner reports it (never accept another window).
            meta_wid = meta.get("window_id")
            meta_pid = meta.get("pid")
            win_mismatch = bool(meta_wid and self._window_id and str(meta_wid) != self._window_id)
            pid_mismatch = (
                meta_pid is not None
                and self._pid is not None
                and int(meta_pid) != int(self._pid)
            )
            if win_mismatch or pid_mismatch:
                wrong_window_seen = True
            else:
                cur_url = str(meta.get("url") or "").strip()
                if not cur_url and outcome_url and (not pre_url or outcome_url != pre_url):
                    cur_url = outcome_url
                cur_gen = int(getattr(self._element_store, "content_gen", 0)) if self._element_store is not None else (pre_gen + 1)
                gen_advanced = (self._element_store is None) or (cur_gen > pre_gen)
                if gen_advanced:
                    gen_advanced_ever = True

                # Accept URL as fresh if it differs from pre_url, OR if already on exact target host/path with bumped gen.
                cur_host = (urlsplit(cur_url).hostname or "").lower().removeprefix("www.") if cur_url else ""
                url_is_fresh = bool(cur_url) and (
                    cur_url != pre_url
                    or (pre_url == target_url and cur_host == expected_host and gen_advanced)
                )
                if url_is_fresh:
                    url_changed_ever = True
                    last_url = cur_url
                    if gen_advanced:
                        return cur_url, meta, "", ""
                elif cur_url:
                    last_url = cur_url

            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            wait_s = min(remaining, self._nav_poll_interval_s)
            replaced_ev = getattr(self._element_store, "_replaced", None)
            if replaced_ev is not None:
                replaced_ev.clear()
                with suppress(TimeoutError):
                    async with asyncio.timeout(wait_s):
                        await replaced_ev.wait()
            else:
                await asyncio.sleep(wait_s)

        if wrong_window_seen and not url_changed_ever:
            return (
                last_url,
                last_meta,
                "window_identity_mismatch",
                "observed page snapshot belonged to a different browser window or PID",
            )
        if url_changed_ever and not gen_advanced_ever:
            return (
                last_url,
                last_meta,
                "stale_accessibility_snapshot",
                "observed URL changed but accessibility content_gen did not advance",
            )
        if gen_advanced_ever and not url_changed_ever:
            return (
                "",
                last_meta,
                "missing_final_url",
                "accessibility content_gen advanced without a verified destination URL",
            )
        return (
            "",
            last_meta,
            "navigation_observation_timeout",
            f"browser did not expose a fresh URL and accessibility snapshot within {self._nav_observe_timeout_s:.1f}s",
        )

    async def fetch_official_page(
        self,
        url: str,
        *,
        cancel: CancellationToken | None = None,
        task_id: int | None = None,
    ) -> WebFetchResponse:
        return (await self.fetch_official_page_detailed(url, cancel=cancel, task_id=task_id)).response


async def extract_official_pdf_notification(
    path: Path,
    *,
    source_url: str,
    registry: ToolRegistry,
    approved_roots: tuple[Path, ...] = DEFAULT_APPROVED_ROOTS,
    trusted_demo_domains: frozenset[str] = frozenset(),
    level_hint: Literal["central", "state"] = "central",
    state_hint: str = "",
    today: date | None = None,
    token: CancellationToken | None = None,
) -> dict[str, Any]:
    """Extract an official recruitment PDF via existing `doc.extract_text` (no OCR, preserves original)."""
    ok_dom, why_dom = is_official_govt_domain(source_url, trusted_demo_domains=trusted_demo_domains)
    if not ok_dom:
        return {"ok": False, "error_code": "unofficial_domain", "message": why_dom}
    p = Path(path).expanduser().resolve()
    perr = validate_safe_path(str(p), approved_roots=approved_roots)
    if perr is not None:
        return {"ok": False, "error_code": "unsafe_path", "message": perr}
    res = await registry.dispatch(
        ActionRequest(
            tool_id="doc.extract_text",
            arguments={"path": str(p)},
            auth=AuthorizationContext(mode="background", dry_run=False),
        ),
        token=token or CancellationToken(),
    )
    out = res.output if isinstance(res.output, dict) else {}
    if not res.ok or not out.get("ok"):
        err_code = str(out.get("error_code") or (res.error.code if res.error else "pdf_extract_failed"))
        err_msg = str(out.get("message") or (res.error.message if res.error else "PDF extraction failed"))
        return {"ok": False, "error_code": err_code, "message": err_msg, "source_url": source_url}
    text = str(out.get("text") or "")
    digest = hashlib.sha256(source_url.encode("utf-8")).hexdigest()[:8].upper()
    note = _parse_notification_from_text(
        job_id=f"PDF-{digest}",
        url=source_url,
        title=p.stem.replace("_", " "),
        text=text,
        level_hint=level_hint,
        state_hint=state_hint,
        today=today or date.today(),
        retrieval_method="pdf_local",
    )
    return {
        "ok": True,
        "notification": note,
        "original_sha256": str(out.get("original_sha256") or ""),
        "page_count": int(out.get("page_count") or 0),
        "backend": str(out.get("backend") or "doc.extract_text"),
    }


_ISO_DATE_RE = re.compile(r"\b(20\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b")
_DMY_DATE_RE = re.compile(r"\b(0?[1-9]|[12]\d|3[01])[/\-.](0?[1-9]|1[0-2])[/\-.](20\d{2})\b")
_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10, "october": 10,
    "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_TEXT_DATE_RE = re.compile(
    r"\b(0?[1-9]|[12]\d|3[01])\s+(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)[,\s]+(20\d{2})\b",
    re.I,
)
_DEADLINE_CUE_RE = re.compile(
    r"(?:last\s+date|closing\s+date|deadline|apply\s+(?:before|by|till|upto|up\s+to)|submission\s+ends?)",
    re.I,
)
_PUB_DATE_CUE_RE = re.compile(r"(?:published|notification\s+date|release\s+date|date\s+of\s+issue|dated)", re.I)
_START_DATE_CUE_RE = re.compile(r"(?:start(?:s|ing)?\s+date|commenc\w+|opening\s+date|apply\s+from)", re.I)
_FEE_RE = re.compile(r"(?:application\s+fee|fee)[^.\n]{0,30}?(?:₹|rs\.?|inr)\s*([\d,]{1,6})", re.I)
_AGE_RANGE_RE = re.compile(r"\bage(?:\s+limit)?[^.\n]{0,30}?(\d{2})\s*(?:to|-|–)\s*(\d{2})\s*(?:years?|yrs?)", re.I)
_QUAL_EVIDENCE_RE = re.compile(
    r"([^.\n]{0,60}\b(?:b\.?tech|b\.?sc|b\.?com|b\.?a\b|m\.?tech|m\.?sc|graduate|bachelor|degree|diploma|intermediate|10th|12th|matriculation|sslc)\b[^.\n]{0,60})",
    re.I,
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S | re.I)


def _extract_first_date_near(text: str, cue_re: re.Pattern[str]) -> tuple[str, str]:
    for m in cue_re.finditer(text):
        window = text[m.start() : min(len(text), m.end() + 80)]
        im = _ISO_DATE_RE.search(window)
        if im:
            raw = im.group(0)
            if _parse_iso_date(raw) is not None:
                return raw, " ".join(window[:120].split())
        dm = _DMY_DATE_RE.search(window)
        if dm:
            d, mo, y = int(dm.group(1)), int(dm.group(2)), int(dm.group(3))
            try:
                return date(y, mo, d).isoformat(), " ".join(window[:120].split())
            except ValueError:
                pass
        tm = _TEXT_DATE_RE.search(window)
        if tm:
            d, mo_s, y = int(tm.group(1)), tm.group(2).lower(), int(tm.group(3))
            mo = _MONTH_MAP.get(mo_s, 0)
            if mo:
                try:
                    return date(y, mo, d).isoformat(), " ".join(window[:120].split())
                except ValueError:
                    pass
    return "", ""


def _parse_notification_from_text(
    *,
    job_id: str,
    url: str,
    title: str,
    text: str,
    level_hint: Literal["central", "state"],
    state_hint: str,
    today: date,
    retrieval_method: str = "http",
    extra_links: tuple[str, ...] = (),
    trusted_demo_domains: frozenset[str] = frozenset(),
) -> RecruitmentNotification:
    evidence: dict[str, str] = {}
    deadline, dl_ev = _extract_first_date_near(text, _DEADLINE_CUE_RE)
    if deadline:
        evidence["deadline"] = dl_ev
    pub_date, pub_ev = _extract_first_date_near(text, _PUB_DATE_CUE_RE)
    if pub_date:
        evidence["publication_date"] = pub_ev
    start_date, start_ev = _extract_first_date_near(text, _START_DATE_CUE_RE)
    if start_date:
        evidence["application_start_date"] = start_ev

    notif_no = ""
    rm = _REF_NO_RE.search(text)
    if rm:
        notif_no = rm.group(1).strip().rstrip(".,;:")[:50]
        evidence["notification_number"] = " ".join(rm.group(0).split())[:120]

    dept = ""
    dm = _DEPT_RE.search(text)
    if dm:
        dept = " ".join(dm.group(1).split())[:120]
        evidence["department"] = dept

    req_docs: list[str] = []
    for doc_key, doc_re in _REQUIRED_DOC_PATTERNS:
        doc_m = doc_re.search(text)
        if doc_m:
            req_docs.append(doc_key)
            evidence[f"document:{doc_key}"] = " ".join(doc_m.group(0).split())[:80]

    apply_url = url
    for cand in list(extra_links) + [m.group(0) for m in _OFFICIAL_URL_IN_TEXT_RE.finditer(text)]:
        if any(tok in cand.lower() for tok in ("apply", "portal", "register", "online")) and is_official_govt_domain(
            cand, trusted_demo_domains=trusted_demo_domains
        )[0]:
            apply_url = cand
            evidence["official_application_url"] = cand
            break

    fee_inr = 0
    fee_found = False
    fm = _FEE_RE.search(text)
    if fm:
        try:
            fee_inr = int(fm.group(1).replace(",", ""))
            fee_found = True
            evidence["application_fee_inr"] = " ".join(fm.group(0).split())[:120]
        except ValueError:
            fee_inr = 0

    min_age, max_age = 18, 35
    age_found = False
    am = _AGE_RANGE_RE.search(text)
    if am:
        lo, hi = int(am.group(1)), int(am.group(2))
        if 14 <= lo <= hi <= 70:
            min_age, max_age = lo, hi
            age_found = True
            evidence["age_limit"] = " ".join(am.group(0).split())[:120]

    age_cutoff, cutoff_ev = _extract_first_date_near(
        text,
        re.compile(r"(?:age\s+(?:limit\s+)?(?:as\s+on|as\s+of|cutoff)|reckon\w*\s+as\s+on)", re.I),
    )
    if age_cutoff:
        evidence["age_cutoff_date"] = cutoff_ev

    qual = ""
    qm = _QUAL_EVIDENCE_RE.search(text)
    if qm:
        qual = " ".join(qm.group(1).split())[:120]
        evidence["required_qualification"] = qual

    dl_parsed = _parse_iso_date(deadline) if deadline else None
    pub_parsed = _parse_iso_date(pub_date) if pub_date else None
    start_parsed = _parse_iso_date(start_date) if start_date else None
    date_order_ok = True
    if dl_parsed is not None and pub_parsed is not None and dl_parsed < pub_parsed:
        date_order_ok = False
    if dl_parsed is not None and start_parsed is not None and dl_parsed < start_parsed:
        date_order_ok = False
    if not date_order_ok:
        evidence["date_validation"] = "deadline_before_publication_or_start"
    if dl_parsed is not None and dl_parsed < today:
        freshness: Literal["current", "outdated", "incomplete", "inaccessible", "unknown"] = "outdated"
    elif not date_order_ok or not deadline or not qual or not age_found:
        freshness = "incomplete"
    else:
        freshness = "current"

    title_raw = (title or "").strip()
    title_verified = bool(title_raw) and title_raw.lower() != "official recruitment notice"
    if title_verified:
        evidence["title"] = title_raw[:160]
    host = (urlsplit(url).hostname or "").lower()
    org = dept or host.removeprefix("www.") or "Official Portal"
    snippet = " ".join(text.split())[:320]
    evidence["official_url"] = url
    field_status = {
        "title": "verified" if title_verified else "unknown",
        "department": "verified" if dept else "unknown",
        "notification_number": "verified" if notif_no else "unknown",
        "publication_date": "verified" if pub_date else "unknown",
        "application_start_date": "verified" if start_date else "unknown",
        "deadline": "verified" if deadline else "unknown",
        "required_qualification": "verified" if qual else "unknown",
        "age_limit": "verified" if age_found else "unknown",
        "age_cutoff_date": "verified" if age_cutoff else "unknown",
        "application_fee_inr": "verified" if fee_found else "unknown",
        "required_documents": "verified" if req_docs else "unknown",
        "official_application_url": "verified" if apply_url else "unknown",
    }
    return RecruitmentNotification(
        job_id=job_id,
        title=(title_raw if title_verified else "unknown")[:160],
        organization=org,
        portal_url=apply_url,
        notification_url=url,
        level=level_hint,
        state_or_location=state_hint or ("All India" if level_hint == "central" else ""),
        required_qualification=qual,
        min_age=min_age,
        max_age=max_age,
        age_cutoff_date=age_cutoff,
        deadline=deadline,
        application_fee_inr=fee_inr,
        required_documents=tuple(req_docs),
        official_verified=True,
        publication_date=pub_date,
        application_start_date=start_date,
        freshness_status=freshness,
        evidence_by_field=evidence,
        source_snippets=(snippet,) if snippet else (),
        notification_number=notif_no,
        retrieval_method=retrieval_method,
        field_status=field_status,
    )


def is_pdf_notification_url(url: str) -> bool:
    """Return True if an official URL points to a PDF notification (requires approval before download)."""
    if not url:
        return False
    try:
        path = urlsplit(url).path.lower()
    except ValueError:
        return False
    return path.endswith(".pdf")


def _sibling_official_link(
    anchor_el: dict[str, Any],
    elements: dict[int, dict[str, Any]],
    *,
    trusted_demo_domains: frozenset[str],
) -> str:
    """Find an official structured `AXLink` URL vertically aligned with an `AXRow`/`AXGroup`."""
    ay = anchor_el.get("y")
    ah = anchor_el.get("h")
    if not isinstance(ay, int) or not isinstance(ah, int) or ah <= 0:
        return ""
    a_top, a_bot = ay - 4, ay + ah + 4
    for cand_el in elements.values():
        if not isinstance(cand_el, dict):
            continue
        if str(cand_el.get("role") or "") in SECURE_ROLES:
            continue
        if str(cand_el.get("role") or "") not in ("AXLink", "AXCell"):
            continue
        cy, ch = cand_el.get("y"), cand_el.get("h")
        if not isinstance(cy, int) or not isinstance(ch, int) or ch <= 0:
            continue
        if cy + ch < a_top or cy > a_bot:
            continue
        for lkey in ("url", "href"):
            u = str(cand_el.get(lkey) or "").strip()
            if u and is_official_govt_domain(u, trusted_demo_domains=trusted_demo_domains)[0]:
                return u
    return ""


def extract_recruitment_notices_from_ax(
    elements: dict[int, dict[str, Any]],
    *,
    source_url: str,
    today: date | None = None,
    level_hint: Literal["central", "state"] = "central",
    state_hint: str = "",
    trusted_demo_domains: frozenset[str] = frozenset(),
    max_notices: int = 10,
) -> list[RecruitmentNotification]:
    """Extract multiple structured notice rows from an official portal's `ElementTable`.

    Uses separately typed structured `url` metadata across `AXRow`, `AXCell`, `AXLink`,
    `AXStaticText`, `AXGroup`, and `AXTab` (never generic fallback titles as verified,
    never invents missing dates, never bypasses official-domain validation).
    """
    ok_src, _ = is_official_govt_domain(source_url, trusted_demo_domains=trusted_demo_domains)
    if not ok_src or not elements:
        return []
    eff_today = today or date.today()
    notice_cue_re = re.compile(
        r"\b(?:notice|advt|advertisement|notification|recruitment|vacancy|examination|exam|corrigendum|apply)\b",
        re.I,
    )
    generic_title_re = re.compile(
        r"^(?:home|(?:official\s+)?(?:recruitment\s+)?notices?(?:\s*board)?|portal|welcome|click\s+here|download(?:\s+pdf)?|pdf|ssc|upsc)$",
        re.I,
    )
    out: list[RecruitmentNotification] = []
    seen_sig: set[str] = set()
    for n in sorted(elements.keys()):
        el = elements[n]
        if not isinstance(el, dict):
            continue
        role = str(el.get("role") or "")
        if role in SECURE_ROLES or role not in ("AXRow", "AXCell", "AXLink", "AXStaticText", "AXGroup", "AXTab"):
            continue
        parts = [str(el.get(k) or "").strip() for k in ("title", "label", "value", "help", "description") if el.get(k)]
        row_text = " ".join(parts).strip()
        row_url = ""
        for lkey in ("url", "href"):
            cand = str(el.get(lkey) or "").strip()
            if cand and is_official_govt_domain(cand, trusted_demo_domains=trusted_demo_domains)[0]:
                row_url = cand
                break
        if not row_url and role in ("AXRow", "AXGroup"):
            row_url = _sibling_official_link(el, elements, trusted_demo_domains=trusted_demo_domains)
        if not row_url:
            for m in _OFFICIAL_URL_IN_TEXT_RE.finditer(row_text):
                cand = m.group(0)
                if is_official_govt_domain(cand, trusted_demo_domains=trusted_demo_domains)[0]:
                    row_url = cand
                    break
        # Require either notice keywords or a structured official PDF/notice link (never bare nav links).
        has_cue = bool(notice_cue_re.search(row_text))
        is_pdf_notice = bool(row_url and is_pdf_notification_url(row_url))
        if role == "AXTab" and not (has_cue and row_url):
            continue
        if len(row_text) < 12 or (not has_cue and not is_pdf_notice):
            continue
        clean_title = row_text[:120]
        if generic_title_re.fullmatch(clean_title.strip(" .:-")):
            clean_title = "unknown"
        sig = f"{row_url}|{row_text[:80].lower()}"
        if sig in seen_sig:
            continue
        seen_sig.add(sig)
        eff_url = row_url or source_url
        digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:8].upper()
        note = _parse_notification_from_text(
            job_id=f"AX-{digest}-{len(out) + 1}",
            url=eff_url,
            title=clean_title,
            text=row_text,
            level_hint=level_hint,
            state_hint=state_hint,
            today=eff_today,
            retrieval_method="browser_ax_pdf_link" if is_pdf_notice else "browser_ax_row",
            extra_links=(row_url,) if row_url else (),
            trusted_demo_domains=trusted_demo_domains,
        )
        out.append(note)
        if len(out) >= max(1, min(25, int(max_notices))):
            break
    return out


async def scroll_and_collect_notices(
    *,
    runner: BrowserCommandRunner,
    element_store: ElementStore,
    source_url: str,
    bundle_id: str = "com.brave.Browser",
    window_id: str = "",
    pid: int | None = None,
    mode: str = "background",
    max_scrolls: int = 2,
    max_notices: int = 15,
    today: date | None = None,
    trusted_demo_domains: frozenset[str] = frozenset(),
    cancel: CancellationToken | None = None,
) -> tuple[list[RecruitmentNotification], int, str]:
    """Bounded sequential scroll collector for lazy-loaded official notice lists.

    Stops immediately when `content_gen` fails to advance, CAPTCHA/OTP appears,
    or the page navigates off the official domain. Never auto-downloads PDFs.
    """
    ok_src, why_src = is_official_govt_domain(source_url, trusted_demo_domains=trusted_demo_domains)
    if not ok_src:
        return [], 0, f"unofficial_domain:{why_src}"
    tok = cancel or CancellationToken()
    collected: list[RecruitmentNotification] = []
    seen_ids: set[str] = set()
    scrolls_done = 0

    def _merge_snap() -> tuple[int, str]:
        snap = element_store.snapshot()
        if snap is None:
            return int(getattr(element_store, "content_gen", 0)), "missing_snapshot"
        blob = " ".join(
            str(el.get(k) or "")
            for el in snap.elements.values()
            if isinstance(el, dict) and str(el.get("role") or "") not in SECURE_ROLES
            for k in ("title", "label", "value")
        )
        if _BROWSER_GATE_RE.search(blob[:8000]):
            return int(getattr(element_store, "content_gen", 0)), "guide_mode_required"
        for note in extract_recruitment_notices_from_ax(
            snap.elements,
            source_url=source_url,
            today=today,
            trusted_demo_domains=trusted_demo_domains,
            max_notices=max_notices,
        ):
            sig = f"{note.notification_url}|{note.title.lower()[:80]}"
            if sig not in seen_ids and len(collected) < max_notices:
                seen_ids.add(sig)
                collected.append(note)
        return int(getattr(element_store, "content_gen", 0)), ""

    cur_gen, stop_reason = _merge_snap()
    if stop_reason or cur_gen <= 0:
        return collected, scrolls_done, stop_reason or "stale_accessibility_snapshot"

    snap_cur = element_store.snapshot()
    cx = max(1, snap_cur.width // 2) if snap_cur is not None else 640
    cy = max(1, snap_cur.height // 2) if snap_cur is not None else 400
    parsed = parse_line(f"scroll {cx} {cy} 0 -400")
    if not isinstance(parsed, Command):
        return collected, scrolls_done, "invalid_scroll_command"

    for _ in range(max(0, min(3, int(max_scrolls)))):
        if len(collected) >= max_notices:
            return collected, scrolls_done, "max_notices_reached"
        tok.check()
        prev_gen = cur_gen
        outcome = await runner.execute_command(
            command=parsed,
            bundle_id=bundle_id,
            window_id=window_id,
            pid=pid,
            mode=mode,
            confirmed=False,
            cancel=tok,
        )
        if not outcome.ok:
            return collected, scrolls_done, outcome.error or "scroll_failed"
        scrolls_done += 1
        meta = await runner.current_page_meta(bundle_id=bundle_id, window_id=window_id)
        cur_url = str((meta.get("url") if isinstance(meta, dict) else "") or outcome.current_url or source_url).strip()
        if not is_official_govt_domain(cur_url, trusted_demo_domains=trusted_demo_domains)[0]:
            return collected, scrolls_done, "unofficial_redirect"
        cur_gen, stop_reason = _merge_snap()
        if stop_reason:
            return collected, scrolls_done, stop_reason
        if cur_gen <= prev_gen:
            return collected, scrolls_done, "end_of_list_or_unchanged"
    return collected, scrolls_done, "max_scrolls_reached"


class OfficialRecruitmentDiscoveryAdapter:
    """Strictly read-only official recruitment discovery reusing `web.search` and `web.fetch_page`."""

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        provider: Provider | None = None,
        browser_fetcher: BrowserBackedRecruitmentFetcher | None = None,
        trusted_demo_domains: frozenset[str] = frozenset(),
        max_search_results: int = 8,
        max_fetch_pages: int = 4,
        today: date | None = None,
    ) -> None:
        self._registry = registry
        self._provider = provider
        self._browser_fetcher = browser_fetcher
        self._trusted_demo_domains = frozenset(trusted_demo_domains)
        self._max_search_results = max(1, min(10, int(max_search_results)))
        self._max_fetch_pages = max(1, min(8, int(max_fetch_pages)))
        self._today = today

    def build_alternate_queries(
        self,
        preferences: dict[str, Any],
        education: dict[str, Any] | None = None,
        *,
        max_queries: int = 3,
    ) -> list[str]:
        """Prepare bounded, non-sensitive alternate queries WITHOUT `site:` operator.

        All returned URLs remain strictly gated by `validate_safe_url()` and
        `is_official_govt_domain()` post-filtering.
        """
        year = (self._today or date.today()).year
        lvl = str(preferences.get("level") or "").strip().lower()
        st = str(preferences.get("state_location") or "").strip()
        cat = str(preferences.get("job_category") or "").strip()
        qual = str((education or {}).get("qualification") or "").strip()

        candidates: list[str] = []
        if lvl == "state" and st:
            candidates.append(f"{st} government recruitment notification {year}")
            if cat and cat.lower() not in ("any", "all"):
                candidates.append(f"{st} {cat} govt jobs official notification {year}")
            candidates.append(f"{st} PSC official recruitment {year}")
        else:
            candidates.append(f"India central government recruitment notification {year}")
            if cat and cat.lower() not in ("any", "all"):
                q_part = f" {qual}" if (qual and len(qual) <= 30) else ""
                candidates.append(f"India {cat}{q_part} govt recruitment official notification {year}")
            candidates.append(f"SSC UPSC official recruitment notification {year}")

        safe: list[str] = []
        seen: set[str] = set()
        for raw_q in candidates:
            cleaned = " ".join(raw_q.split()).strip()[:220]
            if not cleaned or cleaned.lower() in seen:
                continue
            if contains_sensitive_data(cleaned):
                continue
            if any(tok.lower() in NEVER_SEND_TO_GEMINI_FIELDS for tok in cleaned.split()):
                continue
            seen.add(cleaned.lower())
            safe.append(cleaned)
            if len(safe) >= max(1, min(3, int(max_queries))):
                break
        if not safe:
            safe.append(f"India government recruitment notification {year}")
        return safe

    def _build_safe_query(self, preferences: dict[str, Any], education: dict[str, Any] | None = None) -> str:
        """Build a strictly non-sensitive public search query without brittle `site:` operator."""
        return self.build_alternate_queries(preferences, education, max_queries=1)[0]

    async def _refine_with_llm_grounded(
        self,
        note: RecruitmentNotification,
        page_text: str,
    ) -> RecruitmentNotification:
        """Optional Gemini extraction accepted ONLY when each quoted evidence substring exists in `page_text`."""
        if self._provider is None or not page_text.strip():
            return note
        norm_text = " ".join(page_text.lower().split())
        prompt = (
            "Extract official recruitment facts ONLY from the public notice text below as strict JSON with keys: "
            "title, organization, required_qualification, deadline (YYYY-MM-DD), age_cutoff_date (YYYY-MM-DD), "
            "publication_date (YYYY-MM-DD), application_start_date (YYYY-MM-DD), application_fee_inr (int), "
            "evidence (object mapping each extracted key to an exact verbatim quote from the text). "
            "Leave unknown fields empty string or 0. Do NOT invent deadlines or vacancies.\n\n"
            f"URL: {note.notification_url}\nTEXT:\n{page_text[:4500]}"
        )
        try:
            raw = "".join([c async for c in self._provider.stream([Message("user", prompt)], max_tokens=500)]).strip()
        except Exception:
            return note
        m = _JSON_FENCE_RE.search(raw)
        json_str = m.group(1) if m else raw
        if "{" not in json_str or "}" not in json_str:
            return note
        try:
            parsed = json.loads(json_str[json_str.find("{") : json_str.rfind("}") + 1])
        except Exception:
            return note
        if not isinstance(parsed, dict):
            return note
        ev_map = parsed.get("evidence") if isinstance(parsed.get("evidence"), dict) else {}

        def _grounded(key: str) -> str:
            quote = " ".join(str(ev_map.get(key) or "").strip().lower().split())
            return str(ev_map.get(key) or "").strip()[:160] if (len(quote) >= 6 and quote in norm_text) else ""

        updates: dict[str, Any] = {}
        new_ev = dict(note.evidence_by_field)
        for k in ("deadline", "age_cutoff_date", "publication_date", "application_start_date"):
            val = str(parsed.get(k) or "").strip()
            q = _grounded(k)
            if val and _parse_iso_date(val) is not None and q:
                updates[k] = val
                new_ev[k] = q
        qual_v = str(parsed.get("required_qualification") or "").strip()
        qual_q = _grounded("required_qualification")
        if qual_v and qual_q and not note.required_qualification:
            updates["required_qualification"] = qual_v[:160]
            new_ev["required_qualification"] = qual_q
        org_v = str(parsed.get("organization") or "").strip()
        org_q = _grounded("organization")
        if org_v and org_q:
            updates["organization"] = org_v[:160]
            new_ev["organization"] = org_q
        if not updates:
            return note
        updates["evidence_by_field"] = new_ev
        merged = RecruitmentNotification(**{**note.__dict__, **updates})
        today = self._today or date.today()
        dl_parsed = _parse_iso_date(merged.deadline) if merged.deadline else None
        has_age = bool(merged.age_cutoff_date) or ("age_limit" in merged.evidence_by_field)
        if dl_parsed is not None and dl_parsed < today:
            fresh: Literal["current", "outdated", "incomplete", "inaccessible", "unknown"] = "outdated"
        elif not merged.deadline or not merged.required_qualification or not has_age:
            fresh = "incomplete"
        else:
            fresh = "current"
        return RecruitmentNotification(**{**merged.__dict__, "freshness_status": fresh})

    async def discover(
        self,
        preferences: dict[str, Any],
        *,
        education: dict[str, Any] | None = None,
        explicit_query: str = "",
        task_id: int | None = None,
        token: CancellationToken | None = None,
    ) -> OfficialDiscoveryReport:
        tok = token or CancellationToken()
        today = self._today or date.today()
        query = explicit_query.strip()[:220] if explicit_query.strip() else self._build_safe_query(preferences, education)
        if contains_sensitive_data(query):
            return OfficialDiscoveryReport(
                queries_run=[],
                verified_notifications=[],
                incomplete_notifications=[],
                outdated_notifications=[],
                rejected_unofficial=[],
                inaccessible_notifications=[],
                search_error_code="sensitive_query_refused",
                search_error_message="refused sending sensitive data to public search",
            )
        search_res = await self._registry.dispatch(
            ActionRequest(
                tool_id="web.search",
                arguments={"query": query, "max_results": self._max_search_results},
                auth=AuthorizationContext(mode="background", dry_run=False),
            ),
            token=tok,
        )
        out = search_res.output if isinstance(search_res.output, dict) else {}
        if not search_res.ok or not out.get("ok"):
            s_err_code = search_res.error.code if search_res.error is not None else ""
            s_err_msg = search_res.error.message if search_res.error is not None else ""
            return OfficialDiscoveryReport(
                queries_run=[query],
                verified_notifications=[],
                incomplete_notifications=[],
                outdated_notifications=[],
                rejected_unofficial=[],
                inaccessible_notifications=[],
                search_error_code=str(out.get("error_code") or s_err_code or "search_failed"),
                search_error_message=str(out.get("message") or s_err_msg or "search failed"),
            )

        official_candidates: list[dict[str, Any]] = []
        rejected_unofficial: list[dict[str, str]] = []
        for item in out.get("results") or []:
            url = str(item.get("url") or "").strip()
            ok_dom, why_dom = is_official_govt_domain(url, trusted_demo_domains=self._trusted_demo_domains)
            if not ok_dom:
                rejected_unofficial.append({"url": url[:240], "title": str(item.get("title") or "")[:120], "reason": why_dom})
                continue
            official_candidates.append(item)

        verified: list[RecruitmentNotification] = []
        incomplete: list[RecruitmentNotification] = []
        outdated: list[RecruitmentNotification] = []
        inaccessible: list[dict[str, Any]] = []
        guide_blockers: list[dict[str, Any]] = []
        pdf_notifications: list[dict[str, Any]] = []
        browser_fallback_events: list[dict[str, Any]] = []
        level_raw = str(preferences.get("level") or "central").lower()
        level_hint: Literal["central", "state"] = "state" if level_raw == "state" else "central"
        state_hint = str(preferences.get("state_location") or "")

        for idx, item in enumerate(official_candidates[: self._max_fetch_pages], 1):
            tok.check()
            url = str(item.get("url") or "").strip()
            fetch_res = await self._registry.dispatch(
                ActionRequest(
                    tool_id="web.fetch_page",
                    arguments={"url": url},
                    auth=AuthorizationContext(mode="background", dry_run=False),
                ),
                token=tok,
            )
            fout = fetch_res.output if isinstance(fetch_res.output, dict) else {}
            retrieval_method = "http"
            extra_links: tuple[str, ...] = ()
            final_url = str(fout.get("final_url") or url)
            text = str(fout.get("text") or "")
            page_title = str(fout.get("title") or item.get("title") or "Official Notice")

            if not fetch_res.ok or not fout.get("ok") or not fout.get("verified_content"):
                f_err_code = str(fout.get("error_code") or (fetch_res.error.code if fetch_res.error is not None else "") or "page_inaccessible")
                f_err_msg = str(fout.get("message") or (fetch_res.error.message if fetch_res.error is not None else "") or "inaccessible")[:160]
                f_ctype = str(fout.get("content_type") or "").lower()

                # Official PDF notice: NEVER auto-download to arbitrary paths; record scoped approval requirement.
                if f_err_code == "unsupported_content_type" and ("pdf" in f_ctype or url.lower().endswith(".pdf")):
                    pdf_notifications.append(
                        {
                            "url": url[:240],
                            "title": str(item.get("title") or "")[:120],
                            "content_type": f_ctype or "application/pdf",
                            "pdf_approval_required": True,
                            "message": "Official PDF notification requires scoped user approval before temporary download and local PDFKit extraction.",
                        }
                    )
                    continue

                # Transport/TLS failure -> try existing BrowserBackedRecruitmentFetcher sequentially.
                if self._browser_fetcher is not None and f_err_code in TRANSPORT_FALLBACK_ERROR_CODES:
                    bf_res = await self._browser_fetcher.fetch_official_page_detailed(
                        url,
                        cancel=tok,
                        task_id=task_id,
                    )
                    br = bf_res.response
                    browser_fallback_events.append(
                        {
                            "url": url[:240],
                            "http_error_code": f_err_code,
                            "browser_ok": br.ok,
                            "browser_error_code": br.error_code,
                            "regrounded": bf_res.regrounded,
                            "content_gen": bf_res.content_gen,
                            "task_id": task_id,
                        }
                    )
                    if br.ok:
                        retrieval_method = "browser_ax"
                        final_url = br.final_url or url
                        text = br.body.decode("utf-8", errors="replace")
                        page_title = bf_res.title or page_title
                        extra_links = bf_res.links
                    elif br.error_code == "guide_mode_required":
                        blocker = "otp" if br.message.lower().startswith("otp:") else "captcha"
                        guide_blockers.append(
                            {
                                "url": (br.final_url or url)[:240],
                                "blocker": blocker,
                                "message": br.message[:180],
                                "task_id": task_id,
                            }
                        )
                        inaccessible.append(
                            {
                                "url": (br.final_url or url)[:240],
                                "title": str(item.get("title") or "")[:120],
                                "status_code": 0,
                                "error_code": "guide_mode_required",
                                "http_error_code": f_err_code,
                                "message": br.message[:160],
                                "freshness_status": "inaccessible",
                            }
                        )
                        continue
                    elif br.error_code in ("unofficial_redirect", "unsafe_redirect", "unofficial_domain"):
                        rejected_unofficial.append(
                            {
                                "url": (br.final_url or url)[:240],
                                "title": str(item.get("title") or "")[:120],
                                "reason": f"browser_{br.error_code}:{br.message}"[:120],
                            }
                        )
                        continue
                    else:
                        inaccessible.append(
                            {
                                "url": url[:240],
                                "title": str(item.get("title") or "")[:120],
                                "status_code": int(fout.get("status_code") or 0),
                                "error_code": br.error_code or f_err_code,
                                "http_error_code": f_err_code,
                                "message": br.message[:160] or f_err_msg,
                                "freshness_status": "inaccessible",
                            }
                        )
                        continue
                else:
                    inaccessible.append(
                        {
                            "url": url[:240],
                            "title": str(item.get("title") or "")[:120],
                            "status_code": int(fout.get("status_code") or 0),
                            "error_code": f_err_code,
                            "message": f_err_msg,
                            "freshness_status": "inaccessible",
                        }
                    )
                    continue

            ok_final, why_final = is_official_govt_domain(final_url, trusted_demo_domains=self._trusted_demo_domains)
            if not ok_final:
                rejected_unofficial.append({"url": final_url[:240], "title": page_title[:120], "reason": f"redirect_{why_final}"})
                continue
            digest = hashlib.sha256(final_url.encode("utf-8")).hexdigest()[:8].upper()
            note = _parse_notification_from_text(
                job_id=f"GOV-{digest}-{idx}",
                url=final_url,
                title=page_title,
                text=text,
                level_hint=level_hint,
                state_hint=state_hint,
                today=today,
                retrieval_method=retrieval_method,
                extra_links=extra_links,
                trusted_demo_domains=self._trusted_demo_domains,
            )
            note = await self._refine_with_llm_grounded(note, text)
            if note.freshness_status == "outdated":
                outdated.append(note)
            elif note.freshness_status == "incomplete":
                incomplete.append(note)
            else:
                verified.append(note)

        return OfficialDiscoveryReport(
            queries_run=[query],
            verified_notifications=verified,
            incomplete_notifications=incomplete,
            outdated_notifications=outdated,
            rejected_unofficial=rejected_unofficial,
            inaccessible_notifications=inaccessible,
            guide_blockers=guide_blockers,
            pdf_notifications=pdf_notifications,
            browser_fallback_events=browser_fallback_events,
        )


def _loc(lang: str, *, en: str, te: str, mixed: str) -> str:
    if lang == "te":
        return te
    if lang == "mixed":
        return mixed
    return en


class JobApplicationWorkflow:
    """21-step autonomous government job application workflow with strict approval boundaries."""

    def __init__(
        self,
        *,
        portal: JobPortalBackend,
        tasks: TaskStore | None = None,
        provider: Provider | None = None,
        discovery_adapter: OfficialRecruitmentDiscoveryAdapter | None = None,
        session_id: str = "",
        conversation_id: str = "",
        language: str = "en",
        trusted_demo_domains: frozenset[str] = frozenset(),
        bundle_id: str = "com.brave.Browser",
        ack_output_dir: Path | None = None,
        ask_job_category: bool = False,
        collect_missing_form_fields: bool = False,
    ) -> None:
        self.portal = portal
        self.provider = provider
        self.discovery_adapter = discovery_adapter
        self.language = language if language in ("en", "te", "mixed") else "en"
        self.trusted_demo_domains = trusted_demo_domains
        self.bundle_id = bundle_id
        self.ack_output_dir = ack_output_dir
        self.ask_job_category = bool(ask_job_category)
        self.collect_missing_form_fields = bool(collect_missing_form_fields)
        self.profile = ApplicantProfile()
        self.tracker = AutonomousWorkflowTracker(
            tasks=tasks,
            session_id=session_id,
            conversation_id=conversation_id,
            objective="Government job application assistance",
        )
        self.plan = WorkflowPlan(
            goal=WorkflowGoal("Assist with official government job application", "job_application", self.language),
            steps=(
                WorkflowStep("understand_request", "Understand request"),
                WorkflowStep("collect_job_preferences", "Collect job preferences", depends_on=("understand_request",)),
                WorkflowStep("discover_official_jobs", "Discover official jobs", tool_id="web.search", depends_on=("collect_job_preferences",)),
                WorkflowStep("verify_notification", "Verify official notification", tool_id="web.fetch_page", depends_on=("discover_official_jobs",)),
                WorkflowStep("evaluate_eligibility", "Evaluate eligibility", depends_on=("verify_notification",)),
                WorkflowStep("user_selects_job", "Select vacancy", depends_on=("evaluate_eligibility",)),
                WorkflowStep("inspect_official_form", "Inspect application form", depends_on=("user_selects_job",)),
                WorkflowStep("request_scoped_fill_approval", "Approve form fill", risk_tier=RiskTier.TIER_2_CONSEQUENTIAL, depends_on=("inspect_official_form",)),
                WorkflowStep("fill_approved_fields", "Fill approved fields", risk_tier=RiskTier.TIER_2_CONSEQUENTIAL, depends_on=("request_scoped_fill_approval",)),
                WorkflowStep("request_specific_document_upload_approval", "Approve document upload", risk_tier=RiskTier.TIER_2_CONSEQUENTIAL, depends_on=("fill_approved_fields",)),
                WorkflowStep("upload_and_verify_documents", "Upload documents", risk_tier=RiskTier.TIER_2_CONSEQUENTIAL, depends_on=("request_specific_document_upload_approval",)),
                WorkflowStep("validate_all_fields", "Validate form & Guide Mode", depends_on=("upload_and_verify_documents",)),
                WorkflowStep("request_final_submission_approval", "Final submit approval", risk_tier=RiskTier.TIER_3_HIGH_IMPACT, depends_on=("validate_all_fields",)),
                WorkflowStep("submit_only_after_approval", "Submit application", risk_tier=RiskTier.TIER_3_HIGH_IMPACT, depends_on=("request_final_submission_approval",)),
                WorkflowStep("verify_application_reference", "Verify confirmation reference", depends_on=("submit_only_after_approval",)),
                WorkflowStep("save_acknowledgement", "Save acknowledgement", tool_id="fs.write_file", depends_on=("verify_application_reference",)),
            ),
        )
        # Validate DAG upfront.
        self.plan.ordered_steps()

        self.notifications: list[RecruitmentNotification] = []
        self.rejected_notifications: list[dict[str, str]] = []
        self.selected_job: RecruitmentNotification | None = None
        self.eligibility_matrix: tuple[EligibilityRow, ...] = ()
        self.fill_scope: TaskScope | None = None
        self.active_approval: ScopedApproval | None = None
        self.upload_approval: ScopedApproval | None = None
        self.payment_approval: ScopedApproval | None = None
        self.submit_approval: ScopedApproval | None = None
        self.payment_receipt: str = ""
        self.submission_reference: str = ""
        self.filled_field_keys: list[str] = []
        self.uploaded_doc_keys: list[str] = []
        self.active_guide: GuideModeTransition | None = None
        self.pending_clarification: ClarificationRequest | None = None
        self.last_discovery_report: OfficialDiscoveryReport | None = None
        self.last_checklist: dict[str, Any] | None = None
        self.cancelled_reason: str = ""
        self.tracker.record_verified_step("understand_request", evidence="intent_validated")

    def next_preference_question(self) -> ClarificationRequest | None:
        """Ask ONE non-sensitive preference question at a time in the user's language."""
        if "level" not in self.profile.preferences:
            return ClarificationRequest(
                field_name="level",
                question=_loc(
                    self.language,
                    en="Do you want central government jobs or state government jobs?",
                    te="మీరు కేంద్ర ప్రభుత్వ ఉద్యోగాలు కావాలనుకుంటున్నారా లేక రాష్ట్ర ప్రభుత్వ ఉద్యోగాలా?",
                    mixed="Meeku central government jobs kavala leda state government jobs aa?",
                ),
                reason="Narrows official recruitment portals before searching.",
                language=self.language,
                options=("central", "state"),
            )
        if self.profile.preferences.get("level") == "state" and "state_location" not in self.profile.preferences:
            return ClarificationRequest(
                field_name="state_location",
                question=_loc(
                    self.language,
                    en="Which state or preferred work location should I search?",
                    te="ఏ రాష్ట్రం లేదా పని ప్రదేశానికి సంబంధించిన ఉద్యోగాలను వెతకాలి?",
                    mixed="Ae state leda preferred location lo jobs search cheyyali?",
                ),
                reason="Matches state recruitment boards and location eligibility.",
                language=self.language,
            )
        if "qualification" not in self.profile.education:
            return ClarificationRequest(
                field_name="qualification",
                question=_loc(
                    self.language,
                    en="What is your highest educational qualification?",
                    te="మీ అత్యధిక విద్యా అర్హత ఏమిటి?",
                    mixed="Mee highest educational qualification enti?",
                ),
                reason="Filters recruitment notifications by required education.",
                language=self.language,
            )
        if "passing_year" not in self.profile.education:
            return ClarificationRequest(
                field_name="passing_year",
                question=_loc(
                    self.language,
                    en="Which year did you complete it?",
                    te="మీరు ఏ సంవత్సరంలో పూర్తి చేశారు?",
                    mixed="Ae year lo complete chesaru?",
                ),
                reason="Checks graduation cutoff rules.",
                language=self.language,
            )
        if self.ask_job_category and "job_category" not in self.profile.preferences:
            return ClarificationRequest(
                field_name="job_category",
                question=_loc(
                    self.language,
                    en="Which job category do you prefer — engineering/IT, clerical/admin, banking, teaching, or any?",
                    te="మీకు ఏ ఉద్యోగ విభాగం కావాలి — ఇంజనీరింగ్/IT, క్లరికల్/అడ్మిన్, బ్యాంకింగ్, టీచింగ్ లేక ఏదైనా?",
                    mixed="Meeku ae job category kavali — engineering/IT, clerical/admin, banking, teaching, leda any?",
                ),
                reason="Focuses official recruitment discovery on matching roles.",
                language=self.language,
                options=("engineering/IT", "clerical/admin", "banking", "teaching", "defence", "any"),
            )
        return None

    def start_or_collect_preferences(self) -> ExecutionResult:
        q = self.next_preference_question()
        if q is not None:
            self.pending_clarification = q
            self.tracker.transition(WorkflowState.CLARIFYING, step="collect_job_preferences", next_safe_step="collect_job_preferences")
            return ExecutionResult(
                state=WorkflowState.CLARIFYING,
                task_id=self.tracker.task_id,
                summary=q.question,
                clarification=q,
            )
        self.pending_clarification = None
        self.tracker.record_verified_step("collect_job_preferences", evidence="preferences_collected")
        return self.discover_and_verify_jobs()

    async def discover_and_verify_jobs_async(self, *, token: CancellationToken | None = None) -> ExecutionResult:
        """Async discovery using `OfficialRecruitmentDiscoveryAdapter` when configured, else sync portal."""
        if self.discovery_adapter is None:
            return self.discover_and_verify_jobs()
        if self.tracker.state in (WorkflowState.UNDERSTANDING, WorkflowState.CLARIFYING):
            self.tracker.transition(WorkflowState.RESEARCHING, step="discover_official_jobs")
        report = await self.discovery_adapter.discover(
            self.profile.redact_for_llm()["preferences"],
            education=self.profile.redact_for_llm()["education"],
            task_id=self.tracker.task_id,
            token=token,
        )
        self.last_discovery_report = report
        usable = list(report.verified_notifications) + list(report.incomplete_notifications)
        self.notifications = usable
        self.rejected_notifications = list(report.rejected_unofficial)
        self.tracker.record_verified_step(
            "discover_official_jobs",
            evidence="official_domain_verified" if usable else (report.search_error_code or "no_official_results"),
            detail=(
                f"verified={len(report.verified_notifications)} incomplete={len(report.incomplete_notifications)} "
                f"outdated={len(report.outdated_notifications)} rejected={len(report.rejected_unofficial)} "
                f"inaccessible={len(report.inaccessible_notifications)} pdf={len(report.pdf_notifications)} "
                f"guide={len(report.guide_blockers)} browser_fb={len(report.browser_fallback_events)}"
            ),
        )
        self.tracker.record_verified_result(
            kind="official_jobs",
            summary=f"{len(report.verified_notifications)} current, {len(report.incomplete_notifications)} incomplete, {len(report.outdated_notifications)} outdated, {len(report.rejected_unofficial)} rejected",
            count=len(usable),
        )
        if not usable:
            if report.guide_blockers:
                gb = report.guide_blockers[0]
                gm = GuideModeTransition(
                    task_id=self.tracker.task_id,
                    blocker=str(gb.get("blocker") or "captcha"),
                    page_or_field=str(gb.get("url") or "official_portal"),
                    instructions=self._localized_guide_instructions(
                        str(gb.get("blocker") or "captcha"),
                        str(gb.get("url") or "official portal"),
                    ),
                    resume_step="discover_official_jobs",
                    verification_check="portal_verification_cleared",
                    language=self.language,
                )
                return self._enter_guide_mode(gm)
            code = report.search_error_code or "no_official_notifications"
            self.tracker.transition(WorkflowState.PARTIALLY_COMPLETED, step="verify_notification", failure_reason=code)
            return ExecutionResult(
                state=WorkflowState.PARTIALLY_COMPLETED,
                task_id=self.tracker.task_id,
                summary=_loc(
                    self.language,
                    en=f"No current official recruitment notifications could be verified ({code}).",
                    te=f"ప్రస్తుత అధికారిక ప్రభుత్వ ఉద్యోగ ప్రకటనలను ధృవీకరించలేకపోయాము ({code}).",
                    mixed=f"Current official recruitment notifications verify cheyyalekapoyamu ({code}).",
                ),
                error_code=code,
                payload={"discovery_report": report.to_dict()},
            )
        evals = []
        for n in usable:
            overall, matrix = evaluate_eligibility(n, self.profile)
            evals.append({
                "job_id": n.job_id,
                "title": n.title,
                "organization": n.organization,
                "freshness_status": n.freshness_status,
                "deadline": n.deadline,
                "official_url": n.notification_url,
                "status": overall,
                "matrix": [r.to_dict() for r in matrix],
            })
        self.pending_clarification = None
        self.tracker.transition(WorkflowState.AWAITING_USER_INPUT, step="user_selects_job", next_safe_step="user_selects_job")
        lines = [f"{i}. {n.title} ({n.organization}, {n.freshness_status})" for i, n in enumerate(usable, 1)]
        summary = _loc(
            self.language,
            en=f"Found {len(usable)} official notification(s) (rejected {len(report.rejected_unofficial)} unofficial, {len(report.outdated_notifications)} outdated, {len(report.inaccessible_notifications)} inaccessible). Select one: " + "; ".join(lines),
            te=f"{len(usable)} అధికారిక ప్రకటనలు దొరికాయి ({len(report.rejected_unofficial)} అనధికారికవి తిరస్కరించాము). ఒకదాన్ని ఎంచుకోండి: " + "; ".join(lines),
            mixed=f"{len(usable)} official notifications dorikayi ({len(report.rejected_unofficial)} unofficial reject chesamu). Okati select cheyyandi: " + "; ".join(lines),
        )
        return ExecutionResult(
            state=WorkflowState.AWAITING_USER_INPUT,
            task_id=self.tracker.task_id,
            summary=summary,
            payload={
                "notifications": evals,
                "comparison": self.compare_notifications(),
                "rejected": list(report.rejected_unofficial),
                "discovery_report": report.to_dict(),
            },
        )

    def compare_notifications(self) -> list[dict[str, Any]]:
        """Return a structured comparison of verified/incomplete official vacancies."""
        rows: list[dict[str, Any]] = []
        for n in self.notifications:
            overall, matrix = evaluate_eligibility(n, self.profile)
            rows.append(
                {
                    "job_id": n.job_id,
                    "title": n.title,
                    "department": n.organization,
                    "notification_number": n.notification_number or "unknown",
                    "publication_date": n.publication_date or "unknown",
                    "application_start_date": n.application_start_date or "unknown",
                    "deadline": n.deadline or "unknown",
                    "required_qualification": n.required_qualification or "unknown",
                    "age_cutoff_date": n.age_cutoff_date or "unknown",
                    "application_fee_inr": n.application_fee_inr,
                    "required_documents": list(n.required_documents),
                    "official_application_url": n.portal_url,
                    "retrieval_method": n.retrieval_method,
                    "freshness_status": n.freshness_status,
                    "evidence_keys": sorted(n.evidence_by_field.keys()),
                    "eligibility_status": overall,
                    "missing_info": [r.required_clarification for r in matrix if r.required_clarification],
                }
            )
        return rows

    def discover_and_verify_jobs(self) -> ExecutionResult:
        """Tier 0 read-only official recruitment discovery & domain verification."""
        if self.tracker.state in (WorkflowState.UNDERSTANDING, WorkflowState.CLARIFYING):
            self.tracker.transition(WorkflowState.RESEARCHING, step="discover_official_jobs")
        raw_list = self.portal.search_notifications(self.profile.redact_for_llm()["preferences"])
        verified: list[RecruitmentNotification] = []
        rejected: list[dict[str, str]] = []
        for note in raw_list:
            ok_p, why_p = is_official_govt_domain(note.portal_url, trusted_demo_domains=self.trusted_demo_domains)
            ok_n, why_n = is_official_govt_domain(note.notification_url, trusted_demo_domains=self.trusted_demo_domains)
            if ok_p and ok_n:
                verified.append(
                    RecruitmentNotification(**{**note.__dict__, "official_verified": True})
                )
            else:
                rejected.append({"job_id": note.job_id, "reason": f"portal:{why_p},note:{why_n}"})
        self.notifications = verified
        self.rejected_notifications = rejected
        self.tracker.record_verified_step(
            "discover_official_jobs",
            evidence="official_domain_verified" if verified else "no_official_results",
            detail=f"verified={len(verified)} rejected={len(rejected)}",
        )
        self.tracker.record_verified_result(
            kind="official_jobs",
            summary=f"{len(verified)} official, {len(rejected)} unofficial rejected",
            count=len(verified),
        )
        if not verified:
            self.tracker.transition(WorkflowState.PARTIALLY_COMPLETED, step="verify_notification", failure_reason="no_official_notifications")
            return ExecutionResult(
                state=WorkflowState.PARTIALLY_COMPLETED,
                task_id=self.tracker.task_id,
                summary=_loc(
                    self.language,
                    en="No verified official government recruitment notifications matched.",
                    te="ధృవీకరించబడిన అధికారిక ప్రభుత్వ ఉద్యోగ ప్రకటనలు ఏవీ లభించలేదు.",
                    mixed="Verified official government recruitment notifications emi dorakaledu.",
                ),
                error_code="no_official_notifications",
                payload={"rejected": rejected},
            )
        evals = []
        for n in verified:
            overall, matrix = evaluate_eligibility(n, self.profile)
            evals.append({"job_id": n.job_id, "title": n.title, "organization": n.organization, "status": overall, "matrix": [r.to_dict() for r in matrix]})
        self.tracker.transition(WorkflowState.AWAITING_USER_INPUT, step="user_selects_job", next_safe_step="user_selects_job")
        return ExecutionResult(
            state=WorkflowState.AWAITING_USER_INPUT,
            task_id=self.tracker.task_id,
            summary=_loc(
                self.language,
                en=f"Found {len(verified)} verified official notification(s) (rejected {len(rejected)} unofficial listing(s)). Please select one vacancy.",
                te=f"{len(verified)} అధికారిక ఉద్యోగ ప్రకటనలు దొరికాయి ({len(rejected)} అనధికారికవి తిరస్కరించాము). దయచేసి ఒకదాన్ని ఎంచుకోండి.",
                mixed=f"{len(verified)} official notifications dorikayi ({len(rejected)} unofficial listings reject chesamu). Please okati select cheyyandi.",
            ),
            payload={"notifications": evals, "rejected": rejected},
        )

    def select_job(self, job_id: str) -> ExecutionResult:
        match = next((n for n in self.notifications if n.job_id == job_id), None)
        if match is None:
            return ExecutionResult(
                state=self.tracker.state,
                task_id=self.tracker.task_id,
                summary="Unknown vacancy ID.",
                error_code="job_not_found",
            )
        self.selected_job = match
        overall, matrix = evaluate_eligibility(match, self.profile)
        self.eligibility_matrix = matrix
        self.tracker.record_verified_step("user_selects_job", evidence="vacancy_selected", detail=match.job_id)
        missing = [r for r in matrix if r.status == "needs_clarification" and r.required_clarification]
        if missing:
            first = missing[0]
            self.tracker.transition(WorkflowState.AWAITING_USER_INPUT, step="ask_missing_information", next_safe_step="ask_missing_information")
            fname_h = first.required_clarification.replace("_", " ")
            q = ClarificationRequest(
                field_name=first.required_clarification,
                question=_loc(
                    self.language,
                    en=f"To verify eligibility for {match.title}, please provide {fname_h} (format YYYY-MM-DD for date of birth).",
                    te=f"{match.title} అర్హతను ధృవీకరించడానికి, దయచేసి {fname_h} వివరాలు ఇవ్వండి (పుట్టిన తేదీ అయితే YYYY-MM-DD).",
                    mixed=f"{match.title} eligibility verify cheyyadaniki, please {fname_h} ivvandi (date of birth అయితే YYYY-MM-DD).",
                ),
                reason=first.uncertainty or f"Required by official notification {match.job_id}.",
                sensitive=first.required_clarification in NEVER_INFER_FIELDS or first.required_clarification == "date_of_birth",
                language=self.language,
            )
            self.pending_clarification = q
            return ExecutionResult(
                state=WorkflowState.AWAITING_USER_INPUT,
                task_id=self.tracker.task_id,
                summary=q.question,
                clarification=q,
                payload={"eligibility_overall": overall, "matrix": [r.to_dict() for r in matrix]},
            )
        self.pending_clarification = None
        self.tracker.record_verified_step("evaluate_eligibility", evidence="matrix_computed", detail=overall)
        return self.inspect_and_prepare_fill_approval()

    def prepare_application_checklist(self) -> dict[str, Any]:
        """Build a concise, privacy-safe application checklist for the selected vacancy."""
        if self.selected_job is None:
            return {"ready": False, "error_code": "no_job_selected"}
        if self.portal is None:
            return {
                "ready": False,
                "error_code": "portal_backend_unavailable",
                "job_id": self.selected_job.job_id,
                "title": self.selected_job.title,
                "official_url": self.selected_job.notification_url,
                "deadline": self.selected_job.deadline,
                "application_fee_inr": self.selected_job.application_fee_inr,
                "required_documents": list(self.selected_job.required_documents),
            }
        fields = self.portal.inspect_form(self.selected_job.job_id)
        actions, clarifications, guides = map_form_fields(fields, self.profile)
        checklist = {
            "ready": not clarifications,
            "job_id": self.selected_job.job_id,
            "title": self.selected_job.title,
            "official_url": self.selected_job.portal_url,
            "deadline": self.selected_job.deadline,
            "application_fee_inr": self.selected_job.application_fee_inr,
            "required_documents": list(self.selected_job.required_documents),
            "fillable_fields": [a.field.field_key for a in actions if a.action == "fill"],
            "upload_fields": [a.field.field_key for a in actions if a.action == "upload"],
            "missing_fields": [c.field_name for c in clarifications],
            "manual_guide_steps": [g.blocker for g in guides],
        }
        self.last_checklist = checklist
        return checklist

    def inspect_and_prepare_fill_approval(self) -> ExecutionResult:
        """Inspect semantic fields on official form & request ONE Tier-2 scoped fill approval."""
        if self.selected_job is None:
            return ExecutionResult(state=self.tracker.state, task_id=self.tracker.task_id, summary="No job selected.", error_code="no_job_selected")
        checklist = self.prepare_application_checklist()
        if self.portal is None:
            self.tracker.transition(WorkflowState.PARTIALLY_COMPLETED, step="inspect_official_form", failure_reason="portal_backend_unavailable")
            return ExecutionResult(
                state=WorkflowState.PARTIALLY_COMPLETED,
                task_id=self.tracker.task_id,
                summary="Official notification reviewed in read-only mode; live form automation portal is not attached.",
                error_code="portal_backend_unavailable",
                payload={"checklist": checklist},
            )
        fields = self.portal.inspect_form(self.selected_job.job_id)
        actions, clarifications, guides = map_form_fields(fields, self.profile)
        if self.collect_missing_form_fields and clarifications:
            first_c = clarifications[0]
            self.pending_clarification = first_c
            self.tracker.transition(
                WorkflowState.AWAITING_USER_INPUT,
                step="ask_missing_information",
                next_safe_step="inspect_official_form",
            )
            chk_prefix = _loc(
                self.language,
                en=(
                    f"Checklist for {self.selected_job.title}: fee INR {self.selected_job.application_fee_inr}, "
                    f"docs: {', '.join(self.selected_job.required_documents) or 'none'}, "
                    f"missing: {', '.join(c.field_name for c in clarifications)}. "
                ),
                te=(
                    f"{self.selected_job.title} చెక్‌లిస్ట్: ఫీజు INR {self.selected_job.application_fee_inr}, "
                    f"డాక్యుమెంట్లు: {', '.join(self.selected_job.required_documents) or 'ఏవీ లేవు'}. "
                ),
                mixed=(
                    f"{self.selected_job.title} checklist: fee INR {self.selected_job.application_fee_inr}, "
                    f"docs: {', '.join(self.selected_job.required_documents) or 'none'}, "
                    f"missing: {', '.join(c.field_name for c in clarifications)}. "
                ),
            )
            return ExecutionResult(
                state=WorkflowState.AWAITING_USER_INPUT,
                task_id=self.tracker.task_id,
                summary=chk_prefix + first_c.question,
                clarification=first_c,
                payload={"checklist": checklist, "clarifications_pending": [c.field_name for c in clarifications]},
            )
        self.pending_clarification = None
        fillable_keys = tuple(a.field.field_key for a in actions if a.action == "fill")
        domain = (urlsplit(self.selected_job.portal_url).hostname or "").lower()
        self.active_approval = ScopedApproval(
            purpose="job_form_fill",
            task_id=self.tracker.task_id,
            session_id=self.tracker.session_id,
            conversation_id=self.tracker.conversation_id,
            target_domain=domain,
            allowed_actions=frozenset({"fill_field"}),
            selected_files=frozenset(),
            max_uses=max(1, len(fillable_keys)),
            ttl_s=600.0,
        )
        self.tracker.transition(
            WorkflowState.AWAITING_APPROVAL,
            step="request_scoped_fill_approval",
            target_path=domain,
            next_safe_step="fill_approved_fields",
        )
        prompt = format_rich_approval_prompt(
            action_summary=f"fill {len(fillable_keys)} approved field(s) on {self.selected_job.title}",
            target_site_or_app=domain,
            data_affected=", ".join(fillable_keys) or "form fields",
            reversible=True,
            approval_phrase=f"yes, fill form on {domain}",
            lang=self.language,  # type: ignore[arg-type]
        )
        return ExecutionResult(
            state=WorkflowState.AWAITING_APPROVAL,
            task_id=self.tracker.task_id,
            summary=prompt,
            approval_required=self.active_approval.to_metadata(),
            payload={
                "checklist": checklist,
                "fillable_fields": list(fillable_keys),
                "clarifications_pending": [c.field_name for c in clarifications],
                "guide_steps_pending": [g.blocker for g in guides],
            },
        )

    def approve_form_fill(self, *, domain: str) -> tuple[bool, str]:
        if self.active_approval is None or self.selected_job is None:
            return False, "no_pending_fill_approval"
        ok, reason = self.active_approval.validate_use(
            action="fill_field",
            domain=domain,
            session_id=self.tracker.session_id,
            task_id=self.tracker.task_id,
            consume=False,
        )
        if not ok:
            return False, reason
        self.fill_scope = make_form_fill_scope(
            bundle_id=self.bundle_id,
            domain=domain,
            allowed_fields=tuple(
                f.field_key for f in self.portal.inspect_form(self.selected_job.job_id) if f.input_type not in ("file", "captcha", "otp", "unknown") and not DECLARATION_FIELD_RE.search(f"{f.label} {f.field_key}")
            ),
            task_id=str(self.tracker.task_id or ""),
        )
        self.tracker.record_event("job_approval", "approved", f"approval_id={self.active_approval.approval_id} scope=fill_field domain={domain}")
        self.tracker.transition(WorkflowState.EXECUTING, step="fill_approved_fields", target_path=domain)
        return True, "approved"

    def fill_approved_fields(self) -> ExecutionResult:
        """Dynamically re-ground form, fill approved fields, verify values (no value logged!)."""
        if self.selected_job is None or self.active_approval is None:
            return ExecutionResult(state=self.tracker.state, task_id=self.tracker.task_id, summary="Fill approval required.", error_code="approval_required")
        domain = (urlsplit(self.selected_job.portal_url).hostname or "").lower()
        fields = self.portal.inspect_form(self.selected_job.job_id)
        actions, clarifications, guides = map_form_fields(fields, self.profile)
        filled_now: list[str] = []
        for act in actions:
            if act.action == "fill":
                ok, reason = self.active_approval.validate_use(
                    action="fill_field",
                    domain=domain,
                    session_id=self.tracker.session_id,
                    task_id=self.tracker.task_id,
                    consume=True,
                )
                if not ok:
                    return ExecutionResult(state=WorkflowState.AWAITING_APPROVAL, task_id=self.tracker.task_id, summary="Fill approval invalid.", error_code=reason)
                wrote, w_err = self.portal.fill_field(
                    self.selected_job.job_id,
                    act.field.element_id,
                    act.value,
                    expected_page_version=act.field.page_version,
                )
                if not wrote:
                    # Re-ground on stale page_version once before transitioning to Guide Mode.
                    if w_err == "stale_page_version":
                        refreshed = next((f for f in self.portal.inspect_form(self.selected_job.job_id) if f.field_key == act.field.field_key), None)
                        if refreshed is not None:
                            wrote, w_err = self.portal.fill_field(self.selected_job.job_id, refreshed.element_id, act.value, expected_page_version=refreshed.page_version)
                    if not wrote:
                        gm = GuideModeTransition(
                            task_id=self.tracker.task_id,
                            blocker="unknown_field",
                            page_or_field=f"{act.field.page_id}:{act.field.label}",
                            instructions=f"Could not fill '{act.field.label}' ({w_err}). Please enter it manually.",
                            resume_step="validate_all_fields",
                            verification_check=f"field_nonempty:{act.field.element_id}",
                            language=self.language,
                        )
                        self.active_guide = gm
                        self.tracker.transition(WorkflowState.GUIDE_MODE, step="guide_mode", failure_reason=w_err)
                        return ExecutionResult(state=WorkflowState.GUIDE_MODE, task_id=self.tracker.task_id, summary=gm.instructions, guide_mode=gm)
                observed = self.portal.get_field_value(self.selected_job.job_id, act.field.element_id)
                if str(observed).strip() == str(act.value).strip():
                    filled_now.append(act.field.field_key)
                    if act.field.field_key not in self.filled_field_keys:
                        self.filled_field_keys.append(act.field.field_key)

        if filled_now:
            self.tracker.record_verified_step(
                "fill_approved_fields",
                evidence="form_values_verified",
                detail=f"filled_count={len(filled_now)}",  # NEVER log actual values!
            )

        # Separate document upload approval if any upload fields exist.
        uploads = [a for a in actions if a.action == "upload"]
        if uploads:
            doc_paths = frozenset(str(a.value) for a in uploads)
            self.upload_approval = ScopedApproval(
                purpose="document_upload",
                task_id=self.tracker.task_id,
                session_id=self.tracker.session_id,
                conversation_id=self.tracker.conversation_id,
                target_domain=domain,
                allowed_actions=frozenset({"upload_document"}),
                selected_files=doc_paths,
                max_uses=len(uploads),
                ttl_s=300.0,
            )
            self.tracker.transition(WorkflowState.AWAITING_APPROVAL, step="request_specific_document_upload_approval")
            prompt = format_rich_approval_prompt(
                action_summary=f"upload {len(uploads)} selected document(s)",
                target_site_or_app=domain,
                data_affected=", ".join(Path(p).name for p in sorted(doc_paths)),
                reversible=False,
                approval_phrase=f"yes, upload selected documents to {domain}",
                lang=self.language,  # type: ignore[arg-type]
            )
            return ExecutionResult(
                state=WorkflowState.AWAITING_APPROVAL,
                task_id=self.tracker.task_id,
                summary=prompt,
                approval_required=self.upload_approval.to_metadata(),
                payload={"filled_fields": filled_now, "upload_files": sorted(Path(p).name for p in doc_paths)},
            )

        if guides:
            return self._enter_guide_mode(guides[0])
        if clarifications:
            self.tracker.transition(WorkflowState.AWAITING_USER_INPUT, step="ask_missing_information")
            return ExecutionResult(state=WorkflowState.AWAITING_USER_INPUT, task_id=self.tracker.task_id, summary=clarifications[0].question, clarification=clarifications[0])
        return self.validate_and_preview()

    def approve_and_upload_documents(self, *, domain: str, selected_files: tuple[str, ...]) -> ExecutionResult:
        if self.selected_job is None or self.upload_approval is None:
            return ExecutionResult(state=self.tracker.state, task_id=self.tracker.task_id, summary="No upload approval pending.", error_code="approval_required")
        fields = [f for f in self.portal.inspect_form(self.selected_job.job_id) if f.input_type == "file"]
        for f in fields:
            fpath = str(self.profile.get_value(f.field_key) or "")
            if not fpath or fpath not in selected_files:
                return ExecutionResult(state=WorkflowState.AWAITING_APPROVAL, task_id=self.tracker.task_id, summary="Document not in approved selection.", error_code="file_not_in_scope")
            ok, reason = self.upload_approval.validate_use(
                action="upload_document",
                domain=domain,
                session_id=self.tracker.session_id,
                task_id=self.tracker.task_id,
                files=(fpath,),
                consume=True,
            )
            if not ok:
                return ExecutionResult(state=WorkflowState.AWAITING_APPROVAL, task_id=self.tracker.task_id, summary="Upload approval refused.", error_code=reason)
            if self.tracker.state == WorkflowState.AWAITING_APPROVAL:
                self.tracker.transition(WorkflowState.EXECUTING, step="upload_and_verify_documents", target_path=domain)
            up_ok, up_err = self.portal.upload_document(self.selected_job.job_id, f.element_id, fpath)
            if not up_ok:
                return ExecutionResult(state=WorkflowState.FAILED, task_id=self.tracker.task_id, summary=f"Upload failed: {up_err}", error_code=up_err)
            self.uploaded_doc_keys.append(f.field_key)
        self.tracker.record_event("job_approval", "approved", f"approval_id={self.upload_approval.approval_id} scope=upload_document count={len(self.uploaded_doc_keys)}")
        self.tracker.record_verified_step("upload_and_verify_documents", evidence="upload_verified", detail=f"uploaded_count={len(self.uploaded_doc_keys)}")
        self.tracker.transition(WorkflowState.VALIDATING, step="validate_all_fields")
        return self.validate_and_preview()

    def _localized_guide_instructions(self, blocker: str, label: str) -> str:
        if blocker == "portal_unavailable":
            return _loc(
                self.language,
                en=f"The official portal '{label}' is currently unavailable. Please check it in your browser and say 'done' when accessible.",
                te=f"అధికారిక పోర్టల్ '{label}' ప్రస్తుతం అందుబాటులో లేదు. దయచేసి మీ బ్రౌజర్‌లో తనిఖీ చేసి, తెరుచుకున్న తర్వాత 'పూర్తి చేశాను' అనండి.",
                mixed=f"Official portal '{label}' ipudu available ledu. Please browser lo check chesi, open ayyaka 'done' anandi.",
            )
        if blocker == "browser_permission_denied":
            return _loc(
                self.language,
                en=f"macOS Accessibility or Screen Recording permission is needed for '{label}'. Please grant it in System Settings, then say 'done'.",
                te=f"'{label}' కోసం macOS Accessibility లేదా Screen Recording అనుమతి అవసరం. System Settings లో అనుమతించి 'పూర్తి చేశాను' అనండి.",
                mixed=f"'{label}' kosam macOS Accessibility leda Screen Recording permission kavali. System Settings lo allow chesi 'done' anandi.",
            )
        if blocker in ("captcha", "otp"):
            tag = blocker.upper()
            return _loc(
                self.language,
                en=f"Manual step needed: please complete the {tag} check '{label}' yourself on the portal, then say 'done'.",
                te=f"మాన్యువల్ దశ అవసరం: పోర్టల్‌లో '{label}' ({tag}) ను మీరే పూర్తి చేసి, ఆపై 'పూర్తి చేశాను' అని చెప్పండి.",
                mixed=f"Manual step kavali: portal lo '{label}' ({tag}) meere complete chesi, tarvata 'done' leda 'complete chesanu' anandi.",
            )
        if blocker == "human_declaration":
            return _loc(
                self.language,
                en=f"Legal declaration: please read and manually tick '{label}' yourself if you agree, then say 'done'.",
                te=f"చట్టపరమైన ప్రకటన: దయచేసి '{label}' ను చదివి, మీకు అంగీకారమైతే మీరే టిక్ చేసి 'పూర్తి చేశాను' అని చెప్పండి.",
                mixed=f"Legal declaration: please '{label}' chadivi, mee consent unte meere tick chesi 'tick chesanu' leda 'done' anandi.",
            )
        return _loc(
            self.language,
            en=f"Please complete '{label}' manually on the portal and say 'done' when finished.",
            te=f"దయచేసి పోర్టల్‌లో '{label}' ను మీరే పూర్తి చేసి 'పూర్తి చేశాను' అని చెప్పండి.",
            mixed=f"Please portal lo '{label}' manual ga complete chesi 'done' anandi.",
        )

    def _enter_guide_mode(self, guide: GuideModeTransition) -> ExecutionResult:
        label = guide.page_or_field.split(":", 1)[-1]
        loc_inst = self._localized_guide_instructions(guide.blocker, label)
        gm = GuideModeTransition(
            task_id=self.tracker.task_id,
            blocker=guide.blocker,
            page_or_field=guide.page_or_field,
            instructions=loc_inst,
            resume_step=guide.resume_step,
            verification_check=guide.verification_check,
            language=self.language,
        )
        self.active_guide = gm
        self.pending_clarification = None
        if self.tracker.state != WorkflowState.GUIDE_MODE:
            self.tracker.transition(WorkflowState.GUIDE_MODE, step="guide_mode", next_safe_step=gm.resume_step)
        self.tracker.record_event("guide_mode", "entered", f"blocker={gm.blocker} field={gm.page_or_field}")
        return ExecutionResult(
            state=WorkflowState.GUIDE_MODE,
            task_id=self.tracker.task_id,
            summary=gm.instructions,
            guide_mode=gm,
        )

    def resume_from_guide_mode(self) -> ExecutionResult:
        """Re-inspect the page after the user completes a manual step (CAPTCHA/OTP/declaration)."""
        if self.selected_job is None:
            return ExecutionResult(state=self.tracker.state, task_id=self.tracker.task_id, summary="No active job.", error_code="no_job_selected")
        self.active_guide = None
        self.tracker.transition(WorkflowState.VALIDATING, step="validate_all_fields")
        return self.validate_and_preview()

    def cancel(self, *, reason: str = "user_cancelled") -> ExecutionResult:
        """Safely cancel the active job workflow while preserving checkpoint for audit/recovery."""
        self.cancelled_reason = reason[:80]
        self.pending_clarification = None
        self.active_guide = None
        if self.active_approval is not None:
            self.active_approval.revoked = True
        if self.upload_approval is not None:
            self.upload_approval.revoked = True
        if self.payment_approval is not None:
            self.payment_approval.revoked = True
        if self.submit_approval is not None:
            self.submit_approval.revoked = True
        if self.tracker.state not in (WorkflowState.COMPLETED, WorkflowState.FAILED, WorkflowState.CANCELLED):
            self.tracker.transition(WorkflowState.CANCELLED, step="cancelled", failure_reason=self.cancelled_reason)
        self.tracker.record_event("job_workflow", "cancelled", f"reason={self.cancelled_reason}")
        return ExecutionResult(
            state=WorkflowState.CANCELLED,
            task_id=self.tracker.task_id,
            summary=_loc(
                self.language,
                en=f"Cancelled job application task {self.tracker.task_id}. Progress metadata is saved if you want to inspect or restart.",
                te=f"ఉద్యోగ దరఖాస్తు టాస్క్ {self.tracker.task_id} రద్దు చేయబడింది. ప్రోగ్రెస్ మెటాడేటా సురక్షితంగా ఉంది.",
                mixed=f"Job application task {self.tracker.task_id} cancel chesamu. Progress metadata save ayindi; kavalante malli check cheyochu.",
            ),
            error_code="cancelled",
        )

    def status_snapshot(self) -> dict[str, Any]:
        """Privacy-safe status snapshot (zero raw applicant values)."""
        return {
            "task_id": self.tracker.task_id,
            "session_id": self.tracker.session_id,
            "conversation_id": self.tracker.conversation_id,
            "state": self.tracker.state.value,
            "current_step": self.tracker.current_step,
            "selected_job_id": self.selected_job.job_id if self.selected_job else "",
            "selected_job_title": self.selected_job.title if self.selected_job else "",
            "filled_count": len(self.filled_field_keys),
            "uploaded_count": len(self.uploaded_doc_keys),
            "payment_completed": bool(self.payment_receipt),
            "submission_reference": self.submission_reference,
            "pending_field": self.pending_clarification.field_name if self.pending_clarification else "",
            "active_blocker": self.active_guide.blocker if self.active_guide else "",
            "language": self.language,
        }

    def describe_status(self) -> str:
        snap = self.status_snapshot()
        extra = ""
        if snap["active_blocker"]:
            extra = f" (blocker: {snap['active_blocker']})"
        elif snap["pending_field"]:
            extra = f" (waiting for: {snap['pending_field']})"
        elif snap["selected_job_title"]:
            extra = f" ({snap['selected_job_title']}, filled={snap['filled_count']}, uploaded={snap['uploaded_count']})"
        return _loc(
            self.language,
            en=f"Job application task {snap['task_id']} is {snap['state']} at step {snap['current_step']}{extra}.",
            te=f"ఉద్యోగ దరఖాస్తు టాస్క్ {snap['task_id']} ప్రస్తుతం {snap['state']} స్థితిలో ({snap['current_step']}) ఉంది{extra}.",
            mixed=f"Job application task {snap['task_id']} ipudu {snap['state']} state lo ({snap['current_step']}) undi{extra}.",
        )

    @staticmethod
    def inspect_recovery_checkpoint(tasks: TaskStore, task_id: int) -> dict[str, Any]:
        """Inspect a saved Schema V3 job checkpoint for safe recovery (never replays side effects)."""
        task = tasks.get(task_id)
        ckpt = tasks.load_task_checkpoint(task_id)
        if task is None or ckpt is None:
            return {"ok": False, "error_code": "checkpoint_not_found"}
        return {
            "ok": True,
            "task_id": task_id,
            "status": task.status,
            "phase": task.phase,
            "current_stage": ckpt.get("current_stage", ""),
            "target": ckpt.get("target_website_or_path", ""),
            "verified_results": list(ckpt.get("verified_results") or []),
            "next_safe_step": ckpt.get("next_safe_step", ""),
            "auto_replayed": False,
        }

    def validate_and_preview(self) -> ExecutionResult:
        if self.selected_job is None:
            return ExecutionResult(state=self.tracker.state, task_id=self.tracker.task_id, summary="No active job.", error_code="no_job_selected")
        fields = self.portal.inspect_form(self.selected_job.job_id)
        for f in fields:
            val = self.portal.get_field_value(self.selected_job.job_id, f.element_id)
            if f.input_type in ("captcha", "otp") and not val:
                return self._enter_guide_mode(
                    GuideModeTransition(
                        task_id=self.tracker.task_id,
                        blocker=f.input_type,
                        page_or_field=f"{f.page_id}:{f.label}",
                        instructions=f"Please complete the {f.input_type.upper()} step '{f.label}' manually, then confirm.",
                        resume_step="validate_all_fields",
                        verification_check=f"{f.input_type}_done",
                        language=self.language,
                    )
                )
            if f.input_type == "checkbox" and DECLARATION_FIELD_RE.search(f"{f.label} {f.field_key}") and val != "checked":
                return self._enter_guide_mode(
                    GuideModeTransition(
                        task_id=self.tracker.task_id,
                        blocker="human_declaration",
                        page_or_field=f"{f.page_id}:{f.label}",
                        instructions=f"Please read and manually tick '{f.label}' if you agree, then confirm.",
                        resume_step="validate_all_fields",
                        verification_check=f"declaration_checked:{f.element_id}",
                        language=self.language,
                    )
                )
            if f.required and not str(val or "").strip():
                self.tracker.transition(WorkflowState.AWAITING_USER_INPUT, step="ask_missing_information")
                return ExecutionResult(
                    state=WorkflowState.AWAITING_USER_INPUT,
                    task_id=self.tracker.task_id,
                    summary=f"Required field '{f.label}' is still empty.",
                    clarification=ClarificationRequest(f.field_key, f"Please provide '{f.label}'.", "Required by portal.", sensitive=f.field_key in NEVER_INFER_FIELDS, language=self.language),
                )

        domain = (urlsplit(self.selected_job.portal_url).hostname or "").lower()
        # Separate payment approval BEFORE final submission when fee > 0!
        if self.selected_job.application_fee_inr > 0 and not self.payment_receipt:
            self.payment_approval = ScopedApproval(
                purpose="application_fee_payment",
                task_id=self.tracker.task_id,
                session_id=self.tracker.session_id,
                conversation_id=self.tracker.conversation_id,
                target_domain=domain,
                allowed_actions=frozenset({"pay_fee"}),
                max_uses=1,
                ttl_s=180.0,
            )
            self.tracker.transition(WorkflowState.READY_FOR_FINAL_APPROVAL, step="request_payment_approval")
            prompt = format_rich_approval_prompt(
                action_summary=f"pay application fee INR {self.selected_job.application_fee_inr} (separate from submission)",
                target_site_or_app=domain,
                data_affected=f"INR {self.selected_job.application_fee_inr} payment",
                reversible=False,
                approval_phrase=f"yes, pay INR {self.selected_job.application_fee_inr} to {domain}",
                lang=self.language,  # type: ignore[arg-type]
            )
            return ExecutionResult(
                state=WorkflowState.READY_FOR_FINAL_APPROVAL,
                task_id=self.tracker.task_id,
                summary=prompt,
                approval_required=self.payment_approval.to_metadata(),
                payload={"payment_required": True, "amount_inr": self.selected_job.application_fee_inr},
            )

        self.submit_approval = ScopedApproval(
            purpose="final_application_submission",
            task_id=self.tracker.task_id,
            session_id=self.tracker.session_id,
            conversation_id=self.tracker.conversation_id,
            target_domain=domain,
            allowed_actions=frozenset({"submit_application"}),
            max_uses=1,
            ttl_s=180.0,
        )
        self.tracker.transition(WorkflowState.READY_FOR_FINAL_APPROVAL, step="request_final_submission_approval")
        prompt = format_rich_approval_prompt(
            action_summary=f"submit final application for {self.selected_job.title}",
            target_site_or_app=domain,
            data_affected=f"{len(self.filled_field_keys)} verified field(s), {len(self.uploaded_doc_keys)} uploaded doc(s)",
            reversible=False,
            approval_phrase=f"yes, submit application to {domain}",
            lang=self.language,  # type: ignore[arg-type]
        )
        return ExecutionResult(
            state=WorkflowState.READY_FOR_FINAL_APPROVAL,
            task_id=self.tracker.task_id,
            summary=prompt,
            approval_required=self.submit_approval.to_metadata(),
            payload={
                "preview": {
                    "job_id": self.selected_job.job_id,
                    "title": self.selected_job.title,
                    "portal_domain": domain,
                    "filled_field_count": len(self.filled_field_keys),
                    "uploaded_doc_count": len(self.uploaded_doc_keys),
                    "payment_completed": bool(self.payment_receipt),
                }
            },
        )

    def approve_and_pay_fee(self, *, domain: str) -> ExecutionResult:
        if self.selected_job is None or self.payment_approval is None:
            return ExecutionResult(state=self.tracker.state, task_id=self.tracker.task_id, summary="No payment pending.", error_code="approval_required")
        ok, reason = self.payment_approval.validate_use(
            action="pay_fee",
            domain=domain,
            session_id=self.tracker.session_id,
            task_id=self.tracker.task_id,
            consume=True,
        )
        if not ok:
            return ExecutionResult(state=WorkflowState.READY_FOR_FINAL_APPROVAL, task_id=self.tracker.task_id, summary="Payment approval refused.", error_code=reason)
        paid, receipt = self.portal.pay_fee(self.selected_job.job_id, self.selected_job.application_fee_inr)
        if not paid:
            return ExecutionResult(state=WorkflowState.FAILED, task_id=self.tracker.task_id, summary="Payment failed.", error_code=receipt)
        self.payment_receipt = receipt
        self.tracker.record_event("job_payment", "approved", f"approval_id={self.payment_approval.approval_id} amount_inr={self.selected_job.application_fee_inr}")
        self.tracker.record_verified_step("pay_fee", evidence="payment_receipt_verified", detail=f"amount_inr={self.selected_job.application_fee_inr}")
        return self.validate_and_preview()

    def approve_and_submit(self, *, domain: str) -> ExecutionResult:
        """Tier-3 final submission with strict single-use approval & duplicate-submission check."""
        if self.selected_job is None or self.submit_approval is None:
            return ExecutionResult(state=self.tracker.state, task_id=self.tracker.task_id, summary="Final submission approval required.", error_code="approval_required")
        if self.selected_job.application_fee_inr > 0 and not self.payment_receipt:
            return ExecutionResult(state=WorkflowState.READY_FOR_FINAL_APPROVAL, task_id=self.tracker.task_id, summary="Separate payment approval required first.", error_code="payment_required")
        # Duplicate-submission guard: always check existing submission state first!
        existing_ref = self.submission_reference or self.portal.lookup_existing_submission(self.selected_job.job_id)
        if existing_ref:
            self.submission_reference = existing_ref
            return ExecutionResult(
                state=WorkflowState.COMPLETED,
                task_id=self.tracker.task_id,
                summary=f"Application already submitted (reference: {existing_ref}); duplicate submission prevented.",
                error_code="duplicate_submission_prevented",
                payload={"reference": existing_ref},
            )
        ok, reason = self.submit_approval.validate_use(
            action="submit_application",
            domain=domain,
            session_id=self.tracker.session_id,
            task_id=self.tracker.task_id,
            consume=True,
        )
        if not ok:
            return ExecutionResult(state=WorkflowState.READY_FOR_FINAL_APPROVAL, task_id=self.tracker.task_id, summary="Submission approval rejected.", error_code=reason)
        self.tracker.transition(WorkflowState.EXECUTING, step="submit_only_after_approval", target_path=domain)
        sub_ok, ref = self.portal.submit_application(self.selected_job.job_id)
        if not sub_ok or not ref:
            self.tracker.transition(WorkflowState.FAILED, step="submit_only_after_approval", failure_reason=ref or "submission_failed")
            return ExecutionResult(state=WorkflowState.FAILED, task_id=self.tracker.task_id, summary="Submission failed.", error_code=ref or "submission_failed")
        verified_ref = self.portal.lookup_existing_submission(self.selected_job.job_id)
        if verified_ref != ref:
            self.tracker.transition(WorkflowState.PARTIALLY_COMPLETED, step="verify_application_reference", failure_reason="reference_unconfirmed")
            return ExecutionResult(state=WorkflowState.PARTIALLY_COMPLETED, task_id=self.tracker.task_id, summary="Submission sent but reference could not be verified yet.", error_code="reference_unconfirmed")
        self.submission_reference = verified_ref
        self.tracker.record_event("job_submission", "verified", f"approval_id={self.submit_approval.approval_id} ref={verified_ref}")
        self.tracker.record_verified_step("submit_only_after_approval", evidence="submission_ref_verified", detail=verified_ref)
        self.tracker.record_verified_result(kind="job_application_ref", summary=f"ref={verified_ref}", target=domain, count=1)

        ack_path_str = ""
        ack_sha = ""
        if self.ack_output_dir is not None:
            ack_dir = Path(self.ack_output_dir)
            ack_dir.mkdir(parents=True, exist_ok=True)
            ack_file = ack_dir / f"ack_{verified_ref}.json"
            payload = json.dumps(
                {
                    "job_id": self.selected_job.job_id,
                    "title": self.selected_job.title,
                    "portal_domain": domain,
                    "reference": verified_ref,
                    "payment_completed": bool(self.payment_receipt),
                },
                indent=2,
            ).encode("utf-8")
            ack_file.write_bytes(payload)
            ack_sha = hashlib.sha256(payload).hexdigest()
            ack_path_str = str(ack_file)
            self.tracker.record_verified_step("save_acknowledgement", evidence="sha256_verified", detail=f"ack_sha256={ack_sha}"[:160])

        self.tracker.transition(WorkflowState.VALIDATING, step="verify_application_reference", target_path=domain)
        self.tracker.transition(WorkflowState.COMPLETED, step="completed", target_path=domain, summary=f"Application submitted and verified: {verified_ref}")
        return ExecutionResult(
            state=WorkflowState.COMPLETED,
            task_id=self.tracker.task_id,
            summary=_loc(
                self.language,
                en=f"Application submitted and verified! Reference: {verified_ref}",
                te=f"దరఖాస్తు విజయవంతంగా సమర్పించి ధృవీకరించాము! రిఫరెన్స్: {verified_ref}",
                mixed=f"Application submit chesi verify chesamu! Reference: {verified_ref}",
            ),
            verified_results=tuple(self.tracker.verified_results),
            payload={"reference": verified_ref, "ack_path": ack_path_str, "ack_sha256": ack_sha},
        )

    async def summarize_eligibility_with_llm(self) -> str:
        """Calls existing Provider using ONLY redacted non-sensitive profile metadata."""
        if self.provider is None or self.selected_job is None:
            return ""
        safe_profile = self.profile.redact_for_llm()
        prompt = (
            f"Summarize eligibility for {self.selected_job.title} using ONLY these safe fields:\n"
            f"{json.dumps({'profile': safe_profile, 'matrix': [r.to_dict() for r in self.eligibility_matrix]})}\n"
            f"Respond concisely in language={self.language} with no chain-of-thought."
        )
        chunks = [c async for c in self.provider.stream([Message("user", prompt)], max_tokens=250)]
        return "".join(chunks).strip()


# ---------------------------------------------------------------------------
# Controlled local demo fixture (100% synthetic fake portal & fake applicant)
# ---------------------------------------------------------------------------


class DemoGovtJobPortal:
    """Offline mock government recruitment portal with dynamic versioning, CAPTCHA, fee, & declarations."""

    DEMO_DOMAIN = "demo-jobs.example.gov.in"

    def __init__(self) -> None:
        self.notifications = [
            RecruitmentNotification(
                job_id="DEMO-SSC-2026-01",
                title="Junior Systems Assistant",
                organization="Demo Staff Selection Board",
                portal_url=f"https://{self.DEMO_DOMAIN}/apply/ssc-01",
                notification_url=f"https://{self.DEMO_DOMAIN}/notices/ssc-01.pdf",
                level="central",
                state_or_location="Hyderabad / All India",
                required_qualification="Graduate Degree (B.Tech / B.Sc / B.A)",
                min_age=18,
                max_age=30,
                age_cutoff_date="2026-08-01",
                deadline="2026-12-31",
                application_fee_inr=100,
                required_documents=("degree_certificate",),
                requires_domicile=False,
                requires_category_check=True,
            ),
            RecruitmentNotification(
                job_id="UNOFFICIAL-BLOG-99",
                title="Fake Aggregator Listing",
                organization="Random Job Blog",
                portal_url="https://free-govt-jobs-blog.example.com/apply",
                notification_url="https://free-govt-jobs-blog.example.com/note",
                level="central",
                state_or_location="All India",
                required_qualification="Any Graduate",
            ),
        ]
        self.page_version = 1
        self.values: dict[str, str] = {}
        self.uploads: dict[str, str] = {}
        self.fee_paid = False
        self.submitted_ref = ""
        self.submit_calls = 0

    def search_notifications(self, preferences: dict[str, Any]) -> list[RecruitmentNotification]:
        return list(self.notifications)

    def inspect_form(self, job_id: str) -> list[FormField]:
        return [
            FormField("el_name", "full_name", "Full Name", "AXTextField", "text", page_id="page_1", page_version=self.page_version, value=self.values.get("el_name", "")),
            FormField("el_email", "email", "Email Address", "AXTextField", "text", page_id="page_1", page_version=self.page_version, value=self.values.get("el_email", "")),
            FormField("el_dob", "date_of_birth", "Date of Birth", "AXTextField", "date", page_id="page_1", page_version=self.page_version, value=self.values.get("el_dob", "")),
            FormField("el_state", "preferred_exam_city", "Exam City", "AXPopUpButton", "dropdown", page_id="page_2", page_version=self.page_version, options=("Hyderabad", "Vijayawada", "Bengaluru"), value=self.values.get("el_state", "")),
            FormField("el_deg", "degree_certificate", "Degree Certificate PDF", "AXButton", "file", page_id="page_2", page_version=self.page_version, value=self.uploads.get("el_deg", "")),
            FormField("el_cap", "captcha", "Portal CAPTCHA", "AXTextField", "captcha", page_id="page_3", page_version=self.page_version, value=self.values.get("el_cap", "")),
            FormField("el_decl", "legal_declaration", "I declare all facts are true", "AXCheckBox", "checkbox", page_id="page_3", page_version=self.page_version, value=self.values.get("el_decl", "")),
        ]

    def fill_field(self, job_id: str, element_id: str, value: Any, *, expected_page_version: int) -> tuple[bool, str]:
        if expected_page_version != self.page_version:
            return False, "stale_page_version"
        self.values[element_id] = str(value)
        return True, ""

    def upload_document(self, job_id: str, element_id: str, file_path: str) -> tuple[bool, str]:
        self.uploads[element_id] = Path(file_path).name
        return True, ""

    def get_field_value(self, job_id: str, element_id: str) -> str:
        return self.uploads.get(element_id, self.values.get(element_id, ""))

    def pay_fee(self, job_id: str, amount_inr: int) -> tuple[bool, str]:
        self.fee_paid = True
        return True, f"DEMO-PAY-{amount_inr}"

    def lookup_existing_submission(self, job_id: str) -> str:
        return self.submitted_ref

    def submit_application(self, job_id: str) -> tuple[bool, str]:
        self.submit_calls += 1
        if not self.submitted_ref:
            self.submitted_ref = "DEMO-APP-2026-0042"
        return True, self.submitted_ref


def build_demo_govt_job_fixture(
    *,
    tasks: TaskStore | None = None,
    provider: Provider | None = None,
    session_id: str = "demo_session",
    conversation_id: str = "demo_conv",
    language: str = "mixed",
    ack_output_dir: Path | None = None,
) -> tuple[JobApplicationWorkflow, DemoGovtJobPortal]:
    """Build a fully synthetic offline government job application demo (zero real data/network)."""
    portal = DemoGovtJobPortal()
    wf = JobApplicationWorkflow(
        portal=portal,
        tasks=tasks,
        provider=provider,
        session_id=session_id,
        conversation_id=conversation_id,
        language=language,
        trusted_demo_domains=frozenset({DemoGovtJobPortal.DEMO_DOMAIN}),
        ack_output_dir=ack_output_dir,
    )
    return wf, portal


__all__ = [
    "ApplicantProfile",
    "BrowserBackedRecruitmentFetcher",
    "BrowserFetchResult",
    "DemoGovtJobPortal",
    "EligibilityRow",
    "EligibilityStatus",
    "FormField",
    "JobApplicationWorkflow",
    "JobPortalBackend",
    "MappedFieldAction",
    "NEVER_INFER_FIELDS",
    "NEVER_SEND_TO_GEMINI_FIELDS",
    "OFFICIAL_DOMAIN_SUFFIXES",
    "OfficialDiscoveryReport",
    "OfficialRecruitmentDiscoveryAdapter",
    "RecruitmentNotification",
    "build_demo_govt_job_fixture",
    "evaluate_eligibility",
    "extract_official_pdf_notification",
    "extract_recruitment_notices_from_ax",
    "is_official_govt_domain",
    "map_form_fields",
]
