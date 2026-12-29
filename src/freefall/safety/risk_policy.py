"""Centralized semantic risk classification and task-scoped authorization (P0.1.14).

Sits directly inside DROP's authoritative execution boundary (`WireGate` /
`SafetyGate` + `WireSinkBrowserCommandRunner`) — never as a separate bypass.

Key invariants:
- `TIER_0_READ_ONLY` (0): read-only discovery/inspection/status -> auto-allow.
- `TIER_1_LOW_RISK_REVERSIBLE` (1): ordinary reversible action (public search,
  approved navigation, scrolling, typing into a search box) -> auto-allow
  strictly when covered by an active, unexpired, matching `TaskScope`.
- `TIER_2_CONSEQUENTIAL` (2): forms, emails, messages, uploads, publishing,
  sharing, sensitive queries, or actions outside task scope -> ALWAYS explicit
  confirmation (`force=True`).
- `TIER_3_HIGH_IMPACT` (3): payments, purchases, deletions, security changes,
  credentials, OTP, irreversible actions -> ALWAYS strong confirmation
  (`force=True`), never bypassed even when `confirmations=False`.
- Unknown or ambiguous actions fail closed to `TIER_2_CONSEQUENTIAL`.
- `focused=True` identifies a target element; it is NEVER user consent.
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any
from urllib.parse import parse_qs, unquote_plus, urlencode, urlsplit

from ..elements import SECURE_ROLES
from .validators import validate_safe_url

YOUTUBE_SEARCH_HOST = "www.youtube.com"
YOUTUBE_SEARCH_ALLOWED_HOSTS: frozenset[str] = frozenset({"www.youtube.com", "youtube.com"})
YOUTUBE_SEARCH_PATH = "/results"


class RiskTier(IntEnum):
    TIER_0_READ_ONLY = 0
    TIER_1_LOW_RISK_REVERSIBLE = 1
    TIER_2_CONSEQUENTIAL = 2
    TIER_3_HIGH_IMPACT = 3


_READ_ONLY_VERBS: frozenset[str] = frozenset({"inspect", "el_point", "point_at"})
_LOW_RISK_UI_VERBS: frozenset[str] = frozenset({"scroll", "el_focus"})

# Semantic consequence patterns (never rely on command verbs alone).
_TIER_3_RE = re.compile(
    r"\b("
    r"pay|payment|purchase|buy\s+now|checkout|place\s+order|order\s+now|donate|billing|credit\s+card|debit\s+card|"
    r"bank\s+transfer|wire\s+transfer|upi|cvv|iban|"
    r"delete|remove\s+permanently|empty\s+trash|erase|wipe|format\s+disk|factory\s+reset|destroy|drop\s+table|"
    r"password|passcode|otp|one[- ]time\s+(?:code|password)|2fa|mfa|verification\s+code|secret\s+key|"
    r"api[- ]?key|private\s+key|security\s+settings?|permissions?|grant\s+admin|revoke\s+access|sign\s+out|"
    r"deactivate\s+account|close\s+account|irreversible"
    r")\b",
    re.I,
)
_TIER_2_RE = re.compile(
    r"\b("
    r"send|reply|forward|email|mail|message|chat|dm|post|publish|share|tweet|comment|upload|attach|"
    r"submit\s+application|apply\s+now|sign\s+in|log\s*in|register|sign\s+up|create\s+account|"
    r"subscribe|unsubscribe|like|follow|unfollow|download|install|update\s+profile|edit\s+profile|"
    r"save\s+changes|change\s+email|change\s+address|invite|transfer|book\s+now|reserve|confirm\s+booking"
    r")\b",
    re.I,
)
_SEARCH_INPUT_ROLES: frozenset[str] = frozenset({"AXSearchField", "AXTextField", "AXComboBox"})
_SEARCH_LABEL_RE = re.compile(r"\b(search|find|query|వెతుకు|శోధించు)\b", re.I)

# Sensitive personal/credential patterns that disqualify a query from Tier 1 auto-execution.
_EMAIL_RE = re.compile(r"\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b", re.I)
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\s\-()]{8,}\d)(?!\d)")
_CARD_OR_ID_DIGITS_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,19}(?!\d)")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_API_KEY_PREFIX_RE = re.compile(
    r"\b(?:sk-[a-z0-9]{12,}|AIza[0-9A-Za-z\-_]{20,}|ghp_[0-9A-Za-z]{20,}|AKIA[0-9A-Z]{16})\b"
)
_CREDENTIAL_TERM_RE = re.compile(
    r"\b("
    r"password|passcode|otp|one[- ]time\s+code|pin\s+number|cvv|cvc|"
    r"secret\s+key|api\s+key|bearer\s+token"
    r")\b",
    re.I,
)
_PERSONAL_TERM_RE = re.compile(
    r"\b("
    r"ssn|social\s+security|aadhaar|aadhar|pan\s+card|passport\s+number|driver'?s?\s+license|"
    r"bank\s+account|routing\s+number|ifsc|iban|credit\s+card|debit\s+card|account\s+number|"
    r"my\s+(?:home\s+)?address|date\s+of\s+birth|medical\s+record|salary|tax\s+return"
    r")\b",
    re.I,
)


def _norm(value: Any) -> str:
    return " ".join(str(value or "").split()).strip().lower()


def validate_youtube_search_url(url: str, *, expected_query: str = "") -> tuple[bool, str]:
    """Strictly validate a direct YouTube HTTPS search-results URL.

    Enforces: HTTPS only, no credentials, port absent or 443, no fragment, exact
    YouTube hostname (`www.youtube.com` or `youtube.com`), exact `/results` path,
    exactly one `search_query` parameter with zero unexpected params, SSRF safety
    via `validate_safe_url`, and exact normalized query match when specified.
    """
    if not isinstance(url, str) or not url.strip():
        return False, "empty_url"
    if url != url.strip() or not url.isprintable():
        return False, "malformed_url"
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False, "malformed_url"
    if parsed.scheme.lower() != "https":
        return False, "https_required"
    if parsed.username is not None or parsed.password is not None:
        return False, "credentials_not_allowed"
    try:
        port = parsed.port
    except ValueError:
        return False, "invalid_port"
    if port is not None and port != 443:
        return False, "unexpected_port"
    if parsed.fragment:
        return False, "fragment_not_allowed"
    host = (parsed.hostname or "").lower()
    if host not in YOUTUBE_SEARCH_ALLOWED_HOSTS:
        return False, "disallowed_host"
    if parsed.path != YOUTUBE_SEARCH_PATH:
        return False, "invalid_path"
    try:
        qs = parse_qs(parsed.query, keep_blank_values=True, strict_parsing=True)
    except ValueError:
        return False, "malformed_query"
    if set(qs.keys()) != {"search_query"}:
        return False, "unexpected_query_param"
    vals = qs["search_query"]
    if len(vals) != 1:
        return False, "duplicate_search_query"
    norm_got = _norm(vals[0])
    if not norm_got:
        return False, "empty_search_query"
    if expected_query and norm_got != _norm(expected_query):
        return False, "query_mismatch"
    safe_err = validate_safe_url(url)
    if safe_err is not None:
        return False, safe_err or "unsafe_url"
    return True, ""


def build_youtube_search_url(query: str) -> str:
    """Build and validate `https://www.youtube.com/results?search_query=<encoded>`."""
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    clean = " ".join(query.split()).strip()
    if not clean or len(clean) > 200 or not clean.isprintable() or "\n" in query or "\r" in query:
        raise ValueError("query must be 1-200 printable single-line characters")
    url = f"https://{YOUTUBE_SEARCH_HOST}{YOUTUBE_SEARCH_PATH}?{urlencode({'search_query': clean})}"
    ok, reason = validate_youtube_search_url(url, expected_query=clean)
    if not ok:
        raise ValueError(f"invalid YouTube search URL: {reason}")
    return url


def _host_allowed(url_or_host: str, allowed_origins: frozenset[str]) -> bool:
    if not url_or_host or not allowed_origins:
        return False
    raw = url_or_host.strip().lower()
    host = (urlsplit(raw).hostname or "").lower() if "://" in raw else raw
    if not host:
        return False
    for origin in allowed_origins:
        base = origin.strip().lower().removeprefix("www.")
        if base and (host == base or host.endswith("." + base)):
            return True
    return False


def contains_sensitive_data(text: str) -> str:
    """Return the matched sensitive data category name, or `''` if the text appears public/non-sensitive."""
    if not isinstance(text, str) or not text.strip():
        return ""
    if _API_KEY_PREFIX_RE.search(text):
        return "api_key_or_token"
    if _SSN_RE.search(text):
        return "government_id"
    if _CARD_OR_ID_DIGITS_RE.search(text):
        return "card_or_account_digits"
    if _EMAIL_RE.search(text):
        return "email_address"
    if _PHONE_RE.search(text):
        return "phone_number"
    if _CREDENTIAL_TERM_RE.search(text):
        return "credential_term"
    if _PERSONAL_TERM_RE.search(text):
        return "sensitive_personal_term"
    return ""


def _sensitive_tier(category: str) -> RiskTier:
    if category in ("api_key_or_token", "card_or_account_digits", "government_id", "credential_term"):
        return RiskTier.TIER_3_HIGH_IMPACT
    return RiskTier.TIER_2_CONSEQUENTIAL


def _element_text(el: dict[str, Any] | None) -> str:
    if not isinstance(el, dict):
        return ""
    return " ".join(str(el.get(k) or "") for k in ("title", "label", "placeholder", "id", "help", "dialog", "ancestor"))


def _is_search_field(el: dict[str, Any] | None) -> bool:
    if not isinstance(el, dict):
        return False
    role = str(el.get("role") or "")
    if role in SECURE_ROLES:
        return False
    if role == "AXSearchField":
        return True
    return role in _SEARCH_INPUT_ROLES and bool(_SEARCH_LABEL_RE.search(_element_text(el)))


@dataclass(frozen=True)
class ReturnContextClassification:
    """Contextual classification of pressing Return/Enter (Sprint 1.5 Part 3)."""

    context: str  # "unknown_focus" | "chatgpt_or_chat_send" | "multiline_editor_newline" | "single_line_search" | "submit_button_activation" | "form_field_confirm"
    tier: RiskTier
    requires_confirmation: bool
    strong_confirmation: bool
    prefer_semantic_control: bool
    recommended_action: str
    side_effect: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "context": self.context,
            "tier": int(self.tier),
            "requires_confirmation": self.requires_confirmation,
            "strong_confirmation": self.strong_confirmation,
            "prefer_semantic_control": self.prefer_semantic_control,
            "recommended_action": self.recommended_action,
            "side_effect": self.side_effect,
            "reason": self.reason,
        }


_CHAT_COMPOSER_RE = re.compile(
    r"\b(?:ask\s+chatgpt|chatgpt|claude|gemini|copilot|message\s+(?:input|box|composer)?|send\s+(?:a\s+)?message|chat|reply\s+box|dm|prompt)\b",
    re.I,
)
_SUBMIT_BTN_RE = re.compile(
    r"\b(?:submit|final\s+submit|apply(?:\s+now)?|confirm\s+application|place\s+order|pay(?:\s+now)?|checkout|declare|certify|send)\b",
    re.I,
)
_EDITOR_BUNDLE_IDS: frozenset[str] = frozenset(
    {
        "com.apple.textedit",
        "com.apple.notes",
        "com.apple.pages",
        "com.microsoft.word",
        "com.microsoft.vscode",
        "com.todesktop.230313mzl4w4u92",
        "md.obsidian",
    }
)
_MULTILINE_AX_ROLES: frozenset[str] = frozenset({"AXTextArea", "textarea", "document"})
_BUTTON_AX_ROLES: frozenset[str] = frozenset({"AXButton", "button"})
_SINGLE_LINE_FORM_ROLES: frozenset[str] = frozenset({"AXTextField", "textfield", "AXComboBox", "combobox"})


def classify_return_context(
    target_element: dict[str, Any] | None,
    *,
    bundle_id: str = "",
    current_url: str = "",
    keys_down: tuple[str, ...] | frozenset[str] = (),
    has_associated_submit_button: bool = False,
    focus_verified: bool = False,
) -> ReturnContextClassification:
    """Differentiate Return/Enter semantics across chat sends, editors, search boxes, buttons, and forms."""
    if not isinstance(target_element, dict) or not focus_verified:
        return ReturnContextClassification(
            context="unknown_focus",
            tier=RiskTier.TIER_2_CONSEQUENTIAL,
            requires_confirmation=True,
            strong_confirmation=False,
            prefer_semantic_control=True,
            recommended_action="inspect_focus_or_click_verified_control",
            side_effect="unknown_may_submit_or_send",
            reason="focused element is unknown or unverified",
        )

    role = str(target_element.get("role") or "")
    label_text = _element_text(target_element)
    keys = {k.lower() for k in keys_down}
    shift_newline = "shift" in keys and keys <= {"return", "shift"}
    app_low = (bundle_id or "").strip().lower()
    url_low = (current_url or "").lower()

    # 1. Button activation (submit/apply/pay vs harmless button).
    if role in _BUTTON_AX_ROLES:
        if _TIER_3_RE.search(label_text) or re.search(r"\b(?:final\s+submit|pay|payment|checkout|declare|certify)\b", label_text, re.I):
            return ReturnContextClassification(
                context="submit_button_activation",
                tier=RiskTier.TIER_3_HIGH_IMPACT,
                requires_confirmation=True,
                strong_confirmation=True,
                prefer_semantic_control=True,
                recommended_action="ax_confirm_button_after_strong_approval",
                side_effect="final_submission_or_payment_or_declaration",
                reason="high-impact submit/payment/declaration button",
            )
        if _SUBMIT_BTN_RE.search(label_text):
            return ReturnContextClassification(
                context="submit_button_activation",
                tier=RiskTier.TIER_2_CONSEQUENTIAL,
                requires_confirmation=True,
                strong_confirmation=False,
                prefer_semantic_control=True,
                recommended_action="ax_confirm_button_after_approval",
                side_effect="submits_form_or_external_action",
                reason="submit button activation",
            )

    # 2. ChatGPT / chat composer external message send.
    is_chat = bool(_CHAT_COMPOSER_RE.search(label_text)) or ("chatgpt.com" in url_low and role in _MULTILINE_AX_ROLES | _SINGLE_LINE_FORM_ROLES)
    if is_chat:
        if shift_newline and role in _MULTILINE_AX_ROLES:
            return ReturnContextClassification(
                context="multiline_editor_newline",
                tier=RiskTier.TIER_1_LOW_RISK_REVERSIBLE,
                requires_confirmation=False,
                strong_confirmation=False,
                prefer_semantic_control=False,
                recommended_action="shift_return_newline",
                side_effect="inserts_newline_only",
                reason="Shift+Return inserts a newline in a multiline chat box without sending",
            )
        return ReturnContextClassification(
            context="chatgpt_or_chat_send",
            tier=RiskTier.TIER_2_CONSEQUENTIAL,
            requires_confirmation=True,
            strong_confirmation=False,
            prefer_semantic_control=True,
            recommended_action="click_send_button_after_approval",
            side_effect="sends_external_chat_message",
            reason="Return in chat composer (e.g. 'Ask ChatGPT') sends an external message",
        )

    # 3. Single-line search field.
    if _is_search_field(target_element):
        return ReturnContextClassification(
            context="single_line_search",
            tier=RiskTier.TIER_1_LOW_RISK_REVERSIBLE,
            requires_confirmation=False,
            strong_confirmation=False,
            prefer_semantic_control=False,
            recommended_action="submit_search_in_scope",
            side_effect="submits_public_search_query",
            reason="single-line search input",
        )

    # 4. Multiline editor textarea/document (newline, not send).
    if role in _MULTILINE_AX_ROLES and (app_low in _EDITOR_BUNDLE_IDS or shift_newline):
        return ReturnContextClassification(
            context="multiline_editor_newline",
            tier=RiskTier.TIER_1_LOW_RISK_REVERSIBLE,
            requires_confirmation=False,
            strong_confirmation=False,
            prefer_semantic_control=False,
            recommended_action="insert_newline",
            side_effect="inserts_newline_in_local_editor",
            reason="multiline editor newline does not send or submit",
        )

    # 5. Ordinary form input where Return may trigger form submit.
    return ReturnContextClassification(
        context="form_field_confirm",
        tier=RiskTier.TIER_2_CONSEQUENTIAL,
        requires_confirmation=True,
        strong_confirmation=False,
        prefer_semantic_control=has_associated_submit_button,
        recommended_action="use_semantic_field_next_or_explicit_submit_button" if has_associated_submit_button else "confirm_before_return",
        side_effect="may_submit_form",
        reason="Return inside a non-search form input may trigger submission",
    )


@dataclass(frozen=True)
class TaskScope:
    """Immutable, single-task authorization grant bound to exact intent, destination, query, and expiry."""

    intent: str
    allowed_bundle_id: str = ""
    allowed_origins: frozenset[str] = frozenset()
    allowed_query: str = ""
    allowed_search_url: str = ""
    allowed_verbs: frozenset[str] = frozenset()
    allowed_fields: frozenset[str] = frozenset()
    allowed_document_paths: frozenset[str] = frozenset()
    expires_at: float | None = None
    max_submits: int = 1
    task_id: str = field(default_factory=lambda: f"task_{uuid.uuid4().hex[:12]}")
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _state: dict[str, Any] = field(
        default_factory=lambda: {"revoked": False, "submits_used": 0},
        repr=False,
        compare=False,
    )

    def is_active(self, *, now: float | None = None) -> bool:
        with self._lock:
            if self._state["revoked"]:
                return False
        if self.expires_at is None:
            return True
        return (time.monotonic() if now is None else now) <= self.expires_at

    def revoke(self) -> None:
        with self._lock:
            self._state["revoked"] = True

    def remaining_submits(self) -> int:
        with self._lock:
            return max(0, self.max_submits - int(self._state["submits_used"]))

    def consume_submit(self) -> bool:
        """Atomically consume one submit slot; returns False when already exhausted or revoked."""
        if not self.is_active():
            return False
        with self._lock:
            if self._state["revoked"] or int(self._state["submits_used"]) >= self.max_submits:
                return False
            self._state["submits_used"] = int(self._state["submits_used"]) + 1
            return True


def make_public_search_scope(
    *,
    bundle_id: str,
    url: str,
    query: str,
    timeout_s: float = 30.0,
    direct_search: bool = False,
) -> TaskScope:
    """Create a tight single-task scope for one public search.

    When `direct_search=True`, authorizes ONLY `open` of the exact validated
    YouTube `/results?search_query=<encoded>` HTTPS URL (plus read-only `inspect`)
    with a single-action budget (`max_submits=1`) — no typing, no Return, no
    arbitrary navigation.
    """
    norm_q = _norm(query)
    if direct_search:
        if contains_sensitive_data(query):
            raise ValueError("sensitive query cannot receive direct public search TaskScope")
        search_url = build_youtube_search_url(query)
        return TaskScope(
            intent="public_web_search",
            allowed_bundle_id=(bundle_id or "").strip().lower(),
            allowed_origins=YOUTUBE_SEARCH_ALLOWED_HOSTS,
            allowed_query=norm_q,
            allowed_search_url=search_url,
            allowed_verbs=frozenset({"open", "inspect"}),
            expires_at=time.monotonic() + max(1.0, float(timeout_s)),
            max_submits=1,
        )
    host = (urlsplit(url).hostname or "").lower().removeprefix("www.")
    origins = frozenset({host}) if host else frozenset()
    return TaskScope(
        intent="public_web_search",
        allowed_bundle_id=(bundle_id or "").strip().lower(),
        allowed_origins=origins,
        allowed_query=norm_q,
        allowed_verbs=frozenset({"open", "el_type", "press", "inspect", "el_focus", "scroll"}),
        expires_at=time.monotonic() + max(1.0, float(timeout_s)),
        max_submits=1,
    )


def make_form_fill_scope(
    *,
    bundle_id: str,
    domain: str,
    allowed_fields: tuple[str, ...] | frozenset[str],
    allowed_document_paths: tuple[str, ...] | frozenset[str] = (),
    timeout_s: float = 600.0,
    task_id: str = "",
) -> TaskScope:
    """Create a single Tier-2 task-scoped approval covering approved form fields on one official domain.

    Never authorizes final submission, declarations, payments, or unapproved uploads.
    """
    clean_domain = (domain or "").strip().lower().removeprefix("www.")
    if not clean_domain or "/" in clean_domain or " " in clean_domain:
        raise ValueError("form fill scope requires a single valid hostname")
    return TaskScope(
        intent="job_application_fill",
        allowed_bundle_id=(bundle_id or "").strip().lower(),
        allowed_origins=frozenset({clean_domain}),
        allowed_verbs=frozenset({"inspect", "scroll", "el_focus", "el_type", "el_select", "open"}),
        allowed_fields=frozenset(f.strip().lower() for f in allowed_fields if str(f).strip()),
        allowed_document_paths=frozenset(str(p).strip() for p in allowed_document_paths if str(p).strip()),
        expires_at=time.monotonic() + max(1.0, float(timeout_s)),
        max_submits=0,  # NEVER authorizes submit inside a fill scope!
        task_id=task_id or f"task_{uuid.uuid4().hex[:12]}",
    )


@dataclass(frozen=True)
class RiskAssessment:
    tier: RiskTier
    auto_allowed: bool
    requires_confirmation: bool
    strong_confirmation: bool
    task_scoped: bool
    reason: str
    authorization_source: str  # "read_only" | "task_scope" | "confirmation_required" | "denied"


def _confirm(tier: RiskTier, reason: str) -> RiskAssessment:
    return RiskAssessment(
        tier=tier,
        auto_allowed=False,
        requires_confirmation=True,
        strong_confirmation=(tier >= RiskTier.TIER_3_HIGH_IMPACT),
        task_scoped=False,
        reason=reason,
        authorization_source="confirmation_required",
    )


def classify_action(
    *,
    verb: str,
    bundle_id: str = "",
    target_url: str = "",
    current_url: str = "",
    text: str = "",
    target_element: dict[str, Any] | None = None,
    screen_elements: tuple[dict[str, Any], ...] | list[dict[str, Any]] = (),
    task_scope: TaskScope | None = None,
    action_description: str = "",
    intent_hint: str = "",
    focus_verified: bool = False,
) -> RiskAssessment:
    """Classify an action semantically across Tiers 0-3 using intent, target, destination, and data."""
    v = (verb or "").strip().lower()

    # Tier 0: strictly read-only operations.
    if v in _READ_ONLY_VERBS:
        return RiskAssessment(
            tier=RiskTier.TIER_0_READ_ONLY,
            auto_allowed=True,
            requires_confirmation=False,
            strong_confirmation=False,
            task_scoped=False,
            reason="read-only operation",
            authorization_source="read_only",
        )

    el_role = str((target_element or {}).get("role") or "")
    if el_role in SECURE_ROLES:
        return _confirm(RiskTier.TIER_3_HIGH_IMPACT, "secure credential field")

    # Inspect combined semantic text (target, description, intent hint).
    el_txt = _element_text(target_element)
    semantic_txt = " ".join(x for x in (el_txt, action_description, intent_hint) if x)
    if _TIER_3_RE.search(semantic_txt):
        return _confirm(RiskTier.TIER_3_HIGH_IMPACT, "high-impact or irreversible action")
    if _TIER_2_RE.search(semantic_txt):
        return _confirm(RiskTier.TIER_2_CONSEQUENTIAL, "consequential action requires explicit confirmation")

    # Check data/query sensitivity across typed text and URL query strings (URL-decoded!).
    data_text = text
    if target_url and "?" in target_url:
        data_text = f"{data_text} {unquote_plus(urlsplit(target_url).query)}"
    sens = contains_sensitive_data(data_text)
    if sens:
        return _confirm(_sensitive_tier(sens), f"sensitive data detected ({sens})")

    # Any screen-wide password/payment form context stays strict for submit/return.
    if v == "press" and any(str(e.get("role") or "") in SECURE_ROLES for e in screen_elements if isinstance(e, dict)):
        # Do not escalate ordinary public search when the target element itself is explicitly a verified search field
        # matching the active TaskScope; otherwise fail closed.
        if not (
            focus_verified
            and _is_search_field(target_element)
            and task_scope is not None
            and task_scope.is_active()
            and task_scope.intent == "public_web_search"
        ):
            return _confirm(RiskTier.TIER_3_HIGH_IMPACT, "password field present on active page")

    # Task-scoped Tier 1 evaluation for `public_web_search`.
    if task_scope is None or not task_scope.is_active():
        return _confirm(RiskTier.TIER_2_CONSEQUENTIAL, "no active task-scoped authorization")
    if task_scope.allowed_bundle_id and (bundle_id or "").strip().lower() != task_scope.allowed_bundle_id:
        return _confirm(RiskTier.TIER_2_CONSEQUENTIAL, "action targets an unauthorized application")
    if task_scope.allowed_verbs and v not in task_scope.allowed_verbs:
        return _confirm(RiskTier.TIER_2_CONSEQUENTIAL, "action verb is outside active task scope")

    if task_scope.intent == "public_web_search":
        if v == "open":
            if task_scope.allowed_search_url:
                ok_url, url_reason = validate_youtube_search_url(target_url, expected_query=task_scope.allowed_query)
                if not ok_url:
                    return _confirm(RiskTier.TIER_2_CONSEQUENTIAL, f"direct search navigation rejected ({url_reason})")
                if task_scope.remaining_submits() <= 0:
                    return _confirm(RiskTier.TIER_2_CONSEQUENTIAL, "task-scoped search action limit reached")
                return RiskAssessment(
                    tier=RiskTier.TIER_1_LOW_RISK_REVERSIBLE,
                    auto_allowed=True,
                    requires_confirmation=False,
                    strong_confirmation=False,
                    task_scoped=True,
                    reason="exact direct public search navigation within task scope",
                    authorization_source="task_scope",
                )
            if target_url and _host_allowed(target_url, task_scope.allowed_origins):
                return RiskAssessment(
                    tier=RiskTier.TIER_1_LOW_RISK_REVERSIBLE,
                    auto_allowed=True,
                    requires_confirmation=False,
                    strong_confirmation=False,
                    task_scoped=True,
                    reason="navigation within authorized public search scope",
                    authorization_source="task_scope",
                )
            return _confirm(RiskTier.TIER_2_CONSEQUENTIAL, "navigation destination is outside task scope")

        if v in _LOW_RISK_UI_VERBS:
            if current_url and not _host_allowed(current_url, task_scope.allowed_origins):
                return _confirm(RiskTier.TIER_2_CONSEQUENTIAL, "page origin is outside task scope")
            return RiskAssessment(
                tier=RiskTier.TIER_1_LOW_RISK_REVERSIBLE,
                auto_allowed=True,
                requires_confirmation=False,
                strong_confirmation=False,
                task_scoped=True,
                reason="low-risk reversible control within task scope",
                authorization_source="task_scope",
            )

        if v == "el_type":
            if (
                _is_search_field(target_element)
                and _norm(text) == task_scope.allowed_query
                and (not current_url or _host_allowed(current_url, task_scope.allowed_origins))
            ):
                return RiskAssessment(
                    tier=RiskTier.TIER_1_LOW_RISK_REVERSIBLE,
                    auto_allowed=True,
                    requires_confirmation=False,
                    strong_confirmation=False,
                    task_scoped=True,
                    reason="public query typing within authorized search scope",
                    authorization_source="task_scope",
                )
            return _confirm(RiskTier.TIER_2_CONSEQUENTIAL, "typed text or field is outside authorized search scope")

        if v == "press":
            # Only a single public search submission against a positively focused search input
            # holding the exact authorized query on the authorized host qualifies for Tier 1.
            if (
                focus_verified
                and _is_search_field(target_element)
                and _host_allowed(current_url, task_scope.allowed_origins)
                and _norm((target_element or {}).get("value")) == task_scope.allowed_query
                and task_scope.remaining_submits() > 0
            ):
                return RiskAssessment(
                    tier=RiskTier.TIER_1_LOW_RISK_REVERSIBLE,
                    auto_allowed=True,
                    requires_confirmation=False,
                    strong_confirmation=False,
                    task_scoped=True,
                    reason="public search submission within authorized task scope",
                    authorization_source="task_scope",
                )
            return _confirm(RiskTier.TIER_2_CONSEQUENTIAL, "press action does not match authorized public search")

    if task_scope.intent == "job_application_fill":
        if current_url and not _host_allowed(current_url, task_scope.allowed_origins):
            return _confirm(RiskTier.TIER_2_CONSEQUENTIAL, "page domain is outside approved application scope")
        if v in _LOW_RISK_UI_VERBS or v == "open":
            if v == "open" and target_url and not _host_allowed(target_url, task_scope.allowed_origins):
                return _confirm(RiskTier.TIER_2_CONSEQUENTIAL, "navigation destination is outside approved portal")
            return RiskAssessment(
                tier=RiskTier.TIER_1_LOW_RISK_REVERSIBLE,
                auto_allowed=True,
                requires_confirmation=False,
                strong_confirmation=False,
                task_scoped=True,
                reason="reversible navigation/UI action within approved application scope",
                authorization_source="task_scope",
            )
        if v in ("el_type", "el_select"):
            field_key = _norm((target_element or {}).get("field_key") or (target_element or {}).get("name") or (target_element or {}).get("label"))
            if field_key and field_key in task_scope.allowed_fields:
                return RiskAssessment(
                    tier=RiskTier.TIER_2_CONSEQUENTIAL,
                    auto_allowed=True,
                    requires_confirmation=False,
                    strong_confirmation=False,
                    task_scoped=True,
                    reason="approved field covered by active task-scoped form-fill approval",
                    authorization_source="task_scope",
                )
            return _confirm(RiskTier.TIER_2_CONSEQUENTIAL, "field is outside approved form-fill scope")
        # Submission, declarations, uploads, or blind Return always require explicit boundary approval.
        return _confirm(RiskTier.TIER_3_HIGH_IMPACT, "action exceeds form-fill scope (submit/declaration/payment requires separate confirmation)")

    # Unknown or ambiguous action: fail closed.
    return _confirm(RiskTier.TIER_2_CONSEQUENTIAL, "unclassified or ambiguous action")


__all__ = [
    "YOUTUBE_SEARCH_ALLOWED_HOSTS",
    "YOUTUBE_SEARCH_HOST",
    "YOUTUBE_SEARCH_PATH",
    "ReturnContextClassification",
    "RiskAssessment",
    "RiskTier",
    "TaskScope",
    "build_youtube_search_url",
    "classify_action",
    "classify_return_context",
    "contains_sensitive_data",
    "make_form_fill_scope",
    "make_public_search_scope",
    "validate_youtube_search_url",
]
