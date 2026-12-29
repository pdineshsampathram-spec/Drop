"""Live-capable browser runner adapting Freefall's `Session`/`WireSink`/`WireGate` (M3.1).

Reuses upstream Freefall verbatim (zero duplicate engines):
- `Session` (`ring`, `elements`, `state`, `ws`, `request`, `emit`, `validate_mode`)
- `WireSink` (`computer.commands` wire payload, hold check, stale check, mode check)
- `WireGate` (`SafetyGate` rules, risk scoring, `confirm.request`, `confirmed` flag)
- `freefall.commands` (`ELEMENT_REF_VERBS`, `GUIDE_VERBS`, `MUTATING`, `Command`)
- `freefall.elements` (`ElementTable`, `SECURE_ROLES`)
- `freefall.open_links.link_error` (URL sanity for readback from AX address bar)

Honest URL readback note (verified against `ClientSession.swift` / `Protocol.swift`):
- Upstream `FreefallClient` does NOT currently include a dedicated page `url` field in
  `client.state`, `ax.elements`, or `computer.commands` acks (`observed.open == "url"`
  only confirms macOS handed the URL to a handler registered for both http and https).
- Therefore `extract_url_from_element_table()` reads ONLY a genuine `http`/`https` URL
  exposed in an Accessibility address bar / `AXWebArea` value, and otherwise returns `""`
  (never fabricates a URL from `open` acknowledgement alone).
"""

from __future__ import annotations

import asyncio
import dataclasses
import math
import re
from contextlib import suppress
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from ...commands import ELEMENT_REF_VERBS, GUIDE_VERBS, MUTATING, Command, element_describe
from ...elements import SECURE_ROLES, ElementTable, _clean_url
from ...open_links import link_error
from ...safety.gate import Verdict
from ...safety.risk_policy import RiskTier, TaskScope, classify_action
from ...safety.validators import validate_safe_url
from ...server.dispatch import WireGate, WireSink
from ...tlds import TLDS
from .browser import SUPPORTED_BROWSERS, BrowserCommandOutcome

_ADDRESS_BAR_ROLES: frozenset[str] = frozenset({"AXTextField", "AXComboBox", "AXWebArea"})
_ADDRESS_BAR_LABEL_RE = re.compile(
    r"\b(address(?:\s+and\s+search)?\s*bar|smart\s+search\s+field|url|location|omnibox)\b",
    re.I,
)
_EXPLICIT_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_OTHER_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:(?!\d+(?:[/?#]|$))")
_DOMAIN_LABEL_RE = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$", re.I | re.ASCII)


def redact_url_origin(raw_url: str) -> str:
    """Return `scheme://host[:port]` only (strips path, query, and fragment for privacy)."""
    if not raw_url or "://" not in raw_url:
        return ""
    try:
        parsed = urlsplit(raw_url.strip())
    except ValueError:
        return ""
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        return ""
    port = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme.lower()}://{parsed.hostname}{port}"


def normalize_omnibox_url(raw: str) -> str:
    """Strictly normalize an AX address-bar value to a safe HTTP/HTTPS URL, else `""`.

    Unlike `open_links.instant_link()`, never guesses search-engine URLs and rejects
    arbitrary text, whitespace, credentials, non-HTTP(S) schemes, private/local hosts,
    unknown TLDs, and non-default ports via existing `link_error` + `validate_safe_url`.
    """
    if not isinstance(raw, str):
        return ""
    val = raw.strip()
    if not val or len(val) > 2048:
        return ""
    if any(ch.isspace() for ch in val) or "\\" in val:
        return ""

    if _EXPLICIT_SCHEME_RE.match(val):
        scheme = val.split("://", 1)[0].lower()
        if scheme not in ("http", "https"):
            return ""
        candidate = val
    elif _OTHER_SCHEME_RE.match(val):
        # Reject javascript:, data:, file:, chrome:, mailto:, etc.
        return ""
    else:
        # Scheme-less Chromium/Brave omnibox form (e.g. `youtube.com`, `www.youtube.com/results?...`).
        authority = re.split(r"[/#?]", val, maxsplit=1)[0]
        if not authority or "@" in authority or authority.endswith(":"):
            return ""
        host, sep, port = authority.partition(":")
        if sep and not port.isdecimal():
            return ""
        if not _DOMAIN_LABEL_RE.fullmatch(host):
            return ""
        tld = host.rpartition(".")[2].lower()
        if tld not in TLDS:
            return ""
        candidate = "https://" + val

    if link_error(candidate) is not None:
        return ""
    if validate_safe_url(candidate, allow_http=True) is not None:
        return ""
    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return ""
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        return ""
    return candidate


def extract_url_from_element_table(table: ElementTable | None) -> str:
    """Return a single unambiguous validated `http`/`https` URL from AX address bar(s), else `""`.

    Identical duplicate toolbar entries collapse cleanly; conflicting URLs fail closed (`""`).
    """
    if table is None:
        return ""
    candidates: set[str] = set()
    for el in table.elements.values():
        raw_role = str(el.get("role") or "")
        if raw_role in SECURE_ROLES or raw_role not in _ADDRESS_BAR_ROLES:
            continue
        if raw_role != "AXWebArea":
            label = " ".join(str(el.get(k) or "") for k in ("title", "label", "placeholder", "id"))
            if not _ADDRESS_BAR_LABEL_RE.search(label):
                continue
        if raw_role == "AXWebArea":
            raw_u = el.get("url")
            if isinstance(raw_u, str):
                norm_u = normalize_omnibox_url(raw_u)
                if norm_u:
                    candidates.add(norm_u)
                    continue
        raw_val = el.get("value")
        if not isinstance(raw_val, str):
            continue
        normalized = normalize_omnibox_url(raw_val)
        if normalized:
            candidates.add(normalized)
    if len(candidates) != 1:
        # Either zero valid URLs or conflicting address-bar candidates: fail closed.
        return ""
    return next(iter(candidates))


def _norm_ws(value: Any) -> str:
    return " ".join(str(value or "").split()).strip().lower()


DEFAULT_FOCUS_PAIR_TIMEOUT_S = 0.6
_FOCUS_PAIR_WAIT_SLICE_S = 0.15


def _validate_focus_evidence(
    command: Command,
    *,
    elements: Any,
    latest_table: ElementTable | None,
    frame: Any,
) -> tuple[bool, dict[str, Any] | None, str]:
    """Validate optional native AX focus metadata bound to a supervised `press return` command.

    Returns `(has_focus_metadata, focused_element_or_None, error_reason)`.
    Fails closed when metadata is partial, stale, unfocused, secure, disabled, or query-mismatched.
    """
    args = command.args if isinstance(command.args, dict) else {}
    has_meta = any(k in args for k in ("focus_table", "focus_frame_seq", "focus_element_id", "focus_query"))
    if not has_meta:
        return False, None, ""
    if command.verb != "press" or list(args.get("keys") or []) != ["return"] or args.get("ax_only") is not True:
        return True, None, "focus evidence only applies to ax_only press return"
    focus_table = args.get("focus_table")
    focus_seq = args.get("focus_frame_seq")
    focus_el_id = args.get("focus_element_id")
    focus_query = args.get("focus_query")
    if not (isinstance(focus_table, str) and focus_table):
        return True, None, "missing focus_table"
    if type(focus_seq) is not int or focus_seq < 0:
        return True, None, "invalid focus_frame_seq"
    if type(focus_el_id) is not int or focus_el_id < 1:
        return True, None, "invalid focus_element_id"
    if not (isinstance(focus_query, str) and _norm_ws(focus_query)):
        return True, None, "missing focus_query"
    if latest_table is None or frame is None:
        return True, None, "element table or frame missing"
    if latest_table.table != focus_table:
        return True, None, "focus table does not match current element table"
    if (
        hasattr(frame, "width")
        and hasattr(frame, "height")
        and isinstance(frame.width, int)
        and isinstance(frame.height, int)
        and frame.width > 0
        and frame.height > 0
        and not latest_table.fits(frame.width, frame.height)
    ):
        return True, None, "focus_frame_mismatch: frame dimensions do not match element table"
    if latest_table.frame_seq < frame.seq:
        return True, None, "element table is older than newest frame"
    content_seq = int(getattr(elements, "content_seq", latest_table.frame_seq))
    if latest_table.frame_seq < focus_seq or content_seq < focus_seq:
        return True, None, "focus frame sequence is stale"
    el = latest_table.get(focus_el_id)
    if not isinstance(el, dict):
        return True, None, "focused element id not in current element table"
    role = str(el.get("role") or "")
    if role in SECURE_ROLES:
        return True, None, "focused element is a secure field"
    if el.get("enabled") is False:
        return True, None, "focused element is disabled"
    if el.get("focused") is not True:
        return True, None, "focused element is not positively focused"
    if _norm_ws(el.get("value")) != _norm_ws(focus_query):
        return True, None, "focused element value does not match requested query"
    return True, el, ""


async def _acquire_consistent_focus_pair(
    *,
    runner: WireSinkBrowserCommandRunner,
    command: Command,
    bundle_id: str,
    mode: str,
    timeout_s: float,
    cancel: Any,
) -> tuple[Any | None, ElementTable | None, bool, dict[str, Any] | None, str, dict[str, Any]]:
    """Acquire a consistent `(Frame, ElementTable)` pair for `ax_only` focus-verified submission.

    Waits (bounded, monotonic) ONLY when a newer frame arrived before its paired AX publication
    (full table or protocol-verified `unchanged: true` heartbeat for the exact same `focus_table`).
    Revalidates focus, query, element identity, session connectivity, target app, and mode after
    every wake-up; never reuses stale focus evidence as describing a newer frame.
    """
    s = runner.session
    loop = asyncio.get_running_loop()
    eff_timeout = max(0.0, float(timeout_s)) if math.isfinite(timeout_s) else DEFAULT_FOCUS_PAIR_TIMEOUT_S
    deadline = loop.time() + eff_timeout
    elems = getattr(s, "elements", None)
    initial_content_gen = int(getattr(elems, "content_gen", 0)) if elems is not None else 0
    initial_content_seq = int(getattr(elems, "content_seq", -1)) if elems is not None else -1
    wait_attempts = 0
    last_frame: Any = None
    last_table: ElementTable | None = None

    while True:
        cancel.check()
        if runner.invalidated:
            return None, None, True, None, "runner_invalidated", {}
        if not runner.is_connected:
            return None, None, True, None, "wire_disconnected", {}
        if not runner._target_matches_session(bundle_id):
            return None, None, True, None, "off_target_app: session is bound to another app", {}
        eff_mode = str(getattr(s, "mode", "") or "")
        if eff_mode and mode != eff_mode:
            return None, None, True, None, "mode_mismatch: active session mode does not match request", {}

        frame = s.ring.newest() if getattr(s, "ring", None) is not None else None
        if frame is None:
            return None, None, False, None, "no_frame_available", {}
        latest_table = elems.snapshot() if elems is not None else None
        has_meta, focused_el, focus_err = _validate_focus_evidence(
            command,
            elements=elems,
            latest_table=latest_table,
            frame=frame,
        )
        if not has_meta:
            return frame, latest_table, False, None, "", {}

        last_frame, last_table = frame, latest_table
        if focused_el is not None:
            # Guard against a frame landing synchronously between snapshot and return.
            cur_frame = s.ring.newest() if getattr(s, "ring", None) is not None else None
            if cur_frame is not None and latest_table is not None and cur_frame.seq > latest_table.frame_seq:
                frame = cur_frame
                focus_err = "element table is older than newest frame"
            else:
                cur_gen = int(getattr(elems, "content_gen", 0)) if elems is not None else 0
                cur_cseq = int(getattr(elems, "content_seq", -1)) if elems is not None else -1
                pair_info = {
                    "focus_pair_waits": wait_attempts,
                    "focus_pair_frame_seq": int(frame.seq),
                    "focus_pair_table_seq": int(latest_table.frame_seq) if latest_table is not None else -1,
                    "focus_pair_content_seq": cur_cseq,
                    "focus_pair_content_gen": cur_gen,
                    "focus_pair_table_changed": cur_gen != initial_content_gen,
                    "focus_pair_heartbeat_advanced": (
                        latest_table is not None
                        and int(latest_table.frame_seq) > initial_content_seq
                        and cur_gen == initial_content_gen
                    ),
                }
                return frame, latest_table, True, focused_el, "", pair_info

        if focus_err != "element table is older than newest frame":
            return last_frame, last_table, True, None, f"untrusted_focus: {focus_err}", {}

        # Frame-lag race: wait strictly for the paired AX publication (full table or unchanged heartbeat).
        if elems is None or not callable(getattr(elems, "wait_for", None)) or getattr(elems, "received", 0) == 0:
            return last_frame, last_table, True, None, f"untrusted_focus: focus_frame_pair_timeout: {focus_err}", {}
        left = deadline - loop.time()
        if left <= 0:
            return last_frame, last_table, True, None, f"untrusted_focus: focus_frame_pair_timeout: {focus_err}", {}
        wait_attempts += 1
        await elems.wait_for(frame.seq, frame.width, frame.height, timeout=min(left, _FOCUS_PAIR_WAIT_SLICE_S))


class WireSinkBrowserCommandRunner:
    """Adapts `BrowserCommandRunner` directly onto Freefall's `Session`/`WireSink`/`WireGate`."""

    def __init__(
        self,
        session: Any,
        *,
        enabled: bool = False,
        wire_sink: Any = None,
        wire_gate: Any = None,
        decider: Any = None,
        timeout_s: float = 30.0,
        focus_pair_timeout_s: float = DEFAULT_FOCUS_PAIR_TIMEOUT_S,
    ) -> None:
        self._session = session
        self._session_id = str(getattr(session, "id", "") or "")
        # Strictly disabled by default so offline/preview sessions never send wire commands.
        self.enabled = bool(enabled)
        self._invalidated = False
        self._sink = wire_sink if wire_sink is not None else WireSink(session)
        self._gate = wire_gate if wire_gate is not None else WireGate(session, decider)
        self._timeout_s = max(0.05, float(timeout_s))
        self._focus_pair_timeout_s = (
            max(0.0, float(focus_pair_timeout_s))
            if math.isfinite(focus_pair_timeout_s)
            else DEFAULT_FOCUS_PAIR_TIMEOUT_S
        )

    @property
    def session(self) -> Any:
        return self._session

    @property
    def wire_sink(self) -> Any:
        return self._sink

    @property
    def wire_gate(self) -> Any:
        return self._gate

    @property
    def invalidated(self) -> bool:
        return self._invalidated

    @property
    def requires_fresh_table(self) -> bool:
        """Live wire runners must wait for a genuinely newer AX table before verifying."""
        return True

    @property
    def is_connected(self) -> bool:
        s = self._session
        if self._invalidated or not self.enabled:
            return False
        if self._session_id and str(getattr(s, "id", "") or "") != self._session_id:
            return False
        return getattr(s, "ws", None) is not None or bool(getattr(s, "local", False))

    def invalidate(self) -> None:
        """Permanently disable and unbind this runner on Session close/disconnect."""
        self.enabled = False
        self._invalidated = True
        elems = getattr(self._session, "elements", None)
        wake = getattr(elems, "wake", None)
        if callable(wake):
            with suppress(Exception):
                wake()

    def _target_matches_session(self, bundle_id: str) -> bool:
        bound = getattr(self._session, "target_app", None)
        if not isinstance(bound, str) or not bound.strip():
            return True
        b_norm = bound.strip().lower()
        bid_norm = (bundle_id or "").strip().lower()
        if b_norm == bid_norm:
            return True
        display = SUPPORTED_BROWSERS.get(bid_norm, "").lower()
        return bool(display and (b_norm == display or b_norm in display.split()))

    async def execute_command(
        self,
        *,
        command: Command,
        bundle_id: str,
        window_id: str,
        pid: int | None,
        mode: str,
        confirmed: bool,
        cancel: Any,
    ) -> BrowserCommandOutcome:
        cancel.check()
        if self._invalidated:
            return BrowserCommandOutcome(ok=False, error="runner_invalidated")
        if not self.enabled:
            return BrowserCommandOutcome(ok=False, error="browser_runner_disabled")

        s = self._session
        if self._session_id and str(getattr(s, "id", "") or "") != self._session_id:
            return BrowserCommandOutcome(ok=False, error="session_mismatch")
        if getattr(s, "ws", None) is None and not getattr(s, "local", False):
            return BrowserCommandOutcome(ok=False, error="wire_disconnected")

        if not self._target_matches_session(bundle_id):
            return BrowserCommandOutcome(ok=False, error="off_target_app: session is bound to another app")

        eff_mode = str(getattr(s, "mode", "") or "")
        if eff_mode and mode != eff_mode:
            return BrowserCommandOutcome(ok=False, error="mode_mismatch: active session mode does not match request")
        if eff_mode == "dry-run" and command.verb in MUTATING:
            return BrowserCommandOutcome(ok=False, error="dry_run_mode: dry-run never mutates the browser")
        if eff_mode == "guide" and command.verb not in GUIDE_VERBS:
            return BrowserCommandOutcome(ok=False, error="guide_mode: Guide never acts")
        if hasattr(s, "validate_mode") and not getattr(s, "local", False):
            try:
                s.validate_mode(eff_mode or mode)
            except ValueError as exc:
                return BrowserCommandOutcome(ok=False, error=f"mode_refused: {exc}")

        frame, latest_table, has_focus_meta, focused_el, pair_err, pair_info = await _acquire_consistent_focus_pair(
            runner=self,
            command=command,
            bundle_id=bundle_id,
            mode=mode,
            timeout_s=self._focus_pair_timeout_s,
            cancel=cancel,
        )
        if pair_err:
            return BrowserCommandOutcome(ok=False, error=pair_err)
        if frame is None:
            return BrowserCommandOutcome(ok=False, error="no_frame_available")

        # Keep element table IDs synchronized with Session.elements and newest frame before WireGate/WireSink.
        if command.verb in ELEMENT_REF_VERBS:
            cmd_table = command.args.get("table")
            if cmd_table is None or latest_table is None or latest_table.table != cmd_table:
                return BrowserCommandOutcome(ok=False, error="stale_target: element table changed")
            if latest_table.frame_seq < frame.seq:
                return BrowserCommandOutcome(
                    ok=False,
                    error="stale_target: element table is older than newest frame",
                )
        if has_focus_meta and focused_el is None:
            return BrowserCommandOutcome(ok=False, error="untrusted_focus: missing verified focus element")

        active_scope = getattr(s, "_active_task_scope", None)
        eff_scope = active_scope if isinstance(active_scope, TaskScope) else None

        # Assign Session command serial matching SessionBrain._dispatch.
        s.serial += 1
        cmd_id = f"c_{s.serial:012d}"
        s.cmd_id = cmd_id
        show_preview = command.verb in MUTATING and command.verb != "copy" and mode != "guide"
        if show_preview:
            await s.emit("computer.safety.started", cmd_id=cmd_id, frame_seq=frame.seq)
        else:
            await s.emit("computer.safety.started", cmd_id=cmd_id)

        prev_status = getattr(s, "status", None)
        label_fn = getattr(s, "label", None)
        try:
            cancel.check()
            meta_now = await self.current_page_meta(bundle_id=bundle_id, window_id=window_id)
            cur_url = str(meta_now.get("url") or "")
            risk_info: dict[str, Any] = {}
            if focused_el is not None:
                if not (hasattr(self._gate, "assess") and hasattr(self._gate, "finalize")):
                    return BrowserCommandOutcome(ok=False, error="wire_gate_unavailable")
                assert latest_table is not None
                assessed = await self._gate.assess(
                    command,
                    frame,
                    under=element_describe(focused_el),
                    targets=[focused_el],
                    app=bundle_id,
                    screen=list(latest_table.elements.values()),
                )
                ra = classify_action(
                    verb=command.verb,
                    bundle_id=bundle_id,
                    current_url=cur_url,
                    text=str(command.args.get("focus_query") or ""),
                    target_element=focused_el,
                    screen_elements=list(latest_table.elements.values()),
                    task_scope=eff_scope,
                    focus_verified=True,
                )
                risk_info = {
                    "risk_tier": int(ra.tier),
                    "risk_decision": "auto_allowed" if ra.auto_allowed else "confirm_required",
                    "task_scoped": bool(ra.task_scoped),
                    "authorization_source": ra.authorization_source,
                }
                # Never downgrade a SafetyGate deny or force=True (credentials/payments/signatures).
                if assessed.action == "deny":
                    verdict = await self._gate.finalize(command, assessed)
                elif assessed.force:
                    verdict = await self._gate.finalize(command, assessed)
                elif ra.tier <= RiskTier.TIER_1_LOW_RISK_REVERSIBLE and ra.auto_allowed:
                    if eff_scope is not None and not eff_scope.consume_submit():
                        verdict = await self._gate.finalize(
                            command,
                            Verdict(
                                "confirm",
                                "task-scoped search submission limit reached",
                                assessed.risk,
                                assessed.decision_ms,
                                assessed.backend,
                                force=True,
                            ),
                        )
                        risk_info.update(
                            {
                                "risk_tier": int(RiskTier.TIER_2_CONSEQUENTIAL),
                                "risk_decision": "confirm_required",
                                "task_scoped": False,
                                "authorization_source": "confirmation_required",
                            }
                        )
                    else:
                        # Task-scoped public search submission: allow cleanly without per-action pill.
                        allow_v = Verdict(
                            "allow",
                            ra.reason,
                            assessed.risk,
                            assessed.decision_ms,
                            assessed.backend,
                        )
                        verdict = await self._gate.finalize(command, allow_v)
                else:
                    # Without matching active non-sensitive TaskScope (or Tier 2/3): ALWAYS force confirmation.
                    if assessed.action == "allow":
                        assessed = Verdict(
                            "confirm",
                            ra.reason or "submit verified focused search input",
                            assessed.risk,
                            assessed.decision_ms,
                            assessed.backend,
                            force=True,
                        )
                    elif assessed.action == "confirm" and not assessed.force:
                        assessed = dataclasses.replace(assessed, force=True)
                    verdict = await self._gate.finalize(command, assessed)
            else:
                target_el = command.args.get("element") if isinstance(command.args.get("element"), dict) else None
                cmd_text = str(command.args.get("text") or "")
                ra = classify_action(
                    verb=command.verb,
                    bundle_id=bundle_id,
                    target_url=cmd_text if command.verb == "open" else "",
                    current_url=cur_url,
                    text="" if command.verb == "open" else cmd_text,
                    target_element=target_el,
                    screen_elements=list(latest_table.elements.values()) if latest_table is not None else (),
                    task_scope=eff_scope,
                    focus_verified=False,
                )
                must_escalate = not ra.auto_allowed and (
                    eff_scope is not None
                    or ra.tier >= RiskTier.TIER_3_HIGH_IMPACT
                    or ra.reason.startswith(("sensitive data", "consequential action", "high-impact"))
                )
                if must_escalate and hasattr(self._gate, "assess") and hasattr(self._gate, "finalize"):
                    risk_info = {
                        "risk_tier": int(ra.tier),
                        "risk_decision": "confirm_required",
                        "task_scoped": False,
                        "authorization_source": ra.authorization_source,
                    }
                    assessed = await self._gate.assess(
                        command,
                        frame,
                        under=element_describe(target_el) if target_el is not None else "",
                        targets=[target_el] if target_el is not None else (),
                        app=bundle_id,
                        screen=list(latest_table.elements.values()) if latest_table is not None else (),
                    )
                    if assessed.action == "deny":
                        verdict = await self._gate.finalize(command, assessed)
                    elif assessed.force:
                        verdict = await self._gate.finalize(command, assessed)
                    elif assessed.action == "confirm":
                        verdict = await self._gate.finalize(command, dataclasses.replace(assessed, force=True))
                    else:
                        verdict = await self._gate.finalize(
                            command,
                            Verdict(
                                "confirm",
                                ra.reason,
                                assessed.risk,
                                assessed.decision_ms,
                                assessed.backend,
                                force=True,
                            ),
                        )
                elif eff_scope is not None and ra.auto_allowed:
                    if command.verb == "open" and eff_scope.allowed_search_url and not eff_scope.consume_submit():
                        risk_info = {
                            "risk_tier": int(RiskTier.TIER_2_CONSEQUENTIAL),
                            "risk_decision": "confirm_required",
                            "task_scoped": False,
                            "authorization_source": "confirmation_required",
                        }
                        if hasattr(self._gate, "assess") and hasattr(self._gate, "finalize"):
                            assessed = await self._gate.assess(
                                command,
                                frame,
                                under="",
                                targets=(),
                                app=bundle_id,
                                screen=list(latest_table.elements.values()) if latest_table is not None else (),
                            )
                            verdict = await self._gate.finalize(
                                command,
                                assessed
                                if assessed.action == "deny" or assessed.force
                                else Verdict(
                                    "confirm",
                                    "task-scoped search action limit reached",
                                    assessed.risk,
                                    assessed.decision_ms,
                                    assessed.backend,
                                    force=True,
                                ),
                            )
                        else:
                            verdict = Verdict("deny", "task-scoped search action limit reached", None, 0, "risk_policy")
                    else:
                        risk_info = {
                            "risk_tier": int(ra.tier),
                            "risk_decision": "auto_allowed",
                            "task_scoped": bool(ra.task_scoped),
                            "authorization_source": ra.authorization_source,
                        }
                        verdict = await self._gate.check(command, frame)
                else:
                    verdict = await self._gate.check(command, frame)
            if verdict.action != "allow":
                return BrowserCommandOutcome(
                    ok=False,
                    error=f"wire_gate_denied: {verdict.reason or verdict.action}",
                )
            cancel.check()
            if focused_el is not None:
                # Final synchronous check: never dispatch stale focus evidence if a newer frame/table raced in.
                re_frame = s.ring.newest() if getattr(s, "ring", None) is not None else None
                re_table = s.elements.snapshot() if getattr(s, "elements", None) is not None else None
                _hm, re_el, re_err = _validate_focus_evidence(
                    command,
                    elements=getattr(s, "elements", None),
                    latest_table=re_table,
                    frame=re_frame,
                )
                if re_el is None:
                    return BrowserCommandOutcome(ok=False, error=f"untrusted_focus: focus_frame_mismatch: {re_err}")
                frame = re_frame
            exec_cmd = (
                dataclasses.replace(command, args={**command.args, "confirmed": True})
                if getattr(verdict, "confirmed", False)
                else command
            )
            async with asyncio.timeout(self._timeout_s):
                res = await self._sink.execute(exec_cmd, frame)
        except TimeoutError:
            return BrowserCommandOutcome(ok=False, error="wire_timeout")
        finally:
            if show_preview and getattr(s, "sent_cmd_id", None) != cmd_id:
                with suppress(Exception):
                    await s.emit("computer.safety.finished", cmd_id=cmd_id, withdrawn=True)
            if (
                prev_status not in ("Working", "Waiting for you")
                and getattr(s, "status", None) in ("Working", "Waiting for you")
                and callable(label_fn)
            ):
                with suppress(Exception):
                    await label_fn("Listening")

        if res.error is not None:
            err_code = "wire_timeout" if res.error == "no acknowledgement" else res.error
            err_obs = dict(res.error_detail) if isinstance(getattr(res, "error_detail", None), dict) else {}
            return BrowserCommandOutcome(ok=False, error=err_code, observed=err_obs)

        meta = await self.current_page_meta(bundle_id=bundle_id, window_id=window_id)
        observed: dict[str, Any] = {"cmd_id": cmd_id, "verb": command.verb}
        if pair_info:
            observed.update(pair_info)
        if risk_info:
            observed.update(risk_info)
        if getattr(res, "opened_kind", None):
            observed["open"] = res.opened_kind
        if getattr(res, "via", None):
            observed["via"] = res.via
        return BrowserCommandOutcome(
            ok=True,
            observed=observed,
            current_url=str(meta.get("url") or ""),
            page_title=str(meta.get("title") or ""),
        )

    async def current_page_meta(self, *, bundle_id: str, window_id: str) -> dict[str, Any]:
        s = self._session
        snap = s.elements.snapshot() if getattr(s, "elements", None) is not None else None
        url = extract_url_from_element_table(snap)
        state = getattr(s, "state", None) or {}
        raw_title = state.get("page_title")
        title = raw_title if isinstance(raw_title, str) and raw_title.isprintable() else ""
        raw_tabs = state.get("browser_tabs")
        tabs: list[dict[str, Any]] = []
        if isinstance(raw_tabs, list):
            for t in raw_tabs[:32]:
                if not isinstance(t, dict):
                    continue
                t_bid = t.get("bundle_id")
                t_pid = t.get("pid")
                t_wid = t.get("window_id")
                t_tid = t.get("tab_id")
                if not (isinstance(t_bid, str) and t_bid.strip() and isinstance(t_wid, str) and t_wid.strip()):
                    continue
                if not isinstance(t_tid, str) or not t_tid.strip():
                    continue
                safe_tab_url = _clean_url(t.get("url"), redact_query_and_fragment=True)
                if safe_tab_url:
                    sp = urlsplit(safe_tab_url)
                    safe_tab_url = urlunsplit((sp.scheme, sp.netloc, sp.path, "", ""))
                    safe_host = (sp.hostname or "").lower()
                else:
                    safe_host = ""
                raw_t_title = t.get("title")
                safe_t_title = (
                    " ".join(raw_t_title.split())[:120]
                    if isinstance(raw_t_title, str) and raw_t_title.isprintable()
                    else ""
                )
                entry: dict[str, Any] = {
                    "bundle_id": t_bid.strip()[:255],
                    "pid": t_pid if type(t_pid) is int and t_pid > 0 else None,
                    "window_id": t_wid.strip()[:128],
                    "native_window_id": str(t.get("native_window_id") or "")[:64] if t.get("native_window_id") else "",
                    "tab_id": t_tid.strip()[:128],
                    "url": safe_tab_url or "",
                    "hostname": safe_host,
                    "title": safe_t_title,
                    "active": bool(t.get("active", False)),
                    "visible": bool(t.get("visible", False)),
                    "space_visibility": (
                        str(t.get("space_visibility"))
                        if t.get("space_visibility") in ("active_space", "inactive_space", "unknown")
                        else "unknown"
                    ),
                }
                if type(t.get("content_gen")) is int and t["content_gen"] >= 0:
                    entry["content_gen"] = t["content_gen"]
                tabs.append(entry)
        return {"url": url, "title": title, "tabs": tabs}


__all__ = [
    "WireSinkBrowserCommandRunner",
    "extract_url_from_element_table",
    "normalize_omnibox_url",
    "redact_url_origin",
]
