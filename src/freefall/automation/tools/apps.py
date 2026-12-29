"""Typed application control tools (`app.list`, `app.launch`, `app.activate`, `app.hide`, `app.quit`).

Uses exact bundle identifier or exact NFC case-insensitive display name lookup
— never loose substring matching. Protected macOS apps cannot be hidden or quit.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from ..contracts import (
    ALL_MODES,
    ActionRequest,
    CancellationToken,
    ParamSpec,
    ToolSpec,
    VerificationResult,
)
from ..registry import ToolRegistry
from .backends import AppBackend, AppIdentity

PROTECTED_QUIT_BUNDLE_IDS: frozenset[str] = frozenset(
    {
        "com.apple.finder",
        "com.apple.loginwindow",
        "com.apple.windowserver",
        "com.apple.dock",
        "com.apple.systemuiserver",
        "com.apple.securityagent",
        "ai.freefall.app",
    }
)
PROTECTED_HIDE_BUNDLE_IDS: frozenset[str] = frozenset(
    {
        "com.apple.loginwindow",
        "com.apple.windowserver",
        "com.apple.dock",
        "com.apple.systemuiserver",
        "com.apple.securityagent",
    }
)
_ACTING_MODES = frozenset({"dry-run", "background", "drive"})


# Invisible Unicode bidirectional formatting controls (preserves ZWJ U+200D / ZWNJ U+200C).
_BIDI_CONTROL_RE = re.compile(r"[\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")
_WHITESPACE_RE = re.compile(r"\s+")


def _norm(value: str) -> str:
    return unicodedata.normalize("NFC", value).strip().lower()


def normalize_app_name(value: str) -> str:
    """Conservatively normalize an app display name for exact identity matching.

    Applies Unicode NFC, removes invisible bidi formatting controls only
    (preserving ZWJ/ZWNJ joiners, combining marks, and multilingual scripts),
    collapses repeated whitespace, strips surrounding space, and lowercases.
    """
    nfc = unicodedata.normalize("NFC", value)
    cleaned = _BIDI_CONTROL_RE.sub("", nfc)
    return _WHITESPACE_RE.sub(" ", cleaned).strip().lower()


async def _resolve_app(
    backend: AppBackend,
    *,
    bundle_id: str = "",
    display_name: str = "",
) -> tuple[AppIdentity | None, str, list[AppIdentity]]:
    """Resolve an app strictly by exact bundle_id or exact normalized display_name."""
    bid = (bundle_id or "").strip()
    name = normalize_app_name(display_name or "")
    if not bid and not name:
        return None, "missing_app_identifier", []
    apps = await backend.list_apps(running_only=False)
    if bid:
        target = _norm(bid)
        matches = [a for a in apps if _norm(a.bundle_id) == target]
        if not matches:
            return None, "app_not_found", []
        if len(matches) > 1:
            return None, "ambiguous_application", matches
        app = matches[0]
        if name and normalize_app_name(app.display_name) != name:
            return None, "app_identity_mismatch", [app]
        return app, "", []
    matches = [a for a in apps if normalize_app_name(a.display_name) == name]
    if not matches:
        return None, "app_not_found", []
    if len(matches) > 1:
        return None, "ambiguous_application", matches
    return matches[0], "", []


def _identity_err(code: str, matches: list[AppIdentity]) -> dict[str, Any]:
    return {
        "ok": False,
        "error_code": code,
        "candidates": [{"bundle_id": m.bundle_id, "display_name": m.display_name} for m in matches],
    }


def _app_preview(spec: ToolSpec, args: dict[str, Any]) -> str:
    target = args.get("bundle_id") or args.get("display_name") or "<unspecified>"
    return f"[dry-run] {spec.tool_id} target={target!r} options={ {k: v for k, v in args.items() if k not in ('bundle_id', 'display_name')} }"


class AppStateVerifier:
    """Post-action verifier querying live backend state for exact expected app status."""

    def __init__(self, backend: AppBackend, op: str) -> None:
        self._backend = backend
        self._op = op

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
                code=str(raw_output.get("error_code") or "app_operation_failed"),
                message=str(raw_output.get("message") or "application operation failed"),
                observed=raw_output,
            )
        app_info = raw_output.get("app") or {}
        bid = str(app_info.get("bundle_id") or "")
        if not bid:
            return VerificationResult(ok=False, code="missing_bundle_id", message="result lacked bundle_id")
        apps = await self._backend.list_apps(running_only=False)
        current = next((a for a in apps if _norm(a.bundle_id) == _norm(bid)), None)
        if current is None:
            return VerificationResult(ok=False, code="app_disappeared", message=f"{bid} disappeared after {self._op}")
        if self._op == "launch":
            want_active = bool(request.arguments.get("activate", False))
            ok = current.running and (not want_active or current.active)
            return VerificationResult(
                ok=ok,
                code="verified" if ok else "launch_state_mismatch",
                message="application running" if ok else f"{bid} did not reach running state",
                observed=current.to_dict(),
            )
        if self._op == "activate":
            ok = current.running and current.active and not current.hidden
            return VerificationResult(
                ok=ok,
                code="verified" if ok else "activate_state_mismatch",
                message="application active" if ok else f"{bid} is not active",
                observed=current.to_dict(),
            )
        if self._op == "hide":
            ok = current.hidden and not current.active
            return VerificationResult(
                ok=ok,
                code="verified" if ok else "hide_state_mismatch",
                message="application hidden" if ok else f"{bid} is not hidden",
                observed=current.to_dict(),
            )
        if self._op == "quit":
            ok = not current.running and not current.active
            return VerificationResult(
                ok=ok,
                code="verified" if ok else "quit_state_mismatch",
                message="application quit" if ok else f"{bid} is still running",
                observed=current.to_dict(),
            )
        return VerificationResult(ok=False, code="unknown_op", message=self._op)


def register_app_tools(registry: ToolRegistry, backend: AppBackend) -> None:
    """Register all 5 typed application tools on `registry`."""
    id_params = (
        ParamSpec("bundle_id", "str", "Exact bundle identifier (preferred)", required=False, default="", max_len=256),
        ParamSpec("display_name", "str", "Exact application display name", required=False, default="", max_len=128),
    )

    # app.list
    async def handle_list(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        running_only = bool(req.arguments["running_only"])
        regular_only = bool(req.arguments["regular_only"])
        if regular_only:
            apps = await backend.list_apps(running_only=running_only, regular_only=True)
        else:
            apps = await backend.list_apps(running_only=running_only)
        token.check()
        return {
            "ok": True,
            "apps": [a.to_dict() for a in apps],
            "count": len(apps),
            "regular_only": regular_only,
        }

    registry.register(
        ToolSpec(
            tool_id="app.list",
            description="List known or running macOS applications with verified bundle identities.",
            params=(
                ParamSpec("running_only", "bool", "Filter to running apps", required=False, default=False),
                ParamSpec(
                    "regular_only",
                    "bool",
                    "Filter to regular user-facing apps (NSApplicationActivationPolicyRegular)",
                    required=False,
                    default=False,
                ),
            ),
            safety="read_only",
            allowed_modes=ALL_MODES,
            default_timeout_s=5.0,
        ),
        handle_list,
        preview_fn=_app_preview,
    )

    # app.launch
    async def handle_launch(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        app, err, matches = await _resolve_app(
            backend,
            bundle_id=req.arguments["bundle_id"],
            display_name=req.arguments["display_name"],
        )
        if app is None:
            return _identity_err(err, matches)
        token.check()
        want_active = bool(req.arguments["activate"])
        if app.running and (not want_active or (app.active and not app.hidden)):
            return {"ok": True, "idempotent": True, "app": app.to_dict()}
        updated = await backend.launch(app.bundle_id, activate=want_active)
        token.check()
        return {"ok": True, "idempotent": False, "app": updated.to_dict()}

    registry.register(
        ToolSpec(
            tool_id="app.launch",
            description="Launch an application by exact bundle_id or display_name (idempotent if running).",
            params=(
                *id_params,
                ParamSpec("activate", "bool", "Bring app to front after launch", required=False, default=False),
            ),
            safety="reversible",
            allowed_modes=_ACTING_MODES,
            default_timeout_s=10.0,
            requires_verification=True,
        ),
        handle_launch,
        verifier=AppStateVerifier(backend, "launch"),
        preview_fn=_app_preview,
    )

    # app.activate
    async def handle_activate(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        app, err, matches = await _resolve_app(
            backend,
            bundle_id=req.arguments["bundle_id"],
            display_name=req.arguments["display_name"],
        )
        if app is None:
            return _identity_err(err, matches)
        if not app.running:
            return {"ok": False, "error_code": "app_not_running", "app": app.to_dict()}
        if app.active and not app.hidden:
            return {"ok": True, "idempotent": True, "app": app.to_dict()}
        token.check()
        updated = await backend.activate(app.bundle_id)
        token.check()
        return {"ok": True, "idempotent": False, "app": updated.to_dict()}

    registry.register(
        ToolSpec(
            tool_id="app.activate",
            description="Activate an already-running application without launching a stopped app.",
            params=id_params,
            safety="reversible",
            allowed_modes=_ACTING_MODES,
            default_timeout_s=5.0,
            requires_verification=True,
        ),
        handle_activate,
        verifier=AppStateVerifier(backend, "activate"),
        preview_fn=_app_preview,
    )

    # app.hide
    async def handle_hide(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        app, err, matches = await _resolve_app(
            backend,
            bundle_id=req.arguments["bundle_id"],
            display_name=req.arguments["display_name"],
        )
        if app is None:
            return _identity_err(err, matches)
        if app.protected or _norm(app.bundle_id) in PROTECTED_HIDE_BUNDLE_IDS:
            return {"ok": False, "error_code": "protected_application", "app": app.to_dict()}
        if not app.running:
            return {"ok": False, "error_code": "app_not_running", "app": app.to_dict()}
        if app.hidden and not app.active:
            return {"ok": True, "idempotent": True, "app": app.to_dict()}
        token.check()
        updated = await backend.hide(app.bundle_id)
        token.check()
        return {"ok": True, "idempotent": False, "app": updated.to_dict()}

    registry.register(
        ToolSpec(
            tool_id="app.hide",
            description="Hide a running non-protected application without quitting it.",
            params=id_params,
            safety="reversible",
            allowed_modes=_ACTING_MODES,
            default_timeout_s=5.0,
            requires_verification=True,
        ),
        handle_hide,
        verifier=AppStateVerifier(backend, "hide"),
        preview_fn=_app_preview,
    )

    # app.quit
    async def handle_quit(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        app, err, matches = await _resolve_app(
            backend,
            bundle_id=req.arguments["bundle_id"],
            display_name=req.arguments["display_name"],
        )
        if app is None:
            return _identity_err(err, matches)
        if app.protected or _norm(app.bundle_id) in PROTECTED_QUIT_BUNDLE_IDS:
            return {"ok": False, "error_code": "protected_application", "app": app.to_dict()}
        if not app.running:
            return {"ok": True, "idempotent": True, "app": app.to_dict()}
        token.check()
        updated = await backend.quit(app.bundle_id)
        token.check()
        return {"ok": True, "idempotent": False, "app": updated.to_dict()}

    registry.register(
        ToolSpec(
            tool_id="app.quit",
            description="Quit a non-protected application cleanly (requires confirmation).",
            params=id_params,
            safety="confirm_required",
            allowed_modes=_ACTING_MODES,
            default_timeout_s=10.0,
            requires_verification=True,
        ),
        handle_quit,
        verifier=AppStateVerifier(backend, "quit"),
        preview_fn=_app_preview,
    )
