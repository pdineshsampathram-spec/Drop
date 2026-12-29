"""Registry and bounded dispatcher for typed DROP automation tools."""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from ..types import ToolSpec as LegacyToolSpec
from .contracts import (
    ActionError,
    ActionRequest,
    ActionResult,
    ActionStatus,
    AuthorizationAdapter,
    CancellationError,
    CancellationToken,
    ModePolicyAuthorizer,
    ToolSpec,
    VerificationResult,
    Verifier,
    sanitize_metadata,
    validate_arguments,
)

ToolHandler = Callable[[ActionRequest, CancellationToken], Awaitable[dict[str, Any]]]
ToolPreviewFn = Callable[[ToolSpec, dict[str, Any]], str]

_NOT_AVAILABLE_CODES: frozenset[str] = frozenset(
    {
        "not_available",
        "backend_unavailable",
        "native_disabled",
        "ax_unavailable",
        "ax_windows_unavailable",
        "ax_api_disabled",
        "ax_no_value",
        "ax_attribute_unsupported",
        "ax_invalid_ui_element",
        "ax_cannot_complete",
        "ax_geometry_unavailable",
        "ax_malformed_windows",
        "ax_malformed_result",
        "ax_failure",
        "permission_missing",
        "permission_denied",
        "app_not_found",
        "browser_not_found",
        "window_not_found",
        "window_disappeared",
        "app_disappeared",
        "element_table_missing",
        "search_box_not_found",
        "not_found",
        "parent_not_found",
        "source_not_found",
        "destination_dir_not_found",
        "pdf_backend_unavailable",
        "pdf_no_extractable_text",
        "email_integration_unavailable",
        "mail_integration_not_enabled",
        "mail_permission_required",
        "mail_app_unavailable",
        "mail_account_not_configured",
        "draft_unconfirmed",
        "search_backend_unavailable",
        "fetch_backend_unavailable",
        "page_inaccessible",
        "page_blocked",
        "search_blocked_or_captcha",
    }
)
_REFUSED_CODES: frozenset[str] = frozenset(
    {
        "protected_application",
        "unsafe_path",
        "unsafe_source",
        "unsafe_destination",
        "invalid_name",
        "symlink_rejected",
        "extension_change_blocked",
        "move_into_self",
        "destination_exists",
        "organize_plan_invalid",
        "ambiguous_application",
        "ambiguous_window",
        "app_identity_mismatch",
        "window_app_mismatch",
        "window_title_mismatch",
        "window_not_movable",
        "window_not_resizable",
        "window_is_fullscreen",
        "fullscreen_state_unavailable",
        "app_not_running",
        "missing_app_identifier",
        "missing_window_identifier",
        "invalid_category",
        "non_document_surface_excluded",
        "stale_target",
        "stale_process_id",
        "enumeration_index_only_rejected",
        "native_window_id_mismatch",
        "duplicate_native_window_id",
        "missing_native_window_identity",
        "identity_mismatch",
        "open_scheme_refused",
        "unsafe_url",
        "browser_not_supported",
        "secure_field_approval_required",
        "approval_required",
        "guide_mode_refused",
        "invalid_command",
        "element_table_stale",
        "not_a_directory",
        "not_a_regular_file",
        "extension_not_allowed",
        "binary_or_invalid_utf8",
        "file_too_large",
        "unsupported_document_format",
        "pdf_encrypted",
        "corrupt_docx",
        "unsafe_zip_archive",
        "sensitive_query_refused",
        "unsafe_redirect",
        "unsupported_content_type",
        "send_forbidden",
        "invalid_recipient",
        "header_injection_refused",
        "duplicate_draft",
    }
)
_CLARIFICATION_CODES: frozenset[str] = frozenset(
    {
        "clarification_required",
        "unknown_surface_requires_explicit_evidence",
        "ambiguous_with_incomplete_ax",
        "ambiguous_window_identity",
        "cg_correlation_ambiguous",
        "ambiguous_browser_window",
        "ambiguous_search_element",
        "multiple_tabs_ambiguous",
        "ambiguous_display",
        "missing_display_geometry",
        "missing_dimensions",
    }
)


def _safe_message(raw: Any, fallback: str) -> str:
    if not isinstance(raw, str):
        return fallback
    cleaned = "".join(ch for ch in raw if ch.isprintable())[:200].strip()
    return cleaned or fallback


def _classify_handler_failure(raw_output: dict[str, Any]) -> tuple[ActionStatus, ActionError] | None:
    """Classify explicit handler `ok=False` separately from post-action verification failure."""
    if raw_output.get("ok") is not False:
        return None
    code = str(raw_output.get("error_code") or "handler_failed").strip() or "handler_failed"
    msg = _safe_message(raw_output.get("message"), code.replace("_", " "))
    if code in _CLARIFICATION_CODES or raw_output.get("clarification_needed") is True:
        status: ActionStatus = "clarification_required"
    elif code in _NOT_AVAILABLE_CODES:
        status = "not_available"
    elif code in _REFUSED_CODES:
        status = "refused"
    else:
        status = "failed"
    return status, ActionError(code=code, message=msg, phase="execution", retryable=False)


@dataclass(frozen=True)
class _RegisteredTool:
    spec: ToolSpec
    handler: ToolHandler
    verifier: Verifier | None = None
    preview_fn: ToolPreviewFn | None = None


def _default_preview(spec: ToolSpec, arguments: dict[str, Any]) -> str:
    safe_args = sanitize_metadata(arguments)
    return f"[dry-run] would invoke {spec.tool_id} with {safe_args}"


class ToolRegistry:
    """Strict registry: unknown tools and invalid arguments never execute."""

    def __init__(self, *, authorizer: AuthorizationAdapter | None = None) -> None:
        self._tools: dict[str, _RegisteredTool] = {}
        self._authorizer: AuthorizationAdapter = authorizer or ModePolicyAuthorizer()

    def register(
        self,
        spec: ToolSpec,
        handler: ToolHandler,
        *,
        verifier: Verifier | None = None,
        preview_fn: ToolPreviewFn | None = None,
    ) -> None:
        if not isinstance(spec, ToolSpec):
            raise TypeError("spec must be an automation ToolSpec")
        if spec.tool_id in self._tools:
            raise ValueError(f"tool already registered: {spec.tool_id}")
        if not callable(handler):
            raise TypeError(f"handler for {spec.tool_id} must be callable")
        if spec.requires_verification and verifier is None:
            raise ValueError(f"tool {spec.tool_id} requires a Verifier")
        self._tools[spec.tool_id] = _RegisteredTool(
            spec=spec,
            handler=handler,
            verifier=verifier,
            preview_fn=preview_fn,
        )

    def unregister(self, tool_id: str) -> bool:
        return self._tools.pop(tool_id, None) is not None

    def get(self, tool_id: str) -> ToolSpec | None:
        entry = self._tools.get(tool_id)
        return entry.spec if entry is not None else None

    def list_specs(self) -> tuple[ToolSpec, ...]:
        return tuple(entry.spec for _, entry in sorted(self._tools.items()))

    def export_tool_specs(self) -> list[LegacyToolSpec]:
        """Export registered specs as `freefall.types.ToolSpec` instances."""
        return [entry.spec.to_types_tool_spec() for _, entry in sorted(self._tools.items())]

    def validate(self, request: ActionRequest) -> tuple[ToolSpec | None, dict[str, Any], ActionError | None]:
        entry = self._tools.get(request.tool_id)
        if entry is None:
            return (
                None,
                {},
                ActionError(
                    code="unknown_tool",
                    message=f"tool is not registered: {request.tool_id}",
                    phase="lookup",
                ),
            )
        normalized, err = validate_arguments(entry.spec, request.arguments)
        return entry.spec, normalized, err

    async def dispatch(
        self,
        request: ActionRequest,
        *,
        token: CancellationToken | None = None,
        authorizer: AuthorizationAdapter | None = None,
    ) -> ActionResult:
        t0 = time.perf_counter()
        cancel = token or CancellationToken()
        auth_adapter = authorizer or self._authorizer

        def elapsed_ms() -> float:
            return round((time.perf_counter() - t0) * 1000.0, 3)

        def fail(status, error: ActionError, *, dry_run: bool = False, output=None, verification=None) -> ActionResult:
            return ActionResult(
                request_id=request.request_id,
                tool_id=request.tool_id,
                task_id=request.task_id,
                status=status,
                output=output or {},
                error=error,
                verification=verification,
                elapsed_ms=elapsed_ms(),
                dry_run=dry_run,
            )

        # 1. Registry lookup (never execute unregistered tools).
        entry = self._tools.get(request.tool_id)
        if entry is None:
            return fail(
                "denied",
                ActionError(
                    code="unknown_tool",
                    message=f"tool is not registered: {request.tool_id}",
                    phase="lookup",
                ),
            )
        spec = entry.spec

        # 2. Cooperative cancellation before validation/authorization.
        if cancel.is_cancelled:
            return fail(
                "cancelled",
                ActionError(code="cancelled", message=cancel.reason or "cancelled", phase="authorization"),
            )

        # 3. Strict input validation.
        normalized_args, val_err = validate_arguments(spec, request.arguments)
        if val_err is not None:
            return fail("failed", val_err)

        normalized_req = ActionRequest(
            tool_id=request.tool_id,
            arguments=normalized_args,
            task_id=request.task_id,
            request_id=request.request_id,
            auth=request.auth,
            timeout_s=request.timeout_s,
            expected_state=request.expected_state,
        )

        # 4. Authorization boundary check (fails closed on exception).
        try:
            decision = await auth_adapter.authorize(spec, normalized_req)
        except Exception as exc:
            return fail(
                "denied",
                ActionError(
                    code="authorization_error",
                    message=f"authorization failed: {type(exc).__name__}",
                    phase="authorization",
                ),
            )
        if not decision.allowed:
            st = "awaiting_approval" if decision.status == "awaiting_approval" else "denied"
            return fail(
                st,
                ActionError(
                    code=decision.code or st,
                    message=decision.message or f"authorization {st}",
                    phase="authorization",
                ),
            )

        # 5. Dry-run preview (NEVER calls handler).
        is_dry = normalized_req.auth.mode == "dry-run" or normalized_req.auth.dry_run
        if is_dry:
            if not spec.supports_dry_run:
                return fail(
                    "denied",
                    ActionError(
                        code="dry_run_unsupported",
                        message=f"{spec.tool_id} does not support dry-run preview",
                        phase="authorization",
                    ),
                    dry_run=True,
                )
            preview = (
                entry.preview_fn(spec, normalized_args)
                if entry.preview_fn is not None
                else _default_preview(spec, normalized_args)
            )
            return ActionResult(
                request_id=normalized_req.request_id,
                tool_id=spec.tool_id,
                task_id=normalized_req.task_id,
                status="dry_run_preview",
                preview=preview,
                elapsed_ms=elapsed_ms(),
                dry_run=True,
            )

        # 6. Bounded execution with cooperative cancellation.
        timeout_s = spec.default_timeout_s if normalized_req.timeout_s is None else float(normalized_req.timeout_s)
        if timeout_s <= 0 or not math.isfinite(timeout_s):
            return fail(
                "failed",
                ActionError(code="invalid_timeout", message="timeout_s must be finite and > 0", phase="validation"),
            )
        timeout_s = min(timeout_s, max(spec.default_timeout_s * 6.0, 60.0))

        try:
            cancel.check()
            async with asyncio.timeout(timeout_s):
                raw_output = await entry.handler(normalized_req, cancel)
        except CancellationError as exc:
            return fail(
                "cancelled",
                ActionError(code="cancelled", message=exc.reason, phase="execution"),
            )
        except asyncio.CancelledError:
            return fail(
                "cancelled",
                ActionError(code="cancelled", message="task cancelled during execution", phase="execution"),
            )
        except TimeoutError:
            return fail(
                "timed_out",
                ActionError(
                    code="timeout",
                    message=f"{spec.tool_id} exceeded timeout of {timeout_s:g}s",
                    phase="execution",
                    retryable=False,
                ),
            )
        except PermissionError:
            return fail(
                "not_available",
                ActionError(
                    code="permission_denied",
                    message=f"permission denied for {spec.tool_id}",
                    phase="execution",
                    retryable=False,
                ),
            )
        except NotImplementedError:
            return fail(
                "not_available",
                ActionError(
                    code="not_available",
                    message=f"{spec.tool_id} backend is not available",
                    phase="execution",
                    retryable=False,
                ),
            )
        except LookupError:
            return fail(
                "not_available",
                ActionError(
                    code="not_found",
                    message=f"requested target not found for {spec.tool_id}",
                    phase="execution",
                    retryable=False,
                ),
            )
        except Exception as exc:
            return fail(
                "failed",
                ActionError(
                    code="handler_error",
                    message=f"{type(exc).__name__}",
                    phase="execution",
                    retryable=False,
                ),
            )

        if not isinstance(raw_output, dict):
            return fail(
                "failed",
                ActionError(
                    code="invalid_handler_output",
                    message="tool handler must return a dictionary",
                    phase="execution",
                ),
            )

        handler_failure = _classify_handler_failure(raw_output)
        if handler_failure is not None:
            f_status, f_err = handler_failure
            return fail(f_status, f_err, output=raw_output)

        if cancel.is_cancelled:
            return fail(
                "cancelled",
                ActionError(code="cancelled", message=cancel.reason or "cancelled", phase="verification"),
                output=raw_output,
            )

        # 7. Post-action verification.
        verification: VerificationResult | None = None
        if entry.verifier is not None:
            try:
                async with asyncio.timeout(min(timeout_s, 10.0)):
                    verification = await entry.verifier.verify(normalized_req, raw_output, cancel)
            except TimeoutError:
                return fail(
                    "verification_failed",
                    ActionError(
                        code="verification_timeout",
                        message=f"verification timed out for {spec.tool_id}",
                        phase="verification",
                    ),
                    output=raw_output,
                    verification=VerificationResult(ok=False, code="timeout", message="verification timed out"),
                )
            except CancellationError as exc:
                return fail(
                    "cancelled",
                    ActionError(code="cancelled", message=exc.reason, phase="verification"),
                    output=raw_output,
                )
            except Exception as exc:
                return fail(
                    "verification_failed",
                    ActionError(
                        code="verification_error",
                        message=f"verifier raised {type(exc).__name__}",
                        phase="verification",
                    ),
                    output=raw_output,
                    verification=VerificationResult(ok=False, code="error", message=type(exc).__name__),
                )
            if not isinstance(verification, VerificationResult) or not verification.ok:
                v_obj = (
                    verification
                    if isinstance(verification, VerificationResult)
                    else VerificationResult(ok=False, code="invalid_verifier_result", message="malformed verifier")
                )
                return fail(
                    "verification_failed",
                    ActionError(
                        code=v_obj.code or "verification_failed",
                        message=v_obj.message or "post-action verification failed",
                        phase="verification",
                    ),
                    output=raw_output,
                    verification=v_obj,
                )

        return ActionResult(
            request_id=normalized_req.request_id,
            tool_id=spec.tool_id,
            task_id=normalized_req.task_id,
            status="succeeded",
            output=raw_output,
            verification=verification,
            elapsed_ms=elapsed_ms(),
            dry_run=False,
        )
