"""Bounded planner-to-registry bridge (dry-run / mock-only in M2).

Converts structured `ProposedAction` payloads into validated `ActionRequest`
objects and dispatches exclusively through `ToolRegistry`. Never invokes
`Executor.swift`, shell commands, or raw OS APIs directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from .contracts import (
    ActionError,
    ActionRequest,
    ActionResult,
    AuthorizationAdapter,
    AuthorizationContext,
    CancellationToken,
)
from .registry import ToolRegistry

_ALLOWED_PROPOSAL_KEYS = frozenset({"tool_id", "arguments", "task_id", "reason", "expected_state", "timeout_s"})


@dataclass(frozen=True)
class ProposedAction:
    """Structured planner output proposal (untrusted until validated and authorized)."""

    tool_id: str
    arguments: dict[str, Any] = field(default_factory=dict)
    task_id: int | None = None
    reason: str = ""
    expected_state: dict[str, Any] | None = None
    timeout_s: float | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ProposedAction:
        if not isinstance(payload, dict):
            raise ValueError("proposed action must be a dictionary")
        unknown = sorted(set(payload) - _ALLOWED_PROPOSAL_KEYS)
        if unknown:
            raise ValueError(f"unknown proposed action field(s): {', '.join(unknown)}")
        tool_id = payload.get("tool_id")
        if not isinstance(tool_id, str) or not tool_id.strip():
            raise ValueError("proposed action requires non-empty string tool_id")
        args = payload.get("arguments", {})
        if not isinstance(args, dict):
            raise ValueError("proposed action arguments must be a dictionary")
        task_id = payload.get("task_id")
        if task_id is not None and (isinstance(task_id, bool) or not isinstance(task_id, int)):
            raise ValueError("task_id must be an integer or None")
        reason = payload.get("reason", "")
        if not isinstance(reason, str):
            raise ValueError("reason must be a string")
        expected_state = payload.get("expected_state")
        if expected_state is not None and not isinstance(expected_state, dict):
            raise ValueError("expected_state must be a dictionary or None")
        timeout_s = payload.get("timeout_s")
        if timeout_s is not None and (isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float))):
            raise ValueError("timeout_s must be numeric or None")
        return cls(
            tool_id=tool_id.strip(),
            arguments=dict(args),
            task_id=task_id,
            reason=reason.strip(),
            expected_state=dict(expected_state) if expected_state is not None else None,
            timeout_s=float(timeout_s) if timeout_s is not None else None,
        )


class PlannerBridge:
    """Routes structured proposals strictly through `ToolRegistry` with dry-run lock."""

    def __init__(self, registry: ToolRegistry, *, allow_mock_execution: bool = False) -> None:
        self._registry = registry
        # M2 invariant: live OS execution is never enabled through this bridge;
        # `allow_mock_execution` is strictly for offline mock/temp-dir tests.
        self._allow_mock_execution = bool(allow_mock_execution)

    def build_request(
        self,
        proposal: ProposedAction | dict[str, Any],
        *,
        auth: AuthorizationContext | None = None,
    ) -> tuple[ActionRequest | None, ActionError | None]:
        try:
            item = proposal if isinstance(proposal, ProposedAction) else ProposedAction.from_dict(proposal)
        except ValueError as exc:
            return None, ActionError(code="invalid_proposal", message=str(exc), phase="validation")

        base_auth = auth if auth is not None else AuthorizationContext(mode="dry-run", dry_run=True)
        # Enforce M2 dry-run lock unless mock execution was explicitly enabled for offline tests.
        if not self._allow_mock_execution:
            effective_auth = replace(base_auth, mode="dry-run", dry_run=True)
        else:
            effective_auth = base_auth

        req = ActionRequest(
            tool_id=item.tool_id,
            arguments=item.arguments,
            task_id=item.task_id,
            auth=effective_auth,
            timeout_s=item.timeout_s,
            expected_state=item.expected_state,
        )
        _, _, err = self._registry.validate(req)
        if err is not None:
            return None, err
        return req, None

    async def execute_proposal(
        self,
        proposal: ProposedAction | dict[str, Any],
        *,
        auth: AuthorizationContext | None = None,
        token: CancellationToken | None = None,
        authorizer: AuthorizationAdapter | None = None,
    ) -> ActionResult:
        req, err = self.build_request(proposal, auth=auth)
        if req is None:
            assert err is not None
            return ActionResult(
                request_id="rejected_proposal",
                tool_id=str(proposal.get("tool_id", "")) if isinstance(proposal, dict) else proposal.tool_id,
                task_id=proposal.get("task_id") if isinstance(proposal, dict) else proposal.task_id,
                status="denied" if err.code == "unknown_tool" else "failed",
                error=err,
                dry_run=not self._allow_mock_execution,
            )
        return await self._registry.dispatch(req, token=token, authorizer=authorizer)


__all__ = ["PlannerBridge", "ProposedAction"]
