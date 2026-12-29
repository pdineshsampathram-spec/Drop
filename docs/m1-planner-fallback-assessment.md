# DROP M1-E — Planner Provider Fallback Architecture Assessment

**Status:** Design only (NOT wired into `Brain._turn()` in M1).  
**Constraint:** Free-tier-only providers (`gemini`, `nvidia`, local loopback); zero paid fallback switching.

## Why Not Wire Fallback into `Brain._turn()` Yet

Today, `FallbackCoordinator` (`src/freefall/providers/fallback.py`) is wired only to `ConversationResponder` (`src/freefall/server/session.py`). `Brain._turn()` (`src/freefall/brain/loop.py`) uses a single provider instance and performs at most one same-provider retry on `unreadable_reply` or transient `blip_delay` **only when zero commands were dispatched** (`_turn_commands == 0`).

Switching providers mid-action-turn is unsafe without explicit action-dispatch accounting because:
1. Streaming line commands execute incrementally as soon as newlines arrive in `Brain._turn()`.
2. A second provider seeing the same frame after even one dispatched command could re-type text, re-click buttons, or resend messages.
3. Cloud egress consent (`allowed_providers` / `Disclosure`) must be checked for every fallback candidate, including frame-bearing planner turns.

## Safe Future Planner Fallback Contract

A future planner fallback adapter may invoke candidate `N+1` **if and only if ALL** of these invariants hold:

1. **Zero actions dispatched:** `turn_commands_dispatched == 0`, `turn_mutated == False`, and no `confirm.request` is pending or answered for this turn.
2. **Zero partial side effects:** No `hold`, `drag`, `open`, `copy`, or element mutation was queued into the executor or client wire.
3. **Bounded retries:** At most 1 attempt per eligible free-tier fallback provider, capped at a strict total turn budget (e.g., max 2 providers total, zero infinite loops).
4. **Permanent vs temporary failure separation:**
   - Eligible for fallback: pre-first-token `429` quota exhaustion, `500/502/503/504`, connection error, timeout, `404` retired model.
   - Never fall back on: `privacy_blocked`, `frame_hold_active`, `cancelled`, `stale_target`, `safety_denied`, `400` malformed prompt (unless adapter-specific), or any failure **after** the first executable line command was parsed/dispatched.
5. **Capability & privacy parity:** Every fallback candidate must declare `vision=True` and `streaming=True`, pass `egress.is_local` or explicit user cloud consent, and re-run `evaluate_frame_privacy()` on the exact frame before sending.
6. **Context preservation:** Replay the exact `messages` (task, prior completed steps, `feedback`, element table) and `images` snapshot — never drop history or duplicate completed steps.
7. **Free-tier-only guard:** Reject any paid-only provider/model unless explicitly authorized by the user; if all free-tier candidates fail, stop cleanly with a truthful error rather than switching to paid APIs.
8. **User visibility:** Emit a concise fallback notification naming the provider/model that answered (never silent switching).

## Recommended Implementation Sequence

1. Add a read-only `TurnDispatchLedger` inside `Brain._turn()` recording `parsed_commands`, `queued_commands`, `dispatched_commands`, and `mutated` before wiring any fallback.
2. Add a pre-dispatch `PlannerFallbackAdapter` reusing `FallbackCoordinator`'s failure classifier and cooldowns (strictly gated on `ledger.dispatched_commands == 0`).
3. Verify offline with mocked providers simulating: pre-token `429` (switches once), post-first-command stream drop (refuses switch, stops cleanly), unconsented remote backup (skipped), and privacy-denied frame (neither primary nor backup called).
