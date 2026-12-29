# DROP M2.8 — Supervised Live Window Interaction Acceptance Plan

> **Status:** Prepared offline only. **Zero live window operations have been executed.** Live execution requires separate explicit user approval for every individual action.

## 1. Prohibited Targets (Hard Blocked by `LiveInteractionGate`)
- Active **Antigravity IDE** window (`com.google.antigravity-ide`) — do not disrupt development session.
- **DROP / Freefall** companion overlays (`ai.freefall.app`).
- **Finder** desktop surface (`AXScrollArea` / `finder_desktop`).
- **MenuBarAgent** menu surfaces (`com.apple.MenuBarAgent`).
- System UI/daemons (`SystemUIServer`, `ControlCenter`, `Dock`, `loginwindow`, `WindowServer`).
- Any `unknown`, ambiguous, or `ax_available=False` surface.

## 2. Target Selection Requirement
Before requesting approval, the **user must explicitly designate** one harmless test application (e.g., an empty TextEdit or Calculator window with no unsaved private data), giving:
- Exact `bundle_id`
- Exact `window_id` (freshly observed from read-only `window.list`)
- Exact `pid`
- Confirmed `surface_category == "standard_window"` and `ax_available == True`

Never select an application automatically.

## 3. Individual Approval Sequence (Minimize and Restore Are Separate)

1. **Dry-run preview:** DROP resolves the target via `select_window()` and emits a read-only preview describing exact `bundle_id`, `window_id`, `pid`, `surface_category`, and operation (`window.minimize`).
2. **User review:** User inspects the exact target and confirms there is no unsaved/private work affected.
3. **Explicit approval #1 (`window.minimize` only):** Issue one short-lived (`<= 30 s`) single-use token bound strictly to `(bundle_id, window_id, pid, "window.minimize")`.
4. **Gate validation & atomic consume:** `LiveInteractionGate.consume_and_authorize()` verifies identity, allowlists, expiry, cancellation, and non-replay, consuming the token atomically.
5. **Native execution:** `NativeMacWindowAXBackend(enabled=True, allow_mutations=True)` checks `AXIsProcessTrusted()`, re-reads fresh window state, checks `AXMinimized` is settable, calls `AXUIElementSetAttributeValue(welem, "AXMinimized", True)` only (zero mouse/keyboard fallback).
6. **Fresh verification:** Re-reads window state and verifies `minimized == True` and `focused == False`.
7. **Report:** Report exact outcome (`succeeded`, `verification_failed`, or exact `kAXError*` code). Stop immediately on any error.

Only **after** the minimize result is reviewed and the user gives **separate explicit approval #2** may a fresh single-use token be issued for `(bundle_id, window_id, pid, "window.restore")`, repeating steps 4–7 to confirm `minimized == False`.

## 4. Stop & Safety Conditions
- Abort immediately if `AXIsProcessTrusted()` is `False` (never prompt).
- Abort if `bundle_id`, `pid`, or `surface_category` drifted since preview.
- Abort on any `kAXErrorAPIDisabled` (`-25211`), `kAXErrorCannotComplete` (`-25204`), `kAXErrorInvalidUIElement` (`-25202`), `kAXErrorAttributeUnsupported` (`-25205`), or `kAXErrorNoValue` (`-25212`).
- Never fall back to Cmd+M, mouse clicks, AppleScript, or shell commands.
- Revoke all active tokens immediately on cancellation or completion (`gate.revoke_all()`).

## 5. Coordinate Conversion Reference
- **AppKit (`NSScreen`):** origin `(0, 0)` at bottom-left of primary display (`height = P_h`), `+Y` points **up**.
- **Accessibility (`AXPosition`):** origin `(0, 0)` at top-left of primary display, `+Y` points **down**.
- Conversion: `ax_x = appkit_x`, `ax_y = P_h - (appkit_y + appkit_h)`.
- `NativeMacDisplayGeometryProvider` uses `visibleFrame` directly as the usable working rect — menu bar and Dock are **not** subtracted twice.

## 6. M2.8 Live Finding & M2.8.1 Full-Screen Safety Contract
During the supervised YouTube Brave PWA pilot (`com.brave.Browser.app.agimnkijcaahngcdmfeangaknmldooml`, PID `22977`, window `:22977:1`, `AXWindow` + `AXStandardWindow`, `movable=false`):
- `AXMinimized = true` returned `kAXErrorSuccess` (`0`), yet the window remained un-minimized (`minimized=false`, `focused=true`) because **`AXFullScreen` was `true`** (confirmed by read-only Step 2B check).
- The postcondition verifier caught the silent no-op honestly as `verification_failed` / `minimize_state_mismatch`.

**M2.8.1 Expected Behavior (Hardened Offline):**
- `WindowInfo.fullscreen` is a strict tri-state (`True` / `False` / `None` — never coerces unavailable to `False`).
- Immediately before `window.minimize` or `window.move` (and **before** consuming any `LiveInteractionGate` one-use token):
  - `AXFullScreen == True` → refused with `window_is_fullscreen` (zero AX write, token preserved).
  - `AXFullScreen == None` (unavailable/non-bool/AX error) → conservative fail-closed refusal on the native adapter and `LiveInteractionGate` with `fullscreen_state_unavailable` (zero AX write, token preserved).
  - `AXFullScreen == False` → proceeds with normal settability, token consumption, AX write, and postcondition verification.
- `window.restore` behavior is intentionally unchanged pending separate evidence.
- Test target for the next supervised minimize/restore test **must** be confirmed windowed (`AXFullScreen == False`).
