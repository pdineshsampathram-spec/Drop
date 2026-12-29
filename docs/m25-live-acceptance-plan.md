# DROP M2.5 — Future Live macOS Acceptance Sequence (DO NOT EXECUTE YET)

Every step below requires separate explicit user approval before running on the real Mac.
Native adapters remain disabled by default (`enable_native=False`).

## Prerequisite Check
1. Rebuild and re-sign `release-stable/Freefall.app` under `Freefall Local Signing` (deferred milestone).
2. Confirm Screen Recording and Accessibility permissions are granted manually by the user (never auto-prompted or reset).
3. Designate a disposable test directory (e.g., `~/Downloads/DROP_Acceptance_Test/`) containing only dummy files.

## Approved Step-by-Step Sequence (One Approval Boundary Per Step)
1. **Read-only app discovery (`app.list`)** — confirm exact `bundle_id`, `display_name`, and `running` state match actual running apps.
2. **Read-only window discovery (`window.list`)** — verify AX permission check, geometry, `focused`/`minimized`, and incomplete-AX handling on a harmless test app.
3. **Single approved app launch (`app.launch`)** — preview first (`dry-run`), then approve launch of one harmless app (e.g., Calculator or Notes); verify `running=True` via `AppStateVerifier`.
4. **Finder reveal (`fs.reveal`)** — preview first, then reveal the disposable test folder in Finder; verify reveal callback.
5. **Create folder (`fs.create_folder`)** — preview first, then create one subfolder inside the disposable test directory; verify directory exists and no existing file was touched.
6. **Rename & move disposable files (`fs.rename`, `fs.move`)** — preview first with conflict checks, approve each action individually, verify final paths and absence of overwrites or deletions.

## Safety Boundaries
- Zero permanent deletion (Trash-first remains deferred).
- Zero changes to real user documents outside the disposable test folder.
- Stop immediately on any unexpected permission prompt, ambiguous target, or verification failure.
