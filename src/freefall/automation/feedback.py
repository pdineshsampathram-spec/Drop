"""Structured, honest EN / TE / Tenglish user-feedback formatter for automation results.

Pure presentation helper kept cleanly separate from OS execution logic.
Never claims completion for a dry-run preview or unverified outcome.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..intent_router import LanguageTag
from .contracts import ActionResult
from .voice_map import VoiceCommandProposal


def _name(path: str) -> str:
    return Path(path).name if path else ""


def format_preview_summary(tool_id: str, args: dict[str, Any], *, lang: LanguageTag = "en") -> str:
    """Format a plain-language preview sentence without claiming execution happened."""
    if tool_id == "app.launch":
        app = args.get("display_name") or args.get("bundle_id") or "the application"
        if lang == "te":
            return f"DROP {app} యాప్‌ని open చేయడానికి dry-run preview సిద్ధం చేసింది."
        if lang == "mixed":
            return f"DROP {app} open cheyyadaniki dry-run preview ready chesindi."
        return f"DROP will open {app}."
    if tool_id == "app.activate":
        app = args.get("display_name") or args.get("bundle_id") or "the application"
        if lang == "te":
            return f"DROP {app} యాప్‌కు switch చేయడానికి dry-run preview సిద్ధం చేసింది."
        if lang == "mixed":
            return f"DROP {app} ki switch avvadaniki dry-run preview ready chesindi."
        return f"DROP will switch to {app}."
    if tool_id == "app.hide":
        app = args.get("display_name") or args.get("bundle_id") or "the application"
        return f"DROP will hide {app}."
    if tool_id == "app.quit":
        app = args.get("display_name") or args.get("bundle_id") or "the application"
        return f"DROP will ask to quit {app}."
    if tool_id == "window.focus":
        target = args.get("window_id") or args.get("display_name") or "that window"
        return f"DROP prepared a dry-run preview to focus window {target}."
    if tool_id == "window.minimize":
        target = args.get("window_id") or "that window"
        return f"DROP prepared a dry-run preview to minimize window {target}."
    if tool_id == "window.restore":
        target = args.get("window_id") or "that window"
        return f"DROP prepared a dry-run preview to restore window {target}."
    if tool_id == "window.move":
        target = args.get("window_id") or "that window"
        if "x" in args and "y" in args:
            return f"DROP prepared a dry-run preview to move window {target} to ({args['x']}, {args['y']})."
        return f"DROP prepared a dry-run preview to move window {target}."
    if tool_id == "window.resize":
        target = args.get("window_id") or "that window"
        if "width" in args and "height" in args:
            return f"DROP prepared a dry-run preview to resize window {target} to {args['width']}x{args['height']}."
        return f"DROP prepared a dry-run preview to resize window {target}."
    if tool_id == "fs.reveal":
        target = _name(str(args.get("path", ""))) or "that folder"
        if lang == "te":
            return f"DROP Finder లో {target} ఫోల్డర్‌ను చూపించడానికి dry-run preview సిద్ధం చేసింది."
        if lang == "mixed":
            return f"DROP Finder lo {target} folder chupinchadaniki dry-run preview ready chesindi."
        return f"DROP will reveal {target} in Finder."
    if tool_id == "fs.create_folder":
        folder = str(args.get("name", "new folder"))
        parent = _name(str(args.get("parent", ""))) or "the selected folder"
        if lang == "te":
            return f"DROP {parent} లో '{folder}' అనే ఫోల్డర్ create చేయడానికి dry-run preview సిద్ధం చేసింది."
        if lang == "mixed":
            return f"DROP {parent} lo '{folder}' ane folder create cheyyadaniki dry-run preview ready chesindi."
        return f"DROP will create a folder named {folder} inside {parent}."
    if tool_id == "fs.rename":
        src = _name(str(args.get("path", ""))) or "that file"
        new_name = str(args.get("new_name", ""))
        return f"DROP will rename {src} to {new_name}."
    if tool_id == "fs.move":
        src = _name(str(args.get("source", ""))) or "that file"
        dst = _name(str(args.get("destination_dir", ""))) or "that folder"
        return f"DROP will move {src} into {dst}."
    if tool_id == "fs.organize":
        src = _name(str(args.get("source_dir", ""))) or "that folder"
        if lang == "te":
            return f"DROP {src} ఫోల్డర్‌ను organize చేయడానికి dry-run preview సిద్ధం చేసింది."
        if lang == "mixed":
            return f"DROP {src} folder organize cheyyadaniki dry-run preview ready chesindi."
        return f"DROP will prepare an organize plan for {src}."
    if tool_id == "fs.search":
        ext = str(args.get("extension", "")).lstrip(".").upper() or "matching"
        root = _name(str(args.get("root", ""))) or "your folder"
        return f"DROP will search for {ext} files inside {root}."
    if tool_id == "browser.discover":
        return "DROP prepared a dry-run preview to find the active browser window."
    if tool_id == "browser.inspect_page":
        return "DROP prepared a dry-run preview to inspect the current browser page via Accessibility."
    if tool_id == "browser.navigate":
        url = str(args.get("url", ""))
        if lang == "te":
            return f"DROP {url} ఓపెన్ చేయడానికి dry-run preview సిద్ధం చేసింది."
        if lang == "mixed":
            return f"DROP {url} open cheyyadaniki dry-run preview ready chesindi."
        return f"DROP will open {url} in the browser."
    if tool_id == "browser.command":
        return f"DROP prepared a dry-run preview to run browser command: {args.get('command_line', '')}."
    return f"DROP prepared a dry-run preview for {tool_id}."


def _format_window_list_summary(output: dict[str, Any]) -> str:
    discovery_status = str(output.get("discovery_status") or "")
    acc = int(output.get("accessible_count", output.get("count", 0)) or 0)
    unav = int(output.get("unavailable_count", 0) or 0)
    partial = bool(output.get("partial")) or discovery_status == "partial"
    cat_counts = output.get("category_counts")
    filtered_apps = int(output.get("filtered_apps_count", 0) or 0)
    zero_apps = int(output.get("apps_zero_windows", 0) or 0)
    global_presence = str(output.get("global_window_presence") or "")
    space_note = (
        " Other Spaces may still contain open windows."
        if global_presence == "unknown" and (zero_apps > 0 or acc == 0)
        else ""
    )
    if discovery_status == "no_windows" or (acc == 0 and not unav):
        msg = "No windows were exposed by Accessibility." + space_note
        if filtered_apps > 0:
            msg += f" Filtered out {filtered_apps} non-regular app(s)."
        return msg
    if isinstance(cat_counts, dict):
        parts: list[str] = []
        labels = (
            ("standard_windows", "window", "windows"),
            ("dialogs_and_sheets", "dialog/sheet", "dialogs/sheets"),
            ("utility_panels", "utility panel", "utility panels"),
            ("desktop_and_menus", "desktop/menu surface", "desktop/menu surfaces"),
            ("helper_system", "helper surface", "helper surfaces"),
            ("unknown", "unclassified surface", "unclassified surfaces"),
        )
        for key, sing, plur in labels:
            n = int(cat_counts.get(key, 0) or 0)
            if n > 0:
                parts.append(f"{n} {sing if n == 1 else plur}")
        if parts:
            joined = parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"
            msg = f"Found {joined}."
        else:
            msg = f"Found {acc} accessible window(s)."
        if partial or unav > 0:
            msg += " Some background applications could not expose their window information."
        if zero_apps > 0 and global_presence == "unknown":
            msg += f" {zero_apps} app(s) exposed no Accessibility windows on the active Space (other Spaces unknown)."
        if filtered_apps > 0:
            msg += f" Filtered out {filtered_apps} non-regular app(s)."
        return msg
    if partial:
        return (
            f"Partial window discovery: found {acc} accessible window(s), "
            f"but {unav} entry/entries could not be inspected."
        )
    return f"Found {acc} accessible window(s)."


def format_selection_feedback(selection: Any) -> str:
    """Format an honest summary for a `WindowSelectionResult` without claiming execution."""
    status = str(getattr(selection, "status", "") or "")
    if status == "selected":
        win = getattr(selection, "window", None)
        wid = getattr(win, "window_id", "") if win is not None else ""
        return f"Matched window {wid}." if wid else "Matched one window."
    if status == "incomplete_ax":
        return "Accessibility data is incomplete for this window."
    if status in ("clarification_required", "ambiguous"):
        q = str(getattr(selection, "clarification_question", "") or "").strip()
        return q or "Multiple windows match your request. Which one do you mean?"
    return "No matching window was found."


def format_action_feedback(
    result: ActionResult,
    *,
    arguments: dict[str, Any] | None = None,
    lang: LanguageTag = "en",
) -> str:
    """Format an honest user-facing message strictly matching `result.status`."""
    args = arguments or {}
    err_code = result.error.code if result.error else ""
    if result.status == "dry_run_preview":
        return format_preview_summary(result.tool_id, args, lang=lang)
    if result.status == "succeeded":
        if result.tool_id == "app.launch":
            app = (result.output.get("app") or {}).get("display_name") or args.get("display_name") or "The app"
            return f"{app} was opened successfully."
        if result.tool_id == "app.activate":
            app = (result.output.get("app") or {}).get("display_name") or args.get("display_name") or "The app"
            return f"Switched to {app}."
        if result.tool_id == "fs.create_folder":
            return f"Created folder {_name(str(result.output.get('destination', ''))) or args.get('name', '')}."
        if result.tool_id == "window.list":
            return _format_window_list_summary(result.output)
        return f"Completed {result.tool_id} successfully."
    if result.status == "verification_failed":
        return "The operation was attempted, but I could not verify the result."
    if result.status == "not_available":
        if err_code in ("ax_api_disabled", "permission_missing", "permission_denied"):
            return "Accessibility permission is required to inspect that application or window."
        if err_code == "ax_unavailable":
            return "I cannot access that application because Accessibility permission is unavailable."
        if err_code in (
            "ax_windows_unavailable",
            "ax_no_value",
            "ax_attribute_unsupported",
            "ax_invalid_ui_element",
            "ax_cannot_complete",
            "ax_geometry_unavailable",
            "ax_malformed_windows",
            "ax_malformed_result",
            "ax_failure",
        ):
            return f"Accessibility window information is unavailable ({err_code})."
        return f"That target or capability is currently unavailable ({err_code or 'not_available'})."
    if result.status == "clarification_required":
        if err_code == "ambiguous_window_identity":
            return "Multiple windows have ambiguous identity. Please clarify which window you mean."
        if err_code == "cg_correlation_ambiguous":
            return (
                "Could not uniquely match the Accessibility window to a CoreGraphics window ID. "
                "Please clarify which window you mean."
            )
        if err_code == "ambiguous_browser_window":
            return "Multiple browser windows matched. Please clarify which browser window you mean."
        if err_code == "ambiguous_search_element":
            return "Multiple search boxes were found on the page. Please clarify which one to use."
        if err_code == "multiple_tabs_ambiguous":
            return "Multiple browser tabs are open and no single active tab could be confirmed."
        return f"Clarification required before running {result.tool_id} ({err_code or 'clarification_required'})."
    if result.status == "awaiting_approval":
        return f"Approval is required before running {result.tool_id}."
    if result.status == "cancelled":
        return f"Cancelled {result.tool_id}."
    if result.status == "timed_out":
        return f"{result.tool_id} timed out before completing."
    if result.status in ("denied", "refused"):
        if err_code == "window_is_fullscreen":
            return "Cannot perform that action while the window is in macOS full-screen mode."
        if err_code == "fullscreen_state_unavailable":
            return "Cannot verify whether the window is in full-screen mode, so I refused to modify it."
        if err_code == "enumeration_index_only_rejected":
            return "Refused to act on a window identified only by its unstable enumeration index."
        if err_code == "native_window_id_mismatch":
            return "Refused because the window's native runtime identity changed."
        if err_code == "duplicate_native_window_id":
            return "Refused because multiple windows reported the same native identifier."
        if err_code == "missing_native_window_identity":
            return "Refused because a stable native window identifier was unavailable."
        if err_code == "identity_mismatch":
            return "Refused because the resolved window's role, subrole, or category no longer matches."
        if err_code == "stale_process_id":
            return "Refused because the application's process ID changed."
        if err_code == "stale_target":
            return "Refused because the target window identity is stale."
        if err_code in ("open_scheme_refused", "unsafe_url"):
            return "Refused because only safe public HTTP/HTTPS URLs are allowed in the browser."
        if err_code == "secure_field_approval_required":
            return "Approval is required before typing into a password or secure field."
        if err_code == "approval_required":
            return "Approval is required before performing this external side-effect action."
        if err_code == "guide_mode_refused":
            return "Guide mode only allows inspecting and pointing, not clicking or typing."
        if err_code == "element_table_stale":
            return "Refused because the page elements changed before the command ran."
        return f"I refused that action ({err_code or result.status})."
    if err_code in ("ax_discovery_failed", "ax_exception", "ax_collection_error"):
        return f"Window discovery failed ({err_code})."
    return f"The operation failed ({err_code or 'failed'})."


def format_proposal_feedback(proposal: VoiceCommandProposal) -> str:
    if proposal.clarification_needed:
        return proposal.clarification_question
    return format_preview_summary(proposal.tool_id, proposal.arguments, lang=proposal.language)


def format_plan_feedback(plan: Any) -> str:
    """Format an honest dry-run message for a `WindowActionPlan` without claiming execution."""
    stage = str(getattr(plan, "stage", "") or "")
    if stage == "clarification_required":
        q = str(getattr(plan, "clarification_question", "") or "").strip()
        return q or "Multiple windows match your request. Which one do you mean?"
    if stage == "blocked":
        code = str(getattr(plan, "error_code", "") or "blocked")
        return f"Cannot plan {getattr(plan, 'tool_id', 'window action')} ({code})."
    return format_preview_summary(str(getattr(plan, "tool_id", "")), dict(getattr(plan, "arguments", {}) or {}))


def format_youtube_search_clarification(
    reason: str,
    *,
    lang: LanguageTag = "en",
    target_app: str = "",
    query: str = "",
) -> str:
    """Honest localized clarification for ambiguous search requests (preserves query context)."""
    q_clean = (query or "").strip()
    if reason == "missing_website":
        if lang == "te":
            return (
                f'"{q_clean}" కోసం ఏ వెబ్‌సైట్‌లో (ఉదాహరణకు YouTube) వెతకాలో చెప్పగలరా?'
                if q_clean
                else "ఏ వెబ్‌సైట్‌లో (ఉదాహరణకు YouTube) వెతకాలో చెప్పగలరా?"
            )
        if lang == "mixed":
            return (
                f'"{q_clean}" kosam ae website lo (YouTube) search cheyyalo cheppandi.'
                if q_clean
                else "Ae website lo (YouTube) search cheyyalo cheppandi."
            )
        return (
            f'Which website should I search for "{q_clean}" (for example, YouTube)?'
            if q_clean
            else "Which website should I search (for example, YouTube)?"
        )
    if reason == "missing_browser_and_website":
        if lang == "te":
            return (
                f'"{q_clean}" కోసం ఏ బ్రౌజర్‌లో మరియు ఏ వెబ్‌సైట్‌లో (ఉదాహరణకు Brave/Chrome లో YouTube) వెతకాలో చెప్పగలరా?'
                if q_clean
                else "ఏ బ్రౌజర్‌లో మరియు ఏ వెబ్‌సైట్‌లో వెతకాలో చెప్పగలరా?"
            )
        if lang == "mixed":
            return (
                f'"{q_clean}" kosam ae browser mariyu ae website lo (Brave/Chrome lo YouTube) search cheyyalo cheppandi.'
                if q_clean
                else "Ae browser mariyu ae website lo search cheyyalo cheppandi."
            )
        return (
            f'Which browser and website should I use to search for "{q_clean}" (for example, YouTube in Brave or Chrome)?'
            if q_clean
            else "Which browser and website should I use for this search?"
        )
    if reason == "unsupported_website":
        if lang == "te":
            return "ప్రస్తుతం యూట్యూబ్ వెబ్‌సైట్ సెర్చ్ మాత్రమే సపోర్ట్ చేయబడుతోంది. యూట్యూబ్‌లో వెతకమంటారా?"
        if lang == "mixed":
            return "Ippudu YouTube website search matrame support lo undi. YouTube lo search cheyyala?"
        return "Currently only YouTube search is supported. Would you like me to search on YouTube instead?"
    if reason == "vague_query":
        if lang == "te":
            return "యూట్యూబ్‌లో ఖచ్చితంగా ఏ విషయం గురించి వెతకాలో చెప్పగలరా?"
        if lang == "mixed":
            return "YouTube lo exactly em search cheyyalo konchem clear ga cheppandi."
        return "What exactly would you like me to search for on YouTube?"
    if reason == "missing_browser_target":
        if lang == "te":
            return "ఏ supported browser లో (ఉదాహరణకు Brave, Chrome, లేదా Safari) యూట్యూబ్ సెర్చ్ చేయాలో చెప్పగలరా?"
        if lang == "mixed":
            return "Ae supported browser lo (Brave, Chrome, leda Safari) YouTube search cheyyalo cheppandi."
        return "Which supported browser (for example Brave, Chrome, or Safari) should I search YouTube in?"
    if reason == "conflicting_browser":
        bound = target_app or "the currently selected browser"
        if lang == "te":
            return (
                f"ప్రస్తుత సెషన్ {bound} కి పరిమితం అయి ఉంది. "
                "మరో బ్రౌజర్‌లో వెతకడానికి ముందు టార్గెట్ బ్రౌజర్‌ను నిర్ధారించండి."
            )
        if lang == "mixed":
            return (
                f"Current session {bound} ki scope ayi undi. "
                "Vere browser lo search cheyyadaniki mundu target browser confirm cheyyandi."
            )
        return (
            f"This session is currently scoped to {bound}. "
            "Please switch or confirm the target browser before searching there."
        )
    if reason == "unsupported_browser":
        if lang == "te":
            return "ఆ బ్రౌజర్ ప్రస్తుతం సపోర్ట్ చేయబడలేదు. Brave, Chrome, లేదా Safari లో వెతకమంటారా?"
        if lang == "mixed":
            return "Aa browser ippudu support lo ledu. Brave, Chrome, leda Safari lo search cheyyala?"
        return "That browser is not currently supported. Would you like me to search in Brave, Chrome, or Safari?"
    if lang == "te":
        return "యూట్యూబ్‌లో ఏమి వెతకాలో చెప్పగలరా?"
    if lang == "mixed":
        return "YouTube lo em search cheyyalo cheppandi."
    return "What would you like me to search for on YouTube?"


def format_youtube_search_reply(
    query: str,
    result: dict[str, Any],
    *,
    lang: LanguageTag = "en",
) -> str:
    """Honest EN / TE / Tenglish completion or failure reply for `Session.browser_search()`.

    Preserves the exact query string verbatim regardless of `lang`, and NEVER
    claims completion unless `ok=True` and `results_verified=True`.
    """
    if result.get("ok") and result.get("dry_run"):
        if lang == "te":
            return f'డ్రై-రన్ ప్రివ్యూ: యూట్యూబ్‌లో "{query}" కోసం సెర్చ్ ప్లాన్ సిద్ధమైంది (బ్రౌజర్ మార్చలేదు).'
        if lang == "mixed":
            return f'Dry-run preview: YouTube lo "{query}" kosam search plan ready ayindi (browser marchaledu).'
        return f'Dry-run preview: prepared a YouTube search for "{query}" without modifying the browser.'

    if result.get("ok") and result.get("results_verified"):
        count = int(result.get("element_count") or 0)
        if lang == "te":
            return f'యూట్యూబ్‌లో "{query}" కోసం సెర్చ్ చేసి, ఫలితాల పేజీని నిర్ధారించాను ({count} ఫలితాలు కనిపించాయి).'
        if lang == "mixed":
            return (
                f'YouTube lo "{query}" kosam search chesi, results page verify chesanu ({count} results kanipinchayi).'
            )
        return f'Searched YouTube for "{query}" and verified the results page ({count} result elements found).'

    code = str(result.get("error_code") or "").strip().lower()
    diag = result.get("diagnostics") if isinstance(result.get("diagnostics"), dict) else {}
    disc_err = str(diag.get("error_category") or diag.get("discovery_error") or "").strip().lower()
    if code == "browser_not_found":
        if lang == "te":
            return "Brave బ్రౌజర్ ప్రస్తుతం ఓపెన్ అయి లేదు. దయచేసి Brave తెరిచి మళ్ళీ ప్రయత్నించండి."
        if lang == "mixed":
            return "Brave browser ippudu open lo ledu. Please Brave open chesi malli try cheyyandi."
        return "I could not find Brave Browser running. Please open Brave and try again."
    if code == "window_on_inactive_space":
        if lang == "te":
            return "Brave విండో ఉంది, కానీ అది వేరే Desktop Space లో ఉంది. దయచేసి ఆ Space కి మారి మళ్ళీ ప్రయత్నించండి."
        if lang == "mixed":
            return (
                "Brave window undi, kani adi vere Desktop Space lo undi. "
                "Please aa Space ki switch ayyi visible ga unchi malli try cheyyandi."
            )
        return (
            "Brave Browser is open, but its window is on another Desktop Space. "
            "Please switch to Brave's Space and try again."
        )
    if code == "window_minimized":
        if lang == "te":
            return "Brave విండో మినిమైజ్ అయి ఉంది. దయచేసి దాన్ని తెరిచి మళ్ళీ ప్రయత్నించండి."
        if lang == "mixed":
            return "Brave window minimize ayi undi. Please daanni open chesi malli try cheyyandi."
        return "Brave Browser's window is minimized. Please restore it and try again."
    if code == "window_space_visibility_unknown":
        if lang == "te":
            return "Brave విండో ప్రస్తుత Desktop Space లో ఉందో లేదో నిర్ధారించలేకపోయాను. దయచేసి Brave ని కనిపించేలా ఉంచి మళ్ళీ ప్రయత్నించండి."
        if lang == "mixed":
            return (
                "Brave window active Desktop Space lo undo ledo confirm cheyyalekapoyanu. "
                "Please Brave ni visible ga unchi malli try cheyyandi."
            )
        return (
            "I could not confirm whether Brave's window is on the active Desktop Space. "
            "Please make Brave visible and try again."
        )
    if code == "no_frame_available":
        if lang == "te":
            return "ప్రస్తుత Brave విండో స్క్రీన్ ఫ్రేమ్ క్యాప్చర్ కాలేదు. దయచేసి Brave కనిపిస్తున్నప్పుడు మళ్ళీ ప్రయత్నించండి."
        if lang == "mixed":
            return "Current Brave window screen frame capture kaledu. Please malli try cheyyandi."
        return "I could not capture a screen frame for the current Brave window yet. Please try again."
    if code == "element_table_missing":
        if lang == "te":
            return "Brave పేజీ యాక్సెసిబిలిటీ సమాచారం ఇప్పుడు అందుబాటులో లేదు. దయచేసి ఒక క్షణం ఆగి మళ్ళీ ప్రయత్నించండి."
        if lang == "mixed":
            return "Brave page Accessibility info ippudu available lo ledu. Please konchem aagi malli try cheyyandi."
        return "I could not read the current Brave window's Accessibility elements yet. Please wait a moment and try again."
    if code == "stale_frame":
        if lang == "te":
            return "Brave విండో స్థితి మారింది, కాబట్టి తాజా స్నాప్‌షాట్ అవసరం. దయచేసి మళ్ళీ ప్రయత్నించండి."
        if lang == "mixed":
            return "Brave window state marindi, kabatti fresh snapshot kavali. Please malli try cheyyandi."
        return "The Brave window state changed and needs a fresh snapshot. Please try again."
    if code in ("ambiguous_browser_window", "ambiguous_window_identity", "duplicate_native_window_id"):
        if lang == "te":
            return "ఒకటి కంటే ఎక్కువ Brave విండోలు సరిపోలుతున్నాయి. దయచేసి వాడాల్సిన విండోను active చేసి మళ్ళీ ప్రయత్నించండి."
        if lang == "mixed":
            return "Okati kante ekkuva Brave windows match avtunnayi. Please kavalsina window active chesi malli try cheyyandi."
        return "Multiple Brave windows matched ambiguously. Please make the intended window active and try again."
    if code == "uncorrelated_window_identity":
        if lang == "te":
            return "Brave విండో గుర్తింపును సురక్షితంగా నిర్ధారించలేకపోయాను. దయచేసి విండోను active చేసి మళ్ళీ ప్రయత్నించండి."
        if lang == "mixed":
            return "Brave window identity ni safely verify cheyyalekapoyanu. Please window active chesi malli try cheyyandi."
        return "I could not safely correlate Brave's window identity. Please make the intended window active and try again."
    if code in ("ax_unavailable", "ax_api_disabled"):
        if lang == "te":
            return "macOS Accessibility యాక్సెస్ ఇప్పుడు అందుబాటులో లేదు, కాబట్టి బ్రౌజర్ సెర్చ్ చేయలేకపోయాను."
        if lang == "mixed":
            return "macOS Accessibility access ippudu available ledu, kabatti browser search cheyyalekapoyanu."
        return "macOS Accessibility access is unavailable right now, so I did not run the browser search."
    if code == "window_not_found" or disc_err == "no_standard_window":
        if disc_err == "no_standard_window":
            if lang == "te":
                return "Brave లో సాధారణ బ్రౌజర్ విండో కనిపించలేదు. దయచేసి ఒక Brave విండో తెరిచి మళ్ళీ ప్రయత్నించండి."
            if lang == "mixed":
                return "Brave lo standard browser window kanipinchaledu. Please oka Brave window open chesi malli try cheyyandi."
            return "Brave is running, but I could not find a standard browser window. Please open one and try again."
        if lang == "te":
            return "Brave బ్రౌజర్ విండో ఇప్పుడు కనిపించడం లేదు. దయచేసి Brave ని active Desktop Space పైకి తీసుకువచ్చి మళ్ళీ ప్రయత్నించండి."
        if lang == "mixed":
            return (
                "Brave browser window ippudu kanipinchadam ledu. "
                "Please Brave ni active Desktop Space ki teesukochi malli try cheyyandi."
            )
        return (
            "I could not find a visible Brave Browser window right now. "
            "Please bring Brave to the active Desktop Space and try again."
        )
    if code == "frames_held":
        if lang == "te":
            return "ప్రస్తుతం స్క్రీన్ అప్‌డేట్‌లు privacy కారణంగా ఆపి ఉన్నాయి. దయచేసి Brave ని active Desktop Space లో కనిపించేలా ఉంచి మళ్ళీ ప్రయత్నించండి."
        if lang == "mixed":
            return (
                "Screen updates ippudu privacy kosam hold lo unnayi. "
                "Please Brave ni active Desktop Space lo visible ga unchi malli try cheyyandi."
            )
        return (
            "Screen capture is currently paused for privacy, so I did not run the search. "
            "Please keep Brave visible on the active Desktop Space and try again."
        )
    if code in ("off_target_app", "no_target_app"):
        if lang == "te":
            return "ప్రస్తుత సెషన్ మరో బ్రౌజర్ లేదా యాప్‌కు సెట్ అయి ఉంది, కాబట్టి యూట్యూబ్ సెర్చ్ ప్రారంభించలేదు."
        if lang == "mixed":
            return "Current session vere browser leda app ki set ayi undi, kabatti YouTube search start cheyyaledu."
        return "This session is scoped to a different browser or app, so I did not start the YouTube search."
    if code in (
        "confirmation_required",
        "user_denied",
        "sensitive_query_refused",
        "permission_denied",
        "wire_gate_denied",
    ):
        if lang == "te":
            return (
                f'"{query}" సెర్చ్‌లో సున్నితమైన వివరాలు ఉండవచ్చు లేదా స్పష్టమైన అనుమతి అవసరం, '
                "కాబట్టి నేను దానిని ఆటోమేటిక్‌గా రన్ చేయలేదు."
            )
        if lang == "mixed":
            return (
                f'"{query}" search ki explicit confirmation kavali leda safety check block chesindi, '
                "kabatti automatic ga run cheyyaledu."
            )
        return (
            f'I did not run the YouTube search for "{query}" automatically because it '
            "requires explicit approval or was blocked by safety checks."
        )
    if code in (
        "browser_runner_disabled",
        "voice_only_refused",
        "guide_mode_refused",
        "drive_consent_required",
        "mode_refused",
        "session_mismatch",
    ):
        if lang == "te":
            return "ప్రస్తుత మోడ్ లేదా సెషన్ సెట్టింగ్స్ వల్ల బ్రౌజర్ సెర్చ్ చేయడానికి అనుమతి లేదు."
        if lang == "mixed":
            return "Current mode leda session settings valla browser search cheyyadaniki permission ledu."
        return "Browser search is not permitted in the current mode or session settings, so I did not run it."
    if code == "session_busy":
        if lang == "te":
            return "ప్రస్తుతం మరో టాస్క్ నడుస్తోంది, కాబట్టి యూట్యూబ్ సెర్చ్ ప్రారంభించలేదు."
        if lang == "mixed":
            return "Ippudu vere task run avutundi, kabatti YouTube search start cheyyaledu."
        return "Another task is currently running, so I did not start the YouTube search."
    if code == "nav_redirect_rejected":
        if lang == "te":
            return "యూట్యూబ్ పేజీ వేరే సైట్‌కు రీడైరెక్ట్ అవడంతో భద్రత కోసం సెర్చ్‌ను ఆపేశాను."
        if lang == "mixed":
            return "YouTube page vere site ki redirect ayindi, kabatti safety kosam search aapesanu."
        return "I stopped the YouTube search because the page redirected outside YouTube."
    if code == "cancelled":
        if lang == "te":
            return "సరే, యూట్యూబ్ సెర్చ్‌ను రద్దు చేశాను."
        if lang == "mixed":
            return "Sare, YouTube search cancel chesanu."
        return "Okay, I cancelled the YouTube search."
    if code in ("timeout", "search_verification_timeout", "verification_failed"):
        if lang == "te":
            return f'యూట్యూబ్‌లో "{query}" సెర్చ్ ఫలితాలను నిర్ధారించలేకపోయాను. దయచేసి మళ్ళీ ప్రయత్నించండి.'
        if lang == "mixed":
            return f'YouTube lo "{query}" search results verify cheyyalekapoyanu. Please malli try cheyyandi.'
        return f'I could not complete or verify the YouTube search for "{query}". Please try again.'
    if lang == "te":
        return f'యూట్యూబ్‌లో "{query}" సెర్చ్ ఇప్పుడు పూర్తి కాలేదు. దయచేసి మళ్ళీ ప్రయత్నించండి.'
    if lang == "mixed":
        return f'YouTube lo "{query}" search ippudu complete kaledu. Please malli try cheyyandi.'
    return f'I could not complete or verify the YouTube search for "{query}".'


def format_confirmation_speech_prompt(
    summary: str,
    *,
    lang: LanguageTag = "en",
    voice_approval_allowed: bool = True,
) -> str:
    """Concise spoken prompt synchronized with a `confirm.request` UI card."""
    short = " ".join((summary or "").split()).strip()[:140] or "this action"
    if voice_approval_allowed:
        if lang == "te":
            return f'అనుమతి అవసరం: {short}. అనుమతించడానికి "అవును, కొనసాగించు" అనండి, లేదా ఆపడానికి "లేదు, ఆపేయి" అనండి.'
        if lang == "mixed":
            return (
                f"Approval kavali: {short}. "
                'Allow cheyyadaniki "avunu, continue cheyyi" anandi, leda "vaddu, cancel cheyyi" anandi.'
            )
        return f'Approval needed: {short}. Say "yes, proceed" to allow, or "no, cancel" to stop.'
    if lang == "te":
        return (
            f"అధిక భద్రత అనుమతి అవసరం: {short}. "
            'దయచేసి స్క్రీన్ పైనే నిర్ధారించండి; దీనికి వాయిస్ ఆమోదం పనిచేయదు, లేదా ఆపడానికి "లేదు, ఆపేయి" అనండి.'
        )
    if lang == "mixed":
        return (
            f"High-risk approval kavali: {short}. "
            'Please screen meeda confirm cheyyandi; deeniki voice approval allow avvadu, leda "vaddu, cancel cheyyi" anandi.'
        )
    return (
        f"High-risk approval required: {short}. "
        'Please confirm on screen; spoken approval is not accepted for this action, or say "no, cancel" to stop.'
    )


def format_clarification_cancelled(*, lang: LanguageTag = "en") -> str:
    """Localized message when a pending clarification is safely cancelled."""
    if lang == "te":
        return "సరే, ఆ అస్పష్టమైన అభ్యర్థనను సురక్షితంగా రద్దు చేశాను."
    if lang == "mixed":
        return "Sare, aa pending request ni safe ga cancel chesanu."
    return "Okay, I safely cancelled that pending request."


def format_voice_confirm_feedback(reason: str, *, lang: LanguageTag = "en") -> str:
    """Localized spoken feedback for voice confirmation outcomes."""
    if reason == "explicit_approve":
        if lang == "te":
            return "అనుమతి నిర్ధారించబడింది, కొనసాగుతున్నాను."
        if lang == "mixed":
            return "Approval confirm ayindi, continue chestunnanu."
        return "Approved. Proceeding now."
    if reason == "explicit_deny":
        if lang == "te":
            return "సరే, ఆ చర్యను రద్దు చేశాను."
        if lang == "mixed":
            return "Sare, aa action ni cancel chesanu."
        return "Okay, cancelled that action."
    if reason == "tier3_requires_ui_confirmation":
        if lang == "te":
            return "ఈ హై-రిస్క్ చర్యకు వాయిస్ ఆమోదం అనుమతించబడదు. దయచేసి స్క్రీన్ పైనే నిర్ధారించండి లేదా ఆపేయమని చెప్పండి."
        if lang == "mixed":
            return "Ee high-risk action ki voice approval allow avvadu. Please screen meeda confirm cheyyandi leda cancel cheyyamani cheppandi."
        return "Spoken approval is not accepted for this high-risk action. Please confirm on screen or say no to cancel."
    if reason == "expired":
        if lang == "te":
            return "ఆ అనుమతి అభ్యర్థన గడువు ముగిసింది, ఏమీ మార్చలేదు."
        if lang == "mixed":
            return "Aa confirmation expire ayindi, em cheyyaledu."
        return "That confirmation expired, so I did not proceed."
    if reason == "low_confidence":
        if lang == "te":
            return "మీ మాట స్పష్టంగా వినిపించలేదు. దయచేసి మళ్ళీ స్పష్టంగా చెప్పండి లేదా స్క్రీన్ పై ఎంచుకోండి."
        if lang == "mixed":
            return "Mee voice clear ga vinipinchaledu. Malli clear ga cheppandi leda screen meeda select cheyyandi."
        return "I did not hear that clearly enough. Please repeat clearly or use the on-screen confirmation."
    if lang == "te":
        return 'దయచేసి స్పష్టంగా "అవును, కొనసాగించు" లేదా "లేదు, ఆపేయి" అనండి.'
    if lang == "mixed":
        return 'Please clear ga "avunu, continue cheyyi" leda "vaddu, cancel cheyyi" anandi.'
    return 'Please say "yes, proceed" to allow or "no, cancel" to stop.'


def format_unsupported_destination_reply(destination: str = "", *, lang: LanguageTag = "en") -> str:
    """Concise localized clarification when a search explicitly names an unsupported site."""
    import re as _re

    raw = (destination or "").strip()
    safe_label = raw if (raw and len(raw) <= 40 and _re.fullmatch(r"[A-Za-z0-9._-]+", raw)) else ""
    if lang == "te":
        site = safe_label or "ఆ సైట్"
        return f"ప్రస్తుతం {site} లో వెతకలేను; యూట్యూబ్ సెర్చ్ మాత్రమే ఉంది. యూట్యూబ్‌లో వెతకమంటారా?"
    if lang == "mixed":
        site = safe_label or "aa site"
        return f"Ippudu {site} lo search cheyyalenu; YouTube search matrame undi. YouTube lo search cheyyala?"
    site = safe_label or "that site"
    return f"I can't search {site} yet; only YouTube search is supported right now. Search YouTube instead?"


def format_missing_provider_reply(*, lang: LanguageTag = "en") -> str:
    """Concise friendly localized reply when fallback LLM reasoning is unavailable."""
    if lang == "te":
        return "రీజనింగ్ అందుబాటులో లేదు, చర్య రన్ కాలేదు. యూట్యూబ్ సెర్చ్ ప్రయత్నించండి."
    if lang == "mixed":
        return "Reasoning available ledu, action run cheyyaledu. YouTube search try cheyyandi."
    return "Reasoning isn't available, so I didn't run that. Try a YouTube search instead."


def format_research_topic_clarification(*, lang: LanguageTag = "en") -> str:
    if lang == "te":
        return "ఏ టాపిక్ గురించి పరిశోధించి నివేదిక సేవ్ చేయాలో చెప్పగలరా?"
    if lang == "mixed":
        return "Ae topic gurinchi research chesi report save cheyyalo cheppagalara?"
    return "Which topic should I research and save a report on?"


def format_research_approval_prompt(
    *,
    folder_name: str,
    report_filename: str,
    sources_filename: str,
    verified_count: int,
    failed_count: int,
    output_dir: str,
    lang: LanguageTag = "en",
) -> str:
    if lang == "te":
        return (
            f"పరిశోధన పూర్తయింది ({verified_count} ధృవీకరించినవి, {failed_count} విఫలం). "
            f"{output_dir} లో {report_filename} మరియు {sources_filename} సేవ్ చేయడానికి "
            f"'అవును, {folder_name} లో నివేదిక సేవ్ చేయి' అని చెప్పండి లేదా 'వద్దు' అని చెప్పండి."
        )
    if lang == "mixed":
        return (
            f"Research ready ({verified_count} verified, {failed_count} failed). "
            f"{output_dir} lo {report_filename} mariyu {sources_filename} save cheyyadaniki "
            f"'avunu, {folder_name} lo report save cheyyi' ani cheppandi, leda cancel ki 'vaddu' ani cheppandi."
        )
    return (
        f"Research ready ({verified_count} verified, {failed_count} failed). "
        f"To create {output_dir} and save {report_filename} and {sources_filename}, "
        f"say 'yes, save report to {folder_name}', or say 'no' to cancel."
    )


def format_research_bare_yes_warning(
    *,
    folder_name: str,
    report_filename: str,
    lang: LanguageTag = "en",
) -> str:
    if lang == "te":
        return (
            f"కేవలం 'అవును' సరిపోదు. దయచేసి '{folder_name} లో {report_filename} సేవ్ చేయి' అని స్పష్టంగా చెప్పండి "
            "లేదా రద్దు చేయడానికి 'వద్దు' అనండి."
        )
    if lang == "mixed":
        return (
            f"Just 'avunu' saripodu. Please '{folder_name} lo {report_filename} save cheyyi' ani clear ga cheppandi, "
            "leda cancel ki 'vaddu' ani cheppandi."
        )
    return (
        f"A bare 'yes' is not enough to authorize saving files. "
        f"Please say 'yes, save {report_filename} to {folder_name}', or say 'no' to cancel."
    )


def format_research_scope_mismatch(*, folder_name: str, lang: LanguageTag = "en") -> str:
    if lang == "te":
        return (
            f"ఆ అభ్యర్థన ఈ అనుమతి పరిధిలో లేదు; ఎలాంటి ఫైళ్లు సేవ్ కాలేదు. "
            f"కేవలం '{folder_name}' లో నివేదిక సేవ్ చేయడానికి నిర్ధారించండి లేదా రద్దు చేయండి."
        )
    if lang == "mixed":
        return (
            f"Aa action ee approval scope lo ledu; ye files save cheyyaledu. "
            f"Only '{folder_name}' lo report save cheyyadaniki confirm cheyyandi leda cancel cheyyandi."
        )
    return (
        f"That action is outside this approval scope, so no files were created. "
        f"Confirm saving only to '{folder_name}', or say 'no' to cancel."
    )


def format_research_workflow_reply(
    *,
    status: str,
    folder_name: str,
    verified_count: int,
    failed_count: int,
    report_saved: bool,
    email_blocked: bool = False,
    error_code: str = "",
    lang: LanguageTag = "en",
) -> str:
    if status == "succeeded" and report_saved:
        if lang == "te":
            return f"పరిశోధన నివేదిక '{folder_name}' లో సేవ్ చేసి ధృవీకరించాను ({verified_count} సోర్సులు)."
        if lang == "mixed":
            return f"Research report '{folder_name}' lo save chesi verify chesanu ({verified_count} sources)."
        return f"Saved and verified the research report in '{folder_name}' ({verified_count} verified sources)."
    if status == "partial" and report_saved:
        email_note_en = " Email draft could not be saved (no email integration configured)." if email_blocked else ""
        email_note_te = " ఇమెయిల్ డ్రాఫ్ట్ సేవ్ కాలేదు (ఇమెయిల్ ఇంటిగ్రేషన్ సెట్ కాలేదు)." if email_blocked else ""
        email_note_mx = " Email draft save kaledu (email integration configure kaledu)." if email_blocked else ""
        if lang == "te":
            return (
                f"నివేదిక '{folder_name}' లో సేవ్ చేసి ధృవీకరించాను "
                f"({verified_count} ధృవీకరించినవి, {failed_count} విఫలం).{email_note_te}"
            )
        if lang == "mixed":
            return (
                f"Report '{folder_name}' lo save chesi verify chesanu "
                f"({verified_count} verified, {failed_count} failed).{email_note_mx}"
            )
        return (
            f"Saved and verified the report in '{folder_name}' "
            f"({verified_count} verified, {failed_count} failed).{email_note_en}"
        )
    if status == "denied":
        if lang == "te":
            return "సరే, ఎలాంటి ఫోల్డర్ లేదా ఫైళ్లు సేవ్ చేయలేదు."
        if lang == "mixed":
            return "Sare, ye folder leda files save cheyyaledu."
        return "Okay, I didn't create any folder or save any files."
    if status == "cancelled":
        if lang == "te":
            return "పరిశోధనను ఆపాను; పూర్తి అయిన దశల చెక్‌పాయింట్ భద్రపరిచాను."
        if lang == "mixed":
            return "Research aapanu; completed steps checkpoint save chesanu."
        return "Stopped the research workflow and preserved the checkpoint for completed steps."
    if lang == "te":
        return "ప్రస్తుతం ఆ పరిశోధన పూర్తి చేయలేకపోయాను; ఎలాంటి ఫైళ్లు సేవ్ కాలేదు."
    if lang == "mixed":
        return "Ippudu aa research complete cheyyalekapoyanu; ye files save cheyyaledu."
    if error_code in ("search_backend_unavailable", "fetch_backend_unavailable"):
        return "General web research backend isn't enabled in this session yet, so I didn't fabricate results or save a report."
    return "I couldn't complete that research workflow right now, and no unverified report was saved."


def format_rich_approval_prompt(
    *,
    action_summary: str,
    target_site_or_app: str,
    data_affected: str,
    reversible: bool,
    approval_phrase: str,
    lang: LanguageTag = "en",
) -> str:
    """5-element approval prompt: action, target, data, reversibility, and exact phrase."""
    if lang == "te":
        rev = "తిరిగి మార్చవచ్చు" if reversible else "తిరిగి మార్చలేము (శాశ్వతం)"
        return (
            f"అనుమతి అవసరం: {action_summary}. "
            f"సైట్/యాప్: {target_site_or_app}. "
            f"డేటా: {data_affected}. "
            f"మార్పు: {rev}. "
            f"అనుమతించడానికి '{approval_phrase}' అని చెప్పండి లేదా 'వద్దు' అనండి."
        )
    if lang == "mixed":
        rev = "reversible" if reversible else "reversible kadu (irreversible)"
        return (
            f"Approval kavali: {action_summary}. "
            f"Site/app: {target_site_or_app}. "
            f"Data: {data_affected}. "
            f"Status: {rev}. "
            f"Allow cheyyadaniki '{approval_phrase}' anandi, leda 'vaddu' anandi."
        )
    rev = "reversible" if reversible else "NOT reversible"
    return (
        f"Approval needed: {action_summary}. "
        f"Target: {target_site_or_app}. "
        f"Data affected: {data_affected}. "
        f"Reversible: {rev}. "
        f"Say '{approval_phrase}' to approve, or 'no' to cancel."
    )


__all__ = [
    "format_action_feedback",
    "format_clarification_cancelled",
    "format_confirmation_speech_prompt",
    "format_missing_provider_reply",
    "format_plan_feedback",
    "format_preview_summary",
    "format_proposal_feedback",
    "format_research_approval_prompt",
    "format_research_bare_yes_warning",
    "format_research_scope_mismatch",
    "format_research_topic_clarification",
    "format_research_workflow_reply",
    "format_rich_approval_prompt",
    "format_selection_feedback",
    "format_unsupported_destination_reply",
    "format_voice_confirm_feedback",
    "format_youtube_search_clarification",
    "format_youtube_search_reply",
]
