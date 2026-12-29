import ApplicationServices
import Foundation
import Testing
@testable import FreefallClient
@testable import FreefallCore

/// Offline P0.1.10 tests covering:
/// - `AXElementInfo.focused` optional Codable round-trip and backward compatibility
/// - Secure-field privacy (no `focused` metadata or values)
/// - `ElementOrdering.sameTable` detecting focus transitions (`false` -> `true`)
/// - `Executor.execute(..., axOnly: true)` using native `ax-confirm` and refusing
///   with zero synthetic PID/HID event fallback when unsupported or failing.
@Suite struct AXFocusAndConfirmOnlyTests {
    @Test func axElementInfoEncodesTristateFocusAndDecodesLegacyJSON() throws {
        let enc = JSONEncoder()
        let dec = JSONDecoder()

        let focusedEl = AXElementInfo(role: "AXComboBox", placeholder: "Search", x: 10, y: 20, w: 200, h: 30, focused: true)
        let fData = try enc.encode(focusedEl)
        let fObj = try #require(try JSONSerialization.jsonObject(with: fData) as? [String: Any])
        #expect(fObj["focused"] as? Bool == true)
        #expect((try dec.decode(AXElementInfo.self, from: fData)).focused == true)

        let unfocusedEl = AXElementInfo(role: "AXComboBox", placeholder: "Search", x: 10, y: 20, w: 200, h: 30, focused: false)
        let uData = try enc.encode(unfocusedEl)
        let uObj = try #require(try JSONSerialization.jsonObject(with: uData) as? [String: Any])
        #expect(uObj["focused"] as? Bool == false)
        #expect((try dec.decode(AXElementInfo.self, from: uData)).focused == false)

        let unknownEl = AXElementInfo(role: "AXComboBox", placeholder: "Search", x: 10, y: 20, w: 200, h: 30)
        let nData = try enc.encode(unknownEl)
        let nObj = try #require(try JSONSerialization.jsonObject(with: nData) as? [String: Any])
        #expect(nObj["focused"] == nil)
        #expect((try dec.decode(AXElementInfo.self, from: nData)).focused == nil)

        // Legacy payload without `focused` decodes cleanly as nil.
        let legacy = Data(#"{"role":"AXButton","title":"Search","x":1,"y":2,"w":30,"h":20}"#.utf8)
        #expect((try dec.decode(AXElementInfo.self, from: legacy)).focused == nil)
    }

    @Test func secureFieldLeavesFocusAndValueNil() {
        let secure = AXElementInfo(role: "AXSecureTextField", x: 10, y: 20, w: 120, h: 24)
        #expect(secure.focused == nil && secure.value == nil)
    }

    @Test func elementOrderingSameTableDetectsFocusChange() {
        let snap = ElementSnapshot(role: "AXComboBox", name: "Search", frame: [10, 20, 200, 30], enabled: true, pid: 42)
        let a = [ElementEntry(info: AXElementInfo(role: "AXComboBox", x: 10, y: 20, w: 200, h: 30, n: 1, focused: false),
                              actionable: true, snapshot: snap, ref: "a")]
        let b = [ElementEntry(info: AXElementInfo(role: "AXComboBox", x: 10, y: 20, w: 200, h: 30, n: 1, focused: true),
                              actionable: true, snapshot: snap, ref: "b")]
        #expect(!ElementOrdering.sameTable(a, b))
        #expect(ElementOrdering.sameTable(b, b))
    }

    @Test func axOnlyReturnUsesNativeConfirmAndNeverPostsSyntheticEvents() {
        let poster = RecordingPoster()
        let e = Executor(mode: .drive, targetApp: nil, poster: poster)
        e.frontmostPID = { 42 }
        e.typesIntoSecureField = { false }
        var confirmCalls = 0
        e.axPressOverride = { key, pid, _ in
            #expect(key == "return" && pid == 42)
            confirmCalls += 1
            return ExecOutcome(ok: true, via: "ax-confirm", postedAt: 1.0, observed: ["role": "AXComboBox"])
        }

        let out = e.execute(.press(keys: ["return"]), mapping: nil, confirmed: true, axOnly: true)
        #expect(out.ok && out.via == "ax-confirm")
        #expect(confirmCalls == 1)
        #expect(poster.log.isEmpty && e.postedCount == 0)
    }

    @Test func axOnlyReturnUnsupportedOrOtherKeyFailsClosedWithZeroSyntheticEvents() {
        let poster = RecordingPoster()
        let e = Executor(mode: .drive, targetApp: nil, poster: poster)
        e.frontmostPID = { 42 }
        e.typesIntoSecureField = { false }
        var calls = 0
        e.axPressOverride = { _, _, _ in
            calls += 1
            return nil  // simulate missing/unsupported kAXConfirmAction or perform failure
        }

        let retOut = e.execute(.press(keys: ["return"]), mapping: nil, confirmed: true, axOnly: true)
        #expect(!retOut.ok && retOut.error == "ax_confirm_failed" && retOut.via == "none")
        #expect(calls == 1)
        #expect(poster.log.isEmpty && e.postedCount == 0)

        let otherOut = e.execute(.press(keys: ["a"]), mapping: nil, confirmed: true, axOnly: true)
        #expect(!otherOut.ok && otherOut.error == "ax_confirm_failed" && otherOut.via == "none")
        #expect(poster.log.isEmpty && e.postedCount == 0)
    }

    @Test func axErrorNameMapsDocumentedCodes() {
        #expect(AXNode.axErrorName(.success) == "kAXErrorSuccess")
        #expect(AXNode.axErrorName(.actionUnsupported) == "kAXErrorActionUnsupported")
        #expect(AXNode.axErrorName(.invalidUIElement) == "kAXErrorInvalidUIElement")
        #expect(AXNode.axErrorName(.cannotComplete) == "kAXErrorCannotComplete")
        #expect(AXNode.axErrorName(.apiDisabled) == "kAXErrorAPIDisabled")
        #expect(AXNode.axErrorName(.failure) == "kAXErrorFailure")
    }

    @Test func axPressDetailedClassifiesAllFailureModesWithoutLeakingValues() {
        // 1. No focused element
        let noFocus = Executor.axPressDetailed(
            "return", focusedRole: nil, isSecure: false,
            actionsResult: { ([], .success) }, performAction: { _ in .success },
            summary: { ["value": "secret"] }, planned: [], now: 1.0
        )
        #expect(noFocus.outcome == nil)
        #expect(noFocus.failureObserved["reason"] == "no_focused_element")
        #expect(noFocus.failureObserved["requested_action"] == "AXConfirm")

        // 2. Unsupported key
        let badKey = Executor.axPressDetailed(
            "a", focusedRole: "AXComboBox", isSecure: false,
            actionsResult: { (["AXConfirm"], .success) }, performAction: { _ in .success },
            summary: { [:] }, planned: [], now: 1.0
        )
        #expect(badKey.outcome == nil)
        #expect(badKey.failureObserved["reason"] == "unsupported_key")

        // 3. AXUIElementCopyActionNames failed (-25204 cannotComplete)
        let copyFail = Executor.axPressDetailed(
            "return", focusedRole: "AXComboBox", isSecure: false,
            actionsResult: { ([], .cannotComplete) }, performAction: { _ in .success },
            summary: { ["value": "never-leak"] }, planned: [], now: 1.0
        )
        #expect(copyFail.outcome == nil)
        #expect(copyFail.failureObserved["reason"] == "actions_unavailable")
        #expect(copyFail.failureObserved["ax_error_code"] == "-25204")
        #expect(copyFail.failureObserved["ax_error_name"] == "kAXErrorCannotComplete")
        #expect(!copyFail.failureObserved.values.contains("never-leak"))

        // 4. Chromium AXComboBox does not advertise AXConfirm
        let missingAct = Executor.axPressDetailed(
            "return", focusedRole: "AXComboBox", isSecure: false,
            actionsResult: { (["AXShowMenu", "AXRaise"], .success) }, performAction: { _ in .success },
            summary: { ["title": "Private", "value": "never-leak"] }, planned: [], now: 1.0
        )
        #expect(missingAct.outcome == nil)
        #expect(missingAct.failureObserved["reason"] == "action_not_advertised")
        #expect(missingAct.failureObserved["supported_actions"] == "AXShowMenu,AXRaise")
        #expect(missingAct.failureObserved["focused_role"] == "AXComboBox")
        #expect(!missingAct.failureObserved.values.contains("never-leak"))

        // 5. AXUIElementPerformAction returned specific AXError (-25206 / -25202 / -25211)
        for err in [AXError.actionUnsupported, .invalidUIElement, .apiDisabled] {
            let perfFail = Executor.axPressDetailed(
                "return", focusedRole: "AXComboBox", isSecure: false,
                actionsResult: { (["AXConfirm", "AXShowMenu"], .success) }, performAction: { _ in err },
                summary: { ["value": "never-leak"] }, planned: [], now: 1.0
            )
            #expect(perfFail.outcome == nil)
            #expect(perfFail.failureObserved["reason"] == "ax_perform_failed")
            #expect(perfFail.failureObserved["ax_error_code"] == String(err.rawValue))
            #expect(perfFail.failureObserved["ax_error_name"] == AXNode.axErrorName(err))
        }

        // 6. Secure field omits focused_role too
        let sec = Executor.axPressDetailed(
            "return", focusedRole: "AXSecureTextField", isSecure: true,
            actionsResult: { (["AXConfirm"], .success) }, performAction: { _ in .actionUnsupported },
            summary: { [:] }, planned: [], now: 1.0
        )
        #expect(sec.failureObserved["focused_role"] == nil)

        // 7. Success returns ax-confirm cleanly
        let ok = Executor.axPressDetailed(
            "return", focusedRole: "AXComboBox", isSecure: false,
            actionsResult: { (["AXConfirm"], .success) }, performAction: { _ in .success },
            summary: { ["role": "AXComboBox"] }, planned: [], now: 2.5
        )
        #expect(ok.outcome?.ok == true && ok.outcome?.via == "ax-confirm" && ok.failureObserved.isEmpty)
    }
}
