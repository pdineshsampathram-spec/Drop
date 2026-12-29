import CoreGraphics
import Foundation
import Testing
@testable import FreefallApp
@testable import FreefallClient
@testable import FreefallCore

/// Offline regression tests for the stuck "Working" cursor indicator bug:
/// - `BuddyModel` follows the pointer across displays when idle, pauses during
///   `.working`, and resumes immediately after reset.
/// - `resetIfActive()` clears transient active states while preserving `.error`,
///   `.done`, `.listening`, and `.paused`.
/// - `AppState` ignores late label callbacks from a closed/replaced session and
///   resets transient activity on disconnect, mode switch, and reconnect.
/// - `ClientSession.close()` clears stuck `.working` / `.thinking` / `.waiting`
///   without wiping `.error`.
/// No real overlay windows, sockets, microphones, or permissions are touched.
@MainActor
@Suite struct WorkingIndicatorResetTests {
    @Test func buddyTracksPointerAcrossPrimaryAndSecondaryDisplaysAndResumesAfterWorking() {
        let model = BuddyModel()
        model.followPointer = true

        // Primary display move (positive Quartz global coordinates).
        var t = 100.0
        for _ in 0..<40 {
            t += 1.0 / 60.0
            model.advance(pointer: CGPoint(x: 500, y: 300), now: t)
        }
        let target1 = CGPoint(x: 500 + Theme.Buddy.restOffset.width, y: 300 + Theme.Buddy.restOffset.height)
        #expect(abs(model.pose.tip.x - target1.x) < 10)
        #expect(abs(model.pose.tip.y - target1.y) < 10)

        // Secondary display with negative Quartz X origin: tracking pauses while working.
        model.set(state: .working, text: "Working")
        let parked = model.pose.tip
        let secondDisplayPointer = CGPoint(x: -900, y: 240)
        for _ in 0..<20 {
            t += 1.0 / 60.0
            model.advance(pointer: secondDisplayPointer, now: t)
        }
        #expect(model.pose.tip == parked)

        // Resetting back to idle immediately resumes spring tracking onto the secondary display.
        model.resetIfActive()
        #expect(model.state == .idle && model.labelText.isEmpty)
        for _ in 0..<60 {
            t += 1.0 / 60.0
            model.advance(pointer: secondDisplayPointer, now: t)
        }
        let target2 = CGPoint(x: secondDisplayPointer.x + Theme.Buddy.restOffset.width,
                              y: secondDisplayPointer.y + Theme.Buddy.restOffset.height)
        #expect(abs(model.pose.tip.x - target2.x) < 10)
        #expect(abs(model.pose.tip.y - target2.y) < 10)
    }

    @Test func resetIfActiveClearsTransientStatesAndPreservesTerminalOrMicStates() {
        for active in [BuddyState.working, .thinking, .waiting] {
            let model = BuddyModel()
            model.pillRect = CGRect(x: 10, y: 20, width: 120, height: 28)
            model.set(state: active, text: active.word)
            model.resetIfActive()
            #expect(model.state == .idle)
            #expect(model.labelText.isEmpty)
            #expect(model.pillRect == nil)
        }
        for preserved in [BuddyState.error, .done, .listening, .paused] {
            let model = BuddyModel()
            model.set(state: preserved, text: preserved.word)
            model.resetIfActive()
            #expect(model.state == preserved)
            #expect(model.labelText == preserved.word)
        }
    }

    @Test func staleSessionLabelIsIgnoredAfterReplacement() {
        let state = onboardingState()
        let old = ClientSession(config: SessionConfig())
        state.session = old
        state.wire(old)

        let current = ClientSession(config: SessionConfig())
        state.session = current
        state.wire(current)

        old.events.label(LabelUpdated(label: "Working"))
        #expect(state.label == .idle)

        current.events.label(LabelUpdated(label: "Working"))
        #expect(state.label == .working)

        old.events.label(LabelUpdated(label: "Listening"))
        #expect(state.label == .working)
    }

    @Test func nonRecoveringDisconnectAndReconnectClearStuckWorkingState() {
        let state = onboardingState()
        let s = ClientSession(config: SessionConfig())
        state.session = s
        state.wire(s)
        state.status = .connecting
        state.label = .working
        state.overlay.model.set(state: .working, text: "Working")

        s.events.disconnected("refused")
        #expect(state.label == .idle)
        #expect(state.overlay.model.state == .idle)
        #expect(state.overlay.model.labelText.isEmpty)

        // Fresh connect also clears leftover working state even before a label event arrives.
        state.label = .working
        state.overlay.model.set(state: .working, text: "Working")
        s.events.connected(SessionCreated(session: "s_new"))
        #expect(state.label == .idle)
        #expect(state.overlay.model.state == .idle)
    }

    @Test func clientSessionCloseResetsActiveOverlayButPreservesError() {
        var cfg = SessionConfig()
        cfg.mode = .dryRun
        cfg.inputTap = false
        cfg.captureEnabled = false

        let s1 = ClientSession(config: cfg, overlay: OverlayController())
        s1.overlay?.model.set(state: .working, text: "Typing")
        s1.overlay?.model.pillRect = CGRect(x: 0, y: 0, width: 80, height: 24)
        s1.close()
        #expect(s1.overlay?.model.state == .idle)
        #expect(s1.overlay?.model.labelText.isEmpty == true)
        #expect(s1.overlay?.model.pillRect == nil)

        let s2 = ClientSession(config: cfg, overlay: OverlayController())
        s2.overlay?.model.showError("Blocked for safety")
        s2.close()
        #expect(s2.overlay?.model.state == .error)
    }

    @Test func overlayKeepsMousePassthroughAndPreventsDuplicateTimers() throws {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Sources/FreefallClient/UI/Overlay.swift")
        let source = try String(contentsOf: url, encoding: .utf8)
        #expect(source.contains("ignoresMouseEvents = true"))
        #expect(source.contains("hidesOnDeactivate = false"))
        #expect(source.contains("timer?.invalidate()"))
        #expect(source.contains("p.orderOut(nil)"))
        #expect(source.contains("let overPill = pill?.contains(pointer) ?? false"))
    }
}
