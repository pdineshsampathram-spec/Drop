import Foundation
import Testing
@testable import FreefallClient
@testable import FreefallCore

/// Regression tests for explicit Voice-only mode (client + readiness + onboarding).
/// Strictly offline: no microphone, no ScreenCaptureKit, no AX calls, no audio hardware.
@MainActor @Suite struct VoiceOnlyModeTests {
    final class FakeSpeaker: SpeechEngine {
        let name = "fake-system"
        var spoken: [String] = []
        var stopCount = 0
        func speak(_ text: String) { spoken.append(text) }
        func stop() { stopCount += 1 }
    }

    final class FakeVoiceSink: PCMSink {
        var chunks: [Data] = []
        var flushCount = 0
        func play(_ pcm: Data) { chunks.append(pcm) }
        func flush() { flushCount += 1 }
    }

    @Test func voiceOnlyReadinessRequiresOnlyMicrophoneWhileNormalModeUnchanged() {
        let micOnly = InputReadiness.Permissions(screenRecording: false, accessibility: false, microphone: .allowed)
        #expect(InputReadiness.problems(micOnly, for: .spoken, voiceOnly: true).isEmpty)
        #expect(InputReadiness.blocking(micOnly, for: .spoken, voiceOnly: true) == nil)

        let micNotAsked = InputReadiness.Permissions(screenRecording: false, accessibility: false, microphone: .notAsked)
        #expect(InputReadiness.problems(micNotAsked, for: .spoken, voiceOnly: true).isEmpty)

        let micDenied = InputReadiness.Permissions(screenRecording: false, accessibility: false, microphone: .denied)
        #expect(InputReadiness.blocking(micDenied, for: .spoken, voiceOnly: true)?.id == "microphone")

        // Normal Freefall mode (default voiceOnly: false) still requires Screen Recording & Accessibility.
        let normalProblems = InputReadiness.problems(micOnly, for: .spoken)
        #expect(normalProblems.map(\.id) == ["screen-recording", "accessibility"])
    }

    @Test func voiceOnlyOnboardingProceedsWithMicrophonePermissionAlone() {
        var flow = OnboardingFlow()
        let facts = OnboardingFlow.Facts(consentCovered: true, permissionsGranted: true)
        let toShare = flow.next(facts)  // agent -> share
        #expect(toShare)
        let toVoice = flow.next(facts)  // share -> voice (skips permissions gate once mic alone satisfied voice-only)
        #expect(toVoice)
        #expect(flow.step == .voice)
        #expect(flow.canFinish(facts))
    }

    @Test func brainNegotiatedVoiceOnlyDisablesCaptureAXCommandsAndKeepsTTS() {
        var cfg = SessionConfig()
        cfg.captureEnabled = true  // intentionally true to prove server-negotiated voice_only overrides it
        cfg.blankFrames = true
        cfg.inputTap = false
        cfg.speakLive = true
        let s = ClientSession(config: cfg, overlay: OverlayController())
        defer { s.close() }
        let speaker = FakeSpeaker()
        let sink = FakeVoiceSink()
        s.speaker = speaker
        s.voiceSink = sink
        var axEvents = 0
        s.events.axQuery = { _, _, _ in axEvents += 1 }
        var replies: [String] = []
        s.events.say = { replies.append($0) }

        // Negotiate both voice_only=true and voice_out=true from session.created.
        s.handle(Envelope(type: EventType.sessionCreated, ts: 0, data: .object([
            "session": "s_vo",
            "brain": "freefall/0.2",
            "voice_out": .bool(true),
            "voice_only": .bool(true),
        ])))
        #expect(s.brainVoiceOnly == true)
        #expect(s.isVoiceOnly == true)
        #expect(s.capturer == nil)
        #expect(s.capturing == false)
        #expect(s.blankTimer == nil)
        #expect(s.stateTimer == nil)

        // Calling startCapture directly still refuses.
        s.startCapture()
        #expect(s.capturer == nil)
        #expect(s.capturing == false)

        // AX query is ignored cleanly.
        s.handle(Envelope(type: EventType.axQuery, ts: 0.1, data: .object(["query_id": "ax_1"])))
        #expect(axEvents == 0)

        // Desktop commands are refused cleanly.
        s.handle(Envelope(type: EventType.commands, ts: 0.2, data: .object([
            "cmds": .array([.object(["cmd_id": "c1", "line": "click 10 10"])]),
        ])))
        #expect(s.queue.isEmpty)

        // Conversation say + Sarvam voice_out still work cleanly without System Speech.
        s.handle(Envelope(type: EventType.say, ts: 0.3, data: .object(["text": "Namaskaram!"])))
        s.receiveMedia(MediaFrame(kind: .voice, ts: 0.35, seq: 1, payload: Data([0x01, 0x00, 0x02, 0x00])))
        #expect(replies == ["Namaskaram!"])
        #expect(speaker.spoken.isEmpty)
        #expect(sink.chunks == [Data([0x01, 0x00, 0x02, 0x00])])
    }

    @Test func sessionCreatedWithoutVoiceOnlyStaysBackwardCompatible() throws {
        let decoded = try JSONDecoder().decode(
            SessionCreated.self,
            from: Data(#"{"session":"s_old","brain":"freefall/0.2"}"#.utf8)
        )
        #expect(decoded.voice_only == nil)
        #expect(decoded.voice_out == nil)

        var cfg = SessionConfig()
        cfg.captureEnabled = false
        cfg.blankFrames = false
        let s = ClientSession(config: cfg, overlay: OverlayController())
        defer { s.close() }
        s.handle(Envelope(type: EventType.sessionCreated, ts: 0, data: .object([
            "session": "s_old",
            "brain": "freefall/0.2",
        ])))
        #expect(s.brainVoiceOnly == false)
        #expect(s.isVoiceOnly == false)
    }
}
