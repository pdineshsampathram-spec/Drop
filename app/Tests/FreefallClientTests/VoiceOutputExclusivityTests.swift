import Foundation
import Testing
@testable import FreefallClient
@testable import FreefallCore

/// Pre-live hardening: mutually exclusive speech output between streamed
/// `voice_out` audio (e.g., Sarvam TTS) and local System Speech / OpenAI TTS.
/// Completely offline: fake `SpeechEngine` and fake `PCMSink` (no audio hardware).
@MainActor @Suite struct VoiceOutputExclusivityTests {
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

    func makeSession(speakLive: Bool) -> (ClientSession, FakeSpeaker, FakeVoiceSink) {
        var cfg = SessionConfig()
        cfg.captureEnabled = false
        cfg.blankFrames = false
        cfg.speakLive = speakLive
        let s = ClientSession(config: cfg, overlay: OverlayController())
        let speaker = FakeSpeaker()
        let sink = FakeVoiceSink()
        s.speaker = speaker
        s.voiceSink = sink
        return (s, speaker, sink)
    }

    func connect(_ s: ClientSession, voiceOut: Bool?) {
        var data: [String: JSONValue] = ["session": "s_test", "brain": "freefall/0.2"]
        if let voiceOut { data["voice_out"] = .bool(voiceOut) }
        s.handle(Envelope(type: EventType.sessionCreated, ts: 0, data: .object(data)))
    }

    func say(_ s: ClientSession, _ text: String) {
        s.handle(Envelope(type: EventType.say, ts: 0.1, data: ["text": .string(text)]))
    }

    func voiceFrame(_ seq: UInt32, _ bytes: [UInt8]) -> MediaFrame {
        MediaFrame(kind: .voice, ts: Double(seq) * 0.05, seq: seq, payload: Data(bytes))
    }

    @Test func sarvamVoiceOutPreventsSystemSpeechEvenWhenSayArrivesFirstAndPlaysInOrder() {
        let (s, speaker, sink) = makeSession(speakLive: true)
        defer { s.close() }
        var shownReplies: [String] = []
        s.events.say = { shownReplies.append($0) }

        connect(s, voiceOut: true)
        #expect(s.brainStreamsVoice == true)

        // Text `say` arrives BEFORE any `voice_out` binary frames.
        say(s, "Namaskaram! Nenu DROP.")
        #expect(speaker.spoken.isEmpty)
        #expect(shownReplies == ["Namaskaram! Nenu DROP."])

        // Streamed PCM16LE `voice_out` frames play through activeVoiceSink (VoicePlayer path).
        let c1: [UInt8] = [0x01, 0x00, 0x02, 0x00]
        let c2: [UInt8] = [0x03, 0x00, 0x04, 0x00]
        s.receiveMedia(voiceFrame(1, c1))
        s.receiveMedia(voiceFrame(2, c2))
        #expect(sink.chunks == [Data(c1), Data(c2)])
        #expect(speaker.spoken.isEmpty)

        // Rapid consecutive replies keep captions, preserve FIFO PCM order, never touch System Speech.
        say(s, "First reply.")
        say(s, "Second reply.")
        let c3: [UInt8] = [0x05, 0x00, 0x06, 0x00]
        s.receiveMedia(voiceFrame(3, c3))
        #expect(shownReplies == ["Namaskaram! Nenu DROP.", "First reply.", "Second reply."])
        #expect(sink.chunks == [Data(c1), Data(c2), Data(c3)])
        #expect(speaker.spoken.isEmpty)

        // VoicePlayer conforms to PCMSink without starting AVAudioEngine.
        let _: PCMSink = VoicePlayer()
    }

    @Test func textOnlyModeSilencesBothPathsAndPreservesCaptions() {
        let (s, speaker, sink) = makeSession(speakLive: false)
        defer { s.close() }
        s.speaker = nil
        var shownReplies: [String] = []
        s.events.say = { shownReplies.append($0) }

        connect(s, voiceOut: true)
        say(s, "Silent text answer.")
        s.receiveMedia(voiceFrame(1, [0x10, 0x00]))
        #expect(shownReplies == ["Silent text answer."])
        #expect(speaker.spoken.isEmpty)
        #expect(sink.chunks.isEmpty)
    }

    @Test func localSpeechFallbackWorksWhenBrainDoesNotStreamVoiceOut() {
        for flag in [nil, false] as [Bool?] {
            let (s, speaker, sink) = makeSession(speakLive: false)
            defer { s.close() }
            connect(s, voiceOut: flag)
            #expect(s.brainStreamsVoice == false)

            say(s, "Fallback local reply.")
            s.receiveMedia(voiceFrame(1, [0x10, 0x00]))
            #expect(speaker.spoken == ["Fallback local reply."])
            #expect(sink.chunks.isEmpty)
        }
    }

    @Test func interruptionStopsAndMutesLateInFlightFramesUntilNextTurnOrSay() {
        let (s, speaker, sink) = makeSession(speakLive: true)
        defer { s.close() }
        connect(s, voiceOut: true)

        say(s, "Long streamed answer.")
        s.receiveMedia(voiceFrame(1, [0x01, 0x00]))
        #expect(sink.chunks.count == 1)

        // Talk shortcut / Esc calls stopSpeaking(): flushes sink, stops speaker, drops late chunks.
        s.stopSpeaking()
        #expect(speaker.stopCount >= 1)
        #expect(sink.flushCount == 1)
        s.receiveMedia(voiceFrame(2, [0x02, 0x00]))  // late chunk from cancelled reply
        #expect(sink.chunks.count == 1)

        // Next reply unmutes and plays cleanly (never invokes System Speech).
        say(s, "Next reply.")
        s.receiveMedia(voiceFrame(3, [0x03, 0x00]))
        #expect(sink.chunks == [Data([0x01, 0x00]), Data([0x03, 0x00])])
        #expect(speaker.spoken.isEmpty)

        // Single Esc also flushes and mutes.
        s.escapePressed()
        #expect(sink.flushCount == 2)
        s.receiveMedia(voiceFrame(4, [0x04, 0x00]))
        #expect(sink.chunks.count == 2)
    }

    @Test func voicePreferenceChangesNeverCauseDuplicatePlayback() {
        let (s, speaker, sink) = makeSession(speakLive: true)
        defer { s.close() }
        connect(s, voiceOut: true)

        // Swap speech settings mid-session (Settings > Voice changed).
        s.setSpeech(SpeechSettings(enabled: true, engine: .system, voice: nil, rate: 0.6), key: { nil })
        let replacement = FakeSpeaker()
        s.speaker = replacement
        say(s, "After preference swap.")
        #expect(replacement.spoken.isEmpty)
        #expect(speaker.spoken.isEmpty)

        // Toggle speakLive off -> flushes active sink and produces no audio.
        s.speakLive = false
        #expect(sink.flushCount == 1)
        s.receiveMedia(voiceFrame(1, [0x01, 0x00]))
        #expect(sink.chunks.isEmpty)

        // Toggle speakLive back on -> streamed audio resumes cleanly with zero System Speech.
        s.speakLive = true
        say(s, "Back on.")
        s.receiveMedia(voiceFrame(2, [0x02, 0x00]))
        #expect(sink.chunks == [Data([0x02, 0x00])])
        #expect(replacement.spoken.isEmpty)
    }
}
