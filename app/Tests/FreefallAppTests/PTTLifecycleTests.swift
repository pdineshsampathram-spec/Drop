import Foundation
import Testing
@testable import FreefallApp
@testable import FreefallClient
@testable import FreefallCore

private struct TestMicError: Error {}

private final class StubMic: MicrophoneStreaming {
    var onChunk: ((Data) -> Void)?
    var onLevel: ((Double) -> Void)?
    var deviceID: UInt32?
    var startError: Error?
    private(set) var starts = 0
    private(set) var stops = 0

    func start() throws {
        starts += 1
        if let startError { throw startError }
    }

    func stop() { stops += 1 }
    func emit(_ bytes: Data = Data([1, 0, 2, 0])) { onChunk?(bytes) }
}

private final class StubRecognizer: OnDeviceRecognizer {
    func supportsOnDevice(_ locale: Locale) -> Bool { true }
    func authorize() async -> Bool { true }
    func transcribe(_ pcm: Data, locale: Locale) async throws -> String { "stub" }
}

@MainActor
private func makePTTState(_ mic: StubMic) -> (AppState, ClientSession, () -> [String]) {
    let suite = "ai.freefall.app.ptt-lifecycle-tests"
    let store = UserDefaults(suiteName: suite)!
    store.removePersistentDomain(forName: suite)
    let state = AppState(store: store, mic: mic)
    state.keyIsSaved = { _ in false }
    state.chatgptSignIn = .chatgpt
    state.agentAccounts = [.codex: .signedIn, .claude: .missing, .antigravity: .missing]
    state.speechModel = ""
    state.provider = "OpenAI"
    state.model = "gpt-6-luna"
    state.captureMode = .screen
    state.voiceOn = true
    state.consent = Disclosure.Consent(accepted: Set(state.recipients(includeLive: true)))
    state.startAudioWatch = { _ in {} }
    state.readPermissions = { .init(screenRecording: true, accessibility: true, microphone: .allowed) }
    state.recordReadiness = { _ in }
    state.ensureBrain = { _, _ in }  // keep reconnect pending (no real brain launch)
    state.scheduleReconnect = { _, _ in }
    var cfg = SessionConfig()
    cfg.onDeviceSpeech = StubRecognizer()
    let s = ClientSession(config: cfg)
    var sentTypes: [String] = []
    s.connection.sentTap = { sentTypes.append($0.type) }
    state.session = s
    state.wire(s)
    state.status = .connected
    return (state, s, { sentTypes })
}

@MainActor @Test func micStartFailureCleansUpTalkStateWithoutSendingAudioEnd() {
    let mic = StubMic()
    mic.startError = TestMicError()
    let (state, s, sentTypes) = makePTTState(mic)

    // Pre-seed talk buffer via an earlier kept chunk, then simulate mic.start() failing.
    state.startListening()
    #expect(!state.listening)
    #expect(mic.starts == 1)
    #expect(sentTypes().isEmpty, "mic.start() failure must not send input.audio.end")

    // Verify talk.keeping was cleared: a stray chunk must NOT be buffered into talkPCM.
    s.sendAudio(Data([7, 0, 8, 0]), seq: 1)
    #expect(s.talkPCM.isEmpty, "failed mic.start() must close talk keeping state")

    // Repeating startListening() while mic still fails remains safe, then succeeds once recovered.
    state.startListening()
    #expect(!state.listening)
    #expect(sentTypes().isEmpty)

    mic.startError = nil
    state.startListening()
    #expect(state.listening)
    mic.emit(Data([3, 0, 4, 0]))
    #expect(!s.talkPCM.isEmpty)
    state.stopListening()
    #expect(!state.listening)
    #expect(mic.stops == 1)
    #expect(sentTypes() == [EventType.inputAudioEnd])
}

@MainActor @Test func disconnectDuringActivePTTStopsMicAndAllowsNextPressAfterReconnect() {
    let mic = StubMic()
    let (state, oldSession, sentTypes) = makePTTState(mic)

    state.startListening()
    #expect(state.listening && mic.starts == 1)
    mic.emit(Data([1, 0, 2, 0]))
    #expect(!oldSession.talkPCM.isEmpty)

    oldSession.events.disconnected("socket dropped")
    #expect(!state.listening, "disconnect during PTT must clear listening so next press can start")
    #expect(mic.stops == 1, "disconnect during PTT must stop the active microphone")
    #expect(oldSession.talkPCM.isEmpty, "disconnect during PTT must discard partial talk buffer")
    #expect(sentTypes().isEmpty, "disconnect must not emit a bogus input.audio.end")

    // Reconnect with a fresh ClientSession and verify PTT works immediately.
    var cfg = SessionConfig()
    cfg.onDeviceSpeech = StubRecognizer()
    let newSession = ClientSession(config: cfg)
    var newSent: [String] = []
    newSession.connection.sentTap = { newSent.append($0.type) }
    state.session = newSession
    state.wire(newSession)
    newSession.events.connected(SessionCreated(session: "s2"))

    state.startListening()
    #expect(state.listening && mic.starts == 2)
    mic.emit(Data([5, 0, 6, 0]))
    state.stopListening()
    #expect(!state.listening && mic.stops == 2)
    #expect(newSent.filter { $0 == EventType.inputAudioEnd } == [EventType.inputAudioEnd])
}

@MainActor @Test func staleCallbacksFromReplacedSessionCannotMutateActiveSession() {
    let mic = StubMic()
    let (state, oldSession, _) = makePTTState(mic)

    let newSession = ClientSession(config: SessionConfig())
    state.session = newSession
    state.wire(newSession)
    newSession.events.connected(SessionCreated(session: "s2"))
    state.showAnswer("Fresh answer")

    // Late callbacks arriving from the replaced session must be ignored completely.
    oldSession.events.say("Stale old answer")
    oldSession.events.error(ErrorEvent(code: "insert", message: "stale error"))
    oldSession.events.disconnected("stale disconnect")
    #expect(state.answer == "Fresh answer", "stale session say must not overwrite current answer")
    #expect(state.status == .connected, "stale session disconnect must not drop current session")
    #expect(state.reconnectAttempt == 0)
}

@MainActor @Test func twelveConsecutivePTTCyclesStayCleanAndReady() {
    let mic = StubMic()
    let (state, s, sentTypes) = makePTTState(mic)

    for cycle in 1...12 {
        state.startListening()
        #expect(state.listening, "cycle \(cycle) start")
        #expect(mic.starts == cycle)
        // Duplicate press while already listening is a no-op.
        state.startListening()
        #expect(mic.starts == cycle)
        mic.emit(Data([UInt8(cycle), 0, 2, 0]))
        state.stopListening()
        #expect(!state.listening, "cycle \(cycle) stop")
        #expect(mic.stops == cycle)
        // Duplicate release is a no-op.
        state.stopListening()
        #expect(mic.stops == cycle)
        #expect(sentTypes().count == cycle)
    }
    #expect(s.talkPCM.count == 4, "each cycle replaces prior talk buffer")
    s.close()
    #expect(s.connection.onMedia == nil, "close() must clear onMedia callback")
}
