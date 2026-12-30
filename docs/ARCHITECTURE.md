# DROP Architecture

DROP extends the **Freefall** open-source computer-use foundation with multilingual voice/text understanding, structured local memory, and approval-gated productivity workflows.

## System Overview

```mermaid
flowchart TB
    subgraph macOS["macOS Client (app/Sources/)"]
        APP["FreefallApp<br/>PopoverView, SettingsView, HistoryView, OnboardingView"]
        CLI["FreefallClient<br/>AX, Capture (SCK), Audio, Executor, SecureFieldMask"]
        CORE["FreefallCore<br/>Protocol, BrainLaunch, Safety, Memory, Disclosure"]
    end

    subgraph Brain["Python Brain (src/freefall/)"]
        SRV["server/session.py & dispatch.py<br/>Local WebSocket (127.0.0.1:8765)"]
        IR["intent_router.py & language_policy.py<br/>EN / TE / Tenglish routing & script hygiene"]
        AUDIO["audio/<br/>sarvam_stt.py, sarvam_tts.py, speech_coordinator.py, sentence_stream.py"]
        PROV["providers/<br/>gemini.py, fallback.py, nvidia.py + upstream providers"]
        AUTO["automation/<br/>registry.py, research_workflow.py, document_workflow.py,<br/>workflow_engine.py, job_application.py, browser_context.py"]
        TOOLS["automation/tools/<br/>browser.py, browser_wire.py, research.py, documents.py,<br/>files.py, finder.py, email_draft.py, native_macos.py"]
        SAFE["safety/<br/>gate.py, acting.py, risk_policy.py, validators.py"]
        STORE[("SQLite Schema V3<br/>tasks/__init__.py + conversation.py")]
    end

    APP --> CLI --> CORE
    CORE <-->|JSON/binary WS protocol v1| SRV
    SRV --> AUDIO
    SRV --> IR
    IR --> STORE
    IR --> PROV
    IR --> AUTO
    AUTO --> TOOLS
    TOOLS --> SAFE
    SAFE -->|approved commands| SRV
```

## Component Responsibilities

| Layer | Location | Role |
|---|---|---|
| **macOS UI & PTT** | `app/Sources/FreefallApp/` | Menu-bar popover, detached floating card, `Ctrl+Space` push-to-talk lifecycle, settings, onboarding, history |
| **Native Capture & Execution** | `app/Sources/FreefallClient/` | ScreenCaptureKit capture, Accessibility (`AX`) inspection, password-field masking, input tap kill switch, local event execution |
| **Shared Swift Core** | `app/Sources/FreefallCore/` | Wire protocol v1 models, `BrainLaunch` root discovery, safety helpers, permission/readiness diagnostics |
| **Brain WebSocket Server** | `src/freefall/server/` | Single-loop async session manager coordinating turns, streaming TTS, control calls, and task state |
| **Speech Pipeline** | `src/freefall/audio/` | `sarvam:saaras:v4` codemix ASR, `sarvam:bulbul:v4-flash` 48 kHz streaming TTS, sentence chunking, TTS normalization, barge-in coordination |
| **Language & Intent Routing** | `src/freefall/intent_router.py`, `automation/voice_map.py`, `language_policy.py`, `script_hygiene.py` | Natural-language English, Telugu, and Tenglish routing, contextual follow-ups, site-less search resolution, script hygiene |
| **Reasoning Providers** | `src/freefall/providers/` | HTTP-only adapters (no vendor SDKs). DROP primary: `gemini:gemini-3.5-flash-lite` under `--free-tier-only`; upstream adapters retained |
| **Workflows & Tools** | `src/freefall/automation/` | Opt-in web research (`DuckDuckGoHtmlSearchBackend` + `HttpxWebFetchBackend`), document summarization, native macOS window discovery (`AXMainWindow`/`AXFocusedWindow` + `CGWindowList`), opt-in `Mail.app` draft adapter, simulated/offline job-application workflow |
| **Safety & Risk Policy** | `src/freefall/safety/` | Command safety gate, URL validation (`validate_safe_url()`), single-use approval gates before writes, sensitive-action restrictions |
| **Memory & Task Store** | `src/freefall/tasks/`, `src/freefall/conversation.py` | SQLite Schema V3 structured metadata & checkpoints; raw transcripts remain disabled by default (`FREEFALL_PERSIST_TRANSCRIPTS=false`) |

## Task Lifecycle

1. **Input** — Push-to-talk audio (`Ctrl+Space`) or typed message arrives from `Freefall.app`.
2. **Transcription (voice only)** — Sent to `sarvam:saaras:v4` (or local Whisper if configured).
3. **Routing & Context** — `IntentRouter` and `Session` inspect structured conversation context (e.g., pending approvals, verified destinations).
4. **Planning** — Deterministic handlers handle unambiguous intents; complex reasoning invokes the configured LLM (`gemini:gemini-3.5-flash-lite`).
5. **Authorization** — File writes, email drafts, and risky actions pause for explicit user approval.
6. **Execution** — Approved actions execute through the `ToolRegistry`, `SafetyGate`, `BrowserRunner`, or `Executor`.
7. **Verification** — Web research checks HTTP 200 content; file writes verify SHA-256 read-back hashes.
8. **Response** — Text reply renders in `Freefall.app` and streams through `sarvam:bulbul:v4-flash` when TTS is enabled.

## Wire Protocol

The versioned WebSocket schema lives at `protocol/freefall-protocol.v1.json`. Modify the schema first when changing messages between the Python brain and Swift/Rust clients.

## Upstream Attribution

`app/`, `clients/`, `protocol/`, and the core capture/executor/safety-gate architecture originate from [Freefall](https://github.com/walidboulanouar/freefall) (MIT License).
