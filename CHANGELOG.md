# Changelog

All notable DROP additions built on top of upstream [Freefall](https://github.com/walidboulanouar/freefall) (`v0.3.1`).

## Hackathon Publication (`2026-12-30`)

### Added
- **Multilingual Voice & Language Pipeline:** Sarvam Saaras v4 (`te-IN` `codemix`) ASR, Sarvam Bulbul v4 Flash 48 kHz streaming TTS, sentence streaming, TTS normalization, speech coordination, and script hygiene (`src/freefall/audio/`).
- **Gemini Reasoning & Free-Tier Policy:** `gemini:gemini-3.5-flash-lite` integration, provider fallback, and `--free-tier-only` guardrails (`src/freefall/providers/`, `src/freefall/config.py`).
- **Intent Routing & Conversational Memory:** English/Telugu/Tenglish normalization, contextual site-less searches, clarification recovery, SQLite Schema V3 structured metadata & task checkpoints (`src/freefall/intent_router.py`, `src/freefall/conversation.py`, `src/freefall/tasks/`).
- **Supervised Automation Workflows:** Opt-in web research (`DuckDuckGoHtmlSearchBackend` + `HttpxWebFetchBackend` + URL SSRF validation), document summarization, native macOS window discovery (`AXMainWindow`/`AXFocusedWindow` + `CGWindowList`), opt-in draft-only `Mail.app` adapter, and offline-tested autonomous/job-application workflow framework (`src/freefall/automation/`).
- **Safety & Privacy Controls:** Single-use write approval gates with SHA-256 read-back verification, risk policy validators, `FREEFALL_PERSIST_TRANSCRIPTS=false` and `FREEFALL_LOG_SESSIONS=false` defaults.
- **macOS App Updates:** Push-to-talk lifecycle stability, working-indicator resets, browser-context protocol models, and `BrainLaunch` root resolution tests (`app/`).
- **Documentation & Demo Release:** DROP-first `README.md`, `docs/ARCHITECTURE.md`, `docs/SETUP.md`, `docs/SECURITY_AND_PRIVACY.md`, `docs/DEMO.md`, updated `.gitignore` and `.env.example`, authentic V5 screenshots (`docs/assets/`), YouTube demo link (`https://youtu.be/T5J5laIx8Es`), and GitHub Release `demo-2026-12-30` with the verified 90-second V5 demo video.
- **Preservation:** Upstream Freefall MIT `LICENSE`, `SECURITY.md`, `CONTRIBUTING.md`, `BENCHMARKS.md`, and original README (`docs/UPSTREAM_FREEFALL_README.md`) preserved intact.

### Known Limitations
- Complex multi-clause negative visual instructions on static pages can misroute away from `respond_visual()`.
- Live citizen-service/government portal adapters are not implemented (offline simulation fixture only).
- Sprint 1.8.2 Swift `BrainLaunch` / structured `browser_tabs` bridge is offline-tested in a separate candidate, not yet promoted to `release-stable`.
