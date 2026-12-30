# DROP

**Your Software. Your Language. Your Control.**

A multilingual AI desktop assistant designed to make existing macOS software easier to operate through natural language, voice, and text.

> **Upstream foundation:** DROP extends the open-source [Freefall](https://github.com/walidboulanouar/freefall) desktop/computer-use engine (MIT License). DROP adds multilingual Telugu/Tenglish/English routing, Sarvam speech-to-text and text-to-speech adapters, Gemini reasoning integration, structured local memory (SQLite Schema V3), supervised web research and document workflows, and explicit approval boundaries. It does not claim to have independently built the underlying Freefall engine.

<p align="center">
  <a href="https://youtu.be/T5J5laIx8Es"><img src="docs/assets/drop-v5-hero.png" alt="DROP desktop assistant ready state showing English, Telugu, and Tenglish support over macOS" width="840"></a>
</p>

<p align="center">
  <a href="https://youtu.be/T5J5laIx8Es"><img src="https://img.shields.io/badge/YouTube-Watch%2090s%20Demo-FF0000?style=for-the-badge&logo=youtube&logoColor=white" alt="Watch 90s Demo on YouTube"></a>
  <a href="https://github.com/pdineshsampathram-spec/Drop/releases/tag/demo-2026-12-30"><img src="https://img.shields.io/badge/Release-Download%20V5%20MP4-orange?style=for-the-badge" alt="Download V5 MP4 from GitHub Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/Platform-macOS%20Apple%20Silicon-black?style=for-the-badge&logo=apple" alt="macOS Apple Silicon">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Swift-6.x-F05138?style=for-the-badge&logo=swift&logoColor=white" alt="Swift 6">
</p>

---

## Demonstration Video

Watch the verified **90-second authentic product demonstration (V5)** — filmed from the real running macOS app, real browser captures, real saved files, and real captured 48 kHz Sarvam Tenglish & Telugu speech audio (zero slides, zero mock UI):

- **Watch on YouTube:** [https://youtu.be/T5J5laIx8Es](https://youtu.be/T5J5laIx8Es)
- **GitHub Release backup (stream/download):** [DROP Hackathon Demonstration (`demo-2026-12-30`)](https://github.com/pdineshsampathram-spec/Drop/releases/tag/demo-2026-12-30)
- **Direct MP4 download:** [`DROP_Hackathon_Authentic_Product_Demo_V5.mp4`](https://github.com/pdineshsampathram-spec/Drop/releases/download/demo-2026-12-30/DROP_Hackathon_Authentic_Product_Demo_V5.mp4) (`12.77 MiB`, `1920×1080`, `30 fps`, `H.264/AAC`, `90.00 s`)
- **Subtitles:** [`DROP_Hackathon_Authentic_Product_Demo_V5.srt`](https://github.com/pdineshsampathram-spec/Drop/releases/download/demo-2026-12-30/DROP_Hackathon_Authentic_Product_Demo_V5.srt)
- **Details & timestamps:** See [docs/DEMO.md](docs/DEMO.md). *(This is a hackathon prototype demonstration, not a finished consumer release.)*

<p align="center">
  <img src="docs/assets/drop-v5-voice-and-text.png" alt="DROP supporting both Ctrl+Space voice push-to-talk and live text composer side by side" width="49%">
  <img src="docs/assets/drop-v5-telugu-summary.png" alt="DROP explaining a verified research report live in Telugu with real Sarvam Bulbul v4 Flash speech" width="49%">
</p>

---

## The Problem

Modern desktop software expects users to adapt to the software:

- **Complex navigation:** Simple goals are buried across nested menus, tabs, toolbars, and web forms.
- **Repetitive multi-step tasks:** Comparing sources, saving notes, checking statuses, and drafting messages require dozens of manual context switches.
- **Language barriers:** Most desktop tools assume fluent English and technical terminology, shutting out billions of first-language speakers.
- **Steep learning curve:** First-time and non-technical users depend on guides or other people just to operate tools they already have.

## The Solution

DROP lets users describe what they want in **natural language** — via **push-to-talk voice (`Ctrl+Space`)** or **direct text input** — and operates existing macOS software under explicit user supervision:

- **Voice path:** Hold `Ctrl+Space` → audio is transcribed with Sarvam Saaras v4 (`te-IN` `codemix` by default) → routed through intent/context understanding → spoken reply synthesized with Sarvam Bulbul v4 Flash.
- **Text path:** Type directly in the menu-bar popover or detached floating card → same intent router, planner, safety gate, tool registry, and approval prompts.
- **Human-in-the-loop control:** File writes, sensitive actions, and irreversible operations pause for explicit user approval before mutating anything on disk or in apps.

---

## Real Capabilities (Evidence-Backed)

Capabilities are separated honestly by verification level:

### 1. Implemented and Live-Verified (macOS)

| Capability | Evidence |
|---|---|
| Native macOS menu-bar & floating popover (`Freefall.app`) | Built from Freefall Swift foundation, running on Apple Silicon (`release-stable/Freefall.app`) |
| Push-to-talk voice (`Ctrl+Space`) & live text composer | Verified with `sarvam:saaras:v4` ASR (`te-IN` `codemix`) and `sarvam:bulbul:v4-flash` TTS (48 kHz streaming) |
| Multilingual English, Telugu & Tenglish understanding/replies | Verified across live Tenglish research prompts and live Telugu document summaries |
| Gemini reasoning (`gemini:gemini-3.5-flash-lite`) with `--free-tier-only` policy | Verified live with key loaded from environment memory |
| Supervised web research & HTTPS source verification | `DuckDuckGoHtmlSearchBackend` + `HttpxWebFetchBackend` + `validate_safe_url()` verified 6/6 HTTP 200 sources |
| Approval-gated file creation with SHA-256 read-back verification | Verified live (`report.md` and `sources.md` created after approval; unapproved tasks wrote 0 files) |
| Document summarization in Telugu | Verified live (`document_summarize_verified` / `document_summarize_succeeded` + live Sarvam Telugu TTS) |
| Privacy defaults (`FREEFALL_PERSIST_TRANSCRIPTS=false`, `FREEFALL_LOG_SESSIONS=false`) | Verified zero raw transcripts or audio stored in SQLite (`tasks.sqlite`) |
| Native macOS window discovery & Brave browser automation | `AXWindows` + `AXMainWindow`/`AXFocusedWindow` + `CGWindowList` correlation & active-Space checks |

### 2. Implemented — Offline / Simulated Only (Pending Live Verification)

| Capability | Status |
|---|---|
| Native macOS `Mail.app` draft adapter (`--enable-mail-drafts`) | Disabled by default; implemented with CRLF/AppleScript escaping and tested offline |
| Autonomous government-job application workflow (`JobApplicationWorkflow`) | Tested offline against `DemoGovtJobPortal` fixtures — **not** connected to live government portals |
| Official recruitment browser fetcher (`BrowserBackedRecruitmentFetcher`) | Implemented & offline-tested (async navigation & redirect checks); live portal checks depend on active-Space Brave state and site reachability |
| Swift-to-Python structured browser-tab context bridge (`AXElementInfo.url`, `browser_tabs`) | Built in separate Sprint 1.8.1/1.8.2 candidates and offline-tested; not promoted to `release-stable` |
| Structured SQLite Schema V3 memory controls & follow-up recovery | Offline-tested across restart/reconnect flows; broader multi-day live testing ongoing |

### 3. Planned / Under Development

- Live public citizen-service portal adapters (e.g., MeeSeva-style guided workflows — **no** production adapter exists today).
- Screen-understanding classification fix for complex multi-clause negative instructions (read-only diagnosis identified a routing/regex interaction on complex static-page reads).
- Promoting Sprint 1.8.2 candidate (`BrainLaunch` root resolution + browser-tab bridge) into `release-stable`.
- Windows and Linux parity for DROP's multilingual/workflow additions (upstream Freefall provides preview Rust clients under `clients/`).

---

## Architecture

DROP keeps Freefall's local WebSocket architecture and safety-first executor, adding DROP's multilingual voice, reasoning, memory, and workflow modules in `src/freefall/`:

```mermaid
flowchart LR
    U[User: Voice ^Space or Text] --> APP[Freefall.app<br/>Swift / AppKit / AX / SCK]
    APP <-->|ws://127.0.0.1:8765| SRV[Python Brain<br/>freefall.cli serve]
    SRV --> STT[ASR: Sarvam Saaras v4<br/>or Whisper local]
    STT --> IR[Intent Router &<br/>Multilingual Normalization]
    IR --> MEM[(SQLite Schema V3<br/>Structured Metadata)]
    IR --> LLM[Reasoning: Gemini 3.5 Flash-Lite<br/>or Freefall Providers]
    LLM --> WF[Workflows: Research, Docs,<br/>Browser, Mail Drafts opt-in]
    WF --> GATE[Safety Gate &<br/>Approval Boundaries]
    GATE --> EXEC[Executor & Tool Registry<br/>Freefall AX / BrowserRunner]
    EXEC --> MAC[macOS Apps & Browser]
    SRV --> TTS[TTS: Sarvam Bulbul v4 Flash<br/>48 kHz streaming]
    TTS --> APP
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete module map and protocol flow.

---

## How It Works

```text
User instruction (voice or text)
  → ASR / Input handling            [Implemented & live-verified]
  → Intent understanding & context  [Implemented & live-verified; complex negative clauses need refinement]
  → Planning (Gemini / Freefall)    [Implemented & live-verified]
  → Authorization / Safety Gate     [Implemented & live-verified; writes pause for explicit approval]
  → Execution (Browser / Files / AX)[Implemented & live-verified for research/docs/browser; Mail/portals opt-in/planned]
  → Verification (HTTP 200 / SHA256)[Implemented & live-verified]
  → Multilingual response + TTS     [Implemented & live-verified in English, Telugu & Tenglish]
```

---

## Installation and Setup

> **Supported platform for DROP's live macOS features:** macOS 14+ on Apple Silicon (`arm64`), Python 3.11+ (tested on Python `3.12.16`), and Xcode Command Line Tools (`swift` 6.x).

```bash
# 1. Clone your repository
git clone https://github.com/pdineshsampathram-spec/Drop.git
cd Drop

# 2. Set up Python environment & dev dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,voice]"

# 3. Configure environment variables (never commit .env)
cp .env.example .env
# Edit .env locally to set GEMINI_API_KEY and/or SARVAM_API_KEY

# 4. Build the macOS app (uses Freefall's Makefile)
make app
open app/build/Freefall.app

# 5. Start the DROP Python brain (free-tier, privacy-first defaults)
.venv/bin/python -m freefall.cli serve \
  --host 127.0.0.1 \
  --port 8765 \
  --free-tier-only \
  --stt sarvam:saaras:v4 \
  --reply-language mixed \
  --only-named-hosted \
  --enable-browser-runner \
  --enable-native-browser-discovery \
  --enable-web-research
```

**macOS Permissions (grant to `Freefall`, not your terminal):**
- Screen & System Audio Recording
- Accessibility
- Microphone (for push-to-talk voice)

Full step-by-step instructions, optional local Whisper setup, and troubleshooting live in [docs/SETUP.md](docs/SETUP.md).

---

## Configuration

See [`.env.example`](.env.example) for every real supported variable. Mandatory vs optional:

- **No-key offline testing:** Works with `--provider fake:demo --decider local` (no API key required).
- **Gemini reasoning (required for live planning):** `GEMINI_API_KEY` (or `GOOGLE_API_KEY`).
- **Sarvam multilingual voice (optional, required for Telugu/Tenglish ASR & TTS):** `SARVAM_API_KEY`, `FREEFALL_STT=sarvam:saaras:v4`, `FREEFALL_TTS=sarvam:bulbul:v4-flash`.
- **Safe defaults:** `FREEFALL_FREE_TIER_ONLY=1`, `FREEFALL_PERSIST_TRANSCRIPTS=false`, `FREEFALL_LOG_SESSIONS=false`, `FREEFALL_WEB_RESEARCH_ENABLED=0`, `FREEFALL_MAIL_DRAFTS_ENABLED=0`.

---

## Privacy and Security

- **Local loopback control:** The Python brain binds to `127.0.0.1:8765` by default.
- **No stored transcripts or audio by default:** `FREEFALL_PERSIST_TRANSCRIPTS=false` and `FREEFALL_LOG_SESSIONS=false`. SQLite stores structured task/phase metadata, not raw chat transcripts or audio files.
- **Approval before mutations:** File writes, email drafts, and risky actions require explicit user approval; `Esc` twice stops execution.
- **No keys in repo or logs:** Credentials are read from environment variables (or macOS Keychain via the app) at call time and never written to disk by the backend.
- **Password protection:** Upstream Freefall blacks out focused password fields and default password-manager windows before frames leave the machine (see [SECURITY.md](SECURITY.md) for exact limits — no tool offers absolute security).

Full details: [docs/SECURITY_AND_PRIVACY.md](docs/SECURITY_AND_PRIVACY.md) and upstream [SECURITY.md](SECURITY.md).

---

## Testing and Verification

All automated unit/integration tests run **offline** (no network, no microphone, no real screen injection):

```bash
# Python tests (focused or full)
.venv/bin/python -m pytest -p no:cacheprovider

# Swift package tests (macOS)
app/scripts/test.sh

# CI leak & merge-conflict scans (no external downloads required)
.venv/bin/python scripts/ci/gate.py leaks
.venv/bin/python scripts/ci/gate.py conflicts
```

*(Exact test results verified for this published snapshot are recorded in the release notes and final publication report. Offline tests use mocks/fixtures and are distinct from live macOS verification.)*

---

## Roadmap

- Complete visual/static-page routing fix for negative multi-clause instructions (`"read without clicking"`).
- Promote the Sprint 1.8.2 `BrainLaunch` + structured browser-tab bridge candidate into `release-stable` after live active-Space validation.
- Broaden verified Telugu/Tenglish natural-language coverage and streaming TTS resilience on slower connections.
- Add real, read-only public-service portal guides with strict human-only login/CAPTCHA boundaries.
- Package reproducible release builds with updated SHA-256 verification.

---

## Attribution and License

DROP is licensed under the **MIT License** — see [LICENSE](LICENSE).

- **Upstream Engine:** `Copyright (c) 2026 Freefall contributors` — [walidboulanouar/freefall](https://github.com/walidboulanouar/freefall) (original upstream README preserved at [docs/UPSTREAM_FREEFALL_README.md](docs/UPSTREAM_FREEFALL_README.md)).
- DROP extends Freefall without altering its copyright or license notice.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for repository rules (offline tests, dry-run default, no vendor SDKs, pinned dependencies, no secrets).

## Acknowledgements

- **[Freefall](https://github.com/walidboulanouar/freefall)** contributors for the macOS/cross-platform computer-use foundation, safety gate, and companion UI.
- **Google Gemini API** (`gemini-3.5-flash-lite`) for reasoning/planning integration.
- **Sarvam AI** (`saaras:v4` ASR, `bulbul:v4-flash` TTS) for Telugu, English, and Tenglish speech capabilities.
