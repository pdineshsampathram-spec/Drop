# Security and Privacy

DROP inherits Freefall's security guarantees and extends them with opt-in workflow boundaries and privacy-by-default memory settings. See also upstream [SECURITY.md](../SECURITY.md).

> **Important:** No desktop automation assistant can guarantee absolute security or privacy. Always review approval prompts before confirming writes or consequential actions.

## Defaults & Controls

| Setting / Boundary | Default | Behavior |
|---|---|---|
| Brain bind address | `127.0.0.1:8765` | Loopback only; not exposed on LAN |
| `FREEFALL_PERSIST_TRANSCRIPTS` | `false` | Raw user/assistant transcripts are not written to SQLite |
| `FREEFALL_LOG_SESSIONS` | `false` | Per-session JSONL timing logs are disabled unless `--runs-dir` / flag is enabled |
| `FREEFALL_WEB_RESEARCH_ENABLED` | `0` (off) | External web search/fetch requires explicit opt-in (`--enable-web-research`) |
| `FREEFALL_MAIL_DRAFTS_ENABLED` | `0` (off) | Draft-only `Mail.app` adapter requires explicit opt-in; never sends email |
| `FREEFALL_FREE_TIER_ONLY` | opt-in (`1` recommended) | Rejects paid/unapproved reasoning vendors when set |
| File writes (research reports) | Approval required | Pauses on single-use approval ID before creating folders or writing files; SHA-256 read-back verified |
| Kill switch | `Esc` twice | Stops execution and releases held keys |

## Credential Handling

- API keys (`GEMINI_API_KEY`, `SARVAM_API_KEY`, etc.) are read from environment variables or macOS Keychain at call time.
- The backend never writes keys to `.env`, SQLite, or logs.
- Logs record variable names and HTTP status metadata only — never secret values or provider response bodies.
- `.gitignore` excludes `.env`, `.env.*` (except `.env.example`), keychains, certificates, private keys, SQLite databases, WAL/SHM files, and raw media recordings.

## What Leaves Your Computer

- **When using Gemini (`gemini:gemini-3.5-flash-lite`):** Your prompt text (and screen context when performing visual/browser tasks) is sent to Google's Gemini API.
- **When using Sarvam (`sarvam:saaras:v4`, `sarvam:bulbul:v4-flash`):** Push-to-talk audio is sent to Sarvam AI for ASR, and reply text is sent to Sarvam AI for TTS.
- **When using `--enable-web-research`:** Search queries go to DuckDuckGo HTML and candidate HTTPS URLs are fetched directly after `validate_safe_url()` checks (blocking loopback/private-network SSRF targets).
- **Local-only alternatives:** Use `--provider fake:demo` for offline testing, or upstream Freefall's `ollama:` / `whisper-local` options (see [UPSTREAM_FREEFALL_README.md](UPSTREAM_FREEFALL_README.md)).

## Sensitive Actions & Permissions

- **Screen Recording, Accessibility, Microphone:** Required only for the macOS app (`Freefall.app`), granted manually in System Settings.
- **Password fields & password managers:** Upstream `SecureFieldMask` blacks out focused password fields and default password-manager windows before frames are encoded. Custom/non-AX controls and browser vaults remain best-effort.
- **Local data storage:** Task metadata, checkpoints, and structured context summaries are stored locally in `~/.freefall/tasks.sqlite`. Delete `~/.freefall/tasks.sqlite` locally if you want to erase local task metadata.
