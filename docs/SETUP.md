# DROP Setup Guide (macOS)

## Prerequisites

- **Hardware / OS:** Mac with Apple Silicon (`arm64`), macOS 14 or later (tested on macOS 27.0, Apple M5).
- **Command Line Tools:** `xcode-select --install` (provides `swift` 6.x; full Xcode is not required).
- **Python:** Python `3.11+` (tested with `3.12.16`) or [`uv`](https://docs.astral.sh/uv/).
- **Optional API Keys:**
  - `GEMINI_API_KEY` — required for live Gemini planning (`gemini:gemini-3.5-flash-lite`).
  - `SARVAM_API_KEY` — required for Sarvam Telugu/English/Tenglish ASR (`saaras:v4`) and TTS (`bulbul:v4-flash`).
  - Neither key is required for offline tests or `--provider fake:demo`.

## 1. Python Environment

```bash
git clone https://github.com/pdineshsampathram-spec/Drop.git
cd Drop

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,voice]"
```

*(Or with `uv`: `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev,voice]"`.)*

## 2. Environment Configuration

Copy the template and add only the keys you use:

```bash
cp .env.example .env
```

`.env` is gitignored. Never commit it or paste keys into issues/PRs.

## 3. Build & Launch `Freefall.app`

```bash
make app          # Builds .venv brain + signed app/build/Freefall.app
make open         # Opens app/build/Freefall.app
```

For an ad-hoc build (permissions reset on rebuild): `make app-adhoc`.
See [local-signing.md](local-signing.md) for local signing background.

## 4. Grant macOS Permissions

Grant permissions to **Freefall** (not Terminal/iTerm/IDE) in **System Settings → Privacy & Security**:

1. **Screen & System Audio Recording** (relaunch Freefall after enabling).
2. **Accessibility** (required for window discovery and background interaction).
3. **Microphone** (required for `Ctrl+Space` push-to-talk).

Check readiness without launching an action:

```bash
.venv/bin/python -m freefall.cli doctor
```

## 5. Run the DROP Brain

Load your keys from `.env` (or export them in your shell) and start the server on loopback:

```bash
set -a && source .env && set +a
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

### Offline Demo (No API Keys)

```bash
make demo
```

### Optional Flags

| Flag | Default | Purpose |
|---|---|---|
| `--free-tier-only` | off | Restricts LLM/decider selection to approved free-tier vendors (`gemini`, `google`, `nvidia`, `local`, `fake`) |
| `--enable-browser-runner` | off | Enables supervised per-session browser automation |
| `--enable-native-browser-discovery` | off | Allows read-only native window/browser discovery |
| `--enable-web-research` | off | Enables HTTPS-validated web search (`DuckDuckGoHtmlSearchBackend`) and fetch (`HttpxWebFetchBackend`) |
| `--enable-mail-drafts` | off | Enables draft-only `Mail.app` adapter (never sends email) |
| `--reply-language` | `auto` | Preferred reply language: `te`, `en`, `mixed`, or `auto` |

## 6. Troubleshooting

- **`port 8765 already in use`:** Check for an existing brain process (`lsof -nP -iTCP:8765 -sTCP:LISTEN`) before starting another.
- **Browser window reported not visible:** Move Brave onto the active Desktop Space and confirm it is not minimized; macOS hides off-Space windows from `onscreen` queries.
- **Missing API key error (`MissingKey`):** Confirm `GEMINI_API_KEY` or `SARVAM_API_KEY` is exported in the brain's environment.
- **Speech plays silently or skips:** Check `FREEFALL_TTS_ENABLED=true`, `FREEFALL_TTS=sarvam:bulbul:v4-flash`, and macOS output device volume.
- **Upstream Freefall features (Whisper local, Windows/Linux preview):** See [UPSTREAM_FREEFALL_README.md](UPSTREAM_FREEFALL_README.md).
