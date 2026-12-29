# DROP — Stage 14.1 Free-Tier-Only Model & Provider Research

> **Status:** Research & offline hardening only. **Retrieved:** `2026-12-26`.
> **No new models or providers were enabled, no credentials were added, and no live API requests were made during Stage 14.1.**
>
> **Core Project Constraint:** **DROP IS A FREE-TIER-ONLY PROJECT.**
> - Use existing **Gemini** and **NVIDIA** free-tier API access.
> - **Do NOT recommend paid API plans or models.**
> - **Never assume a model is free because its consumer website/chat app or playground is free.**
> - **Never automatically switch to paid or unknown-tier remote providers.** (`FallbackCoordinator(..., free_tier_only=True)` enforces this by default.)
> - Optimize quota usage (avoid blind retries on exhausted/daily `429` quotas) and gracefully fall back to local DROP functionality when free providers are unavailable.

---

## 1. Existing Configured Free-Tier Providers (Per-Capability Verification)

**Offline verification** and **live verification** are tracked separately per capability. Verifying `text` never marks `vision`, `structured_json`, or `tools` as verified.

| Provider / Model | Tier | Adapter Support (`DROP`) | Offline Verification | Live Verification (`DROP`) | Free Quota / Limits (Official Docs) | Card Required? | Regional Notes (India) | Privacy / Data Policy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gemini:gemini-3.5-flash-lite` *(current working primary)* | **Free tier** *(also has optional paid tier)* | `text`, `streaming`, `vision` (`inline_data`). *`structured_json` and `tools` are NOT yet wired in `gemini.py`.* | `text=verified`, `streaming=verified`, `vision=verified`, `structured_json=unverified`, `tools=unverified` | **`text=verified`** (`Stage 6.2`, `HTTP 200`, `1.42 s`), **`streaming=verified`** (`Stage 6.3`, `HTTP 200`, `1.08 s` TTFB / `1.70 s` total), **`vision=unverified` *(Stage 14.2 truncated: `2026-12-26`, `HTTP 200`, `1.97 s`, read all 3 shapes/colors/labels 1–3, hit `maxOutputTokens=128` at `**Total`)***, `structured_json=unverified`, `tools=unverified` | Dynamic **per-project** limits (not a fixed global guarantee; check Google AI Studio console). Lightweight Flash-Lite free-tier baselines are commonly ~`15 RPM`, ~`250K` input TPM, tight RPD resetting midnight PT. Exceeding returns `429 RESOURCE_EXHAUSTED`. | **No** *(Google account only)* | **Available in India** *(paid upgrade requires RBI e-mandate — DROP stays on Free Tier)* | **Free tier inputs/outputs may be reviewed and used to improve Google products.** Do not send confidential/personal data. |
| `gemini:gemini-4-hydrogen` *(default candidate in `gemini.py`)* | **Free tier** *(listed on AI Studio Free Tier; paid tier also exists)* | `text`, `streaming`, `vision` (`gemini.py`; `structured_json`/`tools` not wired) | All `unverified` | All `unverified` *(account access not live-tested)* | Same dynamic per-project AI Studio RPM/TPM/RPD enforcement (stricter than Flash-Lite; check console). | **No** | Available via AI Studio in India | Same free-tier data-usage policy |
| `gemini:gemini-helium` | `unknown` *(free quota unconfirmed)* | `text`, `streaming`, `vision` (`gemini.py`) | All `unverified` | **`text=failed`** (`Stage 6.1`, `HTTP 503` high demand, `2.78 s`), others `unverified` | Unconfirmed in public free-tier docs | Unknown | Unverified | Unverified |
| `nvidia:qwen/qwen4-35b-a3b` | **Free developer prototyping tier** *(non-commercial)* | `text`, `streaming`, `vision`, `structured_json` (`tools=False`) | `text=verified`, `streaming=verified`, `vision=verified`, `structured_json=unverified`, `tools=unverified` | **`text=failed`**, **`streaming=failed`**, **`vision=failed`** (`Stages 5/5.2/5.3`: `45 s` `before_headers` timeout; `GET /v1/models` OK) | Static credit balance phased out; dynamic model-specific limits (~`40 RPM` typical, no free-tier increases). Non-commercial evaluation only; throttles with `429` rather than billing. | **No** *(NVIDIA Developer Program)* | Global developer access subject to export/account checks | Evaluation/prototyping tier; check NVIDIA NIM terms before sending personal screens |

> **Important correction:** `Stage 14` previously listed paid-tier reference rates (`$0.30/$2.50` for `gemini-3.5-flash-lite`) alongside active specs. Those rates apply **only** to Google's Paid Standard tier; on DROP's Free Tier, token cost is `$0` up to project RPM/TPM/RPD caps.

---

## 2. Genuinely Usable Free-Tier / Local Backup Candidates (Research Only — Not Enabled)

Only providers offering **standing no-card free API access** (or genuinely local `$0` execution) are listed as future evaluation candidates. **None of these are enabled in DROP.**

| Provider | API Free Quota (RPM / TPM / RPD / Daily) | Card Required? | Vision / Streaming / Compatibility | Regional & Account Limitations | Privacy / Consent Notes |
| --- | --- | --- | --- | --- | --- |
| **Groq** *(standing free tier)* | Organization-pooled per model (e.g., `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`): **`10 RPM`**, **`100 RPD`**, **`8,000 TPM`**, **`200,000 TPD`**. Whisper has separate tight audio caps. *(Legacy Llama 3.1 8B / 3.3 70B free tiers moved off free.)* | **No** | SSE streaming; **OpenAI-compatible** endpoint (`openai-compatible` adapter). Verify active vision model IDs live — catalog rotates. | Check Groq Console `Limits` page; strict `8K TPM` caps large screenshots/history. | Third-party cloud egress — requires explicit `allowed_providers` approval. |
| **OpenRouter (`:free` models / `openrouter/free`)** | **`20 RPM`**, **`50 RPD`** for accounts with `< $10` lifetime credit spend (`1,000 RPD` only after spending `$10` — which violates pure no-spend unless already purchased). | **No** *(for `20 RPM` / `50 RPD`)* | SSE streaming; **existing `openrouter` adapter**. Only IDs ending in `:free` cost `$0`. Vision depends on active `:free` roster. | Daily cap (`50 RPD`) is tight; `:free` endpoints rotate and may rate-limit (`429`). | Third-party router egress — requires explicit `allowed_providers` approval. Never pick non-`:free` IDs in free-tier-only mode. |
| **Cloudflare Workers AI** *(Workers Free plan)* | **`10,000 Neurons/day`**, resetting `00:00 UTC`. **Hard-stops with an error** on the Free plan rather than billing overages. | **No** *(Workers Free plan)* | OpenAI-compatible gateway; small open-weight text/vision/OCR models fit inside free Neurons. **Frontier models (e.g. DeepSeek V4.1 Flash, GLM-5.2/5.3, Kimi K2.6/K2.7) require Workers Paid (`$5/mo`+ + card).** | Modest daily compute budget; best as lightweight fallback, not heavy multimodal chat. | Third-party cloud egress — requires explicit `allowed_providers` approval. |
| **Local Loopback** *(Ollama / LM Studio / vLLM)* | Unlimited API quota (`$0`, hardware-bounded). | **No** | Existing `ollama`/`lmstudio`/`vllm`/`openai-compatible` adapters; **bypasses cloud egress only when `base_url` is loopback (`127.0.0.1`/`localhost`)**. | Constrained by **16 GB unified memory** and **fanless M5 Air** thermals; heavy VLMs degrade UI responsiveness. | **Zero external egress.** Best privacy option for local text fallback. |

---

## 3. Reviewed & EXCLUDED (NOT Standing No-Card Free APIs — Do NOT Recommend)

Previous Stage 14 notes included `gpt-4o-mini` (outdated) and listed commercial models without explicitly excluding them as paid. The table below records verified findings as of **`2026-12-26`** so DROP never assumes consumer free chat equals free API access.

| Provider / Model | Specs Reviewed (for accuracy only — **NOT recommended**) | Why Excluded from DROP Free-Tier-Only Project | API Compatibility *(reference only)* |
| --- | --- | --- | --- |
| **Anthropic — `claude-haiku-5-5`** *(released `2026-10-07`)* | `1,000,000` ctx / `128,000` max output; text + vision; Messages API streaming; adaptive effort controls; paid rates `$0.10`/`$0.50` (`<=100K`), `$0.50`/`$2.50` (`>100K`) per 1M tokens. | **NO permanent free API tier.** Free access exists on **consumer Claude.ai apps only**; API requires prepaid balance after limited trial credit. Blocked (`tier="paid"` in `fallback.py`). | Existing `anthropic` / `openrouter` adapters *(disabled for free-tier fallback)* |
| **OpenAI — `gpt-6-luna`** *(released `2026-09-22`; replaces outdated `gpt-4o-mini` note)* | `1,050,000` ctx (`922K` input) / `128,000` max output; text + vision; Chat Completions + Responses API; streaming, reasoning effort, caching; paid rates `$0.10` in / `$0.50` out (`$0.01` cache read) per 1M tokens. | **NO permanent free API tier** (`Free: Not supported` on developer rate cards). Free access exists on **consumer ChatGPT Free/Go only**. Blocked (`tier="paid"` in `fallback.py`). | Existing `openai_responses` / `openai_compatible` adapters *(disabled for free-tier fallback)* |
| **DeepSeek — `deepseek-flash`** *(`DeepSeek-V4.1-Flash-1214`; initial `2026-09-10`, snapshot `2026-12-14`)* | `1,000,000`–`1,048,576` ctx / `384K` max output; native vision, streaming, thinking/non-thinking, JSON, tool calls; `2,500` concurrent limit; paid rates `$0.15`/`$0.60` off-peak, `$0.30`/`$1.20` peak (`$0.003`/`$0.006` cache hit). | **NO guaranteed permanent free API tier.** Web chat is separate from `platform.deepseek.com`; signup promo credits vary/expire and ongoing API usage requires paid top-up. Do not depend on as free tier. | Existing `deepseek` adapter (`OpenAI` + `Anthropic` API formats supported) |
| **Mistral AI** *(Free mode, formerly Experiment Plan)* | Consumer Studio/Le Chat free access; strict ~`1 RPS` and dynamic TPM caps. | New free API keys may return **`HTTP 402` (Code 2314)** without prepaid/pay-as-you-go billing; phone verification may apply; free-mode data trains models by default. | OpenAI-compatible *(not dependable as no-card API)* |
| **Cerebras** *(Free Trial tier)* | Shared models (`gpt-oss-120b` `5 RPM`/`1M TPD`, `qwen-3.8-27b` `300 RPM`, `inkling-2-small`). | **Requires a verified credit card** for a **30-day `$5` promotional credit** (not a standing no-card free tier). | OpenAI-compatible |
| **GitHub Models** | Historically `10 RPM`/`50–150 RPD` without card. | **FULLY RETIRED on `2026-07-30`** (playground, catalog, inference API, and BYOK shut down). | Unavailable |

> **Outdated recommendation corrected:** Stage 14's `openai:gpt-4o-mini` reference has been removed. Its GPT-6 successor (`gpt-6-luna`) is also **paid-only for API usage** and is **not recommended** for DROP.

---

## 4. Fallback Coverage Audit (Stage 14.1)

| Path | File / Location | Uses `FallbackCoordinator`? | Notes |
| --- | --- | --- | --- |
| Ordinary conversation turns | `src/freefall/conversation.py` → `ConversationResponder.respond()` | **Yes** *(when `cfg.fallback_providers` is non-empty, wired in `src/freefall/server/session.py:1265-1274`)* | Enforces `egress.check()` for **all** non-primary remote fallbacks (text & vision) and `free_tier_only=True` by default. |
| Visual screen Q&A | `src/freefall/conversation.py` → `ConversationResponder.respond_visual()` | **Yes** *(same `FallbackCoordinator`)* | Requires `{"text", "streaming", "vision"}` + consent + free-tier-only. |
| Desktop planner loop *(GUI actions)* | `src/freefall/brain/loop.py:2164, 3027-3055` | **No — single-provider path** | Uses `blip_delay(exc)` (`BLIP_STATUS = {429, 500, 502, 503, 504}` + network errors) to retry **the same `self.provider` once** when `self._turn_commands == 0` and not stopped. Does **not** switch providers mid-task. Not modified in Stage 14.1 (no duplicate retry coordinator introduced). |
| Intent classifier (`IntentRouter`) & session summary | `src/freefall/intent_router.py`, `src/freefall/conversation.py:build_session_summary()` | **No — single-provider + deterministic fallback** | Gracefully falls back to deterministic local routing/summary on failure with zero retry amplification. |

---

## 5. Free-Tier Quota Optimization Rules Implemented
1. **No blind retries on exhausted free-tier quotas:** `classify_failure()` marks HTTP `429` responses containing hard/daily quota markers (`RESOURCE_EXHAUSTED`, `quota exceeded`, `per day`, `daily`, `rpd`, `tpd`, `billing`) or `Retry-After > 2.0 s` as `retryable=False` (`fallback_eligible=True`).
2. **Free-tier-only fail-closed guard:** `FallbackCoordinator(free_tier_only=True)` blocks auto-switching to `"paid"` or unknown-tier remote providers even if listed in `allowed_providers`.
3. **Consent on ALL non-primary remote fallbacks:** Text and vision fallbacks both require explicit `allowed_providers` consent; only genuinely local providers (`fake` or loopback `ollama`/`lmstudio`/`vllm`/`openai-compatible`/`nemotron`) bypass cloud egress.
4. **Graceful local DROP fallback:** When all free providers fail, are unapproved, or hit quota limits, DROP returns a clear localized EN/TE/TE-EN message and preserves local greetings, session recall, task status, and control without creating desktop tasks.

---

## 6. Official Documentation Sources (Retrieved `2026-12-26`)
- **Google Gemini API Pricing, Models & Rate Limits:** `https://ai.google.dev/gemini-api/docs/models`, `https://ai.google.dev/gemini-api/docs/pricing`, `https://ai.google.dev/gemini-api/docs/rate-limits`
- **NVIDIA NIM Free Developer Access:** `https://build.nvidia.com` (dynamic model-specific rate limits, no card, prototyping/non-commercial)
- **Groq API Rate Limits:** `https://console.groq.com/docs/rate-limits`
- **OpenRouter Free Models & Limits:** `https://openrouter.ai/docs` (`20 RPM` / `50 RPD` no-spend; `$10` lifetime credit unlock for `1,000 RPD`)
- **Cloudflare Workers AI Limits & Pricing:** `https://developers.cloudflare.com/workers-ai/platform/pricing/` (`10,000 Neurons/day` free, hard stop)
- **Anthropic Claude Haiku 5.5 (`excluded — paid API`):** `https://docs.anthropic.com` / `https://www.anthropic.com` (released `2026-10-07`)
- **OpenAI GPT-6 Luna (`excluded — paid API`):** `https://platform.openai.com/docs/models` (released `2026-09-22`, API changelog)
- **DeepSeek `deepseek-flash` (`excluded — no permanent free tier`):** `https://api-docs.deepseek.com` (`DeepSeek-V4.1-Flash-1214`, snapshot `2026-12-14`)
- **Cerebras Free Trial (`excluded — card required`):** `https://inference-docs.cerebras.ai`
- **Mistral API Free Mode (`excluded — HTTP 402 risk`):** `https://docs.mistral.ai`
- **GitHub Models Retirement:** `https://docs.github.com` (retired `2026-07-30`)

---

## 7. Next Recommended Evaluation (Zero Cost, Existing Key — Requires Approval)
1. **Single controlled live vision test on `gemini:gemini-3.5-flash-lite` (Free Tier):** verify `vision` live without adding any new provider, key, or paid plan.
2. **Only if a secondary no-card free cloud backup is desired later:** evaluate **Groq free tier** (`10 RPM` / `100 RPD`, text/lightweight only given `8K TPM`) or **local Ollama** (text-only inside 16 GB M5 Air headroom) after explicit user approval and `allowed_providers` consent.
