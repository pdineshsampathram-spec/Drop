# DROP — Local Code-Signing Identity Guide (Secure Design)

> **Status:** Design & offline-verified companion script ([local-identity-secure.sh](file:///Users/dinesh/Desktop/Antigravity/freefall-upstream/app/scripts/local-identity-secure.sh)).
> **No certificate or keychain has been created.** The legacy [local-identity.sh](file:///Users/dinesh/Desktop/Antigravity/freefall-upstream/app/scripts/local-identity.sh) script, `bundle.sh`, and `Makefile` remain preserved unchanged until you review and approve switching over.

---

## 1. Problems in the Legacy `app/scripts/local-identity.sh`
| Issue | Risk |
| --- | --- |
| Plaintext password file (`~/Library/Application Support/Freefall/signing-keychain.pass`, mode `0600`) | Any process running as your user account can read the keychain password directly from disk. |
| Secrets passed via command-line flags (`-p "$KCPASS"`, `-P "$P12PASS"`, `-k "$KCPASS"`, `-passout "pass:$P12PASS"`) | Temporarily visible to process inspection (`ps`) and tooling wrappers. |
| `set-key-partition-list -S apple-tool:,apple:` | Grants unattended silent signing access without user approval dialogs. |
| `security set-keychain-settings "$KC"` (no `-l`, `-u`, or `-t`) | Disables auto-lock timeout — the signing keychain stays unlocked indefinitely. |
| Unconditionally unlocks and prints key hash | Harder to separate deliberate signing sessions from unattended background use. |

---

## 2. Safer Replacement Design (`app/scripts/local-identity-secure.sh`)
- **Zero plaintext password files:** Never creates, reads, prints, or stores `signing-keychain.pass`. If a legacy file exists, it warns without reading it.
- **Zero secret argv / env / history exposure:**
  - `security create-keychain -P "$KC"` → macOS **SecurityAgent** GUI prompt.
  - `security unlock-keychain -u "$KC"` → macOS **SecurityAgent** GUI prompt.
  - `openssl pkcs12 -export` (without `-passout`) → OpenSSL's own `/dev/tty` no-echo prompt (detects `OpenSSL 3` vs. `LibreSSL` first so `-legacy` never causes a double prompt).
  - `security import "$WORK/id.p12" -k "$KC" -f pkcs12 -x -T /usr/bin/codesign` (without `-P`) → macOS **SecurityAgent** GUI prompt.
- **No unattended signing:** Omits `-A` and omits `set-key-partition-list`. Restricts the ACL to `/usr/bin/codesign` only and prompts through SecurityAgent when signing.
- **Non-extractable key (`-x`):** Prevents exporting the private key back out of the keychain later.
- **Short auto-lock window:** `security set-keychain-settings -l -u -t 300 "$KC"` locks the keychain on sleep and after **5 minutes (300 s)** idle, and `create` locks it again immediately upon completion.
- **Temp workspace hygiene:** `umask 077`, `chmod 700 "$WORK"`, and `trap 'rm -rf "$WORK"' EXIT INT TERM` erase temporary PEM/PKCS#12 files even on failure or Ctrl-C.
- **Hard Developer ID & login-keychain separation:** Refuses any path containing `login.keychain`, `System.keychain`, `/Library/Keychains/`, or `/System/Library/Keychains/`. Never inspects, imports, or alters Developer ID identities (`FREEFALL_SIGN_ID`).

---

## 3. Lifecycle Instructions (Require Separate User Approval Before Running)

### Preview safely (`--dry-run`, zero side effects)
```sh
app/scripts/local-identity-secure.sh --dry-run create
```

### Create the local signing identity (interactive terminal only)
```sh
app/scripts/local-identity-secure.sh create
```
1. Enter a **temporary** passphrase at OpenSSL's PKCS#12 prompt (used only for the import step, then erased with `$WORK`).
2. Choose a **strong, unique** keychain password in macOS SecurityAgent (save it in your password manager — **never** in the repo or a `.pass` file).
3. Enter the temporary PKCS#12 passphrase once more in macOS SecurityAgent to import the key.
4. The script prints the certificate SHA-1 fingerprint and locks the keychain.

### Check status or unlock to sign an isolated bundle
```sh
app/scripts/local-identity-secure.sh status
app/scripts/local-identity-secure.sh unlock
SHA1="$(app/scripts/local-identity-secure.sh print-id)"

# Example: sign an isolated copy (do NOT overwrite app/build/Freefall.app without approval)
OLD_KCS="$(security list-keychains -d user | sed -e 's/^[[:space:]]*"//' -e 's/"[[:space:]]*$//')"
security list-keychains -d user -s $OLD_KCS "$HOME/Library/Keychains/freefall-signing.keychain-db"
codesign --keychain "$HOME/Library/Keychains/freefall-signing.keychain-db" \
  --force --options runtime --timestamp=none \
  --entitlements app/Resources/Freefall.entitlements \
  --sign "$SHA1" app/build/release-stable/Freefall.app
security list-keychains -d user -s $OLD_KCS
app/scripts/local-identity-secure.sh lock
```
*(After signing, verify `codesign --verify --strict` and `codesign -dr -` shows `identifier "ai.freefall.app" and certificate leaf = H"..."`, not `cdhash`.)*

### Back up safely
- Because the imported key uses **`-x` (non-extractable)**, Keychain Access cannot re-export the private key later.
- To preserve TCC continuity across Macs/reinstalls, back up the **encrypted** file `~/Library/Keychains/freefall-signing.keychain-db` into an encrypted offline backup (e.g., encrypted Time Machine or encrypted DMG), and store the keychain password separately in your password manager.
- Never commit `.keychain-db`, `.p12`, `.pem`, or password files to Git.

### Revoke / remove
```sh
app/scripts/local-identity-secure.sh revoke-instructions
```
Which prints the exact manual steps:
1. `security lock-keychain "$HOME/Library/Keychains/freefall-signing.keychain-db"`
2. `security delete-keychain "$HOME/Library/Keychains/freefall-signing.keychain-db"`
3. If a legacy `~/Library/Application Support/Freefall/signing-keychain.pass` ever exists, delete it manually.
4. Remove stale `Freefall` entries in **System Settings → Privacy & Security** (`Screen & System Audio Recording`, `Device Control and Data Access`, `Microphone`).

*(Note: Developer ID signing via `FREEFALL_SIGN_ID` lives in the login keychain and is completely unaffected by removing the local signing keychain.)*

---

## 4. Developer ID vs. Local Development Signing
| Dimension | Local Development (`local-identity-secure.sh`) | Distribution (`FREEFALL_SIGN_ID` Developer ID) |
| --- | --- | --- |
| Keychain | Isolated `~/Library/Keychains/freefall-signing.keychain-db` | Login keychain / Apple-managed signing setup |
| Certificate | Self-signed `"Freefall Local Signing"` (free, 10 yr) | Paid Apple Developer ID Application (\$99/yr) |
| Timestamp / Notarization | `--timestamp=none`, not notarizable, **this Mac only** | `--timestamp`, notarizable via `xcrun notarytool` |
| Scripts | `app/scripts/local-identity-secure.sh` (refused by `build_dmg.sh`) | `FREEFALL_SIGN_ID=... app/scripts/bundle.sh` / `build_dmg.sh` |
| Cost | \$0 (matches DROP free-tier-only policy) | Paid |

---

## 5. Security Notes & Trade-Offs
- **Temporary PEM before import:** `openssl req -nodes` writes `key.pem` briefly inside a `chmod 700` `mktemp -d` directory erased by `trap ... EXIT INT TERM`. On APFS SSDs, OS-level file deletion unlinks immediately though flash wear-leveling means physical erasure is not guaranteed; FileVault (full-disk encryption) mitigates residual-block exposure.
- **Usability vs. security:** Removing `set-key-partition-list` means macOS prompts you when signing — slight extra friction during builds in exchange for stopping silent unattended signing by arbitrary local processes.
- **Interactive SecurityAgent:** GUI prompts protect the password from shell history, `ps` argv, environment dumps, and terminal scrollback.
- **Switchover:** Keep `local-identity.sh`, `bundle.sh`, and `Makefile` untouched until you test `local-identity-secure.sh` interactively and explicitly approve adopting it.
