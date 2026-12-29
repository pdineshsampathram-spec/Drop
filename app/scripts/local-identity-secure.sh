#!/bin/sh
# Secure companion for managing DROP's local self-signed code-signing identity
# ("Freefall Local Signing") in its own isolated macOS keychain.
#
# Preserves the legacy app/scripts/local-identity.sh untouched until reviewed
# and approved for switchover.
#
# Security properties:
# - NEVER creates, reads, or prints a plaintext password file (signing-keychain.pass).
# - NEVER passes passwords on command-line arguments (-p, -P <pw>, -k <pw>, -passout pass:),
#   environment variables, logs, or shell history.
# - Uses macOS SecurityAgent GUI prompts (`create-keychain -P`, `unlock-keychain -u`,
#   and `security import` without `-P`) plus interactive OpenSSL /dev/tty prompting.
# - Imports the private key non-extractable (`-x`) with a narrow ACL (`-T /usr/bin/codesign`).
# - Does NOT call `set-key-partition-list` or `-A` (no unattended silent signing access).
# - Auto-locks the keychain on sleep and after 300 seconds idle (`-l -u -t 300`).
# - Strictly isolated from the login keychain and Developer ID identities (FREEFALL_SIGN_ID).
#
# Usage:
#   app/scripts/local-identity-secure.sh [--dry-run] [--keychain PATH] <command>
#
# Commands:
#   create               Create isolated keychain + self-signed cert (interactive only)
#   status               Show read-only keychain and certificate status
#   print-id             Print SHA-1 hash of "Freefall Local Signing" (if present)
#   unlock               Unlock the signing keychain via macOS SecurityAgent GUI prompt
#   lock                 Lock the signing keychain immediately
#   revoke-instructions  Print manual removal instructions (never deletes anything)
set -eu

NAME="Freefall Local Signing"
DEFAULT_KC="$HOME/Library/Keychains/freefall-signing.keychain-db"
LEGACY_PASSFILE="$HOME/Library/Application Support/Freefall/signing-keychain.pass"
AUTO_LOCK_SECONDS=300
DRY_RUN=0
KC="$DEFAULT_KC"

usage() {
  sed -n '20,30p' "$0" | sed 's/^# \{0,1\}//' >&2
  exit 2
}

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --keychain)
      [ $# -ge 2 ] || { echo "error: --keychain requires a path" >&2; exit 2; }
      KC="$2"
      shift 2
      ;;
    -h|--help)
      usage
      ;;
    --)
      shift
      break
      ;;
    -*)
      echo "error: unknown flag: $1" >&2
      usage
      ;;
    *)
      break
      ;;
  esac
done

[ $# -eq 1 ] || usage
CMD="$1"

# Never touch the user's login keychain, System keychain, or Developer ID identities.
case "$KC" in
  *login.keychain*|*System.keychain*|/Library/Keychains/*|/System/Library/Keychains/*)
    echo "error: refusing to operate on shared/system keychain: $KC" >&2
    exit 2
    ;;
  "")
    echo "error: keychain path cannot be empty" >&2
    exit 2
    ;;
esac

warn_if_legacy_passfile() {
  if [ -e "$LEGACY_PASSFILE" ]; then
    echo "warning: legacy plaintext password file detected (not read or deleted):" >&2
    echo "         $LEGACY_PASSFILE" >&2
  fi
}

find_id() {
  security find-certificate -c "$NAME" -Z "$KC" 2>/dev/null | awk '/SHA-1/{print $3; exit}'
}

require_tty() {
  if [ ! -t 0 ] || [ ! -t 2 ]; then
    echo "error: '$CMD' requires an interactive terminal for secure password prompting" >&2
    exit 2
  fi
}

case "$CMD" in
  status)
    warn_if_legacy_passfile
    if [ "$DRY_RUN" = 1 ]; then
      echo "dry-run: would check $KC for \"$NAME\""
      exit 0
    fi
    if [ ! -f "$KC" ]; then
      echo "keychain: absent ($KC)"
      echo "identity: absent"
      exit 0
    fi
    echo "keychain: present ($KC)"
    id="$(find_id || true)"
    if [ -n "$id" ]; then
      echo "identity: present (SHA-1: $id)"
    else
      echo "identity: absent or keychain locked"
    fi
    ;;

  print-id)
    if [ "$DRY_RUN" = 1 ]; then
      echo "dry-run: would read SHA-1 of \"$NAME\" from $KC"
      exit 0
    fi
    [ -f "$KC" ] || { echo "error: keychain not found: $KC" >&2; exit 1; }
    id="$(find_id || true)"
    [ -n "$id" ] || { echo "error: identity \"$NAME\" not found in $KC (is it unlocked?)" >&2; exit 1; }
    echo "$id"
    ;;

  unlock)
    warn_if_legacy_passfile
    if [ "$DRY_RUN" = 1 ]; then
      echo "dry-run: security unlock-keychain -u $KC"
      exit 0
    fi
    [ -f "$KC" ] || { echo "error: keychain not found: $KC" >&2; exit 1; }
    security unlock-keychain -u "$KC"
    ;;

  lock)
    if [ "$DRY_RUN" = 1 ]; then
      echo "dry-run: security lock-keychain $KC"
      exit 0
    fi
    [ -f "$KC" ] || { echo "error: keychain not found: $KC" >&2; exit 1; }
    security lock-keychain "$KC"
    ;;

  revoke-instructions)
    echo "Manual removal steps for local signing identity \"$NAME\":"
    echo "  1. Lock and delete only the isolated keychain:"
    echo "       security lock-keychain \"$KC\""
    echo "       security delete-keychain \"$KC\""
    echo "  2. If the legacy plaintext password file exists, delete it manually:"
    echo "       rm -f \"$LEGACY_PASSFILE\""
    echo "  3. In System Settings > Privacy & Security, remove stale Freefall entries."
    echo "  Note: This does not affect your login keychain or any Developer ID identity."
    ;;

  create)
    warn_if_legacy_passfile
    if [ -e "$KC" ]; then
      echo "error: keychain already exists (refusing to overwrite): $KC" >&2
      exit 1
    fi
    if [ "$DRY_RUN" = 1 ]; then
      echo "dry-run: planned interactive steps (no keychain, cert, or password file created):"
      echo "  1. Verify interactive TTY and required tools (openssl, security)"
      echo "  2. Create temp workspace with umask 077 + chmod 700 + EXIT cleanup trap"
      echo "  3. openssl req -x509 -newkey rsa:2048 -nodes -days 3650 (self-signed codeSigning cert)"
      echo "  4. openssl pkcs12 -export (interactive /dev/tty passphrase prompt; -legacy only on OpenSSL 3)"
      echo "  5. security create-keychain -P \"$KC\" (macOS SecurityAgent GUI prompt)"
      echo "  6. security set-keychain-settings -l -u -t $AUTO_LOCK_SECONDS \"$KC\" (sleep + 5 min auto-lock)"
      echo "  7. security unlock-keychain -u \"$KC\" (macOS SecurityAgent GUI prompt)"
      echo "  8. security import <tmp>/id.p12 -k \"$KC\" -f pkcs12 -x -T /usr/bin/codesign (non-extractable, no -A, no set-key-partition-list)"
      echo "  9. security lock-keychain \"$KC\""
      echo " 10. Remove temporary workspace (EXIT trap)"
      exit 0
    fi

    require_tty
    command -v openssl >/dev/null 2>&1 || { echo "error: openssl is required" >&2; exit 1; }
    command -v security >/dev/null 2>&1 || { echo "error: macOS security CLI is required" >&2; exit 1; }

    umask 077
    WORK="$(mktemp -d)"
    chmod 700 "$WORK"
    trap 'rm -rf "$WORK"' EXIT INT TERM

    cat > "$WORK/cs.cnf" <<EOF
[req]
distinguished_name=dn
x509_extensions=ext
prompt=no
[dn]
CN=$NAME
[ext]
basicConstraints=critical,CA:false
keyUsage=critical,digitalSignature
extendedKeyUsage=critical,codeSigning
EOF

    echo "==> Generating self-signed code-signing certificate for \"$NAME\"..." >&2
    openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -config "$WORK/cs.cnf" \
      -keyout "$WORK/key.pem" -out "$WORK/cert.pem"

    echo "==> Exporting PKCS#12 archive (enter a temporary export passphrase at OpenSSL's prompt)..." >&2
    if openssl version 2>/dev/null | grep -q '^OpenSSL 3'; then
      openssl pkcs12 -export -legacy -inkey "$WORK/key.pem" -in "$WORK/cert.pem" \
        -name "$NAME" -out "$WORK/id.p12"
    else
      openssl pkcs12 -export -inkey "$WORK/key.pem" -in "$WORK/cert.pem" \
        -name "$NAME" -out "$WORK/id.p12"
    fi

    echo "==> Creating isolated keychain (choose a strong password in macOS SecurityAgent)..." >&2
    security create-keychain -P "$KC"
    security set-keychain-settings -l -u -t "$AUTO_LOCK_SECONDS" "$KC"
    security unlock-keychain -u "$KC"

    echo "==> Importing certificate (non-extractable key; codesign ACL only; no unattended partition list)..." >&2
    security import "$WORK/id.p12" -k "$KC" -f pkcs12 -x -T /usr/bin/codesign

    id="$(find_id || true)"
    security lock-keychain "$KC"

    if [ -n "$id" ]; then
      echo "created identity \"$NAME\" (SHA-1: $id) in $KC"
    else
      echo "created keychain $KC and imported \"$NAME\" (unlock to inspect SHA-1)"
    fi
    ;;

  *)
    usage
    ;;
esac
