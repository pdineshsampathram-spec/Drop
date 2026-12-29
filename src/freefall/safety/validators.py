"""Security validators ported from the original DROP policy module.

Focused, dependency-free validators for future filesystem, browser, and
multilingual confirmation tools:
- `validate_safe_url`: HTTPS-default, port check, SSRF/private/CGNAT/IDN/non-canonical IPv4 guard.
- `validate_safe_path`: macOS APFS NFC case-insensitive root containment + symlink/secret guard.
- `validate_safe_rename_name`: rejects separators, dotfiles, secrets, and executable extensions.
- `validate_open_file_extension`: allowlist paired with app rules (`.svg` -> Preview, `.key` -> Keynote).
- `is_explicit_denial` / `evaluate_confirmation_reply`: English + Tenglish + Telugu denial-wins parsing.
"""

from __future__ import annotations

import ipaddress
import os
import posixpath
import re
import socket
import unicodedata
from pathlib import Path, PurePosixPath
from typing import Literal, Optional
from urllib.parse import urlsplit

ConfirmationReplyVerdict = Literal["confirmed", "denied", "uncertain", "mismatch"]

DEFAULT_APPROVED_ROOTS: tuple[Path, ...] = (
    Path.home() / "Desktop",
    Path.home() / "Documents",
    Path.home() / "Downloads",
)

# Unconditional safe document/image types. `.svg` requires Preview; `.key` requires Keynote + private-key check.
SAFE_OPEN_EXTENSIONS = frozenset(
    {
        ".pdf",
        ".txt",
        ".md",
        ".csv",
        ".tsv",
        ".json",
        ".yaml",
        ".yml",
        ".rtf",
        ".doc",
        ".docx",
        ".xls",
        ".xlsx",
        ".ppt",
        ".pptx",
        ".pages",
        ".numbers",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".heic",
    }
)

_KNOWN_PRIVATE_KEY_FILENAMES = frozenset(
    {
        "private.key",
        "server.key",
        "client.key",
        "id_rsa.key",
        "id_ed25519.key",
        "tls.key",
        "ssl.key",
        "privkey.key",
        "signing.key",
        "master.key",
        "ca.key",
        "host.key",
        "secret.key",
    }
)
_KEY_SENSITIVE_PARENT_PARTS = frozenset(
    {
        ".ssh",
        ".ssl",
        ".gnupg",
        "certs",
        "private",
        "keys",
        "keychains",
    }
)
_EXECUTABLE_OR_HIDDEN_EXTENSIONS = frozenset(
    {
        ".sh",
        ".zsh",
        ".bash",
        ".fish",
        ".command",
        ".app",
        ".scpt",
        ".scptd",
        ".pkg",
        ".dmg",
        ".workflow",
        ".plist",
        ".py",
        ".pl",
        ".rb",
        ".js",
        ".html",
        ".htm",
        ".action",
        ".tool",
        ".terminal",
        ".applescript",
        ".webloc",
        ".inetloc",
        ".fileloc",
        ".jar",
        ".vbs",
        ".ps1",
        ".bat",
        ".exe",
        ".xip",
        ".bin",
        ".run",
    }
)
_FORBIDDEN_PATH_PARTS = frozenset(
    {
        ".env",
        ".env_local",
        ".env-local",
        ".env-prod",
        ".envrc",
        ".ssh",
        ".gemini",
        ".aws",
        ".gnupg",
        ".kube",
        ".netrc",
        ".config",
        ".git",
        ".git-credentials",
        ".npmrc",
        ".pypirc",
        ".docker",
        ".zshrc",
        ".zprofile",
        ".bashrc",
        ".bash_profile",
        ".profile",
        "id_rsa",
        "id_ed25519",
        "authorized_keys",
        "known_hosts",
        "credentials.json",
        "secrets.json",
        "service-account.json",
        "token.json",
        "wallet.dat",
        "drop.db",
        "tasks.sqlite",
        "voiceprint.bin",
        "keychains",
        "login data",
        "cookies",
    }
)
_FORBIDDEN_EXTENSIONS = frozenset(
    {
        ".pem",
        ".p12",
        ".pfx",
        ".kdbx",
        ".keychain",
        ".keychain-db",
        ".mobileprovision",
    }
)
_FORBIDDEN_PATH_PREFIXES = (
    "/system",
    "/library",
    "/etc",
    "/usr",
    "/bin",
    "/sbin",
    "/private/etc",
    "/var/db",
    "/private/var/db",
    "/var/root",
    "/private/var/root",
    "/var/log",
    "/private/var/log",
    "/volumes",
    "/applications",
)

_CONTROL_OR_WS_RE = re.compile(r"[\s\x00-\x1f\x7f]")
_NUMERIC_HOST_RE = re.compile(r"^(?:0x[0-9a-f]+|[0-9]+)(?:\.(?:0x[0-9a-f]+|[0-9]+))*$", re.I)
_CGNAT_NETWORK = ipaddress.IPv4Network("100.64.0.0/10")

_AFFIRMATIVE_TOKENS = frozenset(
    {"yes", "yeah", "yep", "confirm", "confirmed", "proceed", "ok", "okay", "sure", "approve"}
)
_DENIAL_TOKENS = frozenset(
    {
        "no",
        "nope",
        "nah",
        "not",
        "never",
        "cancel",
        "stop",
        "abort",
        "deny",
        "reject",
        "decline",
        "wait",
        "halt",
        "negative",
        "refuse",
        "skip",
        "undo",
        "hold",
        "pause",
        "dont",
        "wont",
        "cant",
        "shouldnt",
        "wouldnt",
        "don't",
        "won't",
        "can't",
        "shouldn't",
        "wouldn't",
        # Romanized Telugu (Tenglish) denials
        "vaddu",
        "vaddhu",
        "vaddule",
        "oddu",
        "oddhu",
        "kaadu",
        "kadu",
        "ledu",
        "ledhu",
        "aapu",
        "apandi",
        "apey",
        "raddu",
        "cheyaku",
        "cheyyaku",
        "cheyyoddu",
        "cheyoddu",
        "cheyakudadu",
        "cheyyakudadu",
        "kudadu",
        "kudadhu",
        "aagandi",
    }
)
_UNCERTAINTY_TOKENS = frozenset(
    {
        "maybe",
        "perhaps",
        "might",
        "unsure",
        "possibly",
        "wonder",
        "should",
        "would",
        "could",
        "if",
        "think",
        "guess",
        "but",
        "later",
    }
)
_EN_DENIAL_PHRASE_RE = re.compile(
    r"\b(?:do\s+not|never\s+mind|hold\s+on|no\s+way|not\s+now|stop\s+it|better\s+not|leave\s+it|"
    r"changed\s+my\s+mind|forget\s+it|don't|won't|can't|should\s+not|would\s+not)\b",
    re.I,
)
_TELUGU_DENIAL_PHRASES = (
    "వద్దు",
    "వద్దులే",
    "వద్దండి",
    "కాదు",
    "లేదు",
    "లేదండి",
    "ఆపు",
    "ఆపండి",
    "ఆపేయ్",
    "ఆగండి",
    "ఆపవా",
    "రద్దు",
    "చేయకు",
    "చేయకూడదు",
    "కూడదు",
    "చేయొద్దు",
    "చేయకండి",
    "వెళ్లొద్దు",
    "నో",
    "క్యాన్సిల్",
)
_TELUGU_QUESTION_MARKERS = ("చేయాలా", "వచ్చా", "ఏంటి")
_APOSTROPHE_TRANS = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u02bc": "'",
        "\u2032": "'",
        "\u0060": "'",
    }
)
_ASCII_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")


def _has_invisible_or_control(text: str, *, allow_basic_ws: bool = False) -> bool:
    for ch in text:
        if allow_basic_ws and ch in (" ", "\t", "\n", "\r"):
            continue
        if unicodedata.category(ch) in ("Cc", "Cf"):
            return True
    return False


def _is_relative_to_ci(path: Path, root: Path) -> bool:
    """Case-insensitive NFC path containment check for macOS APFS."""
    p_parts = tuple(unicodedata.normalize("NFC", part).lower() for part in path.parts)
    r_parts = tuple(unicodedata.normalize("NFC", part).lower() for part in root.parts)
    return len(p_parts) >= len(r_parts) and p_parts[: len(r_parts)] == r_parts


def _check_path_components(path_obj: PurePosixPath | Path) -> Optional[str]:
    lower_parts = [unicodedata.normalize("NFC", part).lower() for part in path_obj.parts]
    for part in lower_parts:
        if part.startswith(".env"):
            return "Access to environment secret file is forbidden."
    for token in _FORBIDDEN_PATH_PARTS:
        if any(part == token or part.startswith(token + ".") for part in lower_parts):
            return f"Access to sensitive path component '{token}' is forbidden."
    lower_name = unicodedata.normalize("NFC", path_obj.name).lower()
    for ext in _FORBIDDEN_EXTENSIONS:
        if lower_name.endswith(ext):
            return f"Access to sensitive file type '{ext}' is forbidden."
    if lower_name in _KNOWN_PRIVATE_KEY_FILENAMES or (
        lower_name.endswith(".key") and any(p in _KEY_SENSITIVE_PARENT_PARTS for p in lower_parts[:-1])
    ):
        return "Access to cryptographic private key file is forbidden."
    if len(lower_parts) >= 4 and lower_parts[0] == "/" and lower_parts[1] == "users" and lower_parts[3] == "library":
        return "Access to user Library directory is forbidden."
    return None


def _check_forbidden_prefix(path_str: str) -> Optional[str]:
    norm_lower = unicodedata.normalize("NFC", posixpath.normpath(path_str)).lower()
    for prefix in _FORBIDDEN_PATH_PREFIXES:
        if norm_lower == prefix or norm_lower.startswith(prefix + "/"):
            return f"Access to protected system directory '{prefix}' is forbidden."
    return None


def _is_forbidden_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return _is_forbidden_ip(ip.ipv4_mapped)
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NETWORK:
        return True
    return ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified


def validate_safe_url(url: str, *, allow_http: bool = False) -> Optional[str]:
    """Validate URL safety: HTTPS-only default, blocks SSRF/private/CGNAT/IDN/non-canonical IPv4."""
    if not url or not url.strip():
        return "URL must not be empty."
    if len(url) > 2048:
        return "URL exceeds maximum allowed length (2048)."
    if _CONTROL_OR_WS_RE.search(url) or _has_invisible_or_control(url) or "\\" in url:
        return "URL must not contain whitespace, backslashes, or control/invisible characters."
    try:
        parsed = urlsplit(url)
    except ValueError:
        return "URL is malformed or contains invalid authority/Unicode characters."
    scheme = parsed.scheme.lower()
    allowed_schemes = ("https", "http") if allow_http else ("https",)
    if scheme not in allowed_schemes:
        allowed_label = "/".join(allowed_schemes)
        return f"Disallowed URL scheme '{scheme or 'none'}'; only {allowed_label} allowed."
    try:
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return "URL contains malformed authority or port."
    if not parsed.netloc or not hostname:
        return "URL must include a valid hostname."
    if parsed.username or parsed.password:
        return "URLs with embedded credentials are not allowed."

    expected_port = 443 if scheme == "https" else 80
    if port is not None and port != expected_port:
        return f"Disallowed port '{port}' for {scheme}; only default port {expected_port} is allowed."

    host = unicodedata.normalize("NFC", hostname).lower().rstrip(".")
    if not host or ".." in host or host.startswith("."):
        return "URL contains malformed hostname."
    if host in ("localhost", "ip6-localhost", "ip6-loopback") or host.endswith(
        (".local", ".localhost", ".internal", ".arpa")
    ):
        return f"Local/internal hostname '{host}' is forbidden."
    if any(ord(ch) > 127 for ch in host) or "xn--" in host:
        return "Non-ASCII or punycode/IDN hostnames are rejected by default."

    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None
    if ip_obj is not None:
        if _is_forbidden_ip(ip_obj):
            return f"Non-public IP address '{host}' is forbidden."
        return None

    try:
        packed = socket.inet_aton(host)
    except OSError:
        packed = None
    if packed is not None:
        return f"Non-canonical IPv4 representation '{host}' is forbidden."
    if _NUMERIC_HOST_RE.fullmatch(host):
        return f"Numeric-only hostname '{host}' is forbidden."
    return None


def validate_safe_path(
    raw_path: str,
    *,
    approved_roots: Optional[tuple[Path, ...]] = None,
) -> Optional[str]:
    """Normalize, resolve symlinks, and enforce APFS case-insensitive root containment."""
    if not raw_path or not raw_path.strip():
        return "Path must not be empty."
    if raw_path != raw_path.strip():
        return "Path must not have leading or trailing whitespace."
    if _has_invisible_or_control(raw_path) or "\\" in raw_path:
        return "Path contains forbidden control/invisible character or backslash."
    nfc_path = unicodedata.normalize("NFC", raw_path)

    raw_posix = PurePosixPath(nfc_path)
    if ".." in raw_posix.parts:
        return "Path traversal ('..') is forbidden."
    if not (nfc_path.startswith("/") or nfc_path == "~" or nfc_path.startswith("~/")):
        return "Only absolute or '~/' paths inside approved roots are allowed."

    expanded_str = os.path.expanduser(nfc_path)
    expanded_norm = posixpath.normpath(expanded_str)
    err = _check_path_components(PurePosixPath(expanded_norm))
    if err:
        return err
    err = _check_forbidden_prefix(expanded_norm)
    if err:
        return err

    resolved_roots = tuple(r.expanduser().resolve(strict=False) for r in (approved_roots or DEFAULT_APPROVED_ROOTS))
    expanded_path = Path(expanded_norm)
    resolved_path = expanded_path.resolve(strict=False)

    err = _check_path_components(resolved_path)
    if err:
        return err
    err = _check_forbidden_prefix(str(resolved_path))
    if err:
        return err

    if not any(_is_relative_to_ci(resolved_path, root) for root in resolved_roots):
        return "Path is outside user-approved directory roots."

    for candidate in (expanded_path, *expanded_path.parents):
        if any(_is_relative_to_ci(candidate, root) and candidate != root for root in resolved_roots):
            if candidate.is_symlink():
                target = candidate.resolve(strict=False)
                if (
                    _check_path_components(target) is not None
                    or _check_forbidden_prefix(str(target)) is not None
                    or not any(_is_relative_to_ci(target, root) for root in resolved_roots)
                ):
                    return "Symbolic link resolves to a forbidden or out-of-root path."
                if candidate == expanded_path:
                    return "Direct symbolic link targets are rejected for safety."
    return None


def validate_safe_rename_name(new_name: str) -> Optional[str]:
    """Validate target filename for rename operations (separate from full path validation)."""
    if not new_name or not new_name.strip():
        return "new_name must not be empty."
    if new_name != new_name.strip():
        return "new_name must not have leading or trailing whitespace."
    if _has_invisible_or_control(new_name) or "/" in new_name or "\\" in new_name:
        return "invalid new_name contains path separator or control/invisible character."
    nfc_name = unicodedata.normalize("NFC", new_name)
    if nfc_name in (".", ".."):
        return "invalid new_name cannot be '.' or '..'."
    if nfc_name.startswith("."):
        return "Renaming to hidden dotfiles is forbidden."
    lower = nfc_name.lower()
    if (
        lower.startswith(".env")
        or lower in _FORBIDDEN_PATH_PARTS
        or any(lower.endswith(ext) for ext in _FORBIDDEN_EXTENSIONS)
    ):
        return "Renaming to a sensitive credential or key filename is forbidden."
    if lower in _KNOWN_PRIVATE_KEY_FILENAMES:
        return "Renaming to a cryptographic private key filename is forbidden."
    if any(lower.endswith(ext) for ext in _EXECUTABLE_OR_HIDDEN_EXTENSIONS):
        return "Renaming to an executable or launchable file extension is forbidden."
    return None


def validate_open_file_extension(raw_path: str, *, app_name: Optional[str] = None) -> tuple[Optional[str], bool]:
    """Validate file extension paired with target app.

    Returns `(error_or_none, requires_private_key_confirmation)`.
    """
    nfc = unicodedata.normalize("NFC", raw_path)
    p = PurePosixPath(nfc)
    suffix = p.suffix.lower()
    if not suffix:
        return "OPEN_FILE extension '(none)' is not in the safe document allowlist.", False
    if suffix == ".svg":
        if app_name != "Preview":
            return "Opening '.svg' files requires app_name='Preview' (browsers may execute embedded scripts).", False
        return None, False
    if suffix == ".key":
        lower_name = p.name.lower()
        lower_parts = [part.lower() for part in p.parts[:-1]]
        if lower_name in _KNOWN_PRIVATE_KEY_FILENAMES or any(
            part in _KEY_SENSITIVE_PARENT_PARTS for part in lower_parts
        ):
            return "Opening cryptographic private key files is forbidden.", False
        if app_name != "Keynote":
            return (
                "Opening '.key' files requires app_name='Keynote' and verification that the file is not a private key.",
                False,
            )
        return None, True
    if suffix not in SAFE_OPEN_EXTENSIONS:
        return f"OPEN_FILE extension '{suffix}' is not in the safe document allowlist.", False
    return None, False


def _normalize_confirmation_reply(user_reply: str) -> tuple[str, bool]:
    if not isinstance(user_reply, str):
        return "", True
    if _has_invisible_or_control(user_reply, allow_basic_ws=True):
        return "", True
    normalized = unicodedata.normalize("NFC", user_reply).translate(_APOSTROPHE_TRANS).strip().lower()
    return normalized, False


def is_explicit_denial(user_reply: str) -> bool:
    """Return True if `user_reply` contains a recognized EN, Tenglish, or Telugu denial."""
    reply, has_bad_chars = _normalize_confirmation_reply(user_reply)
    if has_bad_chars or not reply:
        return False
    tokens = set(_ASCII_TOKEN_RE.findall(reply))
    return bool(
        (tokens & _DENIAL_TOKENS)
        or _EN_DENIAL_PHRASE_RE.search(reply)
        or any(phrase in reply for phrase in _TELUGU_DENIAL_PHRASES)
    )


def evaluate_confirmation_reply(
    user_reply: str,
    *,
    require_keyword: bool = False,
    keywords: frozenset[str] | tuple[str, ...] = (),
) -> ConfirmationReplyVerdict:
    """Evaluate a confirmation reply where denial always beats positive or ambiguous tokens."""
    reply, has_bad_chars = _normalize_confirmation_reply(user_reply)
    if has_bad_chars:
        return "denied"
    if not reply:
        return "mismatch"
    tokens = set(_ASCII_TOKEN_RE.findall(reply))
    # 1. Denials always win over affirmative tokens (EN, Tenglish, Telugu).
    if (
        (tokens & _DENIAL_TOKENS)
        or _EN_DENIAL_PHRASE_RE.search(reply)
        or any(phrase in reply for phrase in _TELUGU_DENIAL_PHRASES)
    ):
        return "denied"
    # 2. Questions and uncertainty never confirm.
    if "?" in reply or (tokens & _UNCERTAINTY_TOKENS) or any(marker in reply for marker in _TELUGU_QUESTION_MARKERS):
        return "uncertain"
    # 3. Positive match only after denial & uncertainty checks pass.
    if require_keyword:
        kw_set = {k.lower() for k in keywords}
        return "confirmed" if (tokens & kw_set) else "mismatch"
    return "confirmed" if (tokens & _AFFIRMATIVE_TOKENS) else "mismatch"


__all__ = [
    "ConfirmationReplyVerdict",
    "DEFAULT_APPROVED_ROOTS",
    "SAFE_OPEN_EXTENSIONS",
    "evaluate_confirmation_reply",
    "is_explicit_denial",
    "validate_open_file_extension",
    "validate_safe_path",
    "validate_safe_rename_name",
    "validate_safe_url",
]
