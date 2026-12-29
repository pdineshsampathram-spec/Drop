"""Offline tests for `app/scripts/local-identity-secure.sh`.

Strictly offline: uses stubbed `security`/`openssl` binaries in a temp PATH and
a fake HOME directory. Never creates a real keychain, certificate, or signature.
"""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECURE_SCRIPT = ROOT / "app" / "scripts" / "local-identity-secure.sh"
LEGACY_SCRIPT = ROOT / "app" / "scripts" / "local-identity.sh"


def _write_stub(bin_dir: Path, name: str, body: str) -> Path:
    p = bin_dir / name
    p.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return p


def _make_env(
    tmp_path: Path, *, openssl_version: str = "LibreSSL 3.3.6", fail_openssl: bool = False
) -> tuple[dict, Path]:
    fake_home = tmp_path / "home"
    fake_home.mkdir(parents=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True)
    log = tmp_path / "calls.log"
    tmpdir = tmp_path / "tmp"
    tmpdir.mkdir(parents=True)

    _write_stub(
        bin_dir,
        "security",
        f'''echo "security $*" >> "{log}"
case "$1" in
  find-certificate)
    echo "SHA-1 hash: AABBCCDDEEFF00112233445566778899AABBCCDD"
    ;;
  create-keychain)
    # Last arg is the keychain path.
    for last in "$@"; do :; done
    mkdir -p "$(dirname "$last")"
    touch "$last"
    ;;
esac
exit 0''',
    )
    fail_code = "1" if fail_openssl else "0"
    _write_stub(
        bin_dir,
        "openssl",
        f'''echo "openssl $*" >> "{log}"
if [ "${{1:-}}" = "version" ]; then
  echo "{openssl_version}"
  exit 0
fi
if [ "${{1:-}}" = "req" ]; then
  out=""
  while [ $# -gt 0 ]; do
    case "$1" in
      -keyout|-out) touch "$2"; shift 2 ;;
      *) shift ;;
    esac
  done
  exit {fail_code}
fi
if [ "${{1:-}}" = "pkcs12" ]; then
  while [ $# -gt 0 ]; do
    case "$1" in
      -out) touch "$2"; shift 2 ;;
      *) shift ;;
    esac
  done
  exit {fail_code}
fi
exit 0''',
    )

    env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(fake_home),
        "TMPDIR": str(tmpdir),
    }
    return env, log


def test_secure_script_syntax_and_static_security_invariants() -> None:
    assert SECURE_SCRIPT.exists()
    assert LEGACY_SCRIPT.exists(), "legacy local-identity.sh must stay preserved until verified"

    syntax = subprocess.run(["sh", "-n", str(SECURE_SCRIPT)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    src = SECURE_SCRIPT.read_text(encoding="utf-8")
    code = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("#", "echo ")))
    # Never pass secrets on argv, never disable auto-lock, never allow unattended access.
    forbidden = (
        ' -p "$',
        ' -P "$P12',
        " -P pass",
        ' -k "$KCPASS"',
        "-passout pass:",
        '-passout "pass:',
        "-passin pass:",
        "set-key-partition-list",
        " -A ",
        '> "$LEGACY_PASSFILE"',
        'cat "$LEGACY_PASSFILE"',
    )
    for bad in forbidden:
        assert bad not in code, f"forbidden insecure pattern found: {bad!r}"
    # Verify `security import` never receives `-P`.
    for line in code.splitlines():
        if line.strip().startswith("security import"):
            assert " -P" not in line, f"security import must not use -P: {line}"

    # Required security controls present.
    for required in (
        "create-keychain -P",
        "unlock-keychain -u",
        "set-keychain-settings -l -u -t",
        "-f pkcs12 -x -T /usr/bin/codesign",
        "umask 077",
        "chmod 700",
        "EXIT INT TERM",
    ):
        assert required in src, f"missing security control: {required!r}"


def test_dry_run_makes_no_changes_and_refuses_shared_keychains(tmp_path: Path) -> None:
    env, log = _make_env(tmp_path)
    res = subprocess.run(["sh", str(SECURE_SCRIPT), "--dry-run", "create"], env=env, capture_output=True, text=True)
    assert res.returncode == 0
    assert "dry-run: planned interactive steps" in res.stdout
    assert not log.exists()
    assert not (Path(env["HOME"]) / "Library" / "Keychains" / "freefall-signing.keychain-db").exists()

    for bad_kc in (
        "/Users/test/Library/Keychains/login.keychain-db",
        "/Library/Keychains/System.keychain",
    ):
        ref = subprocess.run(
            ["sh", str(SECURE_SCRIPT), "--keychain", bad_kc, "create"], env=env, capture_output=True, text=True
        )
        assert ref.returncode == 2
        assert "refusing to operate" in ref.stderr


def test_create_refuses_non_interactive_stdin(tmp_path: Path) -> None:
    env, log = _make_env(tmp_path)
    res = subprocess.run(
        ["sh", str(SECURE_SCRIPT), "create"],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 2
    assert "interactive terminal" in res.stderr
    assert not log.exists()


def test_create_interactive_uses_safe_flags_cleans_tmp_and_no_passfile(tmp_path: Path) -> None:
    import pty

    env, log = _make_env(tmp_path, openssl_version="LibreSSL 3.3.6")
    # Allocate a PTY so both stdin and stderr are genuine TTYs inside the sandboxed test.
    master, slave = pty.openpty()
    try:
        proc = subprocess.run(
            ["sh", str(SECURE_SCRIPT), "create"],
            env=env,
            stdin=slave,
            stdout=subprocess.PIPE,
            stderr=slave,
            close_fds=True,
        )
    finally:
        os.close(slave)
        os.close(master)

    assert proc.returncode == 0
    calls = log.read_text(encoding="utf-8")
    assert "openssl pkcs12 -export -inkey" in calls
    assert "-legacy" not in calls  # LibreSSL omits -legacy to avoid double prompting
    assert "-passout" not in calls
    assert "security create-keychain -P" in calls
    assert "security set-keychain-settings -l -u -t 300" in calls
    assert "security unlock-keychain -u" in calls
    assert "security import" in calls and "-f pkcs12 -x -T /usr/bin/codesign" in calls
    assert "set-key-partition-list" not in calls
    assert "security lock-keychain" in calls
    # No plaintext password file written, and temp dir cleaned up on exit.
    assert not (Path(env["HOME"]) / "Library" / "Application Support" / "Freefall" / "signing-keychain.pass").exists()
    assert list(Path(env["TMPDIR"]).iterdir()) == []


def test_create_openssl3_adds_legacy_and_failure_cleans_tmp(tmp_path: Path) -> None:
    import pty

    env, log = _make_env(tmp_path, openssl_version="OpenSSL 3.3.0", fail_openssl=False)
    master, slave = pty.openpty()
    try:
        ok = subprocess.run(
            ["sh", str(SECURE_SCRIPT), "create"],
            env=env,
            stdin=slave,
            stdout=subprocess.PIPE,
            stderr=slave,
            close_fds=True,
        )
    finally:
        os.close(slave)
        os.close(master)
    assert ok.returncode == 0
    assert "openssl pkcs12 -export -legacy" in log.read_text(encoding="utf-8")

    # Failure during openssl req must exit non-zero and still delete temp dir.
    env_fail, _ = _make_env(tmp_path / "fail", openssl_version="LibreSSL 3.3.6", fail_openssl=True)
    master2, slave2 = pty.openpty()
    try:
        fail = subprocess.run(
            ["sh", str(SECURE_SCRIPT), "create"],
            env=env_fail,
            stdin=slave2,
            stdout=subprocess.PIPE,
            stderr=slave2,
            close_fds=True,
        )
    finally:
        os.close(slave2)
        os.close(master2)
    assert fail.returncode != 0
    assert list(Path(env_fail["TMPDIR"]).iterdir()) == []


def test_status_warns_legacy_passfile_without_reading_and_refuses_overwrite(tmp_path: Path) -> None:
    env, _ = _make_env(tmp_path)
    legacy_dir = Path(env["HOME"]) / "Library" / "Application Support" / "Freefall"
    legacy_dir.mkdir(parents=True)
    legacy_file = legacy_dir / "signing-keychain.pass"
    legacy_file.write_text("TOP_SECRET_DO_NOT_LEAK\n", encoding="utf-8")

    st = subprocess.run(["sh", str(SECURE_SCRIPT), "status"], env=env, capture_output=True, text=True)
    assert st.returncode == 0
    assert "legacy plaintext password file detected" in st.stderr
    assert "TOP_SECRET_DO_NOT_LEAK" not in st.stdout + st.stderr

    kc = Path(env["HOME"]) / "Library" / "Keychains" / "freefall-signing.keychain-db"
    kc.parent.mkdir(parents=True)
    kc.write_text("existing", encoding="utf-8")
    ow = subprocess.run(["sh", str(SECURE_SCRIPT), "create"], env=env, capture_output=True, text=True)
    assert ow.returncode == 1
    assert "refusing to overwrite" in ow.stderr

    rv = subprocess.run(["sh", str(SECURE_SCRIPT), "revoke-instructions"], env=env, capture_output=True, text=True)
    assert rv.returncode == 0
    assert "security delete-keychain" in rv.stdout
    assert kc.exists()  # never deletes anything!
