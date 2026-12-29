"""One agent acts on this computer at a time.

A run that moves the pointer or types (CLI `run --live`, and any app or
`connect` session outside Dry-run and Guide) holds an exclusive lock on a
file at a fixed path in the user's home, whatever `data_dir` says. Another
run that would act while it is held refuses to start: two agents typing into
the same screen fight over it, and a model that types a Freefall command into
a terminal (public #63) cannot start a second agent behind the first one's
back, however the command was typed (in pieces, from shell history, through
an alias).

The lock is flock on macOS and Linux and msvcrt.locking on Windows. Both
belong to the open file, so a run that crashes or is killed lets go at once,
and two sessions in one brain exclude each other like two processes do.
"""

from __future__ import annotations

import errno
import os
import stat
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

try:
    import fcntl
except ImportError:  # Windows: msvcrt.locking below instead
    fcntl = None
try:
    import msvcrt
except ImportError:  # macOS and Linux: fcntl.flock above
    msvcrt = None

FILE_NAME = "acting.lock"
MESSAGE = (
    "Another Freefall agent is acting on this computer. Stop it first (Esc twice, or Stop in the app), then try again."
)


class AgentActing(ValueError):
    """Another run holds the acting lock. A ValueError, so the control
    endpoint and MCP callers get its message, not "control request failed"."""

    def __init__(self, message: str = MESSAGE):
        super().__init__(message)


class LockUnavailable(AgentActing):
    """The lock file cannot be created or opened (a read-only home folder):
    the run refuses, since it could not tell whether another one acts."""

    def __init__(self, exc: OSError):
        why = exc.strerror or type(exc).__name__
        super().__init__(
            f"Freefall cannot create its acting lock ({why}), so it will not act. "
            "Check that your home folder is writable, then try again."
        )


def lock_path() -> Path:
    """Fixed per user: a run cannot pick another lock with --data-dir."""
    return Path.home() / ".freefall" / FILE_NAME


def _has_control_or_null(raw: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw)


def _check_parent_safety(path: Path) -> None:
    """Reject symlinks and unsafe ownership/permissions along lock path parents."""
    raw = str(path)
    if not raw or _has_control_or_null(raw):
        raise OSError(errno.EINVAL, "invalid lock path")
    if not path.name or path.name in (".", ".."):
        raise OSError(errno.EINVAL, "invalid lock file name")
    parent = path.parent
    home = Path.home()
    try:
        rel_parts = parent.relative_to(home).parts
    except ValueError:
        rel_parts = ()
    if rel_parts:
        cur = home
        for part in rel_parts:
            cur = cur / part
            if os.path.lexists(cur) and stat.S_ISLNK(os.lstat(cur).st_mode):
                raise OSError(errno.ELOOP, "symlink in lock directory ancestor")
    if os.path.lexists(parent):
        pst = os.lstat(parent)
        if stat.S_ISLNK(pst.st_mode):
            raise OSError(errno.ELOOP, "lock directory is a symlink")
        if not stat.S_ISDIR(pst.st_mode):
            raise OSError(errno.ENOTDIR, "lock parent is not a directory")
        if hasattr(os, "getuid") and pst.st_uid != os.getuid():
            raise OSError(errno.EACCES, "lock directory not owned by current user")
        if (pst.st_mode & 0o022) != 0:
            raise OSError(errno.EACCES, "lock directory is group- or world-writable")
    else:
        ancestor = parent
        missing: list[Path] = []
        while not os.path.lexists(ancestor):
            missing.append(ancestor)
            if ancestor.parent == ancestor:
                raise OSError(errno.ENOENT, "lock directory root missing")
            ancestor = ancestor.parent
        ast = os.lstat(ancestor)
        if stat.S_ISLNK(ast.st_mode):
            raise OSError(errno.ELOOP, "symlink in lock ancestor")
        if not stat.S_ISDIR(ast.st_mode):
            raise OSError(errno.ENOTDIR, "lock ancestor is not a directory")
        for directory in reversed(missing):
            os.mkdir(directory, 0o700)
            os.chmod(directory, 0o700)
    if os.path.lexists(path) and stat.S_ISLNK(os.lstat(path).st_mode):
        raise OSError(errno.ELOOP, "lock file is a symlink")


def _try_lock(fd: int) -> bool:
    if fcntl is not None:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True
    if msvcrt is not None:
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    return True  # no lock call on this system


@contextmanager
def acting() -> Iterator[None]:
    """Hold the acting lock for the block; AgentActing at once if another run
    holds it, LockUnavailable if the lock file cannot be opened safely."""
    path = lock_path()
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        if fcntl is not None:
            _check_parent_safety(path)
        else:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(path, flags, 0o600)
        if fcntl is not None:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                os.close(fd)
                raise OSError(errno.EINVAL, "lock target is not a regular file")
            if hasattr(os, "getuid") and st.st_uid != os.getuid():
                os.close(fd)
                raise OSError(errno.EACCES, "lock file not owned by current user")
            if st.st_nlink != 1:
                os.close(fd)
                raise OSError(errno.EMLINK, "lock file has multiple hard links")
            if (st.st_mode & 0o077) != 0:
                os.close(fd)
                raise OSError(errno.EACCES, "lock file permissions are too open")
    except OSError as exc:
        raise LockUnavailable(exc) from None
    try:
        if not _try_lock(fd):
            raise AgentActing()
        try:
            if fcntl is not None:
                payload = f"pid={os.getpid()}\nacquired_at={time.time():.3f}\n".encode("utf-8")
                os.lseek(fd, 0, os.SEEK_SET)
                os.ftruncate(fd, 0)
                os.write(fd, payload)
            yield
        finally:
            if fcntl is None and msvcrt is not None:
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    finally:
        os.close(fd)  # closing releases a flock
