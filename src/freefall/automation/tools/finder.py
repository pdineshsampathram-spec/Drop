"""Finder and read-only filesystem tools (`fs.list_dir`, `fs.stat`, `fs.search`, `fs.reveal`).

Strictly enforces `validators.validate_safe_path()` against explicit approved
roots, never reads file contents or secrets, never follows symlink escapes, and
bounds search depth/count/time with cooperative cancellation.
"""

from __future__ import annotations

import os
import stat
import unicodedata
from pathlib import Path
from typing import Any

from ...safety.validators import (
    DEFAULT_APPROVED_ROOTS,
    _check_path_components,
    validate_safe_path,
)
from ..contracts import (
    ALL_MODES,
    ActionRequest,
    CancellationToken,
    ParamSpec,
    ToolSpec,
    VerificationResult,
)
from ..registry import ToolRegistry
from .backends import FinderBackend

_ACTING_MODES = frozenset({"dry-run", "background", "drive"})


def _is_sensitive_entry(path: Path) -> bool:
    return _check_path_components(path) is not None


def _entry_meta(path: Path, st: os.stat_result) -> dict[str, Any]:
    return {
        "name": path.name,
        "path": str(path),
        "is_dir": stat.S_ISDIR(st.st_mode),
        "is_file": stat.S_ISREG(st.st_mode),
        "is_symlink": stat.S_ISLNK(st.st_mode),
        "is_hidden": path.name.startswith("."),
        "size_bytes": int(st.st_size),
        "modified_ts": float(st.st_mtime),
    }


def _check_safe(raw_path: str, roots: tuple[Path, ...]) -> tuple[Path | None, str | None]:
    err = validate_safe_path(raw_path, approved_roots=roots)
    if err is not None:
        return None, err
    return Path(os.path.expanduser(unicodedata.normalize("NFC", raw_path))), None


class FinderRevealVerifier:
    def __init__(self, finder: FinderBackend) -> None:
        self._finder = finder

    async def verify(
        self,
        request: ActionRequest,
        raw_output: dict[str, Any],
        token: CancellationToken,
    ) -> VerificationResult:
        token.check()
        if not raw_output.get("ok"):
            return VerificationResult(
                ok=False,
                code=str(raw_output.get("error_code") or "reveal_failed"),
                message=str(raw_output.get("message") or "Finder reveal failed"),
            )
        target = str(raw_output.get("path") or "")
        ok = bool(target) and await self._finder.was_revealed(target)
        return VerificationResult(
            ok=ok,
            code="verified" if ok else "reveal_unconfirmed",
            message="path revealed in Finder" if ok else "Finder did not confirm reveal",
            observed={"path": target, "revealed": ok},
        )


def register_finder_tools(
    registry: ToolRegistry,
    finder: FinderBackend,
    *,
    approved_roots: tuple[Path, ...] = DEFAULT_APPROVED_ROOTS,
) -> None:
    """Register `fs.list_dir`, `fs.stat`, `fs.search`, and `fs.reveal`."""
    roots = tuple(Path(r) for r in approved_roots)

    def _fs_preview(spec: ToolSpec, args: dict[str, Any]) -> str:
        target = args.get("path") or args.get("root") or ""
        return f"[dry-run] {spec.tool_id} path={target!r}"

    # fs.list_dir
    async def handle_list_dir(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        target, err = _check_safe(req.arguments["path"], roots)
        if target is None:
            return {"ok": False, "error_code": "unsafe_path", "message": err or "path refused"}
        try:
            st = os.lstat(target)
        except FileNotFoundError:
            return {"ok": False, "error_code": "not_found", "message": "directory does not exist"}
        except PermissionError:
            return {"ok": False, "error_code": "permission_denied", "message": "cannot read directory"}
        if stat.S_ISLNK(st.st_mode):
            return {"ok": False, "error_code": "symlink_rejected", "message": "direct symlink rejected"}
        if not stat.S_ISDIR(st.st_mode):
            return {"ok": False, "error_code": "not_a_directory", "message": "path is not a directory"}

        include_hidden = bool(req.arguments["include_hidden"])
        max_entries = int(req.arguments["max_entries"])
        entries: list[dict[str, Any]] = []
        skipped_sensitive = 0
        truncated = False
        try:
            with os.scandir(target) as it:
                for dirent in sorted(it, key=lambda e: e.name.lower()):
                    token.check()
                    p = Path(dirent.path)
                    if _is_sensitive_entry(p):
                        skipped_sensitive += 1
                        continue
                    if not include_hidden and dirent.name.startswith("."):
                        continue
                    est = os.lstat(p)
                    if stat.S_ISLNK(est.st_mode):
                        skipped_sensitive += 1
                        continue
                    if len(entries) >= max_entries:
                        truncated = True
                        break
                    entries.append(_entry_meta(p, est))
        except PermissionError:
            return {"ok": False, "error_code": "permission_denied", "message": "cannot scan directory"}
        return {
            "ok": True,
            "path": str(target),
            "entries": entries,
            "count": len(entries),
            "skipped_sensitive": skipped_sensitive,
            "truncated": truncated,
        }

    registry.register(
        ToolSpec(
            tool_id="fs.list_dir",
            description="List directory entries inside approved roots (never exposes secrets or symlinks).",
            params=(
                ParamSpec("path", "str", "Absolute or ~/ directory path inside approved roots", max_len=1024),
                ParamSpec("include_hidden", "bool", "Include non-secret dotfiles", required=False, default=False),
                ParamSpec(
                    "max_entries",
                    "int",
                    "Maximum entries returned",
                    required=False,
                    default=100,
                    min_value=1,
                    max_value=200,
                ),
            ),
            safety="read_only",
            allowed_modes=ALL_MODES,
            default_timeout_s=5.0,
        ),
        handle_list_dir,
        preview_fn=_fs_preview,
    )

    # fs.stat
    async def handle_stat(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        target, err = _check_safe(req.arguments["path"], roots)
        if target is None:
            return {"ok": False, "error_code": "unsafe_path", "message": err or "path refused"}
        try:
            st = os.lstat(target)
        except FileNotFoundError:
            return {"ok": False, "error_code": "not_found", "message": "path does not exist"}
        except PermissionError:
            return {"ok": False, "error_code": "permission_denied", "message": "cannot stat path"}
        if stat.S_ISLNK(st.st_mode):
            return {"ok": False, "error_code": "symlink_rejected", "message": "direct symlink rejected"}
        return {"ok": True, "stat": _entry_meta(target, st)}

    registry.register(
        ToolSpec(
            tool_id="fs.stat",
            description="Read safe file or folder metadata without reading file contents.",
            params=(ParamSpec("path", "str", "Absolute or ~/ path inside approved roots", max_len=1024),),
            safety="read_only",
            allowed_modes=ALL_MODES,
            default_timeout_s=5.0,
        ),
        handle_stat,
        preview_fn=_fs_preview,
    )

    # fs.search
    async def handle_search(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        root_dir, err = _check_safe(req.arguments["root"], roots)
        if root_dir is None:
            return {"ok": False, "error_code": "unsafe_path", "message": err or "root refused"}
        if not root_dir.exists() or not root_dir.is_dir():
            return {"ok": False, "error_code": "not_found", "message": "search root directory not found"}

        query = unicodedata.normalize("NFC", req.arguments["query"]).strip().lower()
        ext = unicodedata.normalize("NFC", req.arguments["extension"]).strip().lower()
        if ext and not ext.startswith("."):
            ext = "." + ext
        include_hidden = bool(req.arguments["include_hidden"])
        max_results = int(req.arguments["max_results"])
        max_scanned = int(req.arguments["max_scanned"])

        matches: list[dict[str, Any]] = []
        scanned = 0
        truncated = False
        stack: list[tuple[Path, int]] = [(root_dir, 0)]
        max_depth = int(req.arguments["max_depth"])

        while stack and not truncated:
            token.check()
            current, depth = stack.pop()
            if depth > max_depth:
                continue
            try:
                with os.scandir(current) as it:
                    children = sorted(it, key=lambda e: e.name.lower())
            except OSError:
                continue
            for dirent in children:
                token.check()
                scanned += 1
                if scanned > max_scanned:
                    truncated = True
                    break
                p = Path(dirent.path)
                if _is_sensitive_entry(p):
                    continue
                if not include_hidden and dirent.name.startswith("."):
                    continue
                try:
                    est = os.lstat(p)
                except OSError:
                    continue
                if stat.S_ISLNK(est.st_mode):
                    continue
                if stat.S_ISDIR(est.st_mode):
                    if depth < max_depth:
                        stack.append((p, depth + 1))
                name_low = unicodedata.normalize("NFC", dirent.name).lower()
                if query and query not in name_low:
                    continue
                if ext and not name_low.endswith(ext):
                    continue
                matches.append(_entry_meta(p, est))
                if len(matches) >= max_results:
                    truncated = True
                    break

        return {
            "ok": True,
            "root": str(root_dir),
            "matches": matches,
            "count": len(matches),
            "scanned": scanned,
            "truncated": truncated,
        }

    registry.register(
        ToolSpec(
            tool_id="fs.search",
            description="Search filenames inside an approved root with bounded depth, scan, and result limits.",
            params=(
                ParamSpec("root", "str", "Search root directory inside approved roots", max_len=1024),
                ParamSpec(
                    "query", "str", "Optional case-insensitive substring", required=False, default="", max_len=128
                ),
                ParamSpec(
                    "extension", "str", "Optional extension filter (e.g. .pdf)", required=False, default="", max_len=24
                ),
                ParamSpec("include_hidden", "bool", "Include non-secret dotfiles", required=False, default=False),
                ParamSpec(
                    "max_results", "int", "Max matching entries", required=False, default=25, min_value=1, max_value=100
                ),
                ParamSpec(
                    "max_scanned",
                    "int",
                    "Max entries scanned",
                    required=False,
                    default=1000,
                    min_value=1,
                    max_value=2000,
                ),
                ParamSpec(
                    "max_depth", "int", "Max directory depth", required=False, default=4, min_value=0, max_value=8
                ),
            ),
            safety="read_only",
            allowed_modes=ALL_MODES,
            default_timeout_s=8.0,
        ),
        handle_search,
        preview_fn=_fs_preview,
    )

    # fs.reveal
    async def handle_reveal(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        target, err = _check_safe(req.arguments["path"], roots)
        if target is None:
            return {"ok": False, "error_code": "unsafe_path", "message": err or "path refused"}
        if not os.path.lexists(target):
            return {"ok": False, "error_code": "not_found", "message": "path does not exist"}
        if stat.S_ISLNK(os.lstat(target).st_mode):
            return {"ok": False, "error_code": "symlink_rejected", "message": "direct symlink rejected"}
        token.check()
        res = await finder.reveal(str(target))
        token.check()
        return {"ok": bool(res.get("revealed")), "path": str(target)}

    registry.register(
        ToolSpec(
            tool_id="fs.reveal",
            description="Reveal an approved file or folder in Finder without reading or modifying it.",
            params=(ParamSpec("path", "str", "Absolute or ~/ path inside approved roots", max_len=1024),),
            safety="reversible",
            allowed_modes=_ACTING_MODES,
            default_timeout_s=5.0,
            requires_verification=True,
        ),
        handle_reveal,
        verifier=FinderRevealVerifier(finder),
        preview_fn=_fs_preview,
    )
