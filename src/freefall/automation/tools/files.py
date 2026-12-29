"""Safe file-management tools (`fs.create_folder`, `fs.rename`, `fs.move`, `fs.organize`).

Guarantees:
- No permanent deletion tool is registered in M2 (Trash-first reserved for later).
- Every operation validates paths via `validators.validate_safe_path()` and names
  via `validators.validate_safe_rename_name()`.
- Every dry-run generates a structured preview showing source, destination,
  conflicts, overwrite risk, and warnings WITHOUT touching the filesystem.
- `fs.organize` validates the entire plan upfront and refuses partial/conflicting plans.
"""

from __future__ import annotations

import errno
import hashlib
import os
import shutil
import stat
import unicodedata
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...safety.validators import (
    DEFAULT_APPROVED_ROOTS,
    _check_path_components,
    validate_safe_path,
    validate_safe_rename_name,
)
from ..contracts import (
    ActionRequest,
    CancellationToken,
    ParamSpec,
    ToolSpec,
    VerificationResult,
)
from ..registry import ToolRegistry

_ACTING_MODES = frozenset({"dry-run", "background", "drive"})
SAFE_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {".md", ".txt", ".csv", ".tsv", ".json", ".yaml", ".yml"}
)
MAX_WRITE_FILE_BYTES = 262_144
MAX_APPEND_FILE_BYTES = 131_072
MAX_TOTAL_APPENDED_FILE_BYTES = 524_288
MAX_READ_FILE_BYTES = 262_144

DEFAULT_ORGANIZE_RULES: dict[str, str] = {
    ".pdf": "Documents",
    ".doc": "Documents",
    ".docx": "Documents",
    ".txt": "Documents",
    ".md": "Documents",
    ".rtf": "Documents",
    ".pages": "Documents",
    ".xls": "Spreadsheets",
    ".xlsx": "Spreadsheets",
    ".csv": "Spreadsheets",
    ".tsv": "Spreadsheets",
    ".numbers": "Spreadsheets",
    ".ppt": "Presentations",
    ".pptx": "Presentations",
    ".key": "Presentations",
    ".png": "Images",
    ".jpg": "Images",
    ".jpeg": "Images",
    ".gif": "Images",
    ".webp": "Images",
    ".heic": "Images",
    ".zip": "Archives",
    ".tar": "Archives",
    ".gz": "Archives",
    ".mp3": "Audio_Video",
    ".wav": "Audio_Video",
    ".m4a": "Audio_Video",
    ".mp4": "Audio_Video",
    ".mov": "Audio_Video",
}


@dataclass(frozen=True)
class PlannedFileOp:
    operation: str
    source: str
    destination: str
    conflict: bool
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "source": self.source,
            "destination": self.destination,
            "conflict": self.conflict,
            "overwrite": False,
            "warnings": list(self.warnings),
        }


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _is_same_or_descendant(candidate: Path, ancestor: Path) -> bool:
    c_parts = tuple(_nfc(p).lower() for p in candidate.resolve(strict=False).parts)
    a_parts = tuple(_nfc(p).lower() for p in ancestor.resolve(strict=False).parts)
    return len(c_parts) >= len(a_parts) and c_parts[: len(a_parts)] == a_parts


def _case_only_same_file(src: Path, dst: Path) -> bool:
    return (
        _nfc(str(src.parent)).lower() == _nfc(str(dst.parent)).lower()
        and _nfc(src.name).lower() == _nfc(dst.name).lower()
        and src.name != dst.name
    )


def _move_no_overwrite(src: Path, dst: Path) -> str:
    """Move `src` to `dst` without overwriting; handles cross-volume EXDEV safely."""
    if os.path.lexists(dst):
        raise FileExistsError(f"destination already exists: {dst}")
    try:
        os.rename(src, dst)
        return "rename"
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
    # Cross-volume copy to unique sibling temp, fsync, size-verify, atomic link/move, unlink src.
    tmp = dst.with_name(f".{dst.name}.drop-tmp-{os.getpid()}")
    try:
        if src.is_dir():
            shutil.copytree(src, tmp, symlinks=False)
            if os.path.lexists(dst):
                raise FileExistsError(f"destination already exists: {dst}")
            os.rename(tmp, dst)
            shutil.rmtree(src)
        else:
            src_size = src.stat().st_size
            with open(src, "rb") as rf, open(tmp, "xb") as wf:
                shutil.copyfileobj(rf, wf)
                wf.flush()
                os.fsync(wf.fileno())
            if tmp.stat().st_size != src_size:
                raise OSError(errno.EIO, "cross-volume copy size mismatch")
            os.link(tmp, dst)  # fails with EEXIST if dst appeared concurrently
            os.unlink(tmp)
            os.unlink(src)
        return "cross_volume_copy_move"
    except BaseException:
        if tmp.is_dir():
            shutil.rmtree(tmp, ignore_errors=True)
        elif os.path.lexists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise


def _plan_organize(
    source_dir: Path,
    roots: tuple[Path, ...],
    rules: dict[str, str],
) -> tuple[list[PlannedFileOp], list[str], list[str]]:
    """Build and validate a complete organize plan upfront without modifying anything."""
    errors: list[str] = []
    warnings: list[str] = []
    ops: list[PlannedFileOp] = []
    planned_dests_ci: set[str] = set()

    if validate_safe_path(str(source_dir), approved_roots=roots) is not None:
        return [], ["source directory is outside approved roots or unsafe"], []
    if not source_dir.exists() or not source_dir.is_dir():
        return [], ["source directory does not exist"], []

    norm_rules: dict[str, str] = {}
    for ext, folder in rules.items():
        e = _nfc(str(ext)).strip().lower()
        if not e.startswith("."):
            e = "." + e
        ferr = validate_safe_rename_name(str(folder))
        if ferr is not None:
            errors.append(f"invalid target folder name {folder!r}: {ferr}")
            continue
        norm_rules[e] = _nfc(str(folder)).strip()
    if errors:
        return [], errors, warnings

    with os.scandir(source_dir) as it:
        entries = sorted(it, key=lambda e: e.name.lower())

    for dirent in entries:
        p = Path(dirent.path)
        if _check_path_components(p) is not None or dirent.name.startswith("."):
            warnings.append(f"skipped protected/hidden entry: {dirent.name}")
            continue
        est = os.lstat(p)
        if stat.S_ISLNK(est.st_mode):
            warnings.append(f"skipped symlink: {dirent.name}")
            continue
        if stat.S_ISDIR(est.st_mode):
            continue
        if not stat.S_ISREG(est.st_mode):
            continue
        suffix = _nfc(p.suffix).lower()
        folder_name = norm_rules.get(suffix)
        if not folder_name:
            continue
        dest_dir = source_dir / folder_name
        dest_path = dest_dir / p.name
        if validate_safe_path(str(dest_path), approved_roots=roots) is not None:
            errors.append(f"unsafe destination for {p.name}")
            continue
        dest_ci = _nfc(str(dest_path)).lower()
        conflict = os.path.lexists(dest_path) or dest_ci in planned_dests_ci
        op_warnings: list[str] = []
        if conflict:
            op_warnings.append("destination conflict — will not overwrite")
            errors.append(f"destination conflict for {p.name} -> {folder_name}/{p.name}")
        planned_dests_ci.add(dest_ci)
        ops.append(
            PlannedFileOp(
                operation="move",
                source=str(p),
                destination=str(dest_path),
                conflict=conflict,
                warnings=tuple(op_warnings),
            )
        )
    return ops, errors, warnings


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_safe_text_extension(path: Path) -> str | None:
    suffix = _nfc(path.suffix).lower()
    if suffix not in SAFE_TEXT_EXTENSIONS:
        return f"file extension {suffix or '(none)'} is not in safe text allowlist"
    return None


def _read_regular_file_bytes(path: Path, *, max_bytes: int) -> tuple[bytes, os.stat_result]:
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        raise ValueError("symlink_rejected")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("not_a_regular_file")
    if st.st_size > max_bytes:
        raise ValueError("file_too_large")
    with open(path, "rb") as rf:
        data = rf.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("file_too_large")
    return data, st


class FileStateVerifier:
    def __init__(self, op: str) -> None:
        self._op = op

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
                code=str(raw_output.get("error_code") or "file_operation_failed"),
                message=str(raw_output.get("message") or f"{self._op} failed"),
                observed=raw_output,
            )
        if self._op == "create_folder":
            dst = Path(str(raw_output.get("destination") or ""))
            ok = dst.is_dir() and not dst.is_symlink()
            return VerificationResult(ok=ok, code="verified" if ok else "folder_missing", observed={"path": str(dst)})
        if self._op in ("write_file", "append_file"):
            dst = Path(str(raw_output.get("path") or ""))
            expected_sha = str(raw_output.get("sha256") or "")
            expected_size = int(raw_output.get("size_bytes") or 0)
            if not dst.exists() or os.path.islink(dst) or not dst.is_file():
                return VerificationResult(
                    ok=False,
                    code="file_missing_or_unsafe",
                    message="saved file is missing or not a regular file",
                    observed={"path": str(dst)},
                )
            try:
                data, st = _read_regular_file_bytes(dst, max_bytes=MAX_TOTAL_APPENDED_FILE_BYTES)
            except (OSError, ValueError) as exc:
                return VerificationResult(
                    ok=False,
                    code="readback_failed",
                    message=str(exc),
                    observed={"path": str(dst)},
                )
            actual_sha = _sha256_bytes(data)
            sha_ok = bool(expected_sha) and actual_sha == expected_sha
            size_ok = st.st_size == expected_size and len(data) == expected_size
            prefix_ok = True
            if self._op == "append_file":
                prev_size = int(raw_output.get("previous_size_bytes") or 0)
                prev_sha = str(raw_output.get("previous_sha256") or "")
                prefix_ok = len(data) >= prev_size and _sha256_bytes(data[:prev_size]) == prev_sha
            ok = sha_ok and size_ok and prefix_ok
            return VerificationResult(
                ok=ok,
                code="sha256_verified" if ok else "readback_mismatch",
                message="file read-back verified" if ok else "file read-back hash or size mismatch",
                observed={
                    "path": str(dst),
                    "size_bytes": len(data),
                    "sha256": actual_sha,
                    "prefix_preserved": prefix_ok if self._op == "append_file" else None,
                },
            )
        if self._op in ("rename", "move"):
            src = Path(str(raw_output.get("source") or ""))
            dst = Path(str(raw_output.get("destination") or ""))
            same_ci = _case_only_same_file(src, dst)
            ok = os.path.lexists(dst) and (same_ci or not os.path.lexists(src))
            return VerificationResult(
                ok=ok,
                code="verified" if ok else "move_state_mismatch",
                observed={"source_exists": os.path.lexists(src), "destination_exists": os.path.lexists(dst)},
            )
        if self._op == "organize":
            completed = raw_output.get("completed") or []
            bad = [item["destination"] for item in completed if not os.path.lexists(item["destination"])]
            ok = not bad and not raw_output.get("failed")
            return VerificationResult(
                ok=ok,
                code="verified" if ok else "organize_verification_failed",
                message="" if ok else f"missing destination(s): {len(bad)}",
                observed={"verified_count": len(completed) - len(bad), "missing": bad},
            )
        return VerificationResult(ok=False, code="unknown_op", message=self._op)


def register_file_tools(
    registry: ToolRegistry,
    *,
    approved_roots: tuple[Path, ...] = DEFAULT_APPROVED_ROOTS,
) -> None:
    """Register `fs.create_folder`, `fs.rename`, `fs.move`, and `fs.organize`."""
    roots = tuple(Path(r) for r in approved_roots)

    # ------------------------------------------------------- fs.create_folder
    def preview_create_folder(spec: ToolSpec, args: dict[str, Any]) -> str:
        parent = Path(os.path.expanduser(_nfc(args["parent"])))
        name = _nfc(args["name"])
        dest = parent / name
        warnings = []
        if validate_safe_path(str(parent), approved_roots=roots) is not None:
            warnings.append("parent path outside approved roots")
        if validate_safe_rename_name(name) is not None:
            warnings.append("invalid folder name")
        conflict = os.path.lexists(dest)
        if conflict:
            warnings.append("destination already exists")
        return (
            f"[dry-run] create_folder | source={str(parent)} | destination={str(dest)} | "
            f"conflict={conflict} | overwrite=False | warnings={warnings}"
        )

    async def handle_create_folder(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        perr = validate_safe_path(req.arguments["parent"], approved_roots=roots)
        if perr is not None:
            return {"ok": False, "error_code": "unsafe_path", "message": perr}
        nerr = validate_safe_rename_name(req.arguments["name"])
        if nerr is not None:
            return {"ok": False, "error_code": "invalid_name", "message": nerr}
        parent = Path(os.path.expanduser(_nfc(req.arguments["parent"])))
        if not parent.exists() or not parent.is_dir():
            return {"ok": False, "error_code": "parent_not_found", "message": "parent directory does not exist"}
        dest = parent / _nfc(req.arguments["name"])
        if os.path.lexists(dest):
            return {"ok": False, "error_code": "destination_exists", "message": "folder or file already exists"}
        token.check()
        dest.mkdir(exist_ok=False)
        return {"ok": True, "operation": "create_folder", "destination": str(dest)}

    registry.register(
        ToolSpec(
            tool_id="fs.create_folder",
            description="Create a new folder inside an approved directory without overwriting existing entries.",
            params=(
                ParamSpec("parent", "str", "Parent directory inside approved roots", max_len=1024),
                ParamSpec("name", "str", "New folder name", max_len=200),
            ),
            safety="reversible",
            allowed_modes=_ACTING_MODES,
            default_timeout_s=5.0,
            requires_verification=True,
        ),
        handle_create_folder,
        verifier=FileStateVerifier("create_folder"),
        preview_fn=preview_create_folder,
    )

    # -------------------------------------------------------------- fs.rename
    def preview_rename(spec: ToolSpec, args: dict[str, Any]) -> str:
        src = Path(os.path.expanduser(_nfc(args["path"])))
        new_name = _nfc(args["new_name"])
        dst = src.with_name(new_name)
        warnings = []
        if validate_safe_path(str(src), approved_roots=roots) is not None:
            warnings.append("source path unsafe or outside approved roots")
        if validate_safe_rename_name(new_name) is not None:
            warnings.append("invalid new_name")
        if src.suffix and _nfc(dst.suffix).lower() != _nfc(src.suffix).lower() and not args.get("change_extension"):
            warnings.append(f"extension mismatch ({src.suffix} -> {dst.suffix or 'none'})")
        conflict = os.path.lexists(dst) and not _case_only_same_file(src, dst)
        if conflict:
            warnings.append("destination conflict — overwrite refused")
        return (
            f"[dry-run] rename | source={str(src)} | destination={str(dst)} | "
            f"conflict={conflict} | overwrite=False | warnings={warnings}"
        )

    async def handle_rename(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        perr = validate_safe_path(req.arguments["path"], approved_roots=roots)
        if perr is not None:
            return {"ok": False, "error_code": "unsafe_path", "message": perr}
        nerr = validate_safe_rename_name(req.arguments["new_name"])
        if nerr is not None:
            return {"ok": False, "error_code": "invalid_name", "message": nerr}
        src = Path(os.path.expanduser(_nfc(req.arguments["path"])))
        if not os.path.lexists(src):
            return {"ok": False, "error_code": "not_found", "message": "source path does not exist"}
        if stat.S_ISLNK(os.lstat(src).st_mode):
            return {"ok": False, "error_code": "symlink_rejected", "message": "cannot rename symlink"}
        dst = src.with_name(_nfc(req.arguments["new_name"]))
        if src.is_file() and src.suffix and _nfc(dst.suffix).lower() != _nfc(src.suffix).lower():
            if not req.arguments["change_extension"]:
                return {
                    "ok": False,
                    "error_code": "extension_change_blocked",
                    "message": "file extension changed; set change_extension=True explicitly to allow",
                }
        if os.path.lexists(dst) and not _case_only_same_file(src, dst):
            return {"ok": False, "error_code": "destination_exists", "message": "destination already exists"}
        token.check()
        os.rename(src, dst)
        return {"ok": True, "operation": "rename", "source": str(src), "destination": str(dst)}

    registry.register(
        ToolSpec(
            tool_id="fs.rename",
            description="Rename a file or folder inside approved roots (preserves extension by default; no overwrite).",
            params=(
                ParamSpec("path", "str", "Existing file or folder inside approved roots", max_len=1024),
                ParamSpec("new_name", "str", "Safe target filename (Unicode supported)", max_len=200),
                ParamSpec(
                    "change_extension", "bool", "Explicitly allow changing extension", required=False, default=False
                ),
            ),
            safety="confirm_required",
            allowed_modes=_ACTING_MODES,
            default_timeout_s=5.0,
            requires_verification=True,
        ),
        handle_rename,
        verifier=FileStateVerifier("rename"),
        preview_fn=preview_rename,
    )

    # ---------------------------------------------------------------- fs.move
    def preview_move(spec: ToolSpec, args: dict[str, Any]) -> str:
        src = Path(os.path.expanduser(_nfc(args["source"])))
        dest_dir = Path(os.path.expanduser(_nfc(args["destination_dir"])))
        dst = dest_dir / src.name
        warnings = []
        if validate_safe_path(str(src), approved_roots=roots) is not None:
            warnings.append("source path unsafe or outside approved roots")
        if validate_safe_path(str(dest_dir), approved_roots=roots) is not None:
            warnings.append("destination directory unsafe or outside approved roots")
        if src.is_dir() and _is_same_or_descendant(dest_dir, src):
            warnings.append("cannot move directory into itself")
        conflict = os.path.lexists(dst)
        if conflict:
            warnings.append("destination conflict — overwrite refused")
        return (
            f"[dry-run] move | source={str(src)} | destination={str(dst)} | "
            f"conflict={conflict} | overwrite=False | warnings={warnings}"
        )

    async def handle_move(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        serr = validate_safe_path(req.arguments["source"], approved_roots=roots)
        if serr is not None:
            return {"ok": False, "error_code": "unsafe_source", "message": serr}
        derr = validate_safe_path(req.arguments["destination_dir"], approved_roots=roots)
        if derr is not None:
            return {"ok": False, "error_code": "unsafe_destination", "message": derr}
        src = Path(os.path.expanduser(_nfc(req.arguments["source"])))
        dest_dir = Path(os.path.expanduser(_nfc(req.arguments["destination_dir"])))
        if not os.path.lexists(src):
            return {"ok": False, "error_code": "source_not_found", "message": "source does not exist"}
        if stat.S_ISLNK(os.lstat(src).st_mode):
            return {"ok": False, "error_code": "symlink_rejected", "message": "cannot move symlink"}
        if not dest_dir.exists() or not dest_dir.is_dir():
            return {"ok": False, "error_code": "destination_dir_not_found", "message": "destination_dir does not exist"}
        if src.is_dir() and _is_same_or_descendant(dest_dir, src):
            return {"ok": False, "error_code": "move_into_self", "message": "cannot move directory into itself"}
        dst = dest_dir / src.name
        if os.path.lexists(dst):
            return {"ok": False, "error_code": "destination_exists", "message": "destination already exists"}
        token.check()
        method = _move_no_overwrite(src, dst)
        return {
            "ok": True,
            "operation": "move",
            "source": str(src),
            "destination": str(dst),
            "method": method,
        }

    registry.register(
        ToolSpec(
            tool_id="fs.move",
            description="Move a file or folder into an approved destination directory (no overwrite, cross-volume safe).",
            params=(
                ParamSpec("source", "str", "Existing source path inside approved roots", max_len=1024),
                ParamSpec(
                    "destination_dir", "str", "Existing destination directory inside approved roots", max_len=1024
                ),
            ),
            safety="confirm_required",
            allowed_modes=_ACTING_MODES,
            default_timeout_s=15.0,
            requires_verification=True,
        ),
        handle_move,
        verifier=FileStateVerifier("move"),
        preview_fn=preview_move,
    )

    # ------------------------------------------------------------ fs.organize
    def preview_organize(spec: ToolSpec, args: dict[str, Any]) -> str:
        src_dir = Path(os.path.expanduser(_nfc(args["source_dir"])))
        rules = args.get("rules") or DEFAULT_ORGANIZE_RULES
        ops, errs, warns = _plan_organize(src_dir, roots, rules)
        lines = [
            f"[dry-run] organize | source_dir={str(src_dir)} | planned_ops={len(ops)} | "
            f"conflicts={len(errs)} | overwrite=False | warnings={warns + errs}"
        ]
        for op in ops[:25]:
            lines.append(
                f"  - move {Path(op.source).name} -> {Path(op.destination).parent.name}/{Path(op.destination).name}"
                + (" [CONFLICT]" if op.conflict else "")
            )
        if len(ops) > 25:
            lines.append(f"  ... ({len(ops) - 25} more)")
        return "\n".join(lines)

    async def handle_organize(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        src_dir = Path(os.path.expanduser(_nfc(req.arguments["source_dir"])))
        rules = req.arguments["rules"] if req.arguments["rules"] else DEFAULT_ORGANIZE_RULES
        ops, errs, warns = _plan_organize(src_dir, roots, rules)
        if errs:
            return {
                "ok": False,
                "error_code": "organize_plan_invalid",
                "message": "; ".join(errs[:5]),
                "errors": errs,
                "warnings": warns,
                "planned": [o.to_dict() for o in ops],
            }
        completed: list[dict[str, Any]] = []
        failed: list[dict[str, Any]] = []
        for op in ops:
            token.check()
            src = Path(op.source)
            dst = Path(op.destination)
            try:
                dst.parent.mkdir(parents=False, exist_ok=True)
                method = _move_no_overwrite(src, dst)
                completed.append({**op.to_dict(), "method": method})
            except Exception as exc:
                failed.append({**op.to_dict(), "error": type(exc).__name__})
        return {
            "ok": not failed,
            "operation": "organize",
            "completed": completed,
            "failed": failed,
            "warnings": warns,
            "error_code": "partial_failure" if failed else "",
        }

    registry.register(
        ToolSpec(
            tool_id="fs.organize",
            description="Organize top-level files in an approved folder using a fully pre-validated non-destructive plan.",
            params=(
                ParamSpec("source_dir", "str", "Folder to organize inside approved roots", max_len=1024),
                ParamSpec(
                    "rules", "dict", "Optional extension -> subfolder mapping", required=False, default={}, max_len=64
                ),
            ),
            safety="confirm_required",
            allowed_modes=_ACTING_MODES,
            default_timeout_s=30.0,
            requires_verification=True,
        ),
        handle_organize,
        verifier=FileStateVerifier("organize"),
        preview_fn=preview_organize,
    )


def register_file_io_tools(
    registry: ToolRegistry,
    *,
    approved_roots: tuple[Path, ...] = DEFAULT_APPROVED_ROOTS,
) -> None:
    """Register Sprint 1 scoped file I/O tools (`fs.read_file`, `fs.write_file`, `fs.append_file`).

    Kept separate from `register_file_tools()` so `M2_TOOL_IDS` stays strictly at 19 tools.
    """
    from ..contracts import ALL_MODES

    roots = tuple(Path(r) for r in approved_roots)

    # ------------------------------------------------------------ fs.read_file
    def preview_read_file(spec: ToolSpec, args: dict[str, Any]) -> str:
        target = Path(os.path.expanduser(_nfc(args["path"])))
        warnings = []
        if validate_safe_path(str(target), approved_roots=roots) is not None:
            warnings.append("path outside approved roots or unsafe")
        ext_err = _check_safe_text_extension(target)
        if ext_err is not None:
            warnings.append(ext_err)
        return f"[dry-run] read_file | path={str(target)} | max_bytes={args.get('max_bytes', 65536)} | warnings={warnings}"

    async def handle_read_file(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        perr = validate_safe_path(req.arguments["path"], approved_roots=roots)
        if perr is not None:
            return {"ok": False, "error_code": "unsafe_path", "message": perr}
        target = Path(os.path.expanduser(_nfc(req.arguments["path"])))
        ext_err = _check_safe_text_extension(target)
        if ext_err is not None:
            return {"ok": False, "error_code": "extension_not_allowed", "message": ext_err}
        if not os.path.lexists(target):
            return {"ok": False, "error_code": "not_found", "message": "file does not exist"}
        try:
            st = os.lstat(target)
        except PermissionError:
            return {"ok": False, "error_code": "permission_denied", "message": "cannot stat file"}
        if stat.S_ISLNK(st.st_mode):
            return {"ok": False, "error_code": "symlink_rejected", "message": "cannot read symlink"}
        if not stat.S_ISREG(st.st_mode):
            return {"ok": False, "error_code": "not_a_regular_file", "message": "path is not a regular file"}
        max_bytes = int(req.arguments["max_bytes"])
        try:
            with open(target, "rb") as rf:
                raw = rf.read(max_bytes + 1)
        except PermissionError:
            return {"ok": False, "error_code": "permission_denied", "message": "cannot read file"}
        truncated = len(raw) > max_bytes
        if truncated:
            raw = raw[:max_bytes]
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return {"ok": False, "error_code": "binary_or_invalid_utf8", "message": "file is not valid UTF-8 text"}
        full_sha = ""
        if not truncated:
            full_sha = _sha256_bytes(raw)
        elif st.st_size <= MAX_TOTAL_APPENDED_FILE_BYTES:
            try:
                full_data, _ = _read_regular_file_bytes(target, max_bytes=MAX_TOTAL_APPENDED_FILE_BYTES)
                full_sha = _sha256_bytes(full_data)
            except (OSError, ValueError):
                full_sha = ""
        return {
            "ok": True,
            "operation": "read_file",
            "path": str(target),
            "content": text,
            "size_bytes": int(st.st_size),
            "bytes_read": len(raw),
            "truncated": truncated,
            "sha256": full_sha,
            "line_count": len(text.splitlines()),
        }

    registry.register(
        ToolSpec(
            tool_id="fs.read_file",
            description="Read a bounded UTF-8 text or Markdown file inside approved roots (no secrets/symlinks).",
            params=(
                ParamSpec("path", "str", "File path inside approved roots", max_len=1024),
                ParamSpec(
                    "max_bytes",
                    "int",
                    "Maximum bytes to read",
                    required=False,
                    default=65536,
                    min_value=1,
                    max_value=MAX_READ_FILE_BYTES,
                ),
            ),
            safety="read_only",
            allowed_modes=ALL_MODES,
            default_timeout_s=5.0,
        ),
        handle_read_file,
        preview_fn=preview_read_file,
    )

    # ----------------------------------------------------------- fs.write_file
    def preview_write_file(spec: ToolSpec, args: dict[str, Any]) -> str:
        target = Path(os.path.expanduser(_nfc(args["path"])))
        warnings = []
        if validate_safe_path(str(target), approved_roots=roots) is not None:
            warnings.append("path outside approved roots or unsafe")
        if validate_safe_rename_name(target.name) is not None:
            warnings.append("unsafe filename")
        ext_err = _check_safe_text_extension(target)
        if ext_err is not None:
            warnings.append(ext_err)
        exists = os.path.lexists(target)
        overwrite = bool(args.get("overwrite", False))
        if exists and not overwrite:
            warnings.append("file already exists — overwrite refused")
        size = len(str(args.get("content", "")).encode("utf-8"))
        return (
            f"[dry-run] write_file | path={str(target)} | bytes={size} | "
            f"exists={exists} | overwrite={overwrite} | warnings={warnings}"
        )

    async def handle_write_file(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        perr = validate_safe_path(req.arguments["path"], approved_roots=roots)
        if perr is not None:
            return {"ok": False, "error_code": "unsafe_path", "message": perr}
        target = Path(os.path.expanduser(_nfc(req.arguments["path"])))
        nerr = validate_safe_rename_name(target.name)
        if nerr is not None:
            return {"ok": False, "error_code": "invalid_name", "message": nerr}
        ext_err = _check_safe_text_extension(target)
        if ext_err is not None:
            return {"ok": False, "error_code": "extension_not_allowed", "message": ext_err}
        content = req.arguments["content"]
        payload = content.encode("utf-8")
        if len(payload) > MAX_WRITE_FILE_BYTES:
            return {
                "ok": False,
                "error_code": "file_too_large",
                "message": f"content exceeds {MAX_WRITE_FILE_BYTES} bytes",
            }
        overwrite = bool(req.arguments["overwrite"])
        create_parents = bool(req.arguments["create_parents"])
        parent = target.parent
        parent_err = validate_safe_path(str(parent), approved_roots=roots)
        if parent_err is not None:
            return {"ok": False, "error_code": "unsafe_path", "message": parent_err}
        if not parent.exists():
            if not create_parents:
                return {"ok": False, "error_code": "parent_not_found", "message": "parent directory does not exist"}
            parent.mkdir(parents=True, exist_ok=True)
        elif not parent.is_dir() or os.path.islink(parent):
            return {"ok": False, "error_code": "unsafe_path", "message": "parent is not a regular directory"}

        existed = os.path.lexists(target)
        if existed:
            st = os.lstat(target)
            if stat.S_ISLNK(st.st_mode):
                return {"ok": False, "error_code": "symlink_rejected", "message": "cannot overwrite symlink"}
            if not stat.S_ISREG(st.st_mode):
                return {"ok": False, "error_code": "not_a_regular_file", "message": "target is not a regular file"}
            if not overwrite:
                return {"ok": False, "error_code": "destination_exists", "message": "file already exists"}

        token.check()
        tmp = target.with_name(f".{target.name}.drop-tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
        try:
            with open(tmp, "xb") as wf:
                wf.write(payload)
                wf.flush()
                os.fsync(wf.fileno())
            if overwrite:
                os.replace(tmp, target)
            else:
                try:
                    os.link(tmp, target)
                except FileExistsError:
                    return {"ok": False, "error_code": "destination_exists", "message": "file already exists"}
                finally:
                    if os.path.lexists(tmp):
                        os.unlink(tmp)
        except BaseException:
            if os.path.lexists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            raise

        return {
            "ok": True,
            "operation": "write_file",
            "path": str(target),
            "size_bytes": len(payload),
            "sha256": _sha256_bytes(payload),
            "overwritten": existed and overwrite,
            "line_count": len(content.splitlines()),
        }

    registry.register(
        ToolSpec(
            tool_id="fs.write_file",
            description="Atomically write a safe UTF-8 text/Markdown/URLs file inside approved roots with read-back verification.",
            params=(
                ParamSpec("path", "str", "Target file path inside approved roots", max_len=1024),
                ParamSpec("content", "str", "UTF-8 text content to write", max_len=MAX_WRITE_FILE_BYTES),
                ParamSpec("overwrite", "bool", "Explicitly allow overwriting an existing regular file", required=False, default=False),
                ParamSpec("create_parents", "bool", "Create missing parent folders inside approved roots", required=False, default=False),
            ),
            safety="confirm_required",
            allowed_modes=_ACTING_MODES,
            default_timeout_s=10.0,
            requires_verification=True,
        ),
        handle_write_file,
        verifier=FileStateVerifier("write_file"),
        preview_fn=preview_write_file,
    )

    # ---------------------------------------------------------- fs.append_file
    def preview_append_file(spec: ToolSpec, args: dict[str, Any]) -> str:
        target = Path(os.path.expanduser(_nfc(args["path"])))
        warnings = []
        if validate_safe_path(str(target), approved_roots=roots) is not None:
            warnings.append("path outside approved roots or unsafe")
        ext_err = _check_safe_text_extension(target)
        if ext_err is not None:
            warnings.append(ext_err)
        if not os.path.lexists(target):
            warnings.append("target file does not exist")
        size = len(str(args.get("content", "")).encode("utf-8"))
        return f"[dry-run] append_file | path={str(target)} | append_bytes={size} | preserve_existing=True | warnings={warnings}"

    async def handle_append_file(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        perr = validate_safe_path(req.arguments["path"], approved_roots=roots)
        if perr is not None:
            return {"ok": False, "error_code": "unsafe_path", "message": perr}
        target = Path(os.path.expanduser(_nfc(req.arguments["path"])))
        ext_err = _check_safe_text_extension(target)
        if ext_err is not None:
            return {"ok": False, "error_code": "extension_not_allowed", "message": ext_err}
        if not os.path.lexists(target):
            return {"ok": False, "error_code": "not_found", "message": "target file does not exist"}
        try:
            existing, _ = _read_regular_file_bytes(target, max_bytes=MAX_TOTAL_APPENDED_FILE_BYTES)
        except ValueError as exc:
            return {"ok": False, "error_code": str(exc), "message": str(exc).replace("_", " ")}
        try:
            existing.decode("utf-8")
        except UnicodeDecodeError:
            return {"ok": False, "error_code": "binary_or_invalid_utf8", "message": "target file is not valid UTF-8"}
        addition_text = req.arguments["content"]
        ensure_nl = bool(req.arguments["ensure_newline"])
        prefix_sep = b"\n" if (ensure_nl and existing and not existing.endswith(b"\n")) else b""
        addition_bytes = addition_text.encode("utf-8")
        if len(addition_bytes) > MAX_APPEND_FILE_BYTES:
            return {
                "ok": False,
                "error_code": "file_too_large",
                "message": f"append content exceeds {MAX_APPEND_FILE_BYTES} bytes",
            }
        combined = existing + prefix_sep + addition_bytes
        if len(combined) > MAX_TOTAL_APPENDED_FILE_BYTES:
            return {
                "ok": False,
                "error_code": "file_too_large",
                "message": f"combined file size exceeds {MAX_TOTAL_APPENDED_FILE_BYTES} bytes",
            }
        token.check()
        tmp = target.with_name(f".{target.name}.drop-tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
        try:
            with open(tmp, "xb") as wf:
                wf.write(combined)
                wf.flush()
                os.fsync(wf.fileno())
            os.replace(tmp, target)
        except BaseException:
            if os.path.lexists(tmp):
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            raise

        return {
            "ok": True,
            "operation": "append_file",
            "path": str(target),
            "previous_size_bytes": len(existing),
            "previous_sha256": _sha256_bytes(existing),
            "appended_bytes": len(prefix_sep) + len(addition_bytes),
            "size_bytes": len(combined),
            "sha256": _sha256_bytes(combined),
        }

    registry.register(
        ToolSpec(
            tool_id="fs.append_file",
            description="Atomically append UTF-8 text to an existing approved file while verifying prior bytes remain intact.",
            params=(
                ParamSpec("path", "str", "Existing file path inside approved roots", max_len=1024),
                ParamSpec("content", "str", "UTF-8 text to append", max_len=MAX_APPEND_FILE_BYTES),
                ParamSpec("ensure_newline", "bool", "Insert newline separator if missing", required=False, default=True),
            ),
            safety="confirm_required",
            allowed_modes=_ACTING_MODES,
            default_timeout_s=10.0,
            requires_verification=True,
        ),
        handle_append_file,
        verifier=FileStateVerifier("append_file"),
        preview_fn=preview_append_file,
    )
