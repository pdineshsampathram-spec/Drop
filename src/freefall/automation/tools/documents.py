"""Local, read-only document intelligence tool (`doc.extract_text`).

Supports:
- Plain/structured text (`.md`, `.txt`, `.csv`, `.tsv`, `.json`, `.yaml`, `.yml`).
- `.docx` via Python stdlib `zipfile` + `xml.etree.ElementTree` with zip-bomb and DTD guards.
- `.pdf` via macOS native `PDFKit.framework` (PyObjC `objc.loadBundle`) when available,
  or an injectable `PdfTextExtractor`.

Guarantees:
- Strictly read-only: preserves original documents and records `original_sha256` + `original_size_bytes`.
- Enforces `validators.validate_safe_path()` against approved roots and rejects symlinks/secrets.
- Fails honestly for encrypted PDFs, scanned/image-only PDFs (no OCR), corrupt DOCX, or missing backends.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Protocol
from xml.etree import ElementTree as ET

from ...safety.validators import DEFAULT_APPROVED_ROOTS, validate_safe_path
from ..contracts import ALL_MODES, ActionRequest, CancellationToken, ParamSpec, ToolSpec
from ..registry import ToolRegistry

SUPPORTED_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {".md", ".txt", ".csv", ".tsv", ".json", ".yaml", ".yml"}
)
SUPPORTED_DOCUMENT_EXTENSIONS: frozenset[str] = SUPPORTED_TEXT_EXTENSIONS | frozenset({".docx", ".pdf"})

MAX_DOCUMENT_BYTES = 20 * 1024 * 1024
MAX_DOCX_ENTRIES = 200
MAX_DOCX_XML_BYTES = 10 * 1024 * 1024
MAX_DOCX_TOTAL_UNCOMPRESSED = 25 * 1024 * 1024

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_DC_NS = "{http://purl.org/dc/elements/1.1/}"
_URL_RE = re.compile(r"https://[^\s<>\")'\]]+")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{2,}")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "you", "your", "can", "will", "all",
        "into", "about", "more", "than", "when", "what", "which", "who", "how",
        "its", "also", "use", "using", "used", "one", "two", "may", "our", "out",
        "they", "their", "them", "been", "over", "such", "only", "new", "some",
    }
)


class PdfTextExtractor(Protocol):
    """Pluggable local PDF text extractor (mockable for offline tests)."""

    name: str

    def is_available(self) -> bool: ...

    def extract(self, path: Path, *, max_pages: int, max_chars: int) -> dict[str, Any]: ...


class MacOSPDFKitExtractor:
    """Native macOS `PDFKit.framework` text extractor loaded lazily via PyObjC."""

    name = "macos_pdfkit"

    def __init__(self) -> None:
        self._loaded: bool | None = None
        self._pdf_document_cls: Any = None
        self._nsurl_cls: Any = None

    def _ensure_loaded(self) -> bool:
        if self._loaded is not None:
            return self._loaded
        fw_path = "/System/Library/Frameworks/PDFKit.framework"
        if not os.path.exists(fw_path):
            self._loaded = False
            return False
        try:
            import objc
            from Foundation import NSURL

            ns: dict[str, Any] = {}
            objc.loadBundle("PDFKit", ns, bundle_path=fw_path, scan_classes=False)
            pdf_cls = ns.get("PDFDocument") or objc.lookUpClass("PDFDocument")
            if pdf_cls is None:
                self._loaded = False
                return False
            self._pdf_document_cls = pdf_cls
            self._nsurl_cls = NSURL
            self._loaded = True
            return True
        except Exception:
            self._loaded = False
            return False

    def is_available(self) -> bool:
        return self._ensure_loaded()

    def extract(self, path: Path, *, max_pages: int, max_chars: int) -> dict[str, Any]:
        if not self._ensure_loaded():
            return {
                "ok": False,
                "error_code": "pdf_backend_unavailable",
                "message": "macOS PDFKit.framework could not be loaded",
            }
        url = self._nsurl_cls.fileURLWithPath_(str(path))
        doc = self._pdf_document_cls.alloc().initWithURL_(url)
        if doc is None:
            return {
                "ok": False,
                "error_code": "pdf_unreadable",
                "message": "PDFKit could not open the PDF document",
            }
        try:
            locked = bool(doc.isLocked())
        except Exception:
            locked = False
        try:
            encrypted = bool(doc.isEncrypted())
        except Exception:
            encrypted = False
        if locked:
            return {
                "ok": False,
                "error_code": "pdf_encrypted",
                "message": "PDF document is password-locked and cannot be extracted locally",
            }
        page_count = int(doc.pageCount())
        pages_to_read = min(page_count, max_pages)
        chunks: list[str] = []
        total = 0
        truncated = page_count > max_pages
        for idx in range(pages_to_read):
            page = doc.pageAtIndex_(idx)
            if page is None:
                continue
            page_text = str(page.string() or "").strip()
            if not page_text:
                continue
            remaining = max_chars - total
            if remaining <= 0:
                truncated = True
                break
            if len(page_text) > remaining:
                chunks.append(page_text[:remaining])
                total += remaining
                truncated = True
                break
            chunks.append(page_text)
            total += len(page_text)
        text = "\n\n".join(chunks).strip()
        if not text:
            return {
                "ok": False,
                "error_code": "pdf_no_extractable_text",
                "message": "PDF has no selectable text layer (scanned/image-only PDF requires OCR, which is not installed)",
                "page_count": page_count,
                "encrypted": encrypted,
            }
        return {
            "ok": True,
            "backend": self.name,
            "text": text,
            "page_count": page_count,
            "pages_read": pages_to_read,
            "encrypted": encrypted,
            "truncated": truncated,
        }


def _sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with open(path, "rb") as rf:
        while True:
            chunk = rf.read(65536)
            if not chunk:
                break
            total += len(chunk)
            h.update(chunk)
    return h.hexdigest(), total


def _has_unsafe_xml_decl(raw: bytes) -> bool:
    head = raw[:4096].upper()
    return b"<!DOCTYPE" in head or b"<!ENTITY" in head


def _extract_docx_local(path: Path, *, max_chars: int) -> dict[str, Any]:
    if not zipfile.is_zipfile(path):
        return {"ok": False, "error_code": "corrupt_docx", "message": "file is not a valid DOCX/ZIP archive"}
    try:
        with zipfile.ZipFile(path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > MAX_DOCX_ENTRIES:
                return {
                    "ok": False,
                    "error_code": "unsafe_zip_archive",
                    "message": "DOCX archive exceeds safe entry limit",
                }
            total_uncompressed = sum(max(0, int(i.file_size)) for i in infos)
            if total_uncompressed > MAX_DOCX_TOTAL_UNCOMPRESSED:
                return {
                    "ok": False,
                    "error_code": "unsafe_zip_archive",
                    "message": "DOCX archive exceeds safe uncompressed size limit",
                }
            names = {i.filename for i in infos}
            if "word/document.xml" not in names:
                return {
                    "ok": False,
                    "error_code": "missing_document_xml",
                    "message": "DOCX archive is missing word/document.xml",
                }
            doc_info = zf.getinfo("word/document.xml")
            if doc_info.file_size > MAX_DOCX_XML_BYTES:
                return {
                    "ok": False,
                    "error_code": "unsafe_zip_archive",
                    "message": "word/document.xml exceeds safe size limit",
                }
            with zf.open("word/document.xml", "r") as mf:
                raw_doc = mf.read(MAX_DOCX_XML_BYTES + 1)
            if len(raw_doc) > MAX_DOCX_XML_BYTES:
                return {
                    "ok": False,
                    "error_code": "unsafe_zip_archive",
                    "message": "word/document.xml decompressed size exceeded limit",
                }
            if _has_unsafe_xml_decl(raw_doc):
                return {
                    "ok": False,
                    "error_code": "unsafe_zip_archive",
                    "message": "DOCX XML contains disallowed DOCTYPE or ENTITY declaration",
                }
            root = ET.fromstring(raw_doc)

            title = ""
            if "docProps/core.xml" in names:
                core_info = zf.getinfo("docProps/core.xml")
                if core_info.file_size <= 256_000:
                    with zf.open("docProps/core.xml", "r") as cf:
                        raw_core = cf.read(256_001)
                    if len(raw_core) <= 256_000 and not _has_unsafe_xml_decl(raw_core):
                        try:
                            core_root = ET.fromstring(raw_core)
                            t_el = core_root.find(f".//{_DC_NS}title")
                            if t_el is not None and t_el.text:
                                title = t_el.text.strip()[:200]
                        except ET.ParseError:
                            title = ""
    except (zipfile.BadZipFile, zipfile.LargeZipFile, ET.ParseError, OSError):
        return {"ok": False, "error_code": "corrupt_docx", "message": "failed to parse DOCX document"}

    paragraphs: list[str] = []
    headings: list[str] = []
    for p_el in root.iter(f"{_W_NS}p"):
        parts: list[str] = []
        for elem in p_el.iter():
            tag = elem.tag
            if tag == f"{_W_NS}t" and elem.text:
                parts.append(elem.text)
            elif tag == f"{_W_NS}tab":
                parts.append("\t")
            elif tag in (f"{_W_NS}br", f"{_W_NS}cr"):
                parts.append("\n")
        line = "".join(parts).strip()
        if not line:
            continue
        p_style = p_el.find(f".//{_W_NS}pStyle")
        style_val = p_style.attrib.get(f"{_W_NS}val", "") if p_style is not None else ""
        if style_val.lower().startswith("heading") or style_val.lower() == "title":
            headings.append(line[:160])
        paragraphs.append(line)

    full_text = "\n\n".join(paragraphs)
    truncated = len(full_text) > max_chars
    text = full_text[:max_chars] if truncated else full_text
    return {
        "ok": True,
        "backend": "stdlib_zip_xml",
        "title": title,
        "text": text,
        "paragraph_count": len(paragraphs),
        "headings": headings[:20],
        "truncated": truncated,
    }


def analyze_document_text(text: str, *, max_summary_chars: int = 600, max_terms: int = 12) -> dict[str, Any]:
    """Deterministic local document structure & keyword analysis (no LLM calls)."""
    lines = text.splitlines()
    headings: list[str] = []
    bullet_count = 0
    for raw in lines:
        s = raw.strip()
        if s.startswith("#"):
            headings.append(s.lstrip("#").strip()[:160])
        elif s.startswith(("- ", "* ", "• ")):
            bullet_count += 1
    urls = sorted(set(_URL_RE.findall(text)))
    words = [w.lower() for w in _WORD_RE.findall(text) if w.lower() not in _STOPWORDS]
    top_terms = [term for term, _ in Counter(words).most_common(max_terms)]
    compact = " ".join(text.split())
    return {
        "char_count": len(text),
        "word_count": len(text.split()),
        "line_count": len(lines),
        "bullet_count": bullet_count,
        "headings": headings[:20],
        "url_count": len(urls),
        "urls": urls[:30],
        "top_terms": top_terms,
        "excerpt": compact[:max_summary_chars],
    }


def register_document_tools(
    registry: ToolRegistry,
    *,
    approved_roots: tuple[Path, ...] = DEFAULT_APPROVED_ROOTS,
    pdf_extractor: PdfTextExtractor | None = None,
) -> None:
    """Register `doc.extract_text` for safe, local, read-only PDF/DOCX/text extraction."""
    roots = tuple(Path(r) for r in approved_roots)
    pdf_backend: PdfTextExtractor = pdf_extractor if pdf_extractor is not None else MacOSPDFKitExtractor()

    def preview_extract(spec: ToolSpec, args: dict[str, Any]) -> str:
        target = Path(os.path.expanduser(unicodedata.normalize("NFC", args["path"])))
        warnings = []
        if validate_safe_path(str(target), approved_roots=roots) is not None:
            warnings.append("path outside approved roots or unsafe")
        if target.suffix.lower() not in SUPPORTED_DOCUMENT_EXTENSIONS:
            warnings.append(f"unsupported extension {target.suffix.lower() or '(none)'}")
        return f"[dry-run] doc.extract_text | path={str(target)} | read_only=True | warnings={warnings}"

    async def handle_extract(req: ActionRequest, token: CancellationToken) -> dict[str, Any]:
        token.check()
        perr = validate_safe_path(req.arguments["path"], approved_roots=roots)
        if perr is not None:
            return {"ok": False, "error_code": "unsafe_path", "message": perr}
        target = Path(os.path.expanduser(unicodedata.normalize("NFC", req.arguments["path"])))
        if not os.path.lexists(target):
            return {"ok": False, "error_code": "not_found", "message": "document does not exist"}
        try:
            st = os.lstat(target)
        except PermissionError:
            return {"ok": False, "error_code": "permission_denied", "message": "cannot stat document"}
        if stat.S_ISLNK(st.st_mode):
            return {"ok": False, "error_code": "symlink_rejected", "message": "cannot read symlink document"}
        if not stat.S_ISREG(st.st_mode):
            return {"ok": False, "error_code": "not_a_regular_file", "message": "path is not a regular file"}
        if st.st_size > MAX_DOCUMENT_BYTES:
            return {
                "ok": False,
                "error_code": "file_too_large",
                "message": f"document exceeds {MAX_DOCUMENT_BYTES} bytes",
            }
        ext = unicodedata.normalize("NFC", target.suffix).lower()
        if ext not in SUPPORTED_DOCUMENT_EXTENSIONS:
            return {
                "ok": False,
                "error_code": "unsupported_document_format",
                "message": f"unsupported document extension {ext or '(none)'}",
            }

        orig_sha, orig_size = _sha256_file(target)
        max_chars = int(req.arguments["max_chars"])
        max_pages = int(req.arguments["max_pages"])
        token.check()

        if ext in SUPPORTED_TEXT_EXTENSIONS:
            with open(target, "rb") as rf:
                raw = rf.read(min(MAX_DOCUMENT_BYTES, max_chars * 4 + 1024))
            try:
                decoded = raw.decode("utf-8")
            except UnicodeDecodeError:
                return {"ok": False, "error_code": "binary_or_invalid_utf8", "message": "text file is not valid UTF-8"}
            truncated = len(decoded) > max_chars or orig_size > len(raw)
            res: dict[str, Any] = {
                "ok": True,
                "backend": "stdlib_utf8",
                "text": decoded[:max_chars],
                "truncated": truncated,
            }
        elif ext == ".docx":
            res = _extract_docx_local(target, max_chars=max_chars)
        else:
            res = pdf_backend.extract(target, max_pages=max_pages, max_chars=max_chars)

        token.check()
        if not res.get("ok"):
            return {
                **res,
                "path": str(target),
                "format": ext.lstrip("."),
                "original_sha256": orig_sha,
                "original_size_bytes": orig_size,
            }

        text = str(res.get("text") or "")
        analysis = analyze_document_text(text)
        headings = res.get("headings") or analysis["headings"]
        return {
            "ok": True,
            "path": str(target),
            "format": ext.lstrip("."),
            "backend": str(res.get("backend") or "local"),
            "title": str(res.get("title") or ""),
            "text": text,
            "char_count": analysis["char_count"],
            "word_count": analysis["word_count"],
            "line_count": analysis["line_count"],
            "paragraph_count": res.get("paragraph_count"),
            "page_count": res.get("page_count"),
            "pages_read": res.get("pages_read"),
            "encrypted": res.get("encrypted", False),
            "truncated": bool(res.get("truncated")),
            "headings": headings,
            "top_terms": analysis["top_terms"],
            "urls": analysis["urls"],
            "excerpt": analysis["excerpt"],
            "original_sha256": orig_sha,
            "original_size_bytes": orig_size,
            "original_preserved": True,
        }

    registry.register(
        ToolSpec(
            tool_id="doc.extract_text",
            description="Locally extract and analyze text from PDF, DOCX, or UTF-8 text documents inside approved roots (read-only).",
            params=(
                ParamSpec("path", "str", "Document path inside approved roots", max_len=1024),
                ParamSpec("max_chars", "int", "Maximum extracted characters", required=False, default=50000, min_value=100, max_value=200000),
                ParamSpec("max_pages", "int", "Maximum PDF pages to read", required=False, default=50, min_value=1, max_value=200),
            ),
            safety="read_only",
            allowed_modes=ALL_MODES,
            default_timeout_s=20.0,
        ),
        handle_extract,
        preview_fn=preview_extract,
    )


__all__ = [
    "MacOSPDFKitExtractor",
    "PdfTextExtractor",
    "SUPPORTED_DOCUMENT_EXTENSIONS",
    "SUPPORTED_TEXT_EXTENSIONS",
    "analyze_document_text",
    "register_document_tools",
]
