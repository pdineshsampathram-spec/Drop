"""M2 typed macOS automation tools package (offline/mockable backends only)."""

from __future__ import annotations

from pathlib import Path

from ...safety.validators import DEFAULT_APPROVED_ROOTS
from ..contracts import AuthorizationAdapter
from ..registry import ToolRegistry
from .apps import (
    PROTECTED_HIDE_BUNDLE_IDS,
    PROTECTED_QUIT_BUNDLE_IDS,
    normalize_app_name,
    register_app_tools,
)
from .backends import (
    DEFAULT_DISCOVERY_LIMITATION,
    WINDOW_CATEGORIES,
    AppBackend,
    AppIdentity,
    FinderBackend,
    MockAppBackend,
    MockFinderBackend,
    MockWindowAXBackend,
    WindowAXBackend,
    WindowCategory,
    WindowDiscoveryReport,
    WindowInfo,
    format_process_key,
    format_window_id,
    group_windows_by_category,
)
from .browser import (
    M3_BROWSER_TOOL_IDS,
    SUPPORTED_BROWSERS,
    BrowserCommandOutcome,
    BrowserCommandRunner,
    BrowserPageSnapshot,
    DisabledBrowserCommandRunner,
    MockBrowserCommandRunner,
    execute_browser_search_slice,
    find_search_elements,
    project_element_table,
    register_browser_tools,
    validate_browser_url,
)
from .browser_wire import (
    WireSinkBrowserCommandRunner,
    extract_url_from_element_table,
)
from .documents import (
    MacOSPDFKitExtractor,
    PdfTextExtractor,
    SUPPORTED_DOCUMENT_EXTENSIONS,
    SUPPORTED_TEXT_EXTENSIONS,
    analyze_document_text,
    register_document_tools,
)
from .email_draft import (
    CREATE_DRAFT_APPLESCRIPT,
    VERIFY_DRAFT_APPLESCRIPT,
    AsyncioSubprocessRunner,
    EmailDraftBackend,
    EmailDraftVerifier,
    MailAppDraftBackend,
    SubprocessOutcome,
    SubprocessRunner,
    UnconfiguredEmailDraftBackend,
    diagnose_email_integrations,
    register_email_draft_tools,
)
from .files import DEFAULT_ORGANIZE_RULES, PlannedFileOp, register_file_io_tools, register_file_tools
from .finder import register_finder_tools
from .research import (
    DisabledWebFetchBackend,
    DisabledWebSearchBackend,
    DuckDuckGoHtmlSearchBackend,
    HttpxWebFetchBackend,
    SourceComparison,
    WebFetchBackend,
    WebFetchResponse,
    WebSearchBackend,
    compare_research_sources,
    extract_html_readable_text,
    register_research_tools,
)
from .window_classify import (
    DROP_COMPANION_BUNDLE_IDS,
    SelectionStatus,
    WindowClassification,
    WindowSelectionResult,
    classify_window_surface,
    classify_window_surface_detail,
    normalize_window_title,
    select_window,
)
from .windows import register_window_tools

M2_TOOL_IDS: tuple[str, ...] = (
    "app.activate",
    "app.hide",
    "app.launch",
    "app.list",
    "app.quit",
    "fs.create_folder",
    "fs.list_dir",
    "fs.move",
    "fs.organize",
    "fs.rename",
    "fs.reveal",
    "fs.search",
    "fs.stat",
    "window.focus",
    "window.list",
    "window.minimize",
    "window.move",
    "window.resize",
    "window.restore",
)

SPRINT1_TOOL_IDS: tuple[str, ...] = (
    "doc.extract_text",
    "email.create_draft",
    "fs.append_file",
    "fs.read_file",
    "fs.write_file",
    "web.fetch_page",
    "web.search",
)


def register_sprint1_tools(
    registry: ToolRegistry,
    *,
    approved_roots: tuple[Path, ...] = DEFAULT_APPROVED_ROOTS,
    search_backend: WebSearchBackend | None = None,
    fetch_backend: WebFetchBackend | None = None,
    pdf_extractor: PdfTextExtractor | None = None,
    email_backend: EmailDraftBackend | None = None,
) -> ToolRegistry:
    """Register Sprint 1 research, file I/O, document, and draft-only email tools.

    Does NOT alter `M2_TOOL_IDS` or `register_m2_tools()`.
    """
    register_file_io_tools(registry, approved_roots=approved_roots)
    register_document_tools(registry, approved_roots=approved_roots, pdf_extractor=pdf_extractor)
    register_research_tools(registry, search_backend=search_backend, fetch_backend=fetch_backend)
    register_email_draft_tools(registry, backend=email_backend, approved_roots=approved_roots)
    return registry


def register_m2_tools(
    registry: ToolRegistry,
    *,
    app_backend: AppBackend,
    window_backend: WindowAXBackend,
    finder_backend: FinderBackend,
    approved_roots: tuple[Path, ...] = DEFAULT_APPROVED_ROOTS,
) -> ToolRegistry:
    """Register all 19 M2 tools onto an existing `ToolRegistry`."""
    register_app_tools(registry, app_backend)
    register_window_tools(registry, window_backend)
    register_finder_tools(registry, finder_backend, approved_roots=approved_roots)
    register_file_tools(registry, approved_roots=approved_roots)
    return registry


def build_m2_registry(
    *,
    app_backend: AppBackend | None = None,
    window_backend: WindowAXBackend | None = None,
    finder_backend: FinderBackend | None = None,
    approved_roots: tuple[Path, ...] = DEFAULT_APPROVED_ROOTS,
    authorizer: AuthorizationAdapter | None = None,
) -> ToolRegistry:
    """Build a fresh M1 `ToolRegistry` populated with M2 tools (mock backends by default)."""
    reg = ToolRegistry(authorizer=authorizer)
    return register_m2_tools(
        reg,
        app_backend=app_backend if app_backend is not None else MockAppBackend(),
        window_backend=window_backend if window_backend is not None else MockWindowAXBackend(),
        finder_backend=finder_backend if finder_backend is not None else MockFinderBackend(),
        approved_roots=approved_roots,
    )


__all__ = [
    "AppBackend",
    "AppIdentity",
    "AsyncioSubprocessRunner",
    "BrowserCommandOutcome",
    "BrowserCommandRunner",
    "BrowserPageSnapshot",
    "CREATE_DRAFT_APPLESCRIPT",
    "DEFAULT_ORGANIZE_RULES",
    "DisabledBrowserCommandRunner",
    "DisabledWebFetchBackend",
    "DisabledWebSearchBackend",
    "DuckDuckGoHtmlSearchBackend",
    "EmailDraftBackend",
    "EmailDraftVerifier",
    "FinderBackend",
    "HttpxWebFetchBackend",
    "M2_TOOL_IDS",
    "M3_BROWSER_TOOL_IDS",
    "MacOSPDFKitExtractor",
    "MailAppDraftBackend",
    "MockAppBackend",
    "MockBrowserCommandRunner",
    "MockFinderBackend",
    "MockWindowAXBackend",
    "PROTECTED_HIDE_BUNDLE_IDS",
    "PROTECTED_QUIT_BUNDLE_IDS",
    "PdfTextExtractor",
    "PlannedFileOp",
    "SPRINT1_TOOL_IDS",
    "SUPPORTED_BROWSERS",
    "SUPPORTED_DOCUMENT_EXTENSIONS",
    "SUPPORTED_TEXT_EXTENSIONS",
    "DEFAULT_DISCOVERY_LIMITATION",
    "DROP_COMPANION_BUNDLE_IDS",
    "SelectionStatus",
    "SourceComparison",
    "SubprocessOutcome",
    "SubprocessRunner",
    "UnconfiguredEmailDraftBackend",
    "VERIFY_DRAFT_APPLESCRIPT",
    "WINDOW_CATEGORIES",
    "WebFetchBackend",
    "WebFetchResponse",
    "WebSearchBackend",
    "WireSinkBrowserCommandRunner",
    "analyze_document_text",
    "compare_research_sources",
    "diagnose_email_integrations",
    "execute_browser_search_slice",
    "extract_html_readable_text",
    "extract_url_from_element_table",
    "find_search_elements",
    "project_element_table",
    "register_browser_tools",
    "register_document_tools",
    "register_email_draft_tools",
    "register_file_io_tools",
    "register_research_tools",
    "register_sprint1_tools",
    "validate_browser_url",
    "WindowAXBackend",
    "WindowCategory",
    "WindowClassification",
    "WindowDiscoveryReport",
    "WindowInfo",
    "WindowSelectionResult",
    "build_m2_registry",
    "classify_window_surface",
    "classify_window_surface_detail",
    "format_process_key",
    "format_window_id",
    "group_windows_by_category",
    "normalize_app_name",
    "normalize_window_title",
    "register_app_tools",
    "register_file_tools",
    "register_finder_tools",
    "register_m2_tools",
    "register_window_tools",
    "select_window",
]
