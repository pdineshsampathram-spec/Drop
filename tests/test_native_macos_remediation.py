"""Comprehensive offline regression tests for native macOS window discovery remediation.

Strictly offline:
- Uses synthetic Python/ObjC-like collection objects, fake AX/workspace handles,
  and in-memory registries only.
- Zero real macOS Accessibility, NSWorkspace, Finder, API, mic, or permission calls.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from freefall.automation import (
    ActionError,
    ActionRequest,
    ActionResult,
    AuthorizationContext,
    CancellationToken,
    ToolRegistry,
)
from freefall.automation.feedback import (
    format_action_feedback,
    format_preview_summary,
    format_proposal_feedback,
)
from freefall.automation.tools import (
    AppIdentity,
    MockAppBackend,
    MockWindowAXBackend,
    WindowInfo,
    build_m2_registry,
    normalize_app_name,
    register_app_tools,
    register_window_tools,
)
from freefall.automation.tools.apps import AppStateVerifier
from freefall.automation.tools.backends import MockFinderBackend
from freefall.automation.tools.native_macos import (
    NativeMacAppBackend,
    NativeMacFinderBackend,
    NativeMacWindowAXBackend,
    _coerce_ax_window_list,
)
from freefall.automation.voice_map import VoiceCommandProposal

_BG_AUTH = AuthorizationContext(mode="background", dry_run=False, permissions=frozenset({"accessibility"}))


# ============================================================ Synthetic ObjC collections


class _NSArrayLike:
    """Iterable sequence without being a Python list or tuple."""

    def __init__(self, items):
        self._items = list(items)

    def __iter__(self):
        return iter(self._items)


class _CFArrayLike:
    """Objective-C count()/objectAtIndex_() interface without __iter__."""

    def __init__(self, items):
        self._items = list(items)

    def count(self):
        return len(self._items)

    def objectAtIndex_(self, idx):
        return self._items[idx]


class _IndexedOnlySeq:
    """Custom __len__/__getitem__ without __iter__ or ObjC selectors."""

    def __init__(self, items):
        self._items = list(items)

    def __len__(self):
        return len(self._items)

    def __getitem__(self, idx):
        return self._items[idx]


class _NSDictLike:
    """Mapping-like ObjC proxy that iterates keys (must be rejected)."""

    def __init__(self, mapping):
        self._m = dict(mapping)

    def objectForKey_(self, key):
        return self._m.get(key)

    def __iter__(self):
        return iter(self._m)


class _BadIterCollection:
    def __iter__(self):
        raise RuntimeError("sensitive internal bridge detail")


class _BadCountCFArray:
    def count(self):
        return 2

    def objectAtIndex_(self, idx):
        raise RuntimeError("secret handle boom")


class _InvalidCountCFArray:
    def __init__(self, value):
        self._v = value

    def count(self):
        return self._v

    def objectAtIndex_(self, idx):
        return None


class _InvalidLenSeq:
    def __init__(self, value):
        self._v = value

    def __len__(self):
        return self._v

    def __getitem__(self, idx):
        return None


class _RaisingLenSeq:
    def __len__(self):
        raise ValueError("bad length")

    def __getitem__(self, idx):
        return None


class _ScriptableAX:
    kAXValueCGPointType = "point"
    kAXValueCGSizeType = "size"

    def __init__(self, app_results, *, create_raises=None, settable=True, value_get=None, raw_override=None):
        # app_results: pid -> (err, val) | Exception
        self._app_results = app_results
        self._create_raises = create_raises or {}
        self._settable = settable
        self._value_get = value_get
        self._raw_override = raw_override or {}
        self.mutations: list[tuple[str, str]] = []

    def AXUIElementCreateApplication(self, pid: int):
        if pid in self._create_raises:
            raise self._create_raises[pid]
        return {"__pid__": pid}

    def AXUIElementCopyAttributeValue(self, elem, attr, _unused):
        if "__pid__" in elem and attr == "AXWindows":
            pid = elem["__pid__"]
            if pid in self._raw_override:
                return self._raw_override[pid]
            res = self._app_results[pid]
            if isinstance(res, Exception):
                raise res
            return res
        if attr in elem:
            v = elem[attr]
            if isinstance(v, Exception):
                raise v
            if isinstance(v, tuple) and len(v) == 2 and isinstance(v[0], int) and v[0] < 0:
                return v
            if isinstance(v, tuple) and len(v) == 2 and v[0] == 0:
                return v
            return 0, v
        return -25212, None

    def AXUIElementIsAttributeSettable(self, elem, attr, _unused):
        if isinstance(self._settable, Exception):
            raise self._settable
        return 0, elem.get(f"settable_{attr}", self._settable)

    def AXValueGetValue(self, val, val_type, _unused):
        if self._value_get is not None:
            return self._value_get(val, val_type)
        if val is None:
            return False, None
        return True, SimpleNamespace(**val)

    def AXValueCreate(self, val_type, pair):
        return {"x": pair[0], "y": pair[1]} if val_type == "point" else {"width": pair[0], "height": pair[1]}

    def AXUIElementSetAttributeValue(self, elem, attr, val):
        self.mutations.append(("set", attr))
        elem[attr] = val
        return 0

    def AXUIElementPerformAction(self, elem, action):
        self.mutations.append(("action", action))
        return 0


def _win(title: str, x=10, y=20, w=800, h=600, **extra):
    d = {
        "AXTitle": title,
        "AXPosition": {"x": x, "y": y},
        "AXSize": {"width": w, "height": h},
        "AXMain": False,
        "AXFocused": False,
        "AXMinimized": False,
        "AXFullScreen": False,
    }
    d.update(extra)
    return d


def _app(
    bundle_id: str, name: str, pid: int, *, policy: str = "regular", running: bool = True, protected: bool = False
):
    return AppIdentity(
        bundle_id=bundle_id,
        display_name=name,
        pid=pid if running else None,
        running=running,
        protected=protected,
        activation_policy=policy,
    )


# ============================================================ 1. Collection Handling


def test_ax_collection_coercion_valid_empty_rejected_and_errors():
    h1, h2 = _win("First"), _win("Second")

    # Python list & tuple preserve order and exact element identity
    for coll in ([h1, h2], (h1, h2), _NSArrayLike([h1, h2]), _CFArrayLike([h1, h2]), _IndexedOnlySeq([h1, h2])):
        ok, items, code, reason = _coerce_ax_window_list(coll)
        assert ok is True and code == "" and reason == ""
        assert len(items) == 2 and items[0] is h1 and items[1] is h2

    # Empty valid collections succeed cleanly
    for empty in ([], (), _NSArrayLike([]), _CFArrayLike([]), _IndexedOnlySeq([])):
        ok, items, code, reason = _coerce_ax_window_list(empty)
        assert ok is True and items == [] and code == "" and reason == ""

    # Rejected non-window-list values
    for bad in (
        None,
        "win",
        b"win",
        bytearray(b"w"),
        {"a": 1},
        _NSDictLike({"a": 1}),
        {1, 2},
        42,
        3.14,
        True,
        object(),
    ):
        ok, items, code, _ = _coerce_ax_window_list(bad)
        assert ok is False and items == [] and code == "ax_malformed_windows"

    # Invalid count / __len__
    for bad_c in (_InvalidCountCFArray(-1), _InvalidCountCFArray(True), _InvalidLenSeq(True), _InvalidLenSeq(-2)):
        ok, items, code, _ = _coerce_ax_window_list(bad_c)
        assert ok is False and items == [] and code == "ax_malformed_windows"

    # Iteration / indexing exceptions sanitized (no sensitive strings leaked)
    for err_coll in (_BadIterCollection(), _BadCountCFArray(), _RaisingLenSeq()):
        ok, items, code, reason = _coerce_ax_window_list(err_coll)
        assert ok is False and items == [] and code == "ax_collection_error"
        assert "sensitive" not in reason and "secret" not in reason


def test_list_windows_accepts_nsarray_cfarray_preserves_handles_and_numeric_order():
    async def go():
        wins_12 = [_win(f"W{i}", x=i) for i in range(12)]
        ax = _ScriptableAX(
            {
                101: (0, _NSArrayLike(wins_12)),
                102: (0, _CFArrayLike([_win("CF0"), _win("CF1")])),
                103: (0, _NSArrayLike([])),
            }
        )
        apps = [
            _app("com.example.Iter", "Iter", 101),
            _app("com.example.CF", "CF", 102),
            _app("com.example.Empty", "Empty", 103),
            _app("com.example.Stopped", "Stopped", 104, running=False),
        ]
        backend = NativeMacWindowAXBackend(enabled=True, ax=ax, trusted_fn=lambda: True, running_apps_fn=lambda: apps)
        report = await backend.list_windows_report()

        assert report.error_code == ""
        assert report.apps_checked == 3
        assert report.apps_accessible == 2
        assert report.apps_zero_windows == 1
        assert report.apps_unavailable == 0
        assert report.partial is False
        assert report.accessible_window_count == 14
        assert report.unavailable_window_count == 0
        assert [w["bundle_id"] for w in report.zero_window_apps] == ["com.example.Empty"]

        # Order preserved numerically (W0..W11, NOT W0, W1, W10, W11, W2!)
        iter_wins = [w for w in report.windows if w.bundle_id == "com.example.Iter"]
        assert [w.title for w in iter_wins] == [f"W{i}" for i in range(12)]
        # Underlying handle identity preserved in _element_refs
        assert backend._element_refs["com.example.Iter:101:11"][2] is wins_12[11]
        assert backend._element_refs["com.example.CF:102:0"][2]["AXTitle"] == "CF0"

        # bundle_id filter works
        filtered = await backend.list_windows_report(bundle_id="com.example.CF")
        assert filtered.apps_checked == 1 and len(filtered.windows) == 2

    asyncio.run(go())


# ============================================================ 2. Exact AX Error Codes & Placeholders


@pytest.mark.parametrize(
    ("ax_err", "expected_code", "expected_name", "expected_status", "perm_blocked"),
    [
        (-25205, "ax_attribute_unsupported", "kAXErrorAttributeUnsupported", "not_available", False),
        (-25212, "ax_no_value", "kAXErrorNoValue", "not_available", False),
        (-25211, "ax_api_disabled", "kAXErrorAPIDisabled", "not_available", True),
        (-25202, "ax_invalid_ui_element", "kAXErrorInvalidUIElement", "not_available", False),
        (-25204, "ax_cannot_complete", "kAXErrorCannotComplete", "not_available", False),
        (-29999, "ax_error", "kAXErrorUnknown(-29999)", "not_available", False),
    ],
)
def test_exact_ax_error_code_survives_retrieval_classification_and_serialization(
    ax_err, expected_code, expected_name, expected_status, perm_blocked
):
    async def go():
        ax = _ScriptableAX({201: (ax_err, None)})
        apps = [_app("com.example.One", "One", 201)]
        backend = NativeMacWindowAXBackend(enabled=True, ax=ax, trusted_fn=lambda: True, running_apps_fn=lambda: apps)
        reg = ToolRegistry()
        register_window_tools(reg, backend)

        res = await reg.dispatch(ActionRequest("window.list", auth=_BG_AUTH))
        assert res.status == expected_status
        assert res.output["ok"] is False
        assert res.output["accessible_count"] == 0
        assert res.output["unavailable_count"] == 1
        assert res.output["permission_blocked"] is perm_blocked
        assert res.output["error_code"] == ("ax_api_disabled" if perm_blocked else "ax_windows_unavailable")

        # Placeholder metadata must be strictly non-actionable and preserve exact AX error code
        ph = res.output["windows"][0]
        assert ph["ax_available"] is False
        assert ph["movable"] is False
        assert ph["resizable"] is False
        assert ph["focused"] is False
        assert ph["minimized"] is False
        assert (ph["x"], ph["y"], ph["width"], ph["height"]) == (0, 0, 0, 0)
        assert ph["error_code"] == expected_code
        assert ph["ax_error_code"] == ax_err
        assert expected_name in ph["error_reason"]

        # App error record preserves exact code/name
        ae = res.output["app_errors"][0]
        assert ae["error_code"] == expected_code
        assert ae["ax_error_code"] == ax_err
        assert ae["error_name"] == expected_name

        # Placeholder MUST NEVER be accepted by any mutation tool or stored in _element_refs
        assert ph["window_id"] not in backend._element_refs
        for tool_id, extra in (
            ("window.focus", {}),
            ("window.minimize", {}),
            ("window.restore", {}),
            ("window.move", {"x": 5, "y": 5}),
            ("window.resize", {"width": 400, "height": 300}),
        ):
            mr = await reg.dispatch(ActionRequest(tool_id, {"window_id": ph["window_id"], **extra}, auth=_BG_AUTH))
            assert mr.status == "not_available" and mr.error.code == "ax_unavailable"
        assert ax.mutations == []

    asyncio.run(go())


def test_ax_malformed_results_exceptions_and_geometry_failures():
    async def go():
        # 1. All apps raise bridge / collection errors -> status="failed", ax_discovery_failed
        ax_exc = _ScriptableAX(
            {
                301: RuntimeError("private window leak"),
                302: (0, _BadIterCollection()),
            },
            create_raises={303: OSError("secret pid failure")},
        )
        apps_exc = [
            _app("com.ex.A", "A", 301),
            _app("com.ex.B", "B", 302),
            _app("com.ex.C", "C", 303),
        ]
        b_exc = NativeMacWindowAXBackend(
            enabled=True, ax=ax_exc, trusted_fn=lambda: True, running_apps_fn=lambda: apps_exc
        )
        reg_exc = ToolRegistry()
        register_window_tools(reg_exc, b_exc)
        r_exc = await reg_exc.dispatch(ActionRequest("window.list", auth=_BG_AUTH))
        assert r_exc.status == "failed" and r_exc.error.code == "ax_discovery_failed"
        assert r_exc.output["discovery_status"] == "failed"
        blob = repr(r_exc.output)
        assert "private window leak" not in blob and "secret pid failure" not in blob
        assert "Window discovery failed" in format_action_feedback(r_exc)

        # 2. Malformed AX result tuple, non-int error code, scalar AXWindows, geometry failures
        bad_geom_win = _win("BrokenGeom", AXPosition=(-25204, None))
        none_geom_win = _win("NoneGeom", AXSize=(0, None))
        ax_mal = _ScriptableAX(
            {
                401: (0, 12345),
                402: (0, [bad_geom_win, none_geom_win]),
            },
            raw_override={
                403: "not-a-tuple",
                404: (True, []),
            },
        )
        apps_mal = [
            _app("com.m.Scalar", "Scalar", 401),
            _app("com.m.Geom", "Geom", 402),
            _app("com.m.BadTuple", "BadTuple", 403),
            _app("com.m.BoolErr", "BoolErr", 404),
        ]
        b_mal = NativeMacWindowAXBackend(
            enabled=True, ax=ax_mal, trusted_fn=lambda: True, running_apps_fn=lambda: apps_mal
        )
        rep = await b_mal.list_windows_report()
        assert rep.error_code == "ax_windows_unavailable"
        assert rep.apps_unavailable == 4 and rep.accessible_window_count == 0
        by_id = {w.window_id: w for w in rep.windows}
        assert by_id["com.m.Scalar:401:unavailable"].error_code == "ax_malformed_windows"
        assert by_id["com.m.Geom:402:0"].error_code == "ax_cannot_complete"
        assert by_id["com.m.Geom:402:0"].ax_error_code == -25204
        assert by_id["com.m.Geom:402:0"].movable is False and by_id["com.m.Geom:402:0"].resizable is False
        assert by_id["com.m.Geom:402:1"].error_code == "ax_malformed_result"
        assert by_id["com.m.BadTuple:403:unavailable"].error_code == "ax_malformed_result"
        assert by_id["com.m.BoolErr:404:unavailable"].error_code == "ax_malformed_result"
        assert b_mal._element_refs == {}

        # 3. AXValueGetValue returning false & raising exception + is_settable raising
        ax_val = _ScriptableAX(
            {501: (0, [_win("V1")])},
            value_get=lambda v, t: (False, None),
            settable=RuntimeError("nope"),
        )
        b_val = NativeMacWindowAXBackend(
            enabled=True, ax=ax_val, trusted_fn=lambda: True, running_apps_fn=lambda: [_app("com.v.One", "V", 501)]
        )
        rep_v = await b_val.list_windows_report()
        assert rep_v.windows[0].error_code == "ax_malformed_result"

        def _boom_val(v, t):
            raise TypeError("decode boom")

        ax_val2 = _ScriptableAX({502: (0, [_win("V2")])}, value_get=_boom_val)
        b_val2 = NativeMacWindowAXBackend(
            enabled=True, ax=ax_val2, trusted_fn=lambda: True, running_apps_fn=lambda: [_app("com.v.Two", "V2", 502)]
        )
        rep_v2 = await b_val2.list_windows_report()
        assert rep_v2.windows[0].error_code == "ax_exception"
        assert "decode boom" not in rep_v2.windows[0].error_reason

        # 4. Per-window kAXErrorAPIDisabled sets permission_blocked=True when all apps unavailable
        ax_perm = _ScriptableAX({503: (0, [_win("P", AXPosition=(-25211, None))])})
        b_perm = NativeMacWindowAXBackend(
            enabled=True, ax=ax_perm, trusted_fn=lambda: True, running_apps_fn=lambda: [_app("com.p.One", "P", 503)]
        )
        rep_perm = await b_perm.list_windows_report()
        assert rep_perm.permission_blocked is True and rep_perm.error_code == "ax_api_disabled"

    asyncio.run(go())


# ============================================================ 3. Window List Semantics


def test_window_list_semantics_zero_windows_partial_and_fallback_backend():
    async def go():
        # Legitimately zero windows (empty valid array) -> succeeded, NOT an error!
        ax_zero = _ScriptableAX({601: (0, [])})
        b_zero = NativeMacWindowAXBackend(
            enabled=True, ax=ax_zero, trusted_fn=lambda: True, running_apps_fn=lambda: [_app("com.z.One", "Z", 601)]
        )
        reg_zero = ToolRegistry()
        register_window_tools(reg_zero, b_zero)
        rz = await reg_zero.dispatch(ActionRequest("window.list", auth=_BG_AUTH))
        assert rz.status == "succeeded"
        assert rz.output["discovery_status"] == "no_windows"
        assert rz.output["count"] == 0 and rz.output["partial"] is False
        assert "No windows were exposed by Accessibility." in format_action_feedback(rz)

        # Partial discovery: 1 accessible + 1 legitimately empty + 1 AX-inaccessible
        ax_part = _ScriptableAX(
            {
                701: (0, [_win("Main")]),
                702: (0, []),
                703: (-25205, None),
            }
        )
        b_part = NativeMacWindowAXBackend(
            enabled=True,
            ax=ax_part,
            trusted_fn=lambda: True,
            running_apps_fn=lambda: [
                _app("com.p.Ok", "Ok", 701),
                _app("com.p.Zero", "Zero", 702),
                _app("com.p.Bad", "Bad", 703),
            ],
        )
        reg_part = ToolRegistry()
        register_window_tools(reg_part, b_part)
        rp = await reg_part.dispatch(ActionRequest("window.list", auth=_BG_AUTH))
        assert rp.status == "succeeded"
        assert rp.output["discovery_status"] == "partial"
        assert rp.output["partial"] is True
        assert rp.output["accessible_count"] == 1
        assert rp.output["unavailable_count"] == 1
        assert rp.output["apps_zero_windows"] == 1
        msg = format_action_feedback(rp)
        assert "1 unclassified surface" in msg and "could not expose their window information" in msg

        # Fallback WindowAXBackend without list_windows_report(): all unavailable -> not_available!
        mock_unav = MockWindowAXBackend(
            [WindowInfo("u1", "com.x.A", "A", "", 0, 0, 0, 0, ax_available=False, resizable=False, movable=False)]
        )
        reg_fb = ToolRegistry()
        register_window_tools(reg_fb, mock_unav)
        rfb = await reg_fb.dispatch(ActionRequest("window.list", auth=_BG_AUTH))
        assert rfb.status == "not_available" and rfb.error.code == "ax_windows_unavailable"

        # Fallback WindowAXBackend with mix of accessible + unavailable -> partial!
        mock_mix = MockWindowAXBackend(
            [
                WindowInfo("ok1", "com.x.A", "A", "Doc", 0, 0, 500, 400, ax_available=True),
                WindowInfo("u1", "com.x.B", "B", "", 0, 0, 0, 0, ax_available=False, resizable=False, movable=False),
            ]
        )
        reg_mix = ToolRegistry()
        register_window_tools(reg_mix, mock_mix)
        rmix = await reg_mix.dispatch(ActionRequest("window.list", auth=_BG_AUTH))
        assert rmix.status == "succeeded" and rmix.output["partial"] is True

        # Direct native adapter mutation guards fail closed on unavailable & missing & untrusted
        b_part_mut = NativeMacWindowAXBackend(
            enabled=True,
            allow_mutations=True,
            ax=ax_part,
            trusted_fn=lambda: True,
            running_apps_fn=lambda: [
                _app("com.p.Ok", "Ok", 701),
                _app("com.p.Zero", "Zero", 702),
                _app("com.p.Bad", "Bad", 703),
            ],
        )
        await b_part_mut.list_windows()
        with pytest.raises(PermissionError):
            await b_part_mut.focus("com.p.Bad:703:unavailable")
        with pytest.raises(LookupError):
            await b_part_mut.minimize("com.nope:1:0")
        with pytest.raises(LookupError):
            await b_part_mut.restore("com.nope:1:0")
        with pytest.raises(LookupError):
            await b_part_mut.move("com.nope:1:0", 1, 1)
        with pytest.raises(LookupError):
            await b_part_mut.resize("com.nope:1:0", 200, 200)
        b_ok_mut = NativeMacWindowAXBackend(
            enabled=True,
            allow_mutations=True,
            ax=ax_part,
            trusted_fn=lambda: True,
            running_apps_fn=lambda: [_app("com.p.Ok", "Ok", 701)],
        )
        assert (await b_ok_mut.minimize("com.p.Ok:701:0")).ax_available is True
        assert (await b_ok_mut.restore("com.p.Ok:701:0")).ax_available is True

        # window.list permission race / untrusted backend
        untrusted = NativeMacWindowAXBackend(enabled=True, ax=ax_part, trusted_fn=lambda: False)
        reg_u = ToolRegistry()
        register_window_tools(reg_u, untrusted)
        ru = await reg_u.dispatch(ActionRequest("window.list", auth=_BG_AUTH))
        assert ru.status == "not_available" and ru.error.code == "ax_unavailable"
        assert "Accessibility" in format_action_feedback(ru)

    asyncio.run(go())


# ============================================================ 4. Unicode Display-Name Matching


def test_unicode_display_name_normalization_and_exact_matching():
    # LRM, RLM, ALM, bidi embeddings/overrides/isolates removed; whitespace collapsed; lowercase
    assert normalize_app_name("\u200eWhatsApp") == "whatsapp"
    assert normalize_app_name("\u200f  WhatsApp \u061c") == "whatsapp"
    assert normalize_app_name("\u202aGoogle\u202c   \u2066Chrome\u2069") == "google chrome"
    assert normalize_app_name("\u202b\u202d\u202e\u2067\u2068Notes\u2069\u202c") == "notes"
    # Telugu & NFC/NFD Latin accented equivalence
    assert normalize_app_name("వాట్సాప్") == normalize_app_name("\u200e వాట్సాప్ ")
    assert normalize_app_name("Cafe\u0301") == normalize_app_name("Café")
    # Legitimate ZWJ (U+200D) and ZWNJ (U+200C) MUST be preserved!
    assert "\u200c" in normalize_app_name("చాట్\u200cబోట్")
    assert "\u200d" in normalize_app_name("App\u200dName")
    assert normalize_app_name("చాట్\u200cబోట్") != normalize_app_name("చాట్బోట్")

    async def go():
        apps = MockAppBackend(
            [
                _app("net.whatsapp.WhatsApp", "\u200eWhatsApp", 801),
                _app("com.example.Cafe", "Cafe\u0301", 802),
                _app("com.example.Telugu", "క్రోమ్", 803),
                _app("com.example.JoinerA", "App\u200cOne", 804),
                _app("com.example.AmbA", "\u200eMirror", 805),
                _app("com.example.AmbB", "Mirror", 806),
            ]
        )
        reg = ToolRegistry()
        register_app_tools(reg, apps)

        # Matches raw \u200eWhatsApp cleanly via plain "WhatsApp"
        r_wa = await reg.dispatch(ActionRequest("app.launch", {"display_name": "WhatsApp"}, auth=_BG_AUTH))
        assert r_wa.status == "succeeded" and r_wa.output["app"]["bundle_id"] == "net.whatsapp.WhatsApp"

        # NFC / NFD match
        r_cf = await reg.dispatch(ActionRequest("app.launch", {"display_name": "Café"}, auth=_BG_AUTH))
        assert r_cf.status == "succeeded" and r_cf.output["app"]["bundle_id"] == "com.example.Cafe"

        # Telugu exact match
        r_te = await reg.dispatch(ActionRequest("app.launch", {"display_name": "క్రోమ్"}, auth=_BG_AUTH))
        assert r_te.status == "succeeded" and r_te.output["app"]["bundle_id"] == "com.example.Telugu"

        # Preserving ZWNJ prevents silent match to stripped string
        r_jn = await reg.dispatch(ActionRequest("app.launch", {"display_name": "AppOne"}, auth=_BG_AUTH))
        assert r_jn.status == "not_available" and r_jn.error.code == "app_not_found"

        # Bidi-only query treated as missing_app_identifier (refused)
        r_empty = await reg.dispatch(ActionRequest("app.launch", {"display_name": "\u200e\u200f   "}, auth=_BG_AUTH))
        assert r_empty.status == "refused" and r_empty.error.code == "missing_app_identifier"

        # Ambiguity after normalization remains structured refusal
        r_amb = await reg.dispatch(ActionRequest("app.launch", {"display_name": "Mirror"}, auth=_BG_AUTH))
        assert r_amb.status == "refused" and r_amb.error.code == "ambiguous_application"
        assert len(r_amb.output["candidates"]) == 2

        # bundle_id + bidi-wrapped display_name cross-check succeeds
        r_bid = await reg.dispatch(
            ActionRequest(
                "app.activate", {"bundle_id": "net.whatsapp.WhatsApp", "display_name": "\u200fWhatsApp"}, auth=_BG_AUTH
            )
        )
        assert r_bid.status == "succeeded"

    asyncio.run(go())


# ============================================================ 5. Optional regular_only Filtering


class _PolicyNSApp:
    def __init__(self, bid: str, name: str, pid: int, policy: object = 0, *, exe_raises=False, pol_raises=False):
        self._bid = bid
        self._name = name
        self._pid = pid
        self._policy = policy
        self._exe_raises = exe_raises
        self._pol_raises = pol_raises

    def bundleIdentifier(self):
        return self._bid

    def localizedName(self):
        return self._name

    def processIdentifier(self):
        return self._pid

    def executableURL(self):
        if self._exe_raises:
            raise RuntimeError("no exe")
        return SimpleNamespace(path=lambda: f"/Applications/{self._name}.app")

    def isActive(self):
        return False

    def isHidden(self):
        return False

    def activationPolicy(self):
        if self._pol_raises:
            raise RuntimeError("bad policy")
        return self._policy

    def activateWithOptions_(self, opts):
        return True

    def hide(self):
        return True

    def terminate(self):
        return True


def test_app_list_regular_only_filtering_and_native_app_edge_cases():
    async def go():
        regular = _PolicyNSApp("com.google.Chrome", "Google Chrome", 901, policy=0)
        finder = _PolicyNSApp("com.apple.finder", "Finder", 902, policy=0)
        accessory = _PolicyNSApp("com.example.MenuHelper", "MenuHelper", 903, policy=1, exe_raises=True)
        prohibited = _PolicyNSApp("com.apple.loginwindow", "loginwindow", 904, policy=2)
        weird = _PolicyNSApp("com.example.Weird", "Weird", 905, policy=99)
        bad_pol = _PolicyNSApp("com.example.BadPol", "BadPol", 906, pol_raises=True)
        blank_bid = _PolicyNSApp("", "NoBundle", 907, policy=0)

        class _WS:
            def runningApplications(self):
                return [regular, finder, accessory, prohibited, weird, bad_pol, blank_bid]

            def URLForApplicationWithBundleIdentifier_(self, bid):
                return f"file:///Applications/{bid}.app" if bid == "com.example.NewApp" else None

            def openURL_(self, url):
                return True

        installed = [
            _app("com.apple.Safari", "Safari", 0, policy="regular", running=False),
            _app("com.apple.Agent", "Agent", 0, policy="accessory", running=False),
        ]
        backend = NativeMacAppBackend(
            enabled=True,
            workspace=_WS(),
            running_apps_fn=_WS().runningApplications,
            installed_apps_fn=lambda: installed,
        )
        reg = ToolRegistry()
        register_app_tools(reg, backend)

        # Default (regular_only=False) keeps ALL running + installed incl. protected loginwindow & Finder
        r_all = await reg.dispatch(ActionRequest("app.list", auth=_BG_AUTH))
        all_bids = {a["bundle_id"] for a in r_all.output["apps"]}
        assert r_all.status == "succeeded" and r_all.output["regular_only"] is False
        assert {
            "com.google.Chrome",
            "com.apple.finder",
            "com.example.MenuHelper",
            "com.apple.loginwindow",
            "com.apple.Safari",
            "com.apple.Agent",
        }.issubset(all_bids)
        assert "" not in all_bids
        by_bid = {a["bundle_id"]: a for a in r_all.output["apps"]}
        assert by_bid["com.apple.loginwindow"]["protected"] is True
        assert by_bid["com.apple.loginwindow"]["activation_policy"] == "prohibited"
        assert by_bid["com.example.MenuHelper"]["activation_policy"] == "accessory"
        assert by_bid["com.example.MenuHelper"]["executable_path"] == ""
        assert by_bid["com.example.Weird"]["activation_policy"] == "unknown"
        assert by_bid["com.example.BadPol"]["activation_policy"] == "unknown"

        # regular_only=True keeps ONLY regular user-facing apps (excludes accessory, prohibited, unknown)
        r_reg = await reg.dispatch(ActionRequest("app.list", {"regular_only": True}, auth=_BG_AUTH))
        reg_bids = {a["bundle_id"] for a in r_reg.output["apps"]}
        assert r_reg.status == "succeeded" and r_reg.output["regular_only"] is True
        assert reg_bids == {"com.google.Chrome", "com.apple.finder", "com.apple.Safari"}

        # Native launch missing app / did not appear, activate/hide/quit edge cases
        with pytest.raises(LookupError):
            await backend.launch("com.missing.App")
        with pytest.raises(LookupError):
            await backend.launch("com.example.NewApp")
        with pytest.raises(RuntimeError):
            await backend.activate("com.missing.App")
        with pytest.raises(PermissionError):
            await backend.hide("com.apple.loginwindow")
        with pytest.raises(RuntimeError):
            await backend.hide("com.missing.App")
        with pytest.raises(LookupError):
            await backend.quit("com.missing.App")
        still_running = await backend.quit("com.google.Chrome")
        assert still_running.running is True

        # NativeMacFinderBackend disabled & reveal_fn=False
        fb = NativeMacFinderBackend(enabled=True, approved_roots=(), reveal_fn=lambda p: False)
        with patch("freefall.automation.tools.native_macos.validate_safe_path", return_value=None):
            rf = await fb.reveal("/tmp/safe.txt")
        assert rf == {"revealed": False, "path": "/tmp/safe.txt"}
        assert await fb.was_revealed("/tmp/safe.txt") is False

        # AppStateVerifier edge cases
        apps_mock = MockAppBackend([_app("com.x.App", "X", 10, running=True)])
        v = AppStateVerifier(apps_mock, "launch")
        assert (
            await v.verify(ActionRequest("app.launch"), {"ok": False, "error_code": "nope"}, CancellationToken())
        ).ok is False
        assert (
            await v.verify(ActionRequest("app.launch"), {"ok": True, "app": {}}, CancellationToken())
        ).code == "missing_bundle_id"
        assert (
            await v.verify(
                ActionRequest("app.launch"), {"ok": True, "app": {"bundle_id": "com.gone.App"}}, CancellationToken()
            )
        ).code == "app_disappeared"
        assert (
            await AppStateVerifier(apps_mock, "bogus").verify(
                ActionRequest("app.launch"), {"ok": True, "app": {"bundle_id": "com.x.App"}}, CancellationToken()
            )
        ).code == "unknown_op"

    asyncio.run(go())


# ============================================================ 6. Feedback Formatter Coverage


def test_feedback_formatter_all_statuses_and_honest_window_messages():
    # Previews EN / TE / mixed
    assert "open" in format_preview_summary("app.launch", {"display_name": "Chrome"}, lang="en")
    assert "Chrome" in format_preview_summary("app.launch", {"display_name": "Chrome"}, lang="te")
    assert "Chrome" in format_preview_summary("app.launch", {"display_name": "Chrome"}, lang="mixed")
    assert "switch" in format_preview_summary("app.activate", {"display_name": "Finder"}, lang="en")
    assert "Finder" in format_preview_summary("app.activate", {"display_name": "Finder"}, lang="te")
    assert "Finder" in format_preview_summary("app.activate", {"display_name": "Finder"}, lang="mixed")
    assert "hide" in format_preview_summary("app.hide", {"display_name": "Safari"})
    assert "quit" in format_preview_summary("app.quit", {"display_name": "Safari"})
    assert "Downloads" in format_preview_summary("fs.reveal", {"path": "/u/Downloads"}, lang="en")
    assert "Downloads" in format_preview_summary("fs.reveal", {"path": "/u/Downloads"}, lang="te")
    assert "Downloads" in format_preview_summary("fs.reveal", {"path": "/u/Downloads"}, lang="mixed")
    assert "Docs" in format_preview_summary("fs.create_folder", {"parent": "/u/Docs", "name": "P"}, lang="te")
    assert "Docs" in format_preview_summary("fs.create_folder", {"parent": "/u/Docs", "name": "P"}, lang="mixed")
    assert "rename" in format_preview_summary("fs.rename", {"path": "/u/a.pdf", "new_name": "b.pdf"})
    assert "move" in format_preview_summary("fs.move", {"source": "/u/a.pdf", "destination_dir": "/u/Docs"})
    assert "organize" in format_preview_summary("fs.organize", {"source_dir": "/u/Downloads"}, lang="en")
    assert "Downloads" in format_preview_summary("fs.organize", {"source_dir": "/u/Downloads"}, lang="te")
    assert "Downloads" in format_preview_summary("fs.organize", {"source_dir": "/u/Downloads"}, lang="mixed")
    assert "PDF" in format_preview_summary("fs.search", {"extension": ".pdf", "root": "/u/Downloads"})
    assert "dry-run preview" in format_preview_summary("custom.tool", {})

    # format_proposal_feedback
    clar = VoiceCommandProposal(
        matched=False,
        clarification_needed=True,
        clarification_question="Which folder?",
        language="en",
    )
    assert format_proposal_feedback(clar) == "Which folder?"
    prop = VoiceCommandProposal(matched=True, tool_id="app.launch", arguments={"display_name": "Chrome"}, language="en")
    assert "Chrome" in format_proposal_feedback(prop)

    # format_action_feedback covering all statuses and window discovery cases
    def mk(status, tool_id="window.list", output=None, err_code=""):
        return ActionResult(
            request_id="r1",
            tool_id=tool_id,
            task_id="t1",
            status=status,
            output=output or {},
            error=ActionError(code=err_code, message=err_code, phase="execution") if err_code else None,
        )

    assert "dry-run" in format_action_feedback(mk("dry_run_preview", "custom.tool"))
    assert "Chrome was opened" in format_action_feedback(
        mk("succeeded", "app.launch", {"app": {"display_name": "Chrome"}})
    )
    assert "Switched to Finder" in format_action_feedback(
        mk("succeeded", "app.activate", {"app": {"display_name": "Finder"}})
    )
    assert "Created folder Lab" in format_action_feedback(
        mk("succeeded", "fs.create_folder", {"destination": "/u/Lab"})
    )
    assert (
        format_action_feedback(mk("succeeded", "window.list", {"discovery_status": "ok", "accessible_count": 3}))
        == "Found 3 accessible window(s)."
    )
    assert (
        format_action_feedback(
            mk("succeeded", "window.list", {"discovery_status": "no_windows", "accessible_count": 0})
        )
        == "No windows were exposed by Accessibility."
    )
    part_msg = format_action_feedback(
        mk(
            "succeeded",
            "window.list",
            {"discovery_status": "partial", "partial": True, "accessible_count": 2, "unavailable_count": 1},
        )
    )
    assert "2 accessible" in part_msg and "1" in part_msg and "could not be inspected" in part_msg
    assert "Completed fs.stat" in format_action_feedback(mk("succeeded", "fs.stat"))
    assert "permission is required" in format_action_feedback(mk("not_available", err_code="ax_api_disabled"))
    assert "permission is unavailable" in format_action_feedback(mk("not_available", err_code="ax_unavailable"))
    assert "unavailable (ax_windows_unavailable)" in format_action_feedback(
        mk("not_available", err_code="ax_windows_unavailable")
    )
    assert "unavailable (app_not_found)" in format_action_feedback(mk("not_available", err_code="app_not_found"))
    assert "Approval" in format_action_feedback(mk("awaiting_approval", "app.quit"))
    assert "Cancelled" in format_action_feedback(mk("cancelled", "app.list"))
    assert "timed out" in format_action_feedback(mk("timed_out", "app.list"))
    assert "refused" in format_action_feedback(mk("refused", "app.quit", err_code="protected_application"))
    assert "Window discovery failed" in format_action_feedback(
        mk("failed", "window.list", err_code="ax_discovery_failed")
    )
    assert "operation failed" in format_action_feedback(mk("failed", "fs.stat", err_code="io_error"))

    # Confirm build_m2_registry exposes the new app.list regular_only param
    reg = build_m2_registry(
        app_backend=MockAppBackend(), window_backend=MockWindowAXBackend(), finder_backend=MockFinderBackend()
    )
    spec = reg.get("app.list")
    assert spec is not None and any(p.name == "regular_only" for p in spec.params)
