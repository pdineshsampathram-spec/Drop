import AVFoundation
import AppKit
import FreefallCore

extension AXNode: ContextNode {}

/// Answers `ax.query`: the actionable elements of the target app (or, only
/// in a session without a target, the frontmost app) with their frames in
/// screenshot pixels. The brain matches spoken targets ("the search field",
/// "the second result") against these before it pays for a grounding model.
public enum AXSearch {
    static let roles: Set<String> = AXNode.textRoles.union(AXNode.pressRoles).union([
        "AXStaticText", "AXCell", "AXRow", "AXImage", "AXLink", "AXDisclosureTriangle",
    ])

    /// The app AX may read. With a target set, only that target: the process
    /// instance the capture is bound to (pid plus start time) when there is
    /// one, else the target by name, bundle id or pid; nil when it is not
    /// running. Never another app then, not even the frontmost one. Only a
    /// session without a target falls back to the frontmost app.
    public static func app(target: String?, bound: ProcessIdentity? = nil) -> NSRunningApplication? {
        if let t = target {
            if let b = bound {
                guard ProcessIdentity.stillBound(b, current: ProcessIdentity.of(b.pid)) else { return nil }
                return NSRunningApplication(processIdentifier: b.pid)
            }
            return ScreenCapturer.targetProcess(t)
        }
        let own = ProcessInfo.processInfo.processIdentifier
        if let f = Apps.frontmost, f.processIdentifier != own { return f }
        return nil
    }

    /// Password fields (NSSecureTextField reports role AXTextField with
    /// subrole AXSecureTextField) are listed by role and frame only, so their
    /// names and values never leave.
    public static func isSecure(role: String, subrole: String) -> Bool {
        ElementContext.isSecure(role: role, subrole: subrole)
    }

    /// The role the brain sees. A search field is a text field with subrole
    /// AXSearchField and is reported as AXSearchField: the safety gate lets
    /// Return there search without asking, and never trusts a field's label
    /// for that ("Email address" is a form field).
    public static func reportedRole(role: String, subrole: String) -> String {
        role == "AXTextField" && subrole == "AXSearchField" ? "AXSearchField" : role
    }

    public static func elements(of a: NSRunningApplication?, mapping: Mapping?, limit: Int = 300, maxNodes: Int = 4000) -> (String?, [AXElementInfo]) {
        let (name, found) = collect(of: a, mapping: mapping, limit: limit, maxNodes: maxNodes)
        return (name, found.map(\.1))
    }

    /// The walk behind `elements` and the element table (`ElementReader`):
    /// each listed element with its AX handle.
    static func collect(of a: NSRunningApplication?, mapping: Mapping?, limit: Int, maxNodes: Int) -> (String?, [(AXNode, AXElementInfo)]) {
        guard let a, let m = mapping else { return (nil, []) }
        let root = AXNode.application(pid: a.processIdentifier)
        var out: [(AXNode, AXElementInfo)] = []
        let windows = root.allWindows
        // Open menus, popovers, sheets and dialogs are walked first, so the
        // node and element caps never cut them for controls behind them.
        // Only this app's tree: the same root, the same secure-field rule.
        let transient = transientRoots(root, windows: windows)
        // Each node with the nearest named ancestor and the dialog text it
        // inherits (ElementContext), for the brain's safety gate, and the
        // open container it sits in (`layer`).
        // The last field is true only for an open container's own entry.
        var stack: [(AXNode, String, String, String?, Bool)] = windows.map { ($0, "", "", nil, false) }
        // An open container starts with the dialog text of the dialog it sits
        // in (a popover in a "Delete account?" dialog window), as it would
        // have had walked from its window: the gate reads it.
        stack += transient.reversed().map { ($0.node, "", ElementContext.inheritedDialogText($0.node), $0.layer, true) }
        var seen = 0
        while let (n, ancestor, dialog, inherited, isRoot) = stack.popLast(), seen < maxNodes, out.count < limit {
            seen += 1
            // An open container is walked once, from its own entry: not again
            // from its window, nor from a dialog window it sits in (a popover
            // or sheet inside a dialog).
            if !isRoot, transient.contains(where: { CFEqual($0.node.element, n.element) }) { continue }
            let role = n.role, subrole = n.subrole
            if isSecure(role: role, subrole: subrole) {
                // Listed by role and frame only (never a name, value, or URL), so
                // the brain's gate can tell a click or typing lands in a
                // password field; nothing under it is walked.
                if let f = n.frame, f.width > 1, f.height > 1, let r = shotRect(f, m) {
                    out.append((n, AXElementInfo(role: "AXSecureTextField", x: r.x, y: r.y, w: r.w, h: r.h)))
                }
                continue
            }
            let layer = ElementContext.layer(role: role, subrole: subrole) ?? inherited
            let title = n.title, label = n.label
            let axURL = BrowserURLSanitizer.isURLRole(role) ? BrowserURLSanitizer.sanitize(n.url) : nil
            if (roles.contains(role) || (role == "AXWebArea" && axURL != nil)), let f = n.frame, f.width > 1, f.height > 1, let r = shotRect(f, m) {
                let id = n.identifier
                let placeholder = n.string("AXPlaceholderValue") ?? ""
                let help = String((n.string(kAXHelpAttribute) ?? "").prefix(ElementContext.nameLimit))
                let value = String((n.value ?? "").prefix(120))
                let named = !(title.isEmpty && label.isEmpty && id.isEmpty && placeholder.isEmpty && value.isEmpty && axURL == nil)
                if named || ElementContext.listsUnnamed(pressable: AXNode.pressRoles.contains(role), help: help, ancestor: ancestor) {
                    let unnamed = title.isEmpty && label.isEmpty && placeholder.isEmpty && help.isEmpty && id.isEmpty
                    out.append((n, AXElementInfo(role: reportedRole(role: role, subrole: subrole), title: title.nilIfEmpty, label: label.nilIfEmpty, placeholder: placeholder.nilIfEmpty,
                                                 id: id.nilIfEmpty, value: value.nilIfEmpty,
                                                 x: r.x, y: r.y, w: r.w, h: r.h,
                                                 help: help.nilIfEmpty, ancestor: unnamed ? ancestor.nilIfEmpty : nil,
                                                 dialog: dialog.nilIfEmpty, layer: layer,
                                                 focused: n.isFocused, url: axURL)))
                }
            }
            // Text fields and buttons rarely hold more actionable children.
            if !AXNode.textRoles.contains(role) {
                let own = title.isEmpty ? label : title
                let childAncestor = ElementContext.ancestor(role: role, ownName: own, inherited: ancestor)
                let childDialog = ElementContext.isDialog(role: role, subrole: subrole, title: own) ? dialogText(n, title: own) : dialog
                stack.append(contentsOf: n.children.reversed().map { ($0, childAncestor, childDialog, layer, false) })
            }
        }
        return (a.localizedName, out)
    }

    /// An AX frame (global points) in screenshot pixels, clipped to the
    /// display; nil when its top-left is off the frame.
    static func shotRect(_ f: CGRect, _ m: Mapping) -> (x: Int, y: Int, w: Int, h: Int)? {
        guard let p0 = m.toShot(f.minX, f.minY),
              let p1 = m.toShot(min(f.maxX, m.display.x + m.display.widthPt - 0.5), min(f.maxY, m.display.y + m.display.heightPt - 0.5))
        else { return nil }
        return (p0.x, p0.y, max(1, p1.x - p0.x), max(1, p1.y - p0.y))
    }

    /// The app's open menus, popovers, sheets and dialogs, found cheaply
    /// (a few attribute reads, no tree walk): dialog windows, sheets and
    /// popovers directly in a window, menus and popovers hanging off the
    /// app (context and pop-up menus), the open menu of the menu bar, and
    /// the container the focused element sits in. Closed menus have no
    /// frame and are left out. Never another app: everything comes from `root`.
    static func transientRoots(_ root: AXNode, windows: [AXNode]) -> [(node: AXNode, layer: String)] {
        var out: [(node: AXNode, layer: String)] = []
        func add(_ n: AXNode) {
            guard let layer = ElementContext.layer(role: n.role, subrole: n.subrole) else { return }
            guard let f = n.frame, f.width > 1, f.height > 1 else { return }
            if out.contains(where: { CFEqual($0.node.element, n.element) }) { return }
            out.append((n, layer))
        }
        root.children.forEach(add)  // context and pop-up menus
        for w in windows {
            add(w)  // a dialog or alert window
            w.children.forEach(add)  // its sheet or popover
        }
        // An open menu bar menu hangs off its selected item.
        if let bar = root.node(kAXMenuBarAttribute) {
            for item in bar.children where (item.attr(kAXSelectedAttribute) as? Bool) == true { item.children.forEach(add) }
        }
        // Focus sits in what just opened (a menu item, a popover's field).
        var p = root.focused
        for _ in 0..<16 {
            guard let n = p else { break }
            let role = n.role
            if ElementContext.layer(role: role, subrole: n.subrole) != nil {
                add(n)
                break
            }
            if role == "AXApplication" || role == "AXWindow" { break }
            p = n.parent
        }
        return out
    }

    /// A dialog's title and the text in it (static texts, a bounded walk,
    /// never under a password field), for the gate: "Delete “Report 12”?
    /// This cannot be undone."
    static func dialogText(_ d: AXNode, title: String, maxNodes: Int = 80) -> String {
        ElementContext.dialogText(of: d, title: title, maxNodes: maxNodes)
    }

    /// The focused element of the app AX may read (`app(target:bound:)`):
    /// its role, name (title, description, placeholder, help, else its
    /// nearest named ancestor) and the dialog around it. Never a value.
    /// Call it off the main thread: an app that hangs answers late.
    public static func focus(of a: NSRunningApplication?) -> (role: String, title: String, context: String)? {
        guard let a else { return nil }
        let root = AXNode.application(pid: a.processIdentifier)
        AXUIElementSetMessagingTimeout(root.element, 0.1)
        guard let f = root.focused else { return nil }
        let role = isSecure(role: f.role, subrole: f.subrole) ? "AXSecureTextField" : reportedRole(role: f.role, subrole: f.subrole)
        var title = ElementContext.name(title: f.title, label: f.label, placeholder: f.string("AXPlaceholderValue") ?? "",
                                        help: f.string(kAXHelpAttribute) ?? "")
        var context = ""
        var p = f.parent
        var depth = 0
        while let n = p, depth < 12, n.role != "AXApplication" {
            depth += 1
            let own = n.title.isEmpty ? n.label : n.title
            if title.isEmpty, n.role != "AXWindow", !own.isEmpty { title = String(own.prefix(ElementContext.nameLimit)) }
            if context.isEmpty, ElementContext.isDialog(role: n.role, subrole: n.subrole, title: own) {
                context = dialogText(n, title: own)
            }
            if !title.isEmpty && !context.isEmpty { break }
            p = n.parent
        }
        return (role, title, context)
    }

    /// The app's on-screen window rectangles in frame pixels (the same
    /// rectangles the capture mask keeps), so the brain can check that a
    /// frame shows nothing outside them.
    public static func windowRects(of a: NSRunningApplication?, mapping: Mapping?) -> [[Int]] {
        guard let a, let m = mapping else { return [] }
        return CaptureSource.maskRects(windows: ScreenCapturer.windowBounds(pid: a.processIdentifier), mapping: m)
    }

    private struct CGWindowEntry {
        let number: Int
        let bounds: CGRect
        let onscreen: Bool
    }

    private static func cgWindows(pid: pid_t) -> [CGWindowEntry] {
        let onScreenIDs: Set<Int> = {
            guard let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else {
                return []
            }
            var ids = Set<Int>()
            for w in list where (w[kCGWindowOwnerPID as String] as? pid_t) == pid {
                if let layer = w[kCGWindowLayer as String] as? Int, layer == 0,
                   let num = w[kCGWindowNumber as String] as? Int {
                    ids.insert(num)
                }
            }
            return ids
        }()
        guard let all = CGWindowListCopyWindowInfo([.optionAll, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else {
            return []
        }
        var out: [CGWindowEntry] = []
        for w in all where (w[kCGWindowOwnerPID as String] as? pid_t) == pid {
            guard let layer = w[kCGWindowLayer as String] as? Int, layer == 0,
                  let num = w[kCGWindowNumber as String] as? Int,
                  let bdict = w[kCGWindowBounds as String] as? [String: Any],
                  let x = (bdict["X"] as? NSNumber)?.doubleValue,
                  let y = (bdict["Y"] as? NSNumber)?.doubleValue,
                  let width = (bdict["Width"] as? NSNumber)?.doubleValue,
                  let height = (bdict["Height"] as? NSNumber)?.doubleValue,
                  width > 50, height > 50
            else { continue }
            out.append(CGWindowEntry(number: num, bounds: CGRect(x: x, y: y, width: width, height: height),
                                     onscreen: onScreenIDs.contains(num)))
        }
        return out
    }

    private static func isAddressBar(_ node: AXNode) -> Bool {
        guard !node.isSecure, (node.role == "AXTextField" || node.role == "AXComboBox") else { return false }
        let desc = [node.title, node.label, node.string("AXPlaceholderValue") ?? "", node.identifier]
            .joined(separator: " ").lowercased()
        return desc.contains("address") || desc.contains("omnibox") || desc.contains("location")
            || desc.contains("smart search") || desc.contains("url")
    }

    /// Normalize a scheme-less Chromium address bar value without guessing search queries.
    private static func normalizeAddressBarURL(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !s.isEmpty else { return nil }
        if s.contains("://") {
            return BrowserURLSanitizer.sanitize(s, redactQueryAndFragment: true)
        }
        guard !s.contains(" "), !s.contains("@"), !s.contains(":") || s.split(separator: "/").first?.contains(".") == true else {
            return nil
        }
        guard s.contains(".") else { return nil }
        return BrowserURLSanitizer.sanitize("https://" + s, redactQueryAndFragment: true)
    }

    /// Metadata-only, bounded browser tab enumeration using public macOS Accessibility APIs.
    /// - Never reads body text of unrelated tabs (skips `AXStaticText` and web-area children).
    /// - Never reads secure fields.
    /// - Always redacts URL query strings and fragments in `client.state` metadata.
    /// - Never invents OS tab/window IDs when macOS does not expose them.
    public static func browserTabs(of a: NSRunningApplication?, contentGen: Int? = nil, maxTabs: Int = BrowserURLSanitizer.maxTabs)
        -> [ClientState.BrowserTabMeta]?
    {
        guard let a, let bundleID = a.bundleIdentifier, BrowserURLSanitizer.isSupportedBrowser(bundleID: bundleID) else {
            return nil
        }
        let pid = a.processIdentifier
        let root = AXNode.application(pid: pid)
        AXUIElementSetMessagingTimeout(root.element, 0.1)
        let cgList = cgWindows(pid: pid)
        let windows = Array(root.allWindows.prefix(8))
        guard !windows.isEmpty else { return [] }

        var tabsOut: [ClientState.BrowserTabMeta] = []
        let cap = max(1, min(BrowserURLSanitizer.maxTabs, maxTabs))
        for (wIdx, win) in windows.enumerated() where tabsOut.count < cap {
            guard !win.isSecure else { continue }
            let winFrame = win.frame
            let minimized = (win.attr(kAXMinimizedAttribute) as? Bool) ?? false
            let cgMatch: CGWindowEntry? = winFrame.flatMap { wf in
                cgList.first { entry in
                    abs(entry.bounds.minX - wf.minX) <= 4 && abs(entry.bounds.minY - wf.minY) <= 4
                        && abs(entry.bounds.width - wf.width) <= 4 && abs(entry.bounds.height - wf.height) <= 4
                }
            }
            let nativeWinID = cgMatch.map { String($0.number) }
            let windowID = "\(bundleID):\(pid):\(wIdx + 1)"
            let spaceVisibility: String
            let visible: Bool
            if let cgMatch {
                if cgMatch.onscreen && !minimized {
                    spaceVisibility = "active_space"
                    visible = true
                } else {
                    spaceVisibility = "inactive_space"
                    visible = false
                }
            } else {
                spaceVisibility = minimized ? "inactive_space" : "unknown"
                visible = false
            }

            // Shallow metadata-only walk: discover AXTab elements, window toolbar
            // address bar URL, and AXWebArea URL WITHOUT descending into web content.
            var foundTabs: [AXNode] = []
            var activeBarURL: String?
            var stack: [(AXNode, Int)] = [(win, 0)]
            var seenNodes = 0
            while let (node, depth) = stack.popLast(), seenNodes < 160 {
                seenNodes += 1
                let role = node.role
                if isSecure(role: role, subrole: node.subrole) { continue }
                if role == "AXTab" {
                    foundTabs.append(node)
                    continue
                }
                if role == "AXWebArea" {
                    if activeBarURL == nil {
                        activeBarURL = BrowserURLSanitizer.sanitize(node.url, redactQueryAndFragment: true)
                    }
                    continue  // Never descend into web-page body content.
                }
                if activeBarURL == nil && isAddressBar(node) {
                    activeBarURL = normalizeAddressBarURL(node.value)
                    continue
                }
                if depth < 5 && (role == "AXWindow" || role == "AXToolbar" || role == "AXGroup" || role == "AXTabGroup" || role == "AXSplitGroup") {
                    for child in node.children.reversed() {
                        stack.append((child, depth + 1))
                    }
                }
            }

            let winTitle = BrowserURLSanitizer.sanitizeTitle(win.title.nilIfEmpty ?? win.label.nilIfEmpty)
            if !foundTabs.isEmpty {
                for (tIdx, tab) in foundTabs.enumerated() where tabsOut.count < cap {
                    let isActive = (tab.isSelected == true) || (tab.isFocused == true)
                    let tabTitle = BrowserURLSanitizer.sanitizeTitle(tab.title.nilIfEmpty ?? tab.label.nilIfEmpty)
                    let directURL = BrowserURLSanitizer.sanitize(tab.url, redactQueryAndFragment: true)
                    let effURL = directURL ?? (isActive ? activeBarURL : nil)
                    // Never invent an OS tab identifier if AXIdentifier is absent.
                    let rawID = tab.identifier.trimmingCharacters(in: .whitespacesAndNewlines)
                    let tabID = rawID.isEmpty ? "axtab_\(wIdx + 1)_\(tIdx + 1)" : String(rawID.prefix(128))
                    tabsOut.append(ClientState.BrowserTabMeta(
                        bundleID: bundleID,
                        pid: Int(pid),
                        windowID: windowID,
                        nativeWindowID: nativeWinID,
                        tabID: tabID,
                        url: effURL,
                        hostname: BrowserURLSanitizer.hostname(of: effURL),
                        title: tabTitle,
                        active: isActive,
                        visible: visible,
                        spaceVisibility: spaceVisibility,
                        contentGen: contentGen
                    ))
                }
            } else if activeBarURL != nil || winTitle != nil {
                // Report only honest active-window metadata when AXTab elements are not exposed.
                tabsOut.append(ClientState.BrowserTabMeta(
                    bundleID: bundleID,
                    pid: Int(pid),
                    windowID: windowID,
                    nativeWindowID: nativeWinID,
                    tabID: "active_window",
                    url: activeBarURL,
                    hostname: BrowserURLSanitizer.hostname(of: activeBarURL),
                    title: winTitle,
                    active: true,
                    visible: visible,
                    spaceVisibility: spaceVisibility,
                    contentGen: contentGen
                ))
            }
        }
        return tabsOut
    }
}

extension String {
    var nilIfEmpty: String? { isEmpty ? nil : self }
}

/// Plays the live agent's voice (PCM16 24 kHz mono chunks) as it streams in.
public final class VoicePlayer {
    let engine = AVAudioEngine()
    let node = AVAudioPlayerNode()
    let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 24_000, channels: 1, interleaved: false)!
    var started = false
    public var onLevel: ((Double) -> Void)?

    public init() {}

    public func play(_ pcm: Data) {
        let n = pcm.count / 2
        guard n > 0, let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(n)) else { return }
        buf.frameLength = AVAudioFrameCount(n)
        var samples = [Int16](repeating: 0, count: n)
        _ = samples.withUnsafeMutableBytes { pcm.copyBytes(to: $0) }
        let dst = buf.floatChannelData![0]
        for i in 0..<n { dst[i] = Float(Int16(littleEndian: samples[i])) / 32768 }
        onLevel?(AudioLevel.level(samples))
        if !started {
            engine.attach(node)
            engine.connect(node, to: engine.mainMixerNode, format: format)
            do { try engine.start() } catch { return }
            node.play()
            started = true
        }
        node.scheduleBuffer(buf)
    }

    /// Barge-in: drop whatever is still queued.
    public func flush() {
        guard started else { return }
        node.stop()
        node.play()
    }

    public func stop() {
        guard started else { return }
        node.stop()
        engine.stop()
        started = false
    }
}
