import Foundation
import Testing
@testable import FreefallCore

@Suite struct BrowserContextProtocolTests {
    @Test func sanitizerEnforcesSchemeCredentialsTokensFragmentAndLength() {
        #expect(BrowserURLSanitizer.sanitize("https://SSC.GOV.IN/home/notice-board#top") == "https://ssc.gov.in/home/notice-board")
        #expect(
            BrowserURLSanitizer.sanitize("https://ssc.gov.in/notices?id=42&access_token=secret&sid=abc#sec")
                == "https://ssc.gov.in/notices?id=42"
        )
        #expect(
            BrowserURLSanitizer.sanitize("https://ssc.gov.in/notices?id=42&page=2#sec", redactQueryAndFragment: true)
                == "https://ssc.gov.in/notices"
        )
        #expect(
            BrowserURLSanitizer.sanitize("https://chatgpt.com/c/abc?token=xyz#bottom", redactQueryAndFragment: true)
                == "https://chatgpt.com/c/abc"
        )
        #expect(BrowserURLSanitizer.sanitize("javascript:alert(1)") == nil)
        #expect(BrowserURLSanitizer.sanitize("data:text/html,hi") == nil)
        #expect(BrowserURLSanitizer.sanitize("file:///etc/passwd") == nil)
        #expect(BrowserURLSanitizer.sanitize("https://user:pass@ssc.gov.in/home") == nil)
        #expect(BrowserURLSanitizer.sanitize("https://ssc.gov.in/home with space") == nil)
        #expect(BrowserURLSanitizer.sanitize("https://ssc.gov.in/a\\b") == nil)
        #expect(BrowserURLSanitizer.sanitize("https://ssc.gov.in/" + String(repeating: "a", count: 600)) == nil)
        #expect(BrowserURLSanitizer.hostname(of: "https://ssc.gov.in/home/notice-board") == "ssc.gov.in")
        #expect(BrowserURLSanitizer.isSupportedBrowser(bundleID: "com.brave.Browser"))
        #expect(!BrowserURLSanitizer.isSupportedBrowser(bundleID: "com.apple.Terminal"))
        #expect(BrowserURLSanitizer.isURLRole("AXLink"))
        #expect(BrowserURLSanitizer.isURLRole("AXTab"))
        #expect(BrowserURLSanitizer.isURLRole("AXWebArea"))
        #expect(!BrowserURLSanitizer.isURLRole("AXSecureTextField"))
    }

    @Test func axElementURLIsSeparatelyTypedAndTriggersTableChange() throws {
        let a = AXElementInfo(
            role: "AXLink",
            title: "Notice Board",
            x: 10, y: 20, w: 200, h: 24, n: 1,
            url: "https://ssc.gov.in/home/notice-board"
        )
        let b = AXElementInfo(
            role: "AXLink",
            title: "Notice Board",
            x: 10, y: 20, w: 200, h: 24, n: 1,
            url: "https://ssc.gov.in/home/admit-card"
        )
        let snap = ElementSnapshot(role: "AXLink", name: "Notice Board", frame: [10, 20, 200, 24], enabled: true, pid: 762)
        let eA = ElementEntry(info: a, actionable: true, snapshot: snap, ref: 1)
        let eB = ElementEntry(info: b, actionable: true, snapshot: snap, ref: 2)
        #expect(!ElementOrdering.sameTable([eA], [eB]))
        #expect(ElementOrdering.sameTable([eA], [eA]))

        let data = try JSONEncoder().encode(a)
        let decoded = try JSONDecoder().decode(AXElementInfo.self, from: data)
        #expect(decoded.url == "https://ssc.gov.in/home/notice-board")
        #expect(decoded.title == "Notice Board")
        #expect(decoded.value == nil)
    }

    @Test func clientStateBrowserTabsRoundTripAndCapAtMaxTabs() throws {
        var many: [ClientState.BrowserTabMeta] = []
        for i in 1...40 {
            many.append(ClientState.BrowserTabMeta(
                bundleID: "com.brave.Browser",
                pid: 762,
                windowID: "com.brave.Browser:762:\(i <= 20 ? 1 : 2)",
                nativeWindowID: i <= 20 ? "61" : "62",
                tabID: "axtab_\(i)",
                url: i == 3 ? nil : "https://ssc.gov.in/notices/\(i)",
                hostname: i == 3 ? nil : "ssc.gov.in",
                title: "Tab \(i)",
                active: i == 1,
                visible: i <= 20,
                spaceVisibility: i <= 20 ? "active_space" : "inactive_space",
                contentGen: 5
            ))
        }
        let state = ClientState(
            held: [],
            frontmostApp: "Brave Browser",
            pointerX: 100,
            pointerY: 200,
            browserTabs: many
        )
        #expect(state.browser_tabs?.count == BrowserURLSanitizer.maxTabs)

        let data = try JSONEncoder().encode(state)
        let obj = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let tabs = try #require(obj["browser_tabs"] as? [[String: Any]])
        #expect(tabs.count == BrowserURLSanitizer.maxTabs)
        #expect(tabs[0]["bundle_id"] as? String == "com.brave.Browser")
        #expect(tabs[0]["space_visibility"] as? String == "active_space")
        #expect(tabs[0]["content_gen"] as? Int == 5)
        let decoded = try JSONDecoder().decode(ClientState.self, from: data)
        #expect(decoded.browser_tabs?[2].url == nil)
        #expect(decoded.browser_tabs?[20].space_visibility == "inactive_space")

        // Ensure encoded keys are valid according to protocol/freefall-protocol.v1.json.
        let defs = try ProtocolSpecTests.defs()
        let stateProps = Set((defs["ClientState"]?["properties"] as? [String: Any])?.keys ?? [:].keys)
        #expect(Set(obj.keys).isSubset(of: stateProps))
        let tabItems = ((defs["ClientState"]?["properties"] as? [String: Any])?["browser_tabs"] as? [String: Any])?["items"] as? [String: Any]
        let tabProps = Set((tabItems?["properties"] as? [String: Any])?.keys ?? [:].keys)
        #expect(Set(tabs[0].keys).isSubset(of: tabProps))
    }

    @Test func titleSanitizerDropsControlCharactersAndCapsLength() {
        let dirty = "SSC\nNotice\tBoard\u{0007} " + String(repeating: "x", count: 200)
        let cleaned = BrowserURLSanitizer.sanitizeTitle(dirty)
        #expect(cleaned != nil)
        #expect(cleaned!.count == BrowserURLSanitizer.maxTitleLength)
        #expect(!cleaned!.contains("\n"))
        #expect(!cleaned!.contains("\t"))
    }
}
