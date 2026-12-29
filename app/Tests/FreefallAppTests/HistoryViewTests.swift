import Foundation
import Testing
@testable import FreefallApp

@Test func historyDetailIgnoresASelectionHiddenBySearch() {
    let date = Date(timeIntervalSince1970: 0)
    let unrelated = TaskRecord(id: "1", title: "Shopping", state: "done", started: date, mode: "dryRun")
    let matching = TaskRecord(id: "2", title: "Draft notes", state: "done", started: date, mode: "dryRun")

    #expect(HistoryView.detailTask(from: [unrelated, matching], matching: "NOTES", selection: unrelated.id)?.id == matching.id)
    #expect(HistoryView.detailTask(from: [unrelated], matching: "notes", selection: unrelated.id) == nil)
    #expect(HistoryView.detailTask(from: [unrelated, matching], matching: "", selection: unrelated.id)?.id == unrelated.id)
}

@Test func historySearchIgnoresLeadingAndTrailingWhitespace() {
    let date = Date(timeIntervalSince1970: 0)
    let unrelated = TaskRecord(id: "1", title: "Shopping", state: "done", started: date, mode: "dryRun")
    let matching = TaskRecord(id: "2", title: "Draft notes", state: "done", started: date, mode: "dryRun")
    let tasks = [unrelated, matching]

    #expect(HistoryView.filter(tasks, matching: "  draft notes\n") == [matching])
    #expect(HistoryView.detailTask(from: tasks, matching: "\t \n", selection: unrelated.id)?.id == unrelated.id)
    #expect(HistoryView.filter(tasks, matching: "draft  notes").isEmpty)
}

@Test func historyStatusCountsMatchTaskStates() {
    let date = Date(timeIntervalSince1970: 0)
    let tasks = [
        TaskRecord(id: "1", title: "A", state: "active", started: date, mode: "dry-run"),
        TaskRecord(id: "2", title: "B", state: "done", started: date, mode: "dry-run"),
        TaskRecord(id: "3", title: "C", state: "done", started: date, mode: "guide"),
        TaskRecord(id: "4", title: "D", state: "paused", started: date, mode: "background"),
        TaskRecord(id: "5", title: "E", state: "failed", started: date, mode: "dry-run"),
        TaskRecord(id: "6", title: "F", state: "cancelled", started: date, mode: "dry-run"),
        TaskRecord(id: "7", title: "G", state: "stopped", started: date, mode: "background"),
        TaskRecord(id: "8", title: "H", state: "queued", started: date, mode: "background"),
    ]
    let counts = HistoryView.statusCounts(tasks)
    #expect(counts == HistoryView.StatusSummary(active: 1, completed: 2, paused: 2, failed: 3))
}
