"""Single-owner SpeechCoordinator with priority queue and completion continuity.

Ported from DROP's `orchestration/speech.py` onto Freefall's single `voice_out`
pathway (no second audio engine, no second microphone owner, zero extra LLM calls).

Priority order:
  1. `USER_RESPONSE` (10) — direct answers to the user
  2. `COMPLETION` (20)    — completed user-requested tasks (preserved on interrupt)
  3. `PROGRESS` (30)      — routine progress updates (deduplicated & superseded)
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import re
from collections import deque
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

_ABBREV_RE = re.compile(
    r"(?:\b(?:dr|mr|mrs|ms|prof|sr|jr|st|no|vs|etc|inc|ltd|co|approx|fig|eq|e\.g|i\.e|u\.s|u\.k|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)|\b[A-Z])\.$",
    re.I,
)
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.?!।])\s+")
_CLAUSE_BREAK_RE = re.compile(r"(?<=[,;:\u2014])\s+")


def split_for_natural_speech(text: str, *, max_chunk_chars: int = 320) -> list[str]:
    """Split text into natural sentence-boundary chunks without losing words.

    Preserves abbreviations (`Dr.`, `e.g.`, `vs.`), versions (`4.6`), URLs/domains
    (`ai.meta.com`), and Telugu-English mixed transitions.
    """
    clean = " ".join((text or "").split()).strip()
    if not clean:
        return []
    limit = max(60, int(max_chunk_chars))
    if len(clean) <= limit:
        return [clean]

    sentences: list[str] = []
    for part in _SENTENCE_BREAK_RE.split(clean):
        part = part.strip()
        if not part:
            continue
        if sentences and _ABBREV_RE.search(sentences[-1]):
            sentences[-1] = f"{sentences[-1]} {part}"
        else:
            sentences.append(part)

    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if len(sent) > limit:
            if current:
                chunks.append(current)
                current = ""
            sub_cur = ""
            for sp in _CLAUSE_BREAK_RE.split(sent):
                sp = sp.strip()
                if not sp:
                    continue
                if len(sp) > limit:
                    if sub_cur:
                        chunks.append(sub_cur)
                        sub_cur = ""
                    w_cur = ""
                    for w in sp.split():
                        cand = f"{w_cur} {w}".strip()
                        if w_cur and len(cand) > limit:
                            chunks.append(w_cur)
                            w_cur = w
                        else:
                            w_cur = cand
                    if w_cur:
                        sub_cur = w_cur
                else:
                    cand = f"{sub_cur} {sp}".strip()
                    if sub_cur and len(cand) > limit:
                        chunks.append(sub_cur)
                        sub_cur = sp
                    else:
                        sub_cur = cand
            if sub_cur:
                current = sub_cur
            continue
        cand = f"{current} {sent}".strip()
        if current and len(cand) > limit:
            chunks.append(current)
            current = sent
        else:
            current = cand
    if current:
        chunks.append(current)
    return chunks


class SpeechPriority(IntEnum):
    USER_RESPONSE = 10
    COMPLETION = 20
    PROGRESS = 30


SpeakFn = Callable[[str, str, asyncio.Event], Awaitable[bool | None]]


@dataclass(order=True)
class _SpeechItem:
    priority: int
    seq: int
    text: str = field(compare=False)
    task_id: str | None = field(default=None, compare=False)
    turn_id: int | None = field(default=None, compare=False)
    language: str = field(default="te-IN", compare=False)
    item_kind: str = field(default="progress", compare=False)
    on_spoken: Callable[[], Any] | None = field(default=None, compare=False)


class SpeechCoordinator:
    """Sole coordinated owner of voice output across concurrent tasks."""

    def __init__(
        self,
        speak_fn: SpeakFn | None = None,
        *,
        on_interrupt: Callable[[str], Awaitable[Any] | Any] | None = None,
        preserve_completions: bool = True,
        on_state_change: Callable[[bool], Any] | None = None,
        on_error: Callable[[str, str, int | None], Any] | None = None,
    ) -> None:
        self._speak_fn = speak_fn
        self._on_interrupt = on_interrupt
        self.preserve_completions = bool(preserve_completions)
        self._on_state_change = on_state_change
        self._on_error = on_error

        self._heap: list[_SpeechItem] = []
        self._deferred_completions: list[_SpeechItem] = []
        self._spoken_seqs: deque[int] = deque(maxlen=256)
        self._seq = itertools.count()
        self._wake = asyncio.Event()
        self._worker: asyncio.Task[None] | None = None
        self._active_item: _SpeechItem | None = None
        self._active_cancel: asyncio.Event | None = None
        self._active_task: asyncio.Task[bool | None] | None = None
        self._speaking = False
        self._paused = False
        self._closed = False
        self._interrupted_active_seq: int | None = None
        self._seen_progress_texts: dict[str, str] = {}
        self._cancelled_turns: deque[int] = deque(maxlen=128)
        self.stale_chunks_rejected: int = 0
        self.interrupt_count: int = 0
        self.spoken_history: list[tuple[str, str, int]] = []
        self.errors: deque[tuple[str, str]] = deque(maxlen=32)
        self._idle_event = asyncio.Event()
        self._idle_event.set()
        self._stopped_event = asyncio.Event()
        self._stopped_event.set()

    def _defer_completion_once(self, item: _SpeechItem, *, front: bool = False) -> bool:
        if any(d.seq == item.seq for d in self._deferred_completions):
            return False
        if front:
            self._deferred_completions.insert(0, item)
        else:
            self._deferred_completions.append(item)
        return True

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def pending_count(self) -> int:
        return len(self._heap)

    @property
    def deferred_completion_count(self) -> int:
        return len(self._deferred_completions)

    def _ensure_worker(self) -> None:
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run_loop(), name="freefall-speech-coordinator")

    def enqueue(
        self,
        text: str,
        *,
        priority: SpeechPriority = SpeechPriority.PROGRESS,
        task_id: str | None = None,
        turn_id: int | None = None,
        language: str = "te-IN",
        item_kind: str | None = None,
        on_spoken: Callable[[], Any] | None = None,
    ) -> bool:
        clean = " ".join((text or "").split()).strip()
        if not clean or self._closed:
            return False
        if turn_id is not None and turn_id in self._cancelled_turns:
            self.stale_chunks_rejected += 1
            return False
        kind = item_kind or priority.name.lower()

        if priority == SpeechPriority.PROGRESS:
            key = task_id or "_global"
            if self._seen_progress_texts.get(key) == clean:
                return False
            self._heap = [
                it
                for it in self._heap
                if not (it.priority == int(SpeechPriority.PROGRESS) and (it.task_id or "_global") == key)
            ]
            heapq.heapify(self._heap)
            self._seen_progress_texts[key] = clean

        item = _SpeechItem(
            priority=int(priority),
            seq=next(self._seq),
            text=clean,
            task_id=task_id,
            turn_id=turn_id,
            language=language,
            item_kind=kind,
            on_spoken=on_spoken,
        )
        heapq.heappush(self._heap, item)
        self._idle_event.clear()
        self._ensure_worker()
        self._wake.set()
        return True

    def enqueue_chunked(
        self,
        text: str,
        *,
        priority: SpeechPriority = SpeechPriority.USER_RESPONSE,
        task_id: str | None = None,
        turn_id: int | None = None,
        language: str = "te-IN",
        item_kind: str | None = None,
        max_chunk_chars: int = 320,
        on_spoken: Callable[[], Any] | None = None,
    ) -> int:
        """Queue longer speech along sentence boundaries without overlapping or losing words."""
        if priority == SpeechPriority.PROGRESS:
            return (
                1
                if self.enqueue(
                    text,
                    priority=priority,
                    task_id=task_id,
                    turn_id=turn_id,
                    language=language,
                    item_kind=item_kind,
                    on_spoken=on_spoken,
                )
                else 0
            )
        chunks = split_for_natural_speech(text, max_chunk_chars=max_chunk_chars)
        if not chunks:
            return 0
        queued = 0
        last_idx = len(chunks) - 1
        for idx, chunk in enumerate(chunks):
            cb = on_spoken if idx == last_idx else None
            if self.enqueue(
                chunk,
                priority=priority,
                task_id=task_id,
                turn_id=turn_id,
                language=language,
                item_kind=item_kind,
                on_spoken=cb,
            ):
                queued += 1
        return queued

    async def wait_until_stopped(self, *, timeout: float = 1.0) -> bool:
        """Wait until any active utterance has stopped (safe before opening mic)."""
        if not self._speaking and self._active_item is None:
            return True
        try:
            async with asyncio.timeout(timeout):
                await self._stopped_event.wait()
            return True
        except TimeoutError:
            return False

    async def _run_loop(self) -> None:
        while not self._closed:
            if self._paused or not self._heap:
                if not self._heap and self._active_item is None:
                    self._idle_event.set()
                self._wake.clear()
                await self._wake.wait()
                continue
            item = heapq.heappop(self._heap)
            if item.seq in self._spoken_seqs:
                continue
            if item.turn_id is not None and item.turn_id in self._cancelled_turns:
                self.stale_chunks_rejected += 1
                continue
            cancel_event = asyncio.Event()
            self._active_item = item
            self._active_cancel = cancel_event
            self._speaking = True
            self._stopped_event.clear()
            if self._on_state_change is not None:
                with suppress(Exception):
                    self._on_state_change(True)
            try:
                completed: bool | None = True
                if self._speak_fn is not None:
                    self._active_task = asyncio.create_task(self._speak_fn(item.text, item.language, cancel_event))
                    try:
                        completed = await self._active_task
                    except asyncio.CancelledError:
                        # Only swallow cancellation when `interrupt()` cancelled the active utterance.
                        if self._closed or self._interrupted_active_seq != item.seq:
                            raise
                        completed = False
                if self._interrupted_active_seq == item.seq or cancel_event.is_set() or completed is False:
                    if (
                        self._interrupted_active_seq != item.seq
                        and self.preserve_completions
                        and item.priority == int(SpeechPriority.COMPLETION)
                    ):
                        self._defer_completion_once(item, front=True)
                    if self._interrupted_active_seq == item.seq:
                        self._interrupted_active_seq = None
                else:
                    self._spoken_seqs.append(item.seq)
                    self.spoken_history.append((item.item_kind, item.text, item.priority))
                    if item.on_spoken is not None:
                        with suppress(Exception):
                            item.on_spoken()
            except asyncio.CancelledError:
                if (
                    not self._closed
                    and self._interrupted_active_seq != item.seq
                    and self.preserve_completions
                    and item.priority == int(SpeechPriority.COMPLETION)
                ):
                    self._defer_completion_once(item, front=True)
                if self._interrupted_active_seq == item.seq:
                    self._interrupted_active_seq = None
                raise
            except Exception as exc:
                err_cls = type(exc).__name__
                raw_status = getattr(exc, "status", None)
                status_code = (
                    int(raw_status) if isinstance(raw_status, int) and not isinstance(raw_status, bool) else None
                )
                self.errors.append((item.item_kind, err_cls))
                if self._on_error is not None:
                    with suppress(Exception):
                        self._on_error(item.item_kind, err_cls, status_code)
                if self._interrupted_active_seq == item.seq:
                    self._interrupted_active_seq = None
            finally:
                self._active_task = None
                self._active_cancel = None
                self._active_item = None
                self._speaking = False
                self._stopped_event.set()
                if self._on_state_change is not None:
                    with suppress(Exception):
                        self._on_state_change(False)
                if not self._heap:
                    self._idle_event.set()

    def is_turn_cancelled(self, turn_id: int) -> bool:
        return turn_id in self._cancelled_turns

    def mark_turn_cancelled_sync(self, turn_id: int) -> int:
        """Synchronously drop queued chunks for `turn_id` and signal active cancel.

        Safe to call from synchronous code paths before awaiting `cancel_turn()`.
        Does NOT pause the coordinator, allowing a newer turn to speak immediately.
        """
        if turn_id not in self._cancelled_turns:
            self._cancelled_turns.append(turn_id)
        kept: list[_SpeechItem] = []
        dropped = 0
        while self._heap:
            it = heapq.heappop(self._heap)
            if it.turn_id == turn_id:
                dropped += 1
            else:
                kept.append(it)
        for k in kept:
            heapq.heappush(self._heap, k)
        if self._active_item is not None and self._active_item.turn_id == turn_id:
            self._interrupted_active_seq = self._active_item.seq
            if self._active_cancel is not None:
                self._active_cancel.set()
            if self._active_task is not None and not self._active_task.done():
                self._active_task.cancel()
            dropped += 1
        if dropped:
            self.interrupt_count += 1
        if not self._heap and self._active_item is None:
            self._idle_event.set()
        return dropped

    async def cancel_turn(self, turn_id: int, reason: str = "ptt_barge_in") -> int:
        """Idempotently cancel only active and queued speech belonging to `turn_id`.

        Leaves unrelated turns, deferred completions, and global `_paused` intact
        so a new push-to-talk turn can speak cleanly without manual queue resume.
        """
        dropped = self.mark_turn_cancelled_sync(turn_id)
        if dropped and self._on_interrupt is not None:
            with suppress(Exception):
                res = self._on_interrupt(reason)
                if asyncio.iscoroutine(res):
                    await res
        if self._active_item is not None and self._active_item.turn_id == turn_id:
            await self.wait_until_stopped(timeout=1.0)
        return dropped

    async def interrupt(self, reason: str = "user_interrupt") -> int:
        """Pause output and cancel active speech; preserve unplayed completions once."""
        self._paused = True
        self.interrupt_count += 1
        preserved = 0
        kept: list[_SpeechItem] = []
        while self._heap:
            it = heapq.heappop(self._heap)
            if self.preserve_completions and it.priority == int(SpeechPriority.COMPLETION):
                if self._defer_completion_once(it):
                    preserved += 1
            elif it.priority == int(SpeechPriority.USER_RESPONSE):
                kept.append(it)
        if self._active_item is not None:
            self._interrupted_active_seq = self._active_item.seq
            if self.preserve_completions and self._active_item.priority == int(SpeechPriority.COMPLETION):
                if self._defer_completion_once(self._active_item, front=True):
                    preserved += 1
        for k in kept:
            heapq.heappush(self._heap, k)
        if self._active_cancel is not None:
            self._active_cancel.set()
        if self._active_task is not None and not self._active_task.done():
            self._active_task.cancel()
        if self._on_interrupt is not None:
            with suppress(Exception):
                res = self._on_interrupt(reason)
                if asyncio.iscoroutine(res):
                    await res
        await self.wait_until_stopped(timeout=1.0)
        return preserved

    def resume_for_user_response(self) -> None:
        """Clear pause flag for a fresh user-initiated reply without replaying deferred completions."""
        if not self._paused or self._closed:
            return
        self._paused = False
        if self._heap:
            self._idle_event.clear()
            self._ensure_worker()
            self._wake.set()

    def resume_queue(self) -> int:
        """Re-enqueue deferred completions in deterministic (priority, seq) order."""
        requeued = 0
        if self._deferred_completions:
            self._deferred_completions.sort(key=lambda it: (it.priority, it.seq))
            for it in self._deferred_completions:
                if it.seq in self._spoken_seqs:
                    continue
                heapq.heappush(self._heap, it)
                requeued += 1
            self._deferred_completions.clear()
        self._paused = False
        if self._heap:
            self._idle_event.clear()
            self._ensure_worker()
            self._wake.set()
        return requeued

    async def wait_idle(self, *, timeout: float | None = None) -> None:
        if timeout is not None:
            async with asyncio.timeout(timeout):
                await self._idle_event.wait()
        else:
            await self._idle_event.wait()

    async def close(self) -> None:
        self._closed = True
        self._wake.set()
        if self._active_cancel is not None:
            self._active_cancel.set()
        if self._active_task is not None and not self._active_task.done():
            self._active_task.cancel()
        if self._on_interrupt is not None:
            with suppress(Exception):
                res = self._on_interrupt("speech_coordinator_closed")
                if asyncio.iscoroutine(res):
                    await res
        if self._worker is not None and not self._worker.done():
            self._worker.cancel()
            with suppress(asyncio.CancelledError):
                await self._worker
        self._worker = None
        self._heap.clear()
        self._idle_event.set()


__all__ = [
    "SpeakFn",
    "SpeechCoordinator",
    "SpeechPriority",
    "split_for_natural_speech",
]
