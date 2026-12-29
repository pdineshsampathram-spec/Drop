"""Offline tests for single-owner SpeechCoordinator priority, chunking, and interruption."""

from __future__ import annotations

import asyncio

from freefall.audio.speech_coordinator import SpeechCoordinator, SpeechPriority, split_for_natural_speech


def test_split_for_natural_speech_preserves_abbreviations_decimals_and_urls():
    assert split_for_natural_speech("   ") == []
    short = "Dr. Rao tested v4.6 on ai.meta.com today."
    assert split_for_natural_speech(short, max_chunk_chars=320) == [short]

    long_text = (
        "Dr. Rao checked v4.6 benchmarks on ai.meta.com yesterday. "
        "It handled English, తెలుగు మరియు mixed commands reliably! "
        "The second clause, which is intentionally quite long with several words, stays grouped nicely; "
        "finally the last sentence finishes cleanly."
    )
    chunks = split_for_natural_speech(long_text, max_chunk_chars=80)
    assert len(chunks) >= 3
    assert all(len(c) <= 80 for c in chunks)
    assert " ".join(chunks) == " ".join(long_text.split())


def test_priority_order_no_overlap_and_progress_dedup():
    async def go():
        active = 0
        max_active = 0
        order: list[str] = []
        states: list[bool] = []
        gate = asyncio.Event()

        async def speak_fn(text: str, language: str, cancel: asyncio.Event) -> bool:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            order.append(text)
            await gate.wait()
            await asyncio.sleep(0.005)
            active -= 1
            return True

        coord = SpeechCoordinator(speak_fn, on_state_change=states.append)
        # First item starts immediately and waits on gate; subsequent items order by priority.
        assert coord.enqueue("progress-1", priority=SpeechPriority.PROGRESS, task_id="t1")
        assert not coord.enqueue("progress-1", priority=SpeechPriority.PROGRESS, task_id="t1")  # dedup
        await asyncio.sleep(0.01)
        assert coord.is_speaking is True
        # Stale progress superseded by newer progress for same task
        assert coord.enqueue("progress-2", priority=SpeechPriority.PROGRESS, task_id="t1")
        assert coord.enqueue("progress-3", priority=SpeechPriority.PROGRESS, task_id="t1")
        assert coord.enqueue("completion-1", priority=SpeechPriority.COMPLETION, task_id="t1")
        assert coord.enqueue("user-1", priority=SpeechPriority.USER_RESPONSE, task_id="t1")
        assert coord.pending_count == 3

        gate.set()
        await coord.wait_idle(timeout=2.0)
        assert max_active == 1  # strictly no overlapping playback
        assert order == ["progress-1", "user-1", "completion-1", "progress-3"]
        assert states[0] is True and states[-1] is False
        await coord.close()

    asyncio.run(go())


def test_interrupt_preserves_completion_once_and_resume_replays_cleanly():
    async def go():
        started = asyncio.Event()
        interrupted_reasons: list[str] = []
        spoken: list[str] = []
        task1_attempts = 0

        async def speak_fn(text: str, language: str, cancel: asyncio.Event) -> bool:
            nonlocal task1_attempts
            if text == "Task 1 finished.":
                task1_attempts += 1
                if task1_attempts == 1:
                    started.set()
                    try:
                        await asyncio.sleep(5.0)
                    except asyncio.CancelledError:
                        assert cancel.is_set()
                        raise
            spoken.append(text)
            return True

        coord = SpeechCoordinator(speak_fn, on_interrupt=lambda r: interrupted_reasons.append(r))
        try:
            done_flag = []
            coord.enqueue(
                "Task 1 finished.",
                priority=SpeechPriority.COMPLETION,
                task_id="t1",
                on_spoken=lambda: done_flag.append(1),
            )
            coord.enqueue("Task 2 progress.", priority=SpeechPriority.PROGRESS, task_id="t2")
            coord.enqueue("Direct answer.", priority=SpeechPriority.USER_RESPONSE, task_id="t3")
            await asyncio.wait_for(started.wait(), timeout=2.0)

            preserved = await coord.interrupt("barge_in")
            assert interrupted_reasons == ["barge_in"]
            assert preserved == 1
            assert coord.deferred_completion_count == 1
            assert await coord.wait_until_stopped(timeout=1.0) is True
            # Completion callback was NOT fired while interrupted
            assert done_flag == []

            # Resume replays deferred COMPLETION; dropped PROGRESS is gone
            requeued = coord.resume_queue()
            assert requeued == 1
            await coord.wait_idle(timeout=2.0)
            assert spoken == ["Direct answer.", "Task 1 finished."]
            assert done_flag == [1]

            # Resuming again never replays already-spoken completions
            assert coord.resume_queue() == 0
        finally:
            await coord.close()

    asyncio.run(go())


def test_chunked_enqueue_and_error_recording():
    async def go():
        spoken: list[str] = []

        async def speak_fn(text: str, language: str, cancel: asyncio.Event) -> bool:
            if text == "FAIL":
                raise RuntimeError("boom")
            spoken.append(text)
            return True

        coord = SpeechCoordinator(speak_fn)
        assert coord.enqueue_chunked("   ") == 0
        assert coord.enqueue_chunked("One. Two.", priority=SpeechPriority.PROGRESS, task_id="t9") == 1
        assert coord.enqueue("FAIL", priority=SpeechPriority.USER_RESPONSE)
        n = coord.enqueue_chunked(
            "Sentence one is here. Sentence two is here. Sentence three is here.",
            priority=SpeechPriority.USER_RESPONSE,
            max_chunk_chars=60,
        )
        assert n >= 2
        await coord.wait_idle(timeout=2.0)
        assert ("user_response", "RuntimeError") in list(coord.errors)
        assert "One. Two." in spoken
        await coord.close()

    asyncio.run(go())


def test_split_long_clause_and_word_wrapping_and_edge_cases():
    unpunctuated = " ".join(f"word{i}" for i in range(40))
    chunks = split_for_natural_speech(unpunctuated, max_chunk_chars=60)
    assert len(chunks) >= 4
    assert all(len(c) <= 60 for c in chunks)
    assert " ".join(chunks) == unpunctuated

    async def go():
        hold = asyncio.Event()
        started = asyncio.Event()
        seen: list[str] = []

        async def slow_then_false(text: str, language: str, cancel: asyncio.Event) -> bool:
            seen.append(text)
            if text == "hold":
                started.set()
                await hold.wait()
                return True
            if text == "incomplete-completion":
                return False
            return True

        coord = SpeechCoordinator(slow_then_false)
        assert coord.enqueue("   ") is False
        coord.enqueue("hold", priority=SpeechPriority.USER_RESPONSE)
        coord.enqueue("queued-completion", priority=SpeechPriority.COMPLETION, task_id="c1")
        await asyncio.wait_for(started.wait(), timeout=2.0)
        assert await coord.wait_until_stopped(timeout=0.02) is False
        # Interrupt preserves queued unplayed completion once
        assert await coord.interrupt("pause") == 1
        assert coord.deferred_completion_count == 1
        hold.set()
        await coord.wait_until_stopped(timeout=1.0)
        # Resume replays queued completion
        assert coord.resume_queue() == 1
        await coord.wait_idle(timeout=2.0)
        assert "queued-completion" in seen
        # Returning False defers completion without marking it spoken
        coord.enqueue("incomplete-completion", priority=SpeechPriority.COMPLETION, task_id="c2")
        await coord.wait_idle(timeout=2.0)
        assert coord.deferred_completion_count == 1
        await coord.close()
        assert coord.enqueue("after-close") is False

    asyncio.run(go())


def test_close_cancels_active_utterance_cleanly():
    async def go():
        started = asyncio.Event()

        async def block(text: str, language: str, cancel: asyncio.Event) -> bool:
            started.set()
            await asyncio.sleep(5.0)
            return True

        interrupted = []
        coord = SpeechCoordinator(block, on_interrupt=interrupted.append)
        coord.enqueue("blocking", priority=SpeechPriority.USER_RESPONSE)
        await asyncio.wait_for(started.wait(), timeout=2.0)
        await coord.close()
        assert interrupted == ["speech_coordinator_closed"]

    asyncio.run(go())
