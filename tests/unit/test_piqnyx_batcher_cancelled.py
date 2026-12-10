# piqnyx: a cancelled submission waiting in the batch's buffer is not processed (PLAN-razliv, 10.12).
# SPDX-License-Identifier: AGPL-3.0
"""The updater's batch takes its whole buffer when it flushes. A spill cancelled while its
submission waited in the buffer -- behind another spill's merge waiting out a storm under the
batch's lock -- was merged and written once the storm passed (Fable, 10.12, 2). A submission no
one waits for any more is left out of the batch.
"""

import asyncio

import pytest

from openviking.session.memory.utils.streaming_batcher import (
    StreamingBatcher,
    StreamingBatcherConfig,
)


@pytest.mark.asyncio
async def test_a_submission_cancelled_while_it_waited_in_the_buffer_is_not_processed():
    processed: list[list[str]] = []
    first_started = asyncio.Event()
    first_may_end = asyncio.Event()

    async def process_batch(items: list[str], _reason: str) -> str:
        processed.append(list(items))
        if items == ["first"]:
            # The first spill's merge waits out a storm, holding the batch's lock.
            first_started.set()
            await first_may_end.wait()
        return ",".join(items)

    batcher = StreamingBatcher(
        name="test",
        process_batch=process_batch,
        config=StreamingBatcherConfig(
            max_items_per_batch=1,
            max_wait_seconds=0.01,
            timer_check_interval_seconds=0.001,
        ),
    )
    try:
        first = asyncio.ensure_future(batcher.submit("first"))
        await asyncio.wait_for(first_started.wait(), timeout=5)
        second = asyncio.ensure_future(batcher.submit("second"))
        # The second submission is in the buffer; its flush waits for the batch's lock.
        await asyncio.sleep(0.05)
        assert processed == [["first"]]
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second
        # The storm passes: the first merge ends, the lock is free.
        first_may_end.set()
        assert await asyncio.wait_for(first, timeout=5) == "first"
        await asyncio.sleep(0.1)
    finally:
        first_may_end.set()
        await batcher.close()

    assert processed == [["first"]]


@pytest.mark.asyncio
async def test_the_submissions_still_waited_for_are_processed_without_the_cancelled_one():
    processed: list[list[str]] = []
    first_started = asyncio.Event()
    first_may_end = asyncio.Event()

    async def process_batch(items: list[str], _reason: str) -> str:
        processed.append(list(items))
        if items == ["first"]:
            first_started.set()
            await first_may_end.wait()
        return ",".join(items)

    batcher = StreamingBatcher(
        name="test",
        process_batch=process_batch,
        config=StreamingBatcherConfig(
            max_items_per_batch=1,
            max_wait_seconds=0.01,
            timer_check_interval_seconds=0.001,
        ),
    )
    try:
        first = asyncio.ensure_future(batcher.submit("first"))
        await asyncio.wait_for(first_started.wait(), timeout=5)
        cancelled = asyncio.ensure_future(batcher.submit("cancelled"))
        kept = asyncio.ensure_future(batcher.submit("kept"))
        await asyncio.sleep(0.05)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        first_may_end.set()
        assert await asyncio.wait_for(first, timeout=5) == "first"
        assert await asyncio.wait_for(kept, timeout=5) == "kept"
    finally:
        first_may_end.set()
        await batcher.close()

    assert ["cancelled"] not in processed
    assert not any("cancelled" in batch for batch in processed)
    assert any("kept" in batch for batch in processed)
