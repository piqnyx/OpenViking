# piqnyx: a failed merge does not leave its siblings orphaned (PLAN-razliv, 10.12).
# SPDX-License-Identifier: AGPL-3.0
"""The merges of one request's memory types go to their batches together
(`_submit_grouped_merge_request`). When one of them failed for good -- the door refused it by
weight or content, raised under the strict mode -- the step cut the part and extracted its halves
again, while a sibling merge waiting out a storm went on and later wrote the whole part's
patches: merged twice (Fable, 10.12, 3). The siblings not yet done are cancelled now: their
batch sees no one waiting and writes nothing.

The seam: the function itself, the batches standing in (each `submit` is one memory type's).
"""

import asyncio

import pytest

from openviking.session.memory import streaming_memory_updater as module
from openviking.session.memory.streaming_memory_updater import StreamingMemoryUpdater


class Refused(Exception):
    pass


class Batches:
    """The memory types' batches: `x` fails for good, `y` waits out a storm until cancelled."""

    def __init__(self):
        self.y_waiting = asyncio.Event()
        self.y_cancelled = False

    async def submit_x(self, _request):
        await self.y_waiting.wait()
        raise Refused("the door refused the merge of x")

    async def submit_y(self, _request):
        self.y_waiting.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.y_cancelled = True
            raise


@pytest.fixture
def two_types(monkeypatch):
    batches = Batches()
    monkeypatch.setattr(
        module, "split_request_by_merge_group", lambda _request: [("x", "x"), ("y", "y")]
    )

    async def batcher(_self, key):
        return type(
            "B", (), {"submit": staticmethod(batches.submit_x if key == "x" else batches.submit_y)}
        )

    monkeypatch.setattr(StreamingMemoryUpdater, "_get_group_batcher", batcher)
    return batches


@pytest.mark.asyncio
async def test_when_one_merge_fails_the_siblings_still_waiting_are_cancelled(two_types):
    updater = StreamingMemoryUpdater(registry=object())
    with pytest.raises(Refused):
        await asyncio.wait_for(updater._submit_grouped_merge_request(object()), timeout=5)
    assert two_types.y_cancelled, "the sibling merge was left waiting on its own"


@pytest.mark.asyncio
async def test_when_the_spill_is_cancelled_every_merge_is_cancelled(two_types):
    two_types.submit_x = two_types.submit_y  # neither fails: both wait
    updater = StreamingMemoryUpdater(registry=object())
    task = asyncio.ensure_future(updater._submit_grouped_merge_request(object()))
    await asyncio.wait_for(two_types.y_waiting.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert two_types.y_cancelled


@pytest.mark.asyncio
async def test_a_spill_cancelled_while_the_batches_are_fetched_starts_no_merge(monkeypatch):
    # The batches are fetched under a lock; a cancel there must not leave an earlier type's merge
    # started with no one to wait for it or cancel it.
    started: list[str] = []
    fetching_y = asyncio.Event()
    monkeypatch.setattr(
        module, "split_request_by_merge_group", lambda _request: [("x", "x"), ("y", "y")]
    )

    async def submit(request):
        started.append(request)
        await asyncio.Event().wait()

    async def batcher(_self, key):
        if key == "y":
            fetching_y.set()
            await asyncio.Event().wait()
        return type("B", (), {"submit": staticmethod(submit)})

    monkeypatch.setattr(StreamingMemoryUpdater, "_get_group_batcher", batcher)
    updater = StreamingMemoryUpdater(registry=object())
    task = asyncio.ensure_future(updater._submit_grouped_merge_request(object()))
    await asyncio.wait_for(fetching_y.wait(), timeout=5)
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.05)
    assert started == []
