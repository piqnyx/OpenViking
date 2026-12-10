# piqnyx: a link of the memory chain waits out the storm itself (PLAN-razliv, 10.12).
# SPDX-License-Identifier: AGPL-3.0
"""A storm at the door is waited out by the link it hit, not by the whole chain.

Before: a link of the chain -- a request of the extraction's loop or a merge -- had three quick
repeats; when the storm outlasted them, the error went up, the step's repeats ran the whole
extraction again from its first request, and what the failed run had written (events, other
memory types) was written again on a memory it had already changed (trace of 10.12: the first
extraction request answered 200 thirteen times over). Now the link waits until the door answers,
by the same judge and pauses as the step's repeats (`piqnyx_persistence.until_cured`), and what
the chain has done stays done.

A merge runs in the updater's batch, a task of its own: cancelling the spill does not cancel it.
A merge waiting out a storm stops as soon as no one waits for its answer, and writes nothing.

The seam: phase 2 of a real `Session` over the real compressor, loop and OpenAI backend
(`piqnyx_memory_stand`); the stands are the storage and the client of the door.
"""

from __future__ import annotations

import asyncio
import json
import time

import pytest
from piqnyx_memory_stand import (
    EXTRACTION,
    MERGE,
    Door,
    SessionStand,
    archive,
    assistant,
    call_read,
    entities,
    honest,
    remember,
    write_config,
)

from openviking.session.memory import streaming_memory_updater as streaming_module
from openviking.utils import piqnyx_persistence
from openviking_cli.utils.config.open_viking_config import OpenVikingConfigSingleton

ANNA = "viking://user/default/memories/entities/person/anna.md"
# More storms in a row than a link's own quick repeats outlast (openai_vlm: three).
LONG_STORM = 6


class DoorAnswer(Exception):
    """What the client of the door raises for an answer that is not a 200."""

    def __init__(self, status_code: int, message: str):
        super().__init__(f"Error code: {status_code} - {{'error': {{'message': '{message}'}}}}")
        self.status_code = status_code


def storm() -> DoorAnswer:
    return DoorAnswer(503, "The model is overloaded. Please try again later.")


@pytest.fixture(autouse=True)
def config_of_its_own(monkeypatch, tmp_path):
    config = tmp_path / "ov.conf"
    monkeypatch.setenv("OPENVIKING_CONFIG_FILE", str(config))
    write_config(config, tmp_path / "data")
    yield
    OpenVikingConfigSingleton.reset_instance()


@pytest.fixture
def waits(monkeypatch):
    """The waits until cured; they pass no time here."""
    told = []

    async def no_time(seconds):
        told.append(seconds)
        await asyncio.sleep(0)

    monkeypatch.setattr(piqnyx_persistence, "_sleep", no_time)
    return told


def closed(stand: SessionStand) -> bool:
    return (
        stand.storage.marker(archive(1), ".done") is not None
        and stand.storage.marker(archive(1), ".failed.json") is None
    )


def chain_begun(request) -> bool:
    """The extraction's first request of a chain: the system text and the two given messages,
    nothing the chain added (a file read comes back as one more message)."""
    return request.kind == EXTRACTION and len(request.messages) <= 3


def first_requests(stand: SessionStand, since: int = 0):
    """How many times the extraction's chain began, among the requests from `since` on."""
    return [request for request in stand.door.requests[since:] if chain_begun(request)]


def anna_and_bob(request) -> str:
    """The second spill's extraction: anna's card written anew and bob -- anna's card exists,
    so the memory merges it (as in test_piqnyx_write_losses)."""
    answer = json.loads(entities("anna", "bob"))
    answer["entities"][0]["content"] = "# anna\nanna likes tea."
    return json.dumps(answer)


def merged(_request) -> str:
    """The merge's answer: anna (the file read for it as page 1) with the new words, and bob."""
    return json.dumps(
        {
            "entities": [
                {
                    "page_id": 1,
                    "category": "person",
                    "name": "anna",
                    "content": "# anna\nanna likes tea.",
                },
                {
                    "page_id": 100,
                    "category": "person",
                    "name": "bob",
                    "content": "# bob\nbob was spoken of.",
                },
            ],
            "delete_ids": [],
        }
    )


def first_honest_then(answer):
    """The first spill's extraction honest (anna written), every later one `answer`."""
    asked: list = []

    def extraction(request):
        if chain_begun(request):
            asked.append(request)
        return honest(request) if len(asked) <= 1 else answer(request)

    return extraction


ANNA_SPOKEN = [remember(1, "anna"), assistant(1)]
ANNA_AGAIN = [remember(2, "anna", "bob"), assistant(2)]


@pytest.mark.asyncio
async def test_a_long_storm_on_a_merge_is_waited_out_by_the_merge(monkeypatch, tmp_path, waits):
    storms = {"left": LONG_STORM}

    def merge(request):
        if storms["left"] > 0:
            storms["left"] -= 1
            raise storm()
        return merged(request)

    stand = SessionStand(
        monkeypatch, tmp_path, door=Door(extraction=first_honest_then(anna_and_bob), merge=merge)
    )
    try:
        await stand.run(1, ANNA_SPOKEN, "t1")
        since = len(stand.door.requests)
        await stand.run(2, ANNA_AGAIN, "t2")
    finally:
        await stand.close()

    assert stand.storage.marker(archive(2), ".failed.json") is None
    assert stand.storage.marker(archive(2), ".done") is not None
    assert "anna likes tea." in stand.storage.files[ANNA]
    # The second spill's extraction answers at once (its file came prefetched): one request.
    # Begun again after the merge's failure, it would have gone more than once.
    assert [request.kind for request in stand.door.requests[since:]].count(EXTRACTION) == 1
    assert len(stand.door.of(MERGE)) == LONG_STORM + 1
    assert waits, "the merge waited between its tries"


@pytest.mark.asyncio
async def test_a_long_storm_inside_the_extraction_keeps_what_the_chain_has_done(
    monkeypatch, tmp_path, waits
):
    storms = {"left": LONG_STORM}

    def extraction(request):
        if chain_begun(request):
            # The chain's first request: the model reads a file first.
            return call_read(ANNA)
        if storms["left"] > 0:
            storms["left"] -= 1
            raise storm()
        return honest(request)

    stand = SessionStand(monkeypatch, tmp_path, door=Door(extraction=extraction))
    try:
        await stand.run(1, ANNA_SPOKEN, "t1")
    finally:
        await stand.close()

    assert closed(stand)
    assert ANNA in stand.storage.memories()
    # The storm hit the chain's second request; the first one was not asked again.
    assert len(first_requests(stand)) == 1


@pytest.mark.asyncio
async def test_a_merge_waiting_out_a_storm_stops_when_the_spill_is_cancelled(
    monkeypatch, tmp_path, waits
):
    stormy = {"on": True}

    def merge(request):
        if stormy["on"]:
            raise storm()
        return merged(request)

    stand = SessionStand(
        monkeypatch, tmp_path, door=Door(extraction=first_honest_then(anna_and_bob), merge=merge)
    )
    try:
        await stand.run(1, ANNA_SPOKEN, "t1")
        before = stand.storage.files[ANNA]
        run = asyncio.ensure_future(stand.run(2, ANNA_AGAIN, "t2"))
        # Until the merge has met the storm past its own quick repeats. The batch of the merges
        # runs on a timer of real time, so real time is let pass (a bound, not a wait to tune).
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and len(stand.door.of(MERGE)) <= LONG_STORM:
            await asyncio.sleep(0)
        assert len(stand.door.of(MERGE)) > LONG_STORM, "the merge never met the storm"
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        asked_when_cancelled = len(stand.door.of(MERGE))
        # The storm passes after the spill was cancelled; a second of real time for a merge
        # still waiting to ask again and write.
        stormy["on"] = False
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            await asyncio.sleep(0)
    finally:
        await stand.close()

    # No one waits for the merge's answer: once the spill was cancelled, the merge stopped
    # asking (at most the request already on its way), and nothing of it was written.
    assert len(stand.door.of(MERGE)) <= asked_when_cancelled + 1
    assert stand.storage.files[ANNA] == before


@pytest.mark.asyncio
async def test_a_merge_cancelled_during_its_wait_does_not_write_when_the_storm_has_passed(
    monkeypatch, tmp_path
):
    # The spill is cancelled and the storm passes while the merge sleeps between its tries:
    # the next try would get the answer and write it. The merge asks again after the wait.
    stormy = {"on": True}
    spill = {}

    def merge(request):
        if stormy["on"]:
            raise storm()
        return merged(request)

    async def during_the_wait(_seconds):
        if "run" in spill and not spill.get("cancelled"):
            spill["cancelled"] = True
            spill["run"].cancel()
            stormy["on"] = False
            # Let the cancel reach the batch's submitters before the wait ends.
            for _ in range(100):
                await asyncio.sleep(0)
        await asyncio.sleep(0)

    monkeypatch.setattr(piqnyx_persistence, "_sleep", during_the_wait)
    stand = SessionStand(
        monkeypatch, tmp_path, door=Door(extraction=first_honest_then(anna_and_bob), merge=merge)
    )
    try:
        stormy["on"] = False
        await stand.run(1, ANNA_SPOKEN, "t1")
        stormy["on"] = True
        before = stand.storage.files[ANNA]
        spill["run"] = asyncio.ensure_future(stand.run(2, ANNA_AGAIN, "t2"))
        with pytest.raises(asyncio.CancelledError):
            await spill["run"]
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            await asyncio.sleep(0)
    finally:
        await stand.close()

    assert spill.get("cancelled"), "the merge never waited"
    assert stand.storage.files[ANNA] == before


@pytest.mark.asyncio
async def test_a_merge_answered_after_its_spill_was_cancelled_writes_nothing(monkeypatch, tmp_path):
    # The merge's request is on its way to the door when the spill is cancelled; the door then
    # answers 200. No one waits for the answer any more: it is not written (Fable, 10.12, 1).
    stand = SessionStand(
        monkeypatch, tmp_path, door=Door(extraction=first_honest_then(anna_and_bob), merge=merged)
    )
    real_create = stand.door.chat.completions.create
    held = {"hold": False, "on_its_way": False}
    gate = asyncio.Event()

    async def create(**body):
        if held["hold"] and "memory patch merge agent" in str(body["messages"][0]["content"]):
            held["on_its_way"] = True
            await gate.wait()
        return await real_create(**body)

    stand.door.chat.completions.create = create
    try:
        await stand.run(1, ANNA_SPOKEN, "t1")
        before = stand.storage.files[ANNA]
        held["hold"] = True
        run = asyncio.ensure_future(stand.run(2, ANNA_AGAIN, "t2"))
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not held["on_its_way"]:
            await asyncio.sleep(0)
        assert held["on_its_way"], "the merge's request never left"
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        # The door answers the request that was on its way.
        gate.set()
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            await asyncio.sleep(0)
    finally:
        gate.set()
        await stand.close()

    assert stand.storage.files[ANNA] == before
    assert not any(uri.endswith("/bob.md") for uri in stand.storage.memories())


@pytest.mark.asyncio
async def test_a_cancelled_spill_does_not_leave_its_merge_holding_the_batch_through_the_pause(
    monkeypatch, tmp_path
):
    # Fable (10.12, 4): after the cancel the merge slept out its pause (up to 900 s) before asking
    # whether anyone waits, holding its memory type's batch all that time. Here a pause of a real
    # minute; the batch must be free within a few seconds of the cancel.
    monkeypatch.setenv(piqnyx_persistence.ENV_BASE_SECONDS, "60")
    monkeypatch.setenv(piqnyx_persistence.ENV_MAX_SECONDS, "60")
    real_sleep = piqnyx_persistence._sleep
    pausing = asyncio.Event()

    async def pause(seconds):
        pausing.set()
        await real_sleep(seconds)

    monkeypatch.setattr(piqnyx_persistence, "_sleep", pause)

    def merge(_request):
        raise storm()

    stand = SessionStand(
        monkeypatch, tmp_path, door=Door(extraction=first_honest_then(anna_and_bob), merge=merge)
    )

    def batches_busy() -> bool:
        return any(
            batcher._flush_lock.locked()
            for updater in streaming_module._streaming_memory_updater_registry.values()
            for batcher in updater._group_batchers.values()
        )

    try:
        stand.door.merge = merged
        await stand.run(1, ANNA_SPOKEN, "t1")
        stand.door.merge = merge
        run = asyncio.ensure_future(stand.run(2, ANNA_AGAIN, "t2"))
        await asyncio.wait_for(pausing.wait(), timeout=30)
        assert batches_busy(), "the merge did not hold its batch while it paused"
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and batches_busy():
            await asyncio.sleep(0.05)
        assert not batches_busy(), "the merge held its batch through the pause after the cancel"
    finally:
        await stand.close()
