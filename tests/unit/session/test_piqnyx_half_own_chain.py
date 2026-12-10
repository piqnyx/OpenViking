# piqnyx: the trouble of a half is judged by its own chain (PLAN-forma, кусок 5).
# SPDX-License-Identifier: AGPL-3.0
"""What becomes of the archive when a part is cut and one of its halves fails.

The cut (`run_in_parts`, `piqnyx_parts.py`) ran the halves of a part inside the `except`
that caught the part's own trouble. An error raised there -- in the loop, in the backend,
in the step's repeats -- carries the error being handled as its `__context__`, and the
judges of an error read the whole chain: the step's (`curable`), the cut's
(`door_refused_as_too_heavy`, `refused_for_its_content`) and the backend's (the door's
overflow, `openai_vlm`). A half was judged by its parent's trouble:

- the door refused the part by weight, and an answer of the half that could not be used
  was cut by weight down to a piece of one message and failed the archive with no record
  (found by the reviewer, Н3); a refusal of the half's content went the same way, and
  after the handle's verdict it failed the archive at once;
- the whole part's answer could not be used, and a bug of ours or a file error in a half
  was taken for a refusal of that half's content: its message was left out with a record
  instead of the archive failing aloud (found by the reviewer, Н4);
- after a cut by weight a storm in a half was not waited out: «too heavy» stood in its
  chain, and waiting does not cure a weight.

Now a half is cut after its parent's `except` is left, and its trouble is judged by its own
chain alone, the way the trouble of a whole part is.

The seam: phase 2 of a real `Session` over the real compressor, loop and OpenAI backend
(`piqnyx_memory_stand`); the stands are the storage, the client of the door and, where a
test asks for its verdict, the proxy's price handle (`openai_vlm.priced_or_too_heavy`).
"""

from __future__ import annotations

import pytest
from piqnyx_memory_stand import (
    Cut,
    Door,
    Request,
    SessionStand,
    archive,
    assistant,
    honest,
    remember,
    user,
    write_config,
)

from openviking.models.vlm.backends import openai_vlm
from openviking.service.task_tracker import TaskStatus
from openviking.utils import piqnyx_persistence
from openviking.utils.piqnyx_price import TooHeavyForTheDoor
from openviking_cli.utils.config.open_viking_config import OpenVikingConfigSingleton

STEP = "long_term_memory_extraction"
EXTRACTION_UNUSABLE = "memory extraction: the model's final answer could not be used"
ANNA = "viking://user/default/memories/entities/person/anna.md"
BORIS = "viking://user/default/memories/entities/person/boris.md"
# A piece of one message this small the door would still refuse is the ceiling's fault.
TOO_HEAVY_AT_THE_FLOOR = "no bigger than 1000 characters is still too heavy for the door"


class DoorAnswer(Exception):
    """What the client of the door raises for an answer that is not a 200: the status and
    the door's words, the way the OpenAI client words them."""

    def __init__(self, status_code: int, message: str):
        super().__init__(f"Error code: {status_code} - {{'error': {{'message': '{message}'}}}}")
        self.status_code = status_code


class DoorDropped(Exception):
    """The road to the door broke before an answer came: no status at all."""


def overflow() -> DoorAnswer:
    return DoorAnswer(
        400,
        "The input token count (300000) exceeds the maximum number of tokens allowed (245000)",
    )


def content_refusal() -> DoorAnswer:
    return DoorAnswer(400, "The request was blocked by the content policy (PROHIBITED_CONTENT)")


def storm() -> DoorAnswer:
    return DoorAnswer(503, "The model is overloaded. Please try again later.")


def dropped() -> DoorDropped:
    return DoorDropped("Connection error.")


def our_bug() -> TypeError:
    return TypeError("'NoneType' object is not subscriptable")


def file_error() -> PermissionError:
    return PermissionError(13, "Permission denied")


def whole(request: Request) -> bool:
    """The request of the whole archive: all four lines of the conversation."""
    return len(request.said) >= 4


def speaks_of(request: Request, words: str) -> bool:
    return any(words in line for line in request.said)


@pytest.fixture(autouse=True)
def config_of_its_own(monkeypatch, tmp_path):
    config = tmp_path / "ov.conf"
    monkeypatch.setenv("OPENVIKING_CONFIG_FILE", str(config))
    write_config(config, tmp_path / "data")
    yield
    OpenVikingConfigSingleton.reset_instance()


@pytest.fixture
def waits(monkeypatch):
    """The waits of the step's repeats until cured; they pass no time here."""
    told = []

    async def no_time(seconds):
        told.append(seconds)

    monkeypatch.setattr(piqnyx_persistence, "_sleep", no_time)
    return told


def weigh_by(monkeypatch, weight: str, *, heavy=whole):
    """Who refuses a request by weight: the proxy's price handle before it leaves, or the
    door itself, with its overflow words. Returns the door's own part of the script."""
    if weight == "handle":

        async def handle(kwargs, **_kwargs):
            if heavy(Request(kwargs, 0)):
                raise TooHeavyForTheDoor(300000, 245000, "handle")
            return None

        monkeypatch.setattr(openai_vlm, "priced_or_too_heavy", handle)
        return lambda request: False

    def door_says_too_heavy(request: Request) -> bool:
        if heavy(request):
            raise overflow()
        return False

    return door_says_too_heavy


def refused(stand: SessionStand):
    return (stand.storage.marker(archive(1), ".meta.json") or {}).get("refused_messages") or []


def closed(stand: SessionStand) -> bool:
    return (
        stand.storage.marker(archive(1), ".done") is not None
        and stand.storage.marker(archive(1), ".failed.json") is None
    )


POISONED = [remember(1, "anna"), assistant(1), user(2, "poison remember boris"), assistant(2)]
TWO_FACTS = [remember(1, "anna"), assistant(1), remember(2, "boris"), assistant(2)]


@pytest.mark.asyncio
@pytest.mark.parametrize("weight", ["door", "handle"])
@pytest.mark.parametrize("answer", ["words", "cut at the limit"])
async def test_an_answer_that_cannot_be_used_in_a_half_cut_by_weight_is_left_out_with_a_record(
    monkeypatch, tmp_path, weight, answer
):
    # The archive is too heavy as a whole and is cut in halves by turns. One message of the
    # second half makes the model answer with words (or the door cuts the answer at the
    # output limit). That message is left out with a record, as without the cut; the cut by
    # weight does not take it for a weight: with the door's refusal it used to be cut by
    # weight down to a piece of one message and the archive failed with no record (Н3).
    too_heavy = weigh_by(monkeypatch, weight)

    def extraction(request: Request):
        too_heavy(request)
        if speaks_of(request, "poison"):
            return "this is not json" if answer == "words" else Cut(honest(request)[:20])
        return honest(request)

    stand = SessionStand(monkeypatch, tmp_path, door=Door(extraction=extraction))
    await stand.run(1, POISONED, "t1")
    await stand.close()

    failed = stand.storage.marker(archive(1), ".failed.json")
    assert failed is None, failed["error"]
    assert [record["message_id"] for record in refused(stand)] == ["u2"]
    kind = "parse_error" if answer == "words" else "length"
    assert refused(stand)[0]["reason"] == f"{EXTRACTION_UNUSABLE} ({kind})"
    assert stand.storage.memories() == [ANNA]
    assert closed(stand)
    assert not any("in two pieces by its text" in stage for stage in stand.stages), stand.stages
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
@pytest.mark.parametrize("weight", ["door", "handle"])
async def test_a_refusal_of_the_content_of_a_half_cut_by_weight_is_left_out_with_a_record(
    monkeypatch, tmp_path, weight
):
    # The door refuses the content of one message of a half the weight cut made. It is left
    # out with a record, as it is when no weight came before: after the handle's verdict the
    # refusal used to fail the archive at once («too heavy» in its chain is no refusal of
    # content); after the door's, it was cut by weight down to a piece of one message.
    too_heavy = weigh_by(monkeypatch, weight)

    def extraction(request: Request):
        too_heavy(request)
        if speaks_of(request, "poison"):
            raise content_refusal()
        return honest(request)

    stand = SessionStand(monkeypatch, tmp_path, door=Door(extraction=extraction))
    await stand.run(1, POISONED, "t1")
    await stand.close()

    failed = stand.storage.marker(archive(1), ".failed.json")
    assert failed is None, failed["error"]
    assert [record["message_id"] for record in refused(stand)] == ["u2"]
    assert "PROHIBITED_CONTENT" in refused(stand)[0]["reason"]
    assert stand.storage.memories() == [ANNA]
    assert closed(stand)
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
@pytest.mark.parametrize("weight", ["door", "handle"])
@pytest.mark.parametrize("trouble", ["503", "dropped"])
async def test_a_storm_in_a_half_cut_by_weight_is_waited_out(
    monkeypatch, tmp_path, waits, weight, trouble
):
    # After the cut by weight the first half meets a storm at the door, longer than the
    # quick repeats. It is waited out (by the link it hit since 10.12, by the step before), as
    # for a part no cut came before (PIQNYX.md, stage 1); it used to see «too heavy» of the parent in the storm's chain,
    # give up waiting and fail the archive.
    too_heavy = weigh_by(monkeypatch, weight)

    def extraction(request: Request):
        too_heavy(request)
        if speaks_of(request, "remember anna") and not waits:
            raise storm() if trouble == "503" else dropped()
        return honest(request)

    stand = SessionStand(monkeypatch, tmp_path, door=Door(extraction=extraction))
    await stand.run(1, TWO_FACTS, "t1")
    await stand.close()

    failed = stand.storage.marker(archive(1), ".failed.json")
    assert failed is None, failed["error"]
    assert waits, "the step never waited"
    # piqnyx (PLAN-razliv, 10.12): the storm is waited out by the link it hit (the loop's request,
    # `until_cured`), not by the step: the step is never repeated, the chain is not begun again.
    assert not any(stage.startswith(f"repeating {STEP}") for stage in stand.stages), stand.stages
    assert refused(stand) == []
    assert stand.storage.memories() == [ANNA, BORIS]
    assert closed(stand)
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
@pytest.mark.parametrize("whole_answer", ["words", "cut at the limit"])
@pytest.mark.parametrize("trouble", ["our bug", "file error"])
async def test_trouble_of_no_content_in_a_half_of_an_unusable_part_fails_the_archive(
    monkeypatch, tmp_path, whole_answer, trouble
):
    # The answer to the whole archive cannot be used, so the part is cut to find the message
    # that earns it. The first half passes; the second meets a bug of ours (or a file error):
    # that is nobody's content, and it goes up as it would with no cut before it -- the
    # archive fails aloud, the half done stays done. It used to be taken for a refusal of
    # that half's content, and its message was left out with a record (Н4).
    def extraction(request: Request):
        if whole(request):
            return "this is not json" if whole_answer == "words" else Cut(honest(request)[:20])
        if speaks_of(request, "remember boris"):
            raise our_bug() if trouble == "our bug" else file_error()
        return honest(request)

    stand = SessionStand(monkeypatch, tmp_path, door=Door(extraction=extraction))
    await stand.run(1, TWO_FACTS, "t1")
    await stand.close()

    assert refused(stand) == []
    assert stand.storage.marker(archive(1), ".done") is None
    failed = stand.storage.marker(archive(1), ".failed.json")
    assert failed is not None and failed["stage"] == "memory_extraction"
    words = "not subscriptable" if trouble == "our bug" else "Permission denied"
    assert words in failed["error"], failed["error"]
    assert sorted(failed["completed_memory_steps"]["long_term"]) == ["a1", "u1"]
    assert stand.storage.memories() == [ANNA]
    assert (await stand.task("t1")).status == TaskStatus.FAILED


@pytest.mark.asyncio
@pytest.mark.parametrize("trouble", ["our bug", "file error"])
async def test_trouble_of_no_content_with_no_part_before_it_fails_the_archive(
    monkeypatch, tmp_path, trouble
):
    # The guard of the one above: the same trouble on the whole archive, nothing cut before.
    def extraction(request: Request):
        if speaks_of(request, "remember boris"):
            raise our_bug() if trouble == "our bug" else file_error()
        return honest(request)

    stand = SessionStand(monkeypatch, tmp_path, door=Door(extraction=extraction))
    await stand.run(1, TWO_FACTS, "t1")
    await stand.close()

    assert refused(stand) == []
    assert stand.storage.marker(archive(1), ".done") is None
    failed = stand.storage.marker(archive(1), ".failed.json")
    words = "not subscriptable" if trouble == "our bug" else "Permission denied"
    assert failed is not None and words in failed["error"], failed
    assert stand.storage.memories() == []
    assert (await stand.task("t1")).status == TaskStatus.FAILED


@pytest.mark.asyncio
@pytest.mark.parametrize("weight", ["door", "handle"])
async def test_a_half_still_too_heavy_is_cut_further_by_messages(monkeypatch, tmp_path, weight):
    # A guard: a half the weight refuses again is cut again -- one turn by its messages --
    # and every fact comes through; nothing is left out.
    too_heavy = weigh_by(monkeypatch, weight, heavy=lambda request: len(request.said) >= 2)

    def extraction(request: Request):
        too_heavy(request)
        return honest(request)

    stand = SessionStand(monkeypatch, tmp_path, door=Door(extraction=extraction))
    await stand.run(1, TWO_FACTS, "t1")
    await stand.close()

    failed = stand.storage.marker(archive(1), ".failed.json")
    assert failed is None, failed["error"]
    assert refused(stand) == []
    assert stand.storage.memories() == [ANNA, BORIS]
    assert sum("halves by messages" in stage for stage in stand.stages) == 2, stand.stages
    assert closed(stand)
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
@pytest.mark.parametrize("trouble", ["content refusal", "words", "cut at the limit"])
async def test_a_part_refused_for_its_content_is_cut_down_to_the_message_left_out(
    monkeypatch, tmp_path, trouble
):
    # A guard: no weight at all. The door refuses the content of one message (or the model
    # cannot answer it): the part and then its half are refused the same way, the half is cut
    # down to that message, and it alone is left out with a record.
    def extraction(request: Request):
        if speaks_of(request, "poison"):
            if trouble == "content refusal":
                raise content_refusal()
            return "this is not json" if trouble == "words" else Cut(honest(request)[:20])
        return honest(request)

    stand = SessionStand(monkeypatch, tmp_path, door=Door(extraction=extraction))
    await stand.run(1, POISONED, "t1")
    await stand.close()

    failed = stand.storage.marker(archive(1), ".failed.json")
    assert failed is None, failed["error"]
    assert [record["message_id"] for record in refused(stand)] == ["u2"]
    assert stand.storage.memories() == [ANNA]
    assert closed(stand)
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
