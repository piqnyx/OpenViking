# piqnyx: an answer of the model that cannot be used is not «no changes» (PLAN-instrumenty, step 2).
# SPDX-License-Identifier: AGPL-3.0
"""What becomes of the archive when the model answers the extraction or the merge with
nothing, or with words that are not the operations asked for.

Upstream's loop asks once more and then takes the answer for «no operations»: the step
passes, the archive is closed, not one fact is written. In the merge the same swallows
the patches of the whole group, for every commit in the batch. Here such an answer is an
`UnusableAnswer`. For the extraction the step does with it what it does for the summary
since PLAN-gorizont 3ж: a few repeats at once, then the part is cut down to the one
message that earns it, and that message is left out with a record. For the merge, since
PLAN-neraz, the merge alone is asked again, as many times, and then the patches of its
group go to the folder «unclassified» (`test_piqnyx_unclassified.py`): the extraction is
not repeated. An answer that can be read and holds no operations stays what it was: a
success.

The seam: phase 2 of a real `Session` over the real compressor, loop and updater
(`piqnyx_memory_stand`); the stands are the storage and the client of the door.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from piqnyx_memory_stand import (
    EXTRACTION,
    GARBAGE,
    MERGE,
    NOTHING,
    Door,
    MemoryStand,
    Request,
    SessionStand,
    archive,
    assistant,
    honest,
    remember,
    user,
    write_config,
)

from openviking.service.task_tracker import TaskStatus
from openviking.session.memory import StreamingMemoryUpdaterConfig
from openviking.session.memory.dataclass import MemoryTypeSchema
from openviking.session.memory.extract_loop import ExtractLoop
from openviking.session.memory.utils.memory_file_utils import MemoryFileUtils
from openviking.utils.piqnyx_persistence import UnusableAnswer, curable, refused_for_its_content
from openviking_cli.utils.config.open_viking_config import OpenVikingConfigSingleton

STEP = "long_term_memory_extraction"
EXTRACTION_UNUSABLE = "memory extraction: the model's final answer could not be used"
MERGE_UNUSABLE = "memory merge: the model's final answer could not be used"
# Upstream's loop asks an extraction up to four times before it gives up (three rounds and
# one more for the format), a merge twice (one round and one more); the step repeats the
# loop three times at once (`_MEMORY_EXTRACTION_MAX_RETRIES`).
ASKS_OF_AN_EXTRACTION = 4
ASKS_OF_A_MERGE = 2
RUNS_OF_A_STEP = 4


def entity(name: str) -> str:
    return f"viking://user/default/memories/entities/person/{name}.md"


@pytest.fixture(autouse=True)
def config_of_its_own(monkeypatch, tmp_path):
    config = tmp_path / "ov.conf"
    monkeypatch.setenv("OPENVIKING_CONFIG_FILE", str(config))
    write_config(config, tmp_path / "data")
    yield
    OpenVikingConfigSingleton.reset_instance()


def refused(stand: SessionStand, index: int = 1):
    return (stand.storage.marker(archive(index), ".meta.json") or {}).get("refused_messages") or []


def done_ids(stand: SessionStand, index: int = 1):
    done = stand.storage.marker(archive(index), ".done")
    return None if done is None else done["completed_memory_steps"].get("long_term")


@pytest.mark.asyncio
async def test_an_extraction_answer_that_cannot_be_read_is_asked_again_and_the_fact_is_kept(
    monkeypatch, tmp_path
):
    # The loop gives up on its fourth ask. Upstream closes the archive there with no fact
    # written; the step asks again instead, and the next answer is good.
    answers = [GARBAGE] * ASKS_OF_AN_EXTRACTION

    def flaky(request: Request):
        return answers.pop(0) if answers else honest(request)

    stand = SessionStand(monkeypatch, tmp_path, door=Door(extraction=flaky))
    turn = [remember(1, "anna"), assistant(1)]
    await stand.run(1, turn, "t1")
    await stand.close()

    assert stand.storage.memories() == [entity("anna")]
    assert [request.kind for request in stand.door.requests] == [EXTRACTION] * 5
    assert done_ids(stand) == ["a1", "u1"]
    assert refused(stand) == []
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_the_message_the_model_cannot_answer_is_left_out_with_a_record(monkeypatch, tmp_path):
    # One message makes the model answer with words, whatever stands beside it. The part
    # is cut down to that message; the others give their facts, the archive is closed,
    # and the one left out is written into the archive's meta.
    def poisoned(request: Request):
        if any("poison" in words for words in request.said):
            return GARBAGE
        return honest(request)

    stand = SessionStand(monkeypatch, tmp_path, door=Door(extraction=poisoned))
    turns = [
        remember(1, "anna"),
        assistant(1),
        user(2, "poison remember boris"),
        assistant(2),
        remember(3, "vera"),
        assistant(3),
    ]
    await stand.run(1, turns, "t1")
    await stand.close()

    assert stand.storage.memories() == [entity("anna"), entity("vera")]
    records = refused(stand)
    assert [(record["step"], record["message_id"]) for record in records] == [(STEP, "u2")]
    assert records[0]["reason"].startswith(EXTRACTION_UNUSABLE)
    assert done_ids(stand) == ["a1", "a2", "a3", "u1", "u2", "u3"]
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
    assert any(f"{STEP}: message u2 refused by the door" in stage for stage in stand.stages)
    # Four parts hold the poison on the way down (all six, the last two turns, the second
    # turn, its question alone), each asked the loop's four times in each of the step's
    # four runs; three parts are clean and take one request each.
    poisoned_parts, clean_parts = 4, 3
    assert len(stand.door.requests) == (
        poisoned_parts * RUNS_OF_A_STEP * ASKS_OF_AN_EXTRACTION + clean_parts
    )


@pytest.mark.asyncio
async def test_a_model_that_never_answers_fails_the_archive_aloud(monkeypatch, tmp_path):
    # Every answer is words. That is not four messages' fault: after three are left out
    # the step fails, the archive is marked failed and stays for the next commit to take.
    stand = SessionStand(monkeypatch, tmp_path, door=Door(extraction=lambda request: GARBAGE))
    turns = [remember(1, "anna"), assistant(1), remember(2, "boris"), assistant(2)]
    await stand.run(1, turns, "t1")
    await stand.close()

    assert stand.storage.marker(archive(1), ".done") is None
    failed = stand.storage.marker(archive(1), ".failed.json")
    assert failed is not None and failed["stage"] == "memory_extraction"
    assert "refused in one run" in failed["error"] and EXTRACTION_UNUSABLE in failed["error"]
    assert [record["message_id"] for record in refused(stand)] == ["u1", "a1", "u2"]
    assert stand.storage.memories() == []
    assert (await stand.task("t1")).status == TaskStatus.FAILED
    # All four, each half, each of the four messages: seven parts.
    assert len(stand.door.requests) == 7 * RUNS_OF_A_STEP * ASKS_OF_AN_EXTRACTION


@pytest.mark.asyncio
async def test_an_answer_that_reads_as_no_changes_is_a_success(monkeypatch, tmp_path):
    stand = SessionStand(monkeypatch, tmp_path, door=Door(extraction=lambda request: NOTHING))
    turn = [user(1), assistant(1)]
    await stand.run(1, turn, "t1")
    await stand.close()

    assert len(stand.door.requests) == 1
    assert done_ids(stand) == ["a1", "u1"]
    assert refused(stand) == []
    assert stand.storage.marker(archive(1), ".failed.json") is None
    assert stand.storage.memories() == []
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_a_merge_answer_that_cannot_be_read_is_asked_again_and_the_patches_are_kept(
    monkeypatch, tmp_path
):
    # Two entities in one answer go to the door to be merged. The merge loop gives up on
    # its second ask; upstream then lays an empty list in place of the group's patches.
    answers = [GARBAGE] * ASKS_OF_A_MERGE

    def flaky(request: Request):
        return answers.pop(0) if answers else honest(request)

    stand = SessionStand(monkeypatch, tmp_path, door=Door(merge=flaky))
    turn = [remember(1, "anna", "boris"), assistant(1)]
    await stand.run(1, turn, "t1")
    await stand.close()

    assert stand.storage.memories() == [entity("anna"), entity("boris")]
    # The merge alone is asked again (PLAN-neraz); the extraction is not repeated.
    assert [request.kind for request in stand.door.requests] == [
        EXTRACTION,
        MERGE,
        MERGE,
        MERGE,
    ]
    assert done_ids(stand) == ["a1", "u1"]
    assert refused(stand) == []
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_a_merge_that_never_answers_is_written_down_and_not_passed_in_silence(
    monkeypatch, tmp_path
):
    # The merge answers with words every time. The patches cannot be laid in their places,
    # and they are not lost in silence: since PLAN-neraz each lies in «unclassified» with a
    # mark of why and from where, and the archive is closed with no message left out.
    stand = SessionStand(monkeypatch, tmp_path, door=Door(merge=lambda request: GARBAGE))
    turns = [
        remember(1, "anna", "boris"),
        assistant(1),
        remember(2, "vera", "gleb"),
        assistant(2),
    ]
    await stand.run(1, turns, "t1")
    await stand.close()

    assert refused(stand) == []
    laid_aside = [uri for uri in stand.storage.memories() if "/memories/unclassified/" in uri]
    assert len(laid_aside) == 4
    assert [uri for uri in stand.storage.memories() if uri not in laid_aside] == []
    for uri in laid_aside:
        mark = MemoryFileUtils.read(stand.storage.files[uri]).extra_fields["unclassified"]
        assert mark["details"]["error"].startswith(MERGE_UNUSABLE)
    assert done_ids(stand) == ["a1", "a2", "u1", "u2"]
    # One part, all four messages: one extraction, then the merge alone, its two asks in each
    # of its four runs.
    assert len(stand.door.requests) == 1 + RUNS_OF_A_STEP * ASKS_OF_A_MERGE


async def _two_commits_in_one_batch(monkeypatch, tmp_path, door: Door):
    """Two sessions of one user commit at once: their patches of one kind share a batch,
    and a batch of more than one extraction is always merged by the door."""
    stand = MemoryStand(monkeypatch, tmp_path, door=door)
    stand.compressor.streaming_memory_updater_config = StreamingMemoryUpdaterConfig(
        max_wait_seconds=0.3, timer_check_interval_seconds=0.01
    )
    outcomes = await asyncio.gather(
        stand.extract([remember(1, "anna"), assistant(1)], archive_index=1, session_id="s1"),
        stand.extract([remember(2, "boris"), assistant(2)], archive_index=2, session_id="s2"),
        return_exceptions=True,
    )
    await stand.close()
    return stand, outcomes


@pytest.mark.asyncio
async def test_two_commits_in_one_batch_are_merged_together(monkeypatch, tmp_path):
    stand, outcomes = await _two_commits_in_one_batch(monkeypatch, tmp_path, Door())

    assert not any(isinstance(outcome, BaseException) for outcome in outcomes), outcomes
    merges = stand.door.of(MERGE)
    assert len(merges) == 1 and sorted(merges[0].names) == ["anna", "boris"]
    assert stand.storage.memories() == [entity("anna"), entity("boris")]


@pytest.mark.asyncio
async def test_every_commit_of_a_batch_keeps_its_patches_when_its_merge_cannot_be_read(
    monkeypatch, tmp_path
):
    # Upstream answers both commits with a success and writes nothing of either. Since
    # PLAN-neraz the merge is asked again, and then each commit's patch lies in
    # «unclassified»; nothing is passed off as written in its place.
    real_sleep = asyncio.sleep

    async def no_time(_seconds, *_args, **_kwargs):
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", no_time)
    stand, outcomes = await _two_commits_in_one_batch(
        monkeypatch, tmp_path, Door(merge=lambda request: GARBAGE)
    )

    merges = stand.door.of(MERGE)
    assert len(merges) == RUNS_OF_A_STEP * ASKS_OF_A_MERGE
    assert sorted(merges[0].names) == ["anna", "boris"]
    assert not any(isinstance(outcome, BaseException) for outcome in outcomes), outcomes
    assert [uri for uri in stand.storage.memories() if "/unclassified/" not in uri] == []
    laid_aside = [uri for uri in stand.storage.memories() if "/memories/unclassified/" in uri]
    assert len(laid_aside) == 2


@pytest.mark.asyncio
async def test_the_manual_extraction_says_so_too(monkeypatch, tmp_path):
    # `POST /sessions/{id}/extract` calls the compressor with no step around it and with
    # `strict_extract_errors` off: the answer that cannot be read comes out as the error.
    stand = MemoryStand(monkeypatch, tmp_path, door=Door(extraction=lambda request: GARBAGE))
    with pytest.raises(UnusableAnswer) as caught:
        await stand.compressor.extract_long_term_memories(
            messages=[remember(1, "anna"), assistant(1)],
            ctx=stand.ctx,
            session_id="s1",
            archive_uri=f"{archive(1)}/manual_extract",
            allowed_memory_types={"entities"},
            agent_evolution_enabled=False,
        )
    await stand.close()
    assert str(caught.value).startswith(EXTRACTION_UNUSABLE)
    assert len(stand.door.requests) == ASKS_OF_AN_EXTRACTION


@pytest.mark.asyncio
async def test_the_manual_extraction_lays_the_patches_aside_when_the_merge_cannot_be_read(
    monkeypatch, tmp_path
):
    # With `strict_extract_errors` off and one commit in the batch upstream has a way of
    # its own for a merge that failed: the patches are laid as they came. For an answer
    # that cannot be used, PLAN-neraz has one rule on both ways: the merge is asked again,
    # then the patches go to «unclassified».
    real_sleep = asyncio.sleep

    async def no_time(_seconds, *_args, **_kwargs):
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", no_time)
    stand = MemoryStand(monkeypatch, tmp_path, door=Door(merge=lambda request: GARBAGE))
    await stand.compressor.extract_long_term_memories(
        messages=[remember(1, "anna", "boris"), assistant(1)],
        ctx=stand.ctx,
        session_id="s1",
        archive_uri=f"{archive(1)}/manual_extract",
        allowed_memory_types={"entities"},
        agent_evolution_enabled=False,
    )
    await stand.close()

    assert [request.kind for request in stand.door.requests] == [EXTRACTION] + [MERGE] * (
        RUNS_OF_A_STEP * ASKS_OF_A_MERGE
    )
    assert [uri for uri in stand.storage.memories() if "/unclassified/" not in uri] == []
    laid_aside = [uri for uri in stand.storage.memories() if "/memories/unclassified/" in uri]
    assert len(laid_aside) == 2


# --- the loop itself: upstream's way by default, ours only where it is asked for ---


class _PlainProvider:
    """A provider of somebody else's, as upstream's tests write one."""

    read_file_contents: dict = {}

    def get_memory_schemas(self, ctx):
        return [
            MemoryTypeSchema(
                memory_type="preferences",
                description="Preferences",
                directory="viking://user/{user_space}/memories/preferences",
                filename_template="{topic}.md",
                fields=[],
            )
        ]

    def get_tools(self):
        return []

    def get_extract_context(self):
        return Mock()

    def get_output_language(self):
        return "en"

    def instruction(self):
        return "Extract memory operations."

    async def prefetch(self):
        return []


class _Model:
    model = "test-model"

    def __init__(self, answer):
        self.answer = answer
        self.asked = 0

    async def get_completion_async(self, **kwargs):
        self.asked += 1
        return self.answer


def _loop(model, **kwargs) -> ExtractLoop:
    return ExtractLoop(
        vlm=model,
        viking_fs=Mock(),
        context_provider=_PlainProvider(),
        isolation_handler=SimpleNamespace(get_read_scope=lambda: None),
        **kwargs,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [GARBAGE, "", "Sorry, I cannot help with that."])
async def test_the_loop_nobody_asked_still_takes_it_for_no_operations(answer):
    # The agent kinds (trajectories, experiences, skills, training) and upstream's own
    # tests use the loop as it was.
    model = _Model(answer)
    operations, _tools = await _loop(model, max_iterations=1).run()

    assert operations.upsert_operations == [] and operations.delete_file_contents == []
    assert len(operations.errors) == 1
    assert "Final response could not be parsed as JSON operations" in operations.errors[0]
    assert model.asked == ASKS_OF_A_MERGE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer, kind",
    [
        (GARBAGE, "parse_error"),
        ("", "empty_response"),
        ("Sorry, I cannot help with that.", "refusal_text"),
    ],
)
async def test_the_loop_asked_for_it_raises_what_the_step_knows_how_to_treat(answer, kind):
    model = _Model(answer)
    with pytest.raises(UnusableAnswer) as caught:
        await _loop(model, max_iterations=1, unusable_answer_as="memory merge").run()

    error = caught.value
    assert str(error) == f"{MERGE_UNUSABLE} ({kind})"
    # The step's way with it: asked again at once, then a refusal of that content; never
    # a thing to wait out, which would repeat it for ever.
    assert refused_for_its_content(error) is True
    assert curable(error) is None
    assert error.__cause__ is None and error.__context__ is None
    assert model.asked == ASKS_OF_A_MERGE


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ['{"preferences": [], "delete_ids": []}', "{}", "[]"])
async def test_the_loop_asked_for_it_still_takes_empty_lists_for_a_success(answer):
    model = _Model(answer)
    operations, _tools = await _loop(
        model, max_iterations=1, unusable_answer_as="memory merge"
    ).run()

    assert operations.upsert_operations == [] and operations.errors == []
    assert model.asked == 1
