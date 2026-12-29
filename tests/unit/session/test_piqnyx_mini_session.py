# piqnyx: the session's step over the compressor of mini extractions (TZ-mini 3.2, 14.3).
# SPDX-License-Identifier: AGPL-3.0
"""Phase 2 of a session's commit over the compressor whose extraction is a spill of mini
extractions: the archive closes, and what the spill brought lies in its folder.

The chains of a spill live through their own troubles and let none of them out, so the step
never hears of a message a group left out or of a group that fell. They are told to the step
all the same, and the archive keeps a record of each, the group named: a message left out goes
among `refused_messages` of the archive's meta, where the step wrote such messages before; a
group that fell goes among `fallen_chains`. By the records one finds what a group did not get
and asks it again. When every group fell, that is no trouble of a group: the archive fails, and
the cutting the step has around the whole extraction is not set off by it.

Who is to be told is left in the context for the time of the call (`piqnyx_mini_told`), the
way Viking's merge is told who still waits for its answer: the session's call of the compressor
stays what it was, and the compressor before this one never looks there.

The seam: a real `Session` and its phase 2 over the compressor Viking's service would give it
-- the one place the running code takes its compressor at, `create_session_compressor`, gives
the one of mini extractions, with no switch back (TZ-mini 3.2); Viking's storage over a folder
of the test with the memory of the samples; the settings of the test with the templates of the
samples over those Viking ships; the model of the settings over a stand client of the door.
"""

from __future__ import annotations

import asyncio
import json
import re

import pytest
from piqnyx_memory_stand import _TaskStore
from piqnyx_mini_samples import SAMPLES
from test_piqnyx_mini_spill import (
    A_PAGE,
    CTX,
    NO_RECORDS,
    POLICY,
    TALKED,
    USER,
    DoorAnswer,
    Gathering,
    _Laid,
)

from openviking.models.vlm.backends.openai_vlm import OpenAIVLM
from openviking.service.task_tracker import TaskStatus, TaskTracker, set_task_tracker
from openviking.session import create_session_compressor
from openviking.session import piqnyx_mini_told as told_module
from openviking.session.piqnyx_mini_compressor import MiniCompressor
from openviking.session.session import Session
from openviking.storage import viking_fs as viking_fs_module
from openviking.utils import piqnyx_persistence
from openviking_cli.exceptions import NotFoundError
from openviking_cli.utils.config.open_viking_config import OpenVikingConfigSingleton

URI = f"viking://user/{USER}/sessions/s1"
ARCHIVE = f"{URI}/history/archive_001"
STEP = "long_term_memory_extraction"
# The groups of the samples and the two kinds Viking ships whose path the groups know.
GROUPS = ["entities", "events", "identity", "life", "motto", "notes", "person", "preferences"]
GROUPS += ["profile", "soul"]
# What one chain asks before it falls when the door refuses every message: the whole talk, the
# left half, its first turn, the two messages of it, the second turn and its two messages.
ASKED_BY_A_CHAIN_THAT_FALLS = 8


class Stand:
    """A session whose phase 2 runs over the compressor of mini extractions."""

    def __init__(self, monkeypatch, tmp_path, door):
        config = tmp_path / "ov.conf"
        monkeypatch.setenv("OPENVIKING_CONFIG_FILE", str(config))
        # The price handle of the proxy is not asked: nothing of a test leaves the process.
        monkeypatch.setenv("OPENVIKING_PHASE2_PRICE_URL", "")
        address = {"provider": "openai", "api_key": "none", "api_base": "http://127.0.0.1:9/v1"}
        config.write_text(
            json.dumps(
                {
                    "storage": {"workspace": str(tmp_path / "workspace")},
                    "embedding": {"dense": {**address, "model": "none", "dimension": 1024}},
                    "vlm": {**address, "model": "the-model"},
                    "memory": {"custom_templates_dir": str(SAMPLES / "templates")},
                }
            )
        )
        OpenVikingConfigSingleton.reset_instance()
        memory = _Laid(tmp_path)
        memory.lay("profile", "- живёт у моря", "Вит")
        memory.lay("identity", "- рыжая", "Эва")
        self.files = memory.files
        monkeypatch.setattr(viking_fs_module, "_instance", self.files)
        self.door = door
        monkeypatch.setattr(OpenAIVLM, "get_async_client", lambda _vlm: door)
        self.session = Session(
            viking_fs=self.files,
            session_id="s1",
            session_uri=URI,
            # As Viking's service makes it (`OpenVikingService.initialize`), not by its name.
            session_compressor=create_session_compressor(vikingdb=None),
            ctx=CTX,
        )
        self.tracker = TaskTracker(_TaskStore())
        self.stages = []
        update = self.tracker.update_stage

        async def remember_stage(task_id, stage, **how):
            self.stages.append(stage)
            return await update(task_id, stage, **how)

        self.tracker.update_stage = remember_stage

    @property
    def _owner(self):
        return {"account_id": CTX.account_id, "user_id": CTX.user.user_id}

    async def run(self, messages=TALKED):
        """Phase 2 of the archive of these messages, as the commit's queue runs it; the task."""
        meta = json.dumps({"session_id": "s1"})
        await self.files.write_file(uri=f"{URI}/.meta.json", content=meta, ctx=CTX)
        lines = "".join(message.to_jsonl() + "\n" for message in messages)
        await self.files.write_file(uri=f"{ARCHIVE}/messages.jsonl", content=lines, ctx=CTX)
        set_task_tracker(self.tracker)
        try:
            await self.tracker.create(
                "session_commit", resource_id="s1", task_id="t1", **self._owner
            )
            await self.session._run_memory_extraction(
                task_id="t1",
                archive_uri=ARCHIVE,
                messages=list(messages),
                usage_records=[],
                first_message_id=messages[0].id,
                last_message_id=messages[-1].id,
                memory_policy={"working_memory": {"enabled": False}},
                agent_evolution_enabled=False,
            )
        finally:
            set_task_tracker(None)
        return await self.tracker.get("t1", **self._owner)

    async def laid(self, name):
        """A file of the archive's folder, read as JSON; None when it is not there."""
        try:
            return json.loads(await self.files.read_file(f"{ARCHIVE}/{name}", ctx=CTX))
        except NotFoundError:
            return None


@pytest.fixture
def stand(monkeypatch, tmp_path):
    def over(door=None):
        return Stand(monkeypatch, tmp_path, door or Gathering())

    yield over
    OpenVikingConfigSingleton.reset_instance()


@pytest.fixture(autouse=True)
def no_time(monkeypatch):
    """The pauses of the repeats and of the waits pass no time here."""
    real_sleep = asyncio.sleep

    async def at_once(_seconds, *_args, **_kwargs):
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", at_once)
    monkeypatch.setattr(piqnyx_persistence, "_sleep", at_once)


def _by_group(records):
    return sorted(records, key=lambda record: (record["group"], record.get("message_id", "")))


async def test_a_commit_closes_its_archive_with_what_the_spill_brought_laid_in_it(stand):
    this = stand(Gathering(waves=[len(GROUPS)]))

    task = await this.run()

    assert task.status == TaskStatus.COMPLETED
    assert await this.laid(".done") is not None and await this.laid(".failed.json") is None
    told = await this.laid("mini_extraction.json")
    assert list(told["groups"]) == GROUPS
    assert [group["fell"] for group in told["groups"].values()] == [""] * len(GROUPS)
    # No trouble of a chain: the archive keeps no record of one.
    meta = await this.laid(".meta.json")
    assert "refused_messages" not in meta and "fallen_chains" not in meta
    assert sorted(meta["completed_memory_steps"]["long_term"]) == [m.id for m in TALKED]
    assert told_module.told() == (None, None, None)


async def test_a_message_a_group_left_out_is_recorded_in_the_archive_with_the_group(stand):
    refusal = DoorAnswer(400, POLICY)
    this = stand(Gathering(lambda group, talk: refusal if "яд" in talk else NO_RECORDS))

    task = await this.run()

    # Every group cut the message out by itself, and each of them left a record.
    meta = await this.laid(".meta.json")
    assert _by_group(meta["refused_messages"]) == [
        {"step": STEP, "group": group, "message_id": "m2", "reason": str(refusal)}
        for group in GROUPS
    ]
    assert "fallen_chains" not in meta
    for group in GROUPS:
        assert [
            stage
            for stage in this.stages
            if f"{STEP} ({group})" in stage and "message m2 refused" in stage
        ]
    assert task.status == TaskStatus.COMPLETED and await this.laid(".done") is not None


async def test_a_group_that_fell_is_recorded_in_the_archive_and_the_others_go_on(stand):
    refusal = DoorAnswer(400, POLICY)

    def judge(group, talk):
        if group == "life":
            return refusal
        return A_PAGE if group == "person" else NO_RECORDS

    this = stand(Gathering(judge))

    task = await this.run()

    meta = await this.laid(".meta.json")
    (fallen,) = meta["fallen_chains"]
    assert (fallen["step"], fallen["group"]) == (STEP, "life")
    assert "messages refused in one run" in fallen["reason"]
    # What the group had left out before it fell is recorded too.
    assert [(record["group"], record["message_id"]) for record in meta["refused_messages"]] == [
        ("life", "m0"),
        ("life", "m1"),
        ("life", "m2"),
    ]
    assert [stage for stage in this.stages if f"{STEP} (life)" in stage and "fell" in stage]
    # The archive closes: the other groups were asked, and the file tells of all of them.
    assert task.status == TaskStatus.COMPLETED and await this.laid(".done") is not None
    told = await this.laid("mini_extraction.json")
    assert [group for group, chain in told["groups"].items() if chain["fell"]] == ["life"]
    assert [len(chain["parts"]) for group, chain in told["groups"].items() if group != "life"] == (
        [1] * (len(GROUPS) - 1)
    )


async def test_when_every_group_fell_the_archive_fails_and_the_step_cuts_nothing(stand):
    this = stand(Gathering(lambda group, talk: DoorAnswer(400, POLICY)))

    task = await this.run()

    assert task.status == TaskStatus.FAILED
    failed = await this.laid(".failed.json")
    assert failed["error"] == "every group of the mini extraction fell"
    assert await this.laid(".done") is None and await this.laid("mini_extraction.json") is None
    # Each chain asked what one chain asks before it falls, and no more: the step did not take
    # the error for a weight or a refusal and did not run the extraction again in halves.
    assert len(this.door.bodies) == ASKED_BY_A_CHAIN_THAT_FALLS * len(GROUPS)
    meta = await this.laid(".meta.json")
    assert sorted(record["group"] for record in meta["fallen_chains"]) == GROUPS


# --- who the chains tell ---


async def test_a_wait_of_a_group_is_told_in_the_stage_of_the_task_with_the_group(stand):
    # Six storms at the door of the life: the quick repeats of its call run out, and it waits.
    storms = [DoorAnswer(503, "The model is overloaded.") for _ in range(6)]

    def judge(group, talk):
        return storms.pop() if group == "life" and storms else NO_RECORDS

    this = stand(Gathering(judge))
    task = await this.run()

    assert task.status == TaskStatus.COMPLETED
    # The words are the step's own for its waits, the group named beside the step.
    told = [stage for stage in this.stages if stage.startswith(f"{STEP} (life): ")]
    assert len(told) == 2 and told[1] == f"{STEP} (life): passed after repeats"
    assert told[0].startswith(f"{STEP} (life): repeating: attempt 1 failed (")
    # No other group waited, and none is said to have.
    assert [stage for stage in this.stages if "repeating" in stage] == told[:1]


async def test_a_cut_of_a_group_is_told_in_the_stage_of_the_task_with_the_group(stand):
    too_heavy = (
        "The input token count (300000) exceeds the maximum number of tokens allowed (250000)."
    )

    def judge(group, talk):
        said = len(re.findall(r"(?m)^\[\d+\]\[", talk))
        return DoorAnswer(400, too_heavy) if group == "life" and said > 1 else NO_RECORDS

    this = stand(Gathering(judge))
    task = await this.run()

    assert task.status == TaskStatus.COMPLETED
    cuts = [stage for stage in this.stages if "cutting" in stage]
    assert cuts and all(stage.startswith(f"{STEP} (life): cutting") for stage in cuts)
    assert cuts[0].startswith(f"{STEP} (life): cutting: 8 messages are too heavy for the door (")
    assert [
        stage for stage in cuts if stage.startswith(f"{STEP} (life): cutting inside one turn (")
    ]


def test_outside_a_step_the_chains_tell_no_one():
    assert told_module.told() == (None, None, None)


async def test_the_chains_tell_whoever_stands_in_the_context_for_the_time_of_the_call():
    async def refused(group, message, error): ...

    async def fell(group, error): ...

    async def other(group, error): ...

    async def stage(group, words): ...

    with told_module.chains_tell(on_refused=refused, on_fell=fell, on_stage=stage):
        assert told_module.told() == (refused, fell, stage)
        # A task started inside sees the same: the chains of a spill are such tasks.
        assert await asyncio.create_task(_what_is_told()) == (refused, fell, stage)
        with told_module.chains_tell(on_fell=other):
            assert told_module.told() == (None, other, None)
        assert told_module.told() == (refused, fell, stage)
    assert told_module.told() == (None, None, None)


def test_an_error_inside_the_call_leaves_no_one_in_the_context():
    async def fell(group, error): ...

    with pytest.raises(RuntimeError):
        with told_module.chains_tell(on_fell=fell):
            raise RuntimeError("the extraction failed")

    assert told_module.told() == (None, None, None)


async def _what_is_told():
    return told_module.told()


def test_the_place_viking_takes_its_compressor_at_gives_the_one_of_mini_extractions(
    monkeypatch, tmp_path
):
    Stand(monkeypatch, tmp_path, Gathering(lambda group, talk: NO_RECORDS))
    base, processor = object(), object()

    made = create_session_compressor(vikingdb=base, skill_processor=processor)

    assert type(made) is MiniCompressor
    # What the service hands over reaches it: Viking's own steps after the extraction read both.
    assert made.vikingdb is base
    assert made.skill_processor is processor


def test_the_version_of_the_memory_in_old_settings_changes_nothing_of_it(monkeypatch, tmp_path):
    Stand(monkeypatch, tmp_path, Gathering(lambda group, talk: NO_RECORDS))

    for version in ("v2", "v3", "unsupported"):
        assert type(create_session_compressor(vikingdb=None, memory_version=version)) is (
            MiniCompressor
        )
