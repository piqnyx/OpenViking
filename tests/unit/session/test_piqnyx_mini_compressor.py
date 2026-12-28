# piqnyx: the session compressor whose extraction is a spill of mini extractions (TZ-mini 3.2).
# SPDX-License-Identifier: AGPL-3.0
"""The compressor a commit calls for the long-term memory, with the one big extraction request
taken out and a spill of mini extractions put in its place: every group of kinds is asked about
the talk, and what came of it is laid as a file in the folder of the archive. Nothing is written
into memory and no merge is called -- that is the next stage; the step gets an empty list back.

Everything else of the compressor is Viking's own and stays: which kinds a commit may write (the
enabled ones of the user's stage, of those the commit allows), the model of the settings.

The seam: the compressor called the way the session's step calls it; the settings of the test
with the small templates of the samples laid over the templates Viking ships; Viking's storage
over a folder of the test with the memory of the samples; the model of the settings over a stand
client of the door (`test_piqnyx_mini_spill`).
"""

from __future__ import annotations

import asyncio
import json
import shutil

import pytest
import yaml
from piqnyx_mini_samples import HELD, SAMPLES
from test_piqnyx_mini_spill import (
    A_PAGE,
    ACCOUNT,
    CTX,
    DIARY,
    NO_RECORDS,
    POLICY,
    TALKED,
    THE_TALK,
    USER,
    DoorAnswer,
    Gathering,
    _Laid,
)

from openviking.models.vlm.backends.openai_vlm import OpenAIVLM
from openviking.session import piqnyx_mini_compressor as mini
from openviking.session.compressor_v3 import SessionCompressorV3
from openviking.session.memory.memory_type_registry import create_default_registry
from openviking.session.memory.piqnyx_mini_groups import groups_of
from openviking.session.memory.piqnyx_mini_request import request
from openviking.session.memory.piqnyx_mini_spill import EveryChainFell, known_to_the_groups
from openviking.storage import viking_fs as viking_fs_module
from openviking_cli.exceptions import NotFoundError
from openviking_cli.utils.config.open_viking_config import OpenVikingConfigSingleton

ARCHIVE = f"viking://user/{USER}/sessions/s1/history/archive_001"
THE_FILE = f"{ARCHIVE}/mini_extraction.json"
# The groups of the samples and the two kinds Viking ships whose path the groups know.
GROUPS = ["entities", "events", "identity", "life", "motto", "notes", "person", "preferences"]
GROUPS += ["profile", "soul"]
SWITCHED_OFF = "switched_off"


class Stand:
    """The compressor over the settings, the storage and the door of a test."""

    def __init__(self, monkeypatch, tmp_path, door):
        config = tmp_path / "ov.conf"
        monkeypatch.setenv("OPENVIKING_CONFIG_FILE", str(config))
        # The price handle of the proxy is not asked: nothing of a test leaves the process.
        monkeypatch.setenv("OPENVIKING_PHASE2_PRICE_URL", "")
        address = {"provider": "openai", "api_key": "none", "api_base": "http://127.0.0.1:9/v1"}
        # The templates of the samples, and one more kind that is switched off: Viking's
        # extraction takes no such kind, and neither does the spill.
        templates = tmp_path / "templates"
        shutil.copytree(SAMPLES / "templates", templates)
        off = yaml.safe_load((templates / "values.yaml").read_text(encoding="utf-8"))
        off.update(memory_type=SWITCHED_OFF, enabled=False)
        off["directory"] = off["directory"].replace("character/values", "character/switched_off")
        (templates / f"{SWITCHED_OFF}.yaml").write_text(
            yaml.safe_dump(off, allow_unicode=True), encoding="utf-8"
        )
        config.write_text(
            json.dumps(
                {
                    "storage": {"workspace": str(tmp_path / "workspace")},
                    "embedding": {"dense": {**address, "model": "none", "dimension": 1024}},
                    "vlm": {**address, "model": "the-model"},
                    "memory": {"custom_templates_dir": str(templates)},
                }
            )
        )
        OpenVikingConfigSingleton.reset_instance()
        self.memory = _Laid(tmp_path)
        self.memory.lay("profile", "- живёт у моря", "Вит")
        self.memory.lay("identity", "- рыжая", "Эва")
        self.files = self.memory.files
        monkeypatch.setattr(viking_fs_module, "_instance", self.files)
        self.door = door
        monkeypatch.setattr(OpenAIVLM, "get_async_client", lambda _vlm: door)
        self.compressor = mini.MiniCompressor(vikingdb=None)

    async def extract(self, messages=TALKED, **how):
        """One extraction as the session's step asks for it."""
        asked = {"ctx": CTX, "archive_uri": ARCHIVE, "agent_evolution_enabled": False, **how}
        return await self.compressor.extract_long_term_memories(
            messages=list(messages), session_id="s1", strict_extract_errors=True, **asked
        )

    async def told(self):
        """What the file of the spill tells, or None when no file was laid."""
        try:
            return json.loads(await self.files.read_file(THE_FILE, ctx=CTX))
        except NotFoundError:
            return None

    def memories(self):
        """Every file of the user's memory with what it holds."""
        return {
            str(path.relative_to(self.memory.place)): path.read_text(encoding="utf-8")
            for path in sorted(self.memory.place.rglob("*"))
            if path.is_file()
        }


@pytest.fixture
def stand(monkeypatch, tmp_path):
    def over(door=None):
        return Stand(monkeypatch, tmp_path, door or Gathering())

    yield over
    OpenVikingConfigSingleton.reset_instance()


@pytest.fixture(autouse=True)
def no_time(monkeypatch):
    """The pauses of the repeats pass no time here."""
    real_sleep = asyncio.sleep

    async def at_once(_seconds, *_args, **_kwargs):
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", at_once)


@pytest.fixture
def journal(monkeypatch):
    """What the compressor writes into its journal. The settings, once read, set up Viking's
    own journal anew, so the lines are taken at the compressor's own logger."""
    lines = []

    class Keeper:
        def info(self, message, *words, **_how):
            lines.append(("INFO", message % words if words else message))

        def warning(self, message, *words, **_how):
            lines.append(("WARNING", message % words if words else message))

    monkeypatch.setattr(mini, "logger", Keeper())
    return lines


def _kinds_of_a_commit(allowed=None):
    """The kinds a commit may write, as Viking's extraction takes them: the enabled ones of the
    user's stage, without those of the agent's evolution, of those the commit allows."""
    kinds = [
        schema
        for schema in create_default_registry().list_all(include_disabled=False)
        if schema.stage == "user" and schema.memory_type != "cases"
    ]
    return [schema for schema in kinds if allowed is None or schema.memory_type in allowed]


async def test_the_extraction_of_a_commit_is_a_spill_laid_as_a_file(stand):
    this = stand(Gathering(waves=[len(GROUPS)]))
    before = this.memories()
    taken, left_out = known_to_the_groups(_kinds_of_a_commit())

    brought = await this.extract()

    # The step gets an empty list: nothing is written into memory yet.
    assert brought == []
    assert this.memories() == before
    # Every group was asked, at once: those of the samples and of the kinds Viking ships.
    assert list(groups_of(taken)) == GROUPS and sorted(left_out) == ["skills", "tools"]
    assert sorted(this.door.order) == GROUPS
    assert this.door.bodies[0]["model"] == "the-model"
    # The request is made of the templates the settings give and of what the memory holds, the
    # names of the sides read from their files.
    assert this.door.asked("life") == request(
        "life",
        taken,
        HELD["life"],
        user="Вит",
        assistant="Эва",
        ranges=True,
        days=THE_TALK.table,
    )
    # What the spill brought lies in the folder of the archive.
    told = await this.told()
    assert list(told["groups"]) == GROUPS and sorted(told["left_out"]) == ["skills", "tools"]
    assert told["names"] == {"user": "Вит", "assistant": "Эва"} and told["first"] == []
    (part,) = told["groups"]["life"]["parts"]
    assert part["asked"] == this.door.asked("life") and part["answer"] == A_PAGE
    assert [record["address"] for record in part["records"]] == [f"{DIARY}/2026/09/20.md"]


async def test_only_the_kinds_the_commit_allows_are_asked_about(stand):
    this = stand(Gathering(waves=[2]))

    await this.extract(allowed_memory_types={"diary", "values", "cases"})

    assert sorted(this.door.order) == ["life", "person"]
    # The profile and the card of the assistant are not among the kinds of this commit, so their
    # names are not read and the sides are called by their roles.
    assert this.door.asked("life") == request(
        "life",
        _kinds_of_a_commit({"diary", "values"}),
        HELD["life"],
        ranges=True,
        days=THE_TALK.table,
    )
    assert list((await this.told())["groups"]) == ["life", "person"]


async def test_a_commit_that_names_no_kinds_may_write_every_enabled_kind_of_the_user(stand):
    # Viking hands «every kind» on as no list at all when the agent's evolution is on; the kinds
    # of the agent's own stage (its trajectories and experiences) and a kind that is switched off
    # are no kinds of a user's commit either way.
    this = stand(Gathering(waves=[len(GROUPS)]))

    brought = await this.compressor._extract_user_memories(
        messages=list(TALKED), ctx=CTX, archive_uri=ARCHIVE, allowed_memory_types=None
    )

    assert (brought.contexts, brought.cases, brought.memory_diff) == ([], [], None)
    assert sorted(this.door.order) == GROUPS
    told = await this.told()
    assert sorted(told["left_out"]) == ["cases", "skills", "tools"]
    assert f"### {SWITCHED_OFF}" not in this.door.asked("person")
    assert "### values" in this.door.asked("person")


async def test_a_name_that_is_missing_sends_the_spill_the_way_of_the_first_time(stand):
    this = stand(Gathering(waves=[2, len(GROUPS) - 2]))
    this.memory.lay("profile", "- живёт у моря", "")

    await this.extract()

    assert sorted(this.door.order[:2]) == ["identity", "profile"]
    told = await this.told()
    assert told["first"] == ["identity", "profile"]
    assert told["names"] == {"user": "", "assistant": "Эва"}


async def test_a_commit_without_the_users_own_memory_asks_no_one(stand, journal):
    this = stand()

    brought = await this.extract(allow_self_memory=False)

    assert brought == [] and this.door.bodies == [] and await this.told() is None
    assert [line for level, line in journal if level == "INFO" and "own memory" in line]


@pytest.mark.parametrize("how", [{"messages": []}, {"ctx": None}])
async def test_nothing_to_ask_about_or_no_one_to_ask_for_is_no_spill(stand, how):
    this = stand()

    brought = await this.extract(**how)

    assert brought == [] and this.door.bodies == [] and await this.told() is None


async def test_when_every_chain_fell_the_extraction_fails_and_lays_no_file(stand):
    this = stand(Gathering(lambda group, talk: DoorAnswer(400, POLICY)))

    with pytest.raises(EveryChainFell):
        await this.extract()

    assert await this.told() is None


async def test_without_a_folder_of_an_archive_the_spill_runs_and_lays_no_file(stand, journal):
    this = stand(Gathering(waves=[len(GROUPS)]))

    brought = await this.extract(archive_uri=None)

    assert brought == [] and sorted(this.door.order) == GROUPS and await this.told() is None
    assert [line for level, line in journal if level == "WARNING" and "no folder" in line]


async def test_a_file_that_could_not_be_laid_fails_the_extraction(stand, monkeypatch):
    this = stand()
    write = this.files.write_file

    async def full(uri, content, **how):
        if uri == THE_FILE:
            raise OSError("the disk is full")
        return await write(uri=uri, content=content, **how)

    monkeypatch.setattr(this.files, "write_file", full)
    with pytest.raises(OSError, match="the disk is full"):
        await this.extract()


def test_the_compressor_is_vikings_own_with_one_thing_put_in_another_place():
    assert issubclass(mini.MiniCompressor, SessionCompressorV3)
    changed = {
        name
        for name, value in vars(mini.MiniCompressor).items()
        if callable(value) and not name.startswith("__")
    }
    assert changed == {"_extract_user_memories"}
    assert ACCOUNT  # the memory of the test is a user's of this account
    assert NO_RECORDS == '{"records": []}'
