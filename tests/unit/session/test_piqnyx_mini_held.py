# piqnyx: what memory holds for a group, read from Viking's storage (TZ-mini 5.1).
# SPDX-License-Identifier: AGPL-3.0
"""The request of a group shows the model what memory holds for that group already: the folders
with their notes, the files with their titles, and for a kind of one file the file itself. The
request is made by a pure function that takes all this as given (`Held`); here it is read from
Viking's storage.

The storage is the real one -- Viking's own file system over a folder of the test, with no model,
no queues and no vectors behind it. The memory is the small memory of the samples, laid on the disk
the way the storage keeps the memory of a user; what must be read of it is written out by hand in
`piqnyx_mini_samples.HELD`, the very words the tests of the request are fed with.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Optional

import pytest
from piqnyx_mini_samples import HELD, SAMPLES, templates

# `openviking.session` as the first import of the package fails on a circular import (PIQNYX.md).
from openviking import AsyncOpenViking  # noqa: F401
from openviking.server.identity import RequestContext, Role
from openviking.session.memory.piqnyx_mini_groups import groups_of
from openviking.session.memory.piqnyx_mini_held import held_of
from openviking.session.memory.piqnyx_mini_request import Held, request
from openviking.storage.viking_fs import VikingFS
from openviking.utils.agfs_utils import RagfsBindingConfig, create_agfs_client
from openviking_cli.session.user_id import UserIdentifier
from openviking_cli.utils.config.agfs_config import AGFSConfig

ACCOUNT, USER = "home", "vit"
ROOT = f"viking://user/{USER}/memories"
CTX = RequestContext(user=UserIdentifier(ACCOUNT, USER), role=Role.USER)
GROUPS = groups_of(templates().values())
MEASURED = sorted(
    path.stem for path in (SAMPLES / "expected").glob("*.txt") if path.stem.split("__")[1] == "full"
)


@pytest.fixture
def storage(tmp_path):
    """Viking's storage over a folder of the test, with a memory of the samples laid in it."""

    def over(memory: Optional[str], user: str = USER) -> VikingFS:
        data = tmp_path / "data"
        if memory:
            place = data / "viking" / ACCOUNT / "user" / user / "memories"
            shutil.copytree(SAMPLES / "memory" / memory, place)
        agfs = create_agfs_client(
            RagfsBindingConfig(agfs=AGFSConfig(path=str(data), backend="local"))
        )
        return VikingFS(agfs=agfs)

    return over


@pytest.mark.parametrize("group", sorted(HELD))
async def test_what_memory_holds_for_a_group_is_read_in_the_words_of_the_request(storage, group):
    # The note of a folder without its common beginning, and none where the folder has none; the
    # title of a file from the contents of its folder, else from its own heading, else none; only
    # the folders and the files under the kinds of the group; no hidden file, nothing but «.md».
    held = await held_of(GROUPS[group], ROOT, storage("full"), CTX)

    # The times of the files are no words of a request: they are held beside, a time a file.
    assert replace(held, changed={}) == HELD[group]
    assert set(held.changed) == set(held.files)


async def test_a_slash_at_the_end_of_the_address_of_memory_changes_nothing(storage):
    files = storage("full")

    person = await held_of(GROUPS["person"], ROOT + "/", files, CTX)
    assert replace(person, changed={}) == HELD["person"] and set(person.changed) == set(
        person.files
    )
    assert await held_of(GROUPS["motto"], ROOT + "/", files, CTX) == HELD["motto"]


def _on_the_disk(tmp_path, path: str):
    return tmp_path / "data" / "viking" / ACCOUNT / "user" / USER / "memories" / path


async def test_every_file_of_the_list_comes_with_the_time_it_was_last_written(storage, tmp_path):
    # TZ-mini 5.4.20: when the list does not fit, the files written last are shown first. The time
    # is the storage's own, of the file on the disk, in whole seconds.
    files = storage("full")
    written = {}
    for number, path in enumerate(sorted(HELD["person"].files)):
        seconds = 1_700_000_000 + 1000 * number
        os.utime(_on_the_disk(tmp_path, path), (seconds + 0.75, seconds + 0.75))
        written[path] = datetime.fromtimestamp(seconds, tz=timezone.utc)

    held = await held_of(GROUPS["person"], ROOT, files, CTX)

    assert len(written) == 5
    assert held.changed == written
    assert all(time.utcoffset() == timedelta(0) for time in held.changed.values())


async def test_a_file_written_anew_has_a_new_time_and_its_neighbours_keep_theirs(storage, tmp_path):
    files = storage("full")
    for path in HELD["person"].files:
        os.utime(_on_the_disk(tmp_path, path), (1_700_000_000, 1_700_000_000))
    before = (await held_of(GROUPS["person"], ROOT, files, CTX)).changed
    anew = "person/body/health/other/spina.md"

    await files.write_file(f"{ROOT}/{anew}", "# Спина\n\n- болит меньше", ctx=CTX)
    after = (await held_of(GROUPS["person"], ROOT, files, CTX)).changed

    assert after[anew] > before[anew]
    assert {path: time for path, time in after.items() if path != anew} == {
        path: time for path, time in before.items() if path != anew
    }


async def test_a_kind_of_one_file_and_an_empty_memory_hold_no_times(storage):
    files = storage("full")

    assert (await held_of(GROUPS["profile"], ROOT, files, CTX)).changed == {}
    assert (await held_of(GROUPS["motto"], ROOT, files, CTX)).changed == {}
    assert Held().changed == {}
    # A picture with a time is not the picture without it: the comparisons above see the times.
    assert Held(changed={"notes/misc/other/klyuchi.md": datetime.now(timezone.utc)}) != Held()


async def test_the_one_file_of_a_kind_is_read_without_its_hidden_block(storage):
    held = await held_of(GROUPS["profile"], ROOT, storage("full"), CTX)

    assert held == Held(whole={"profile": "# Вит\n\n- живёт у моря\n- пьёт кофе по утрам"})


async def test_a_file_that_is_there_and_empty_is_there(storage):
    held = await held_of(GROUPS["profile"], ROOT, storage("blank"), CTX)

    assert held == Held(whole={"profile": ""})


@pytest.mark.parametrize("memory", [None, "none"])
async def test_an_empty_memory_holds_nothing(storage, memory):
    # Neither when the user has no memory at all, nor when the folder of memory is there and empty.
    files = storage(memory)

    for group, kinds in GROUPS.items():
        assert await held_of(kinds, ROOT, files, CTX) == Held(), group


async def test_the_memory_of_another_user_is_not_read(storage):
    files = storage("full", user="someone_else")

    for group, kinds in GROUPS.items():
        assert await held_of(kinds, ROOT, files, CTX) == Held(), group


@pytest.mark.parametrize(
    "group, broken",
    [("person", "tree"), ("person", "abstract"), ("person", "read_file"), ("profile", "read_file")],
)
async def test_a_failure_of_the_storage_is_not_taken_for_an_empty_memory(
    storage, monkeypatch, group, broken
):
    # «There is no such file» is one answer of the storage; any other failure of a reading must
    # stop the request, or the model would be told the memory is empty and write it anew.
    files = storage("full")

    async def fails(*_args, **_kwargs):
        raise OSError("the disk is gone")

    monkeypatch.setattr(files, broken, fails)

    with pytest.raises(OSError, match="the disk is gone"):
        await held_of(GROUPS[group], ROOT, files, CTX)


async def test_a_large_memory_is_read_whole(storage, tmp_path):
    # The storage lists a thousand entries and no more unless told otherwise, without a word.
    files = storage("full")
    folder = tmp_path / "data" / "viking" / ACCOUNT / "user" / USER / "memories/notes/misc/other"
    for number in range(1100):
        (folder / f"note_{number:04d}.md").write_text(f"# Заметка {number}\n", encoding="utf-8")

    held = await held_of(GROUPS["notes"], ROOT, files, CTX)

    assert len(held.files) == 1101
    assert held.files["notes/misc/other/note_1099.md"] == "Заметка 1099"


def test_the_measured_texts_made_of_the_full_memory_are_all_there():
    assert len(MEASURED) == 11


@pytest.mark.parametrize("sample", MEASURED)
async def test_the_request_made_of_what_was_read_is_the_measured_one(storage, sample):
    # The whole way: the storage, what is read of it, the request -- to the letter.
    group, _memory, mode, *sides = sample.split("__")
    named = sides == ["names"]

    held = await held_of(GROUPS[group], ROOT, storage("full"), CTX)
    asked = request(
        group,
        templates().values(),
        held,
        user="Вит" if named else "",
        assistant="Эва" if named else "",
        ranges=mode == "ranges",
    )

    assert asked == (SAMPLES / "expected" / f"{sample}.txt").read_text(encoding="utf-8")
