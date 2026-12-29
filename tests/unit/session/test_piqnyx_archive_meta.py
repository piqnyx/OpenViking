# piqnyx: the records of an archive are not wiped by a reading that failed (TZ-mini 14.3, шаг М2).
# SPDX-License-Identifier: AGPL-3.0
"""`Session._merge_archive_meta` -- the one place the records of an archive are written through:
the plan of the retention, the marks of the steps done, the messages left out, the groups that
fell. It reads the file, merges and writes it back.

Upstream took any failure of the reading for «no file yet» and wrote the file anew: a storage
that failed for a moment, or a file broken by a process that died in the middle of a write, wiped
every record the archive had. The base itself tells «not found» from the rest wherever it reads
such a file (`_is_storage_not_found`); now this place does too. Only «not found» starts the file
anew; anything else goes up as it came, and the file is left as it was.

The seam: a real `Session` over Viking's storage in a folder of the test.
"""

from __future__ import annotations

import json

import pytest
from test_piqnyx_mini_session import ARCHIVE, Stand
from test_piqnyx_mini_spill import CTX, Gathering

from openviking_cli.utils.config.open_viking_config import OpenVikingConfigSingleton

META = f"{ARCHIVE}/.meta.json"


@pytest.fixture
def this(monkeypatch, tmp_path):
    yield Stand(monkeypatch, tmp_path, Gathering())
    OpenVikingConfigSingleton.reset_instance()


async def _lay(this, text: str) -> None:
    await this.files.write_file(uri=META, content=text, ctx=CTX)


async def _laid(this) -> str:
    return await this.files.read_file(META, ctx=CTX)


async def test_the_first_record_of_an_archive_makes_the_file(this):
    await this.session._merge_archive_meta(ARCHIVE, {"overview_tokens": 7})

    assert json.loads(await _laid(this)) == {"overview_tokens": 7}


async def test_a_record_is_merged_into_what_the_archive_already_keeps(this):
    kept = {"phase1": {"status": "ready"}, "refused_messages": [{"message_id": "m1"}]}
    await _lay(this, json.dumps(kept))

    await this.session._merge_archive_meta(
        ARCHIVE, {"overview_tokens": 7}, append_to={"refused_messages": {"message_id": "m2"}}
    )

    assert json.loads(await _laid(this)) == {
        "phase1": {"status": "ready"},
        "refused_messages": [{"message_id": "m1"}, {"message_id": "m2"}],
        "overview_tokens": 7,
    }


async def test_a_reading_that_failed_wipes_nothing_and_goes_up(this, monkeypatch):
    before = json.dumps({"phase1": {"status": "ready"}})
    await _lay(this, before)
    read, written = this.files.read_file, []
    away = RuntimeError("the storage is away")

    async def failing(uri, *args, **how):
        if uri == META:
            raise away
        return await read(uri, *args, **how)

    write = this.files.write_file

    async def counted(*args, **how):
        written.append(how.get("uri"))
        return await write(*args, **how)

    monkeypatch.setattr(this.files, "read_file", failing)
    monkeypatch.setattr(this.files, "write_file", counted)

    # The error as it came -- the step judges it as it judges a write that failed.
    with pytest.raises(RuntimeError) as raised:
        await this.session._merge_archive_meta(ARCHIVE, {"overview_tokens": 7})

    assert raised.value is away and written == []
    monkeypatch.setattr(this.files, "read_file", read)
    assert await _laid(this) == before


@pytest.mark.parametrize("broken", ['{"phase1": {"status": "rea', "not json at all"])
async def test_a_file_that_cannot_be_read_as_json_is_left_as_it_is(this, broken):
    await _lay(this, broken)

    with pytest.raises(ValueError):
        await this.session._merge_archive_meta(ARCHIVE, {"overview_tokens": 7})

    assert await _laid(this) == broken


@pytest.mark.parametrize("not_an_object", ["[]", "null", '"words"'])
async def test_a_file_that_holds_no_object_holds_nothing_to_keep(this, not_an_object):
    # As before: such a file has no record to lose, and the merge starts it anew.
    await _lay(this, not_an_object)

    await this.session._merge_archive_meta(ARCHIVE, {"overview_tokens": 7})

    assert json.loads(await _laid(this)) == {"overview_tokens": 7}
