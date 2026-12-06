# piqnyx: the numbers of messages a patch names (`ranges`) are counted in the messages they
# were taken from (PLAN-forma, «Дата шапки дневника»).
# SPDX-License-Identifier: AGPL-3.0
"""`ranges` are the places of messages in the list of ONE extraction. The merge of a batch and
its write count them in the messages of all the batch's requests glued together: the second
request's "0-1" pointed at the first request's messages. A diary of 04.12 extracted beside one
of 03.12 was shown to the merge with the date of 03.12 and written to the file of 03.12 (its
address is counted from the same numbers), the text of 03.12 replaced. Vit's decision of 06.12
(В1): before the merge of a batch of several requests, the numbers of every patch are moved by
the place of its request in the glued list; a batch of one request is as it was.

Everything runs on the stand: the real compressor, extraction and merge loops, batcher and
write; the storage and the door are the stand's; the diary comes from a folder of own
templates, as on the server.
"""

from __future__ import annotations

import asyncio
import re

import pytest
from piqnyx_memory_stand import MERGE, Door, archive
from test_piqnyx_template_head import ROOT, TemplateStand, answer, body, said

# `openviking.session` as the first import of the package fails on a circular import (PIQNYX.md).
from openviking import AsyncOpenViking  # noqa: F401
from openviking.session.memory import StreamingMemoryUpdaterConfig
from openviking_cli.utils.config.open_viking_config import OpenVikingConfigSingleton

D03 = f"{ROOT}/diary/2026/12/03.md"
D04 = f"{ROOT}/diary/2026/12/04.md"
_PATCH = re.compile(r"\nPatch \d+\n")
_RANGES = re.compile(r"\n  ranges:\n    @@ [^\n]*\n    \+([^\n]*)")
_TEXT = re.compile(r"\+(Ночь\.|Утро\.)")


@pytest.fixture
def stands(monkeypatch, tmp_path):
    def make(door):
        return TemplateStand(monkeypatch, tmp_path, door=door)

    yield make
    OpenVikingConfigSingleton.reset_instance()


def a_day(request) -> str:
    """The extraction's answer: one diary of the day its messages speak of, at places 0-1."""
    text = "Ночь." if "ночь" in request.text else "Утро."
    return answer(diary=[{"page_id": 100, "content": text, "ranges": "0-1"}])


def as_shown(request) -> str:
    """The merge's answer of a model that keeps the patches apart: each new file as the
    request shows it -- its text and its `ranges` (the merge does not see the conversation)."""
    items = []
    for index, patch in enumerate(
        _PATCH.split(request.text.split("# Memory File Patches", 1)[1])[1:]
    ):
        items.append(
            {
                "page_id": 100 + index,
                "content": _TEXT.search(patch).group(1),
                "ranges": _RANGES.search(patch).group(1),
            }
        )
    return answer(diary=items)


async def two_extractions_in_one_batch(stand):
    stand.compressor.streaming_memory_updater_config = StreamingMemoryUpdaterConfig(
        max_wait_seconds=0.3, timer_check_interval_seconds=0.01
    )

    async def one(index, messages):
        return await stand.compressor.extract_long_term_memories(
            messages=messages,
            ctx=stand.ctx,
            session_id=f"s{index}",
            strict_extract_errors=True,
            archive_uri=archive(index),
            allowed_memory_types={"diary"},
            agent_evolution_enabled=False,
        )

    outcomes = await asyncio.gather(
        one(1, said(1, "ночь", at="2026-12-03T22:00:00")),
        one(2, said(2, "утро", at="2026-12-04T10:00:00")),
        return_exceptions=True,
    )
    await stand.close()
    assert not any(isinstance(outcome, BaseException) for outcome in outcomes), outcomes


@pytest.mark.asyncio
async def test_two_days_extracted_in_one_batch_go_each_to_its_own_file(stands):
    stand = stands(Door(extraction=a_day, merge=as_shown))
    await two_extractions_in_one_batch(stand)

    [merge] = stand.door.of(MERGE)
    shown = merge.text.split("# Memory File Patches", 1)[1]
    # The merge is shown each day with its own date and its places in the batch's messages.
    assert "+# 2026-12-03 (Thursday)\n    +\n    +Ночь." in shown
    assert "+# 2026-12-04 (Friday)\n    +\n    +Утро." in shown
    assert [m.group(1) for m in _RANGES.finditer(shown)] == ["0-1", "2-3"]
    assert body(stand.storage, D03) == "# 2026-12-03 (Thursday)\n\nНочь."
    assert body(stand.storage, D04) == "# 2026-12-04 (Friday)\n\nУтро."


@pytest.mark.asyncio
async def test_the_file_of_a_batch_keeps_the_numbers_as_the_merge_counted_them(stands):
    stand = stands(Door(extraction=a_day, merge=as_shown))
    await two_extractions_in_one_batch(stand)

    from openviking.session.memory.utils.memory_file_utils import MemoryFileUtils

    assert MemoryFileUtils.read(stand.storage.files[D04]).extra_fields["ranges"] == "2-3"
    assert MemoryFileUtils.read(stand.storage.files[D03]).extra_fields["ranges"] == "0-1"


def test_the_numbers_are_moved_by_the_place_of_their_request():
    from openviking.session.memory.piqnyx_batch_ranges import moved_ranges

    assert moved_ranges("0-3,7,15-20", 4) == "4-7,11,19-24"
    assert moved_ranges(" 2 - 4 , 9", 3) == "5-7,12"
    # Nothing to move, or numbers the extraction itself cannot read (it reads text alone,
    # `ExtractContext.read_message_ranges`): as they are.
    for kept in ("0-1", "", None, "x-y", "1-2-3", "-1", "1.5", 5, True):
        assert moved_ranges(kept, 0 if kept == "0-1" else 2) == kept


def test_the_place_of_a_request_is_counted_in_pieces_of_long_messages():
    """The extraction counts places in its messages cut into pieces (`ExtractContext`): a long
    message of three sentences is three places, so the next request starts four places on."""
    from types import SimpleNamespace

    from openviking.message import Message, TextPart
    from openviking.session.memory.dataclass import ResolvedOperation, ResolvedOperations
    from openviking.session.memory.piqnyx_batch_ranges import operations_in_one_list

    def request(messages, ranges):
        op = ResolvedOperation(
            memory_fields={"content": "x", "ranges": ranges}, memory_type="diary", uris=[]
        )
        ops = ResolvedOperations(upsert_operations=[op], delete_file_contents=[], errors=[])
        return SimpleNamespace(operations=ops, messages=messages)

    long = Message(id="u1", role="user", parts=[TextPart(("a" * 120 + ". ") * 3)])
    short = Message(id="a1", role="assistant", parts=[TextPart("ok")])
    first, second = request([long, short], "0-3"), request(said(2, "утро"), "0-1")
    moved = operations_in_one_list([first, second])

    assert [ops.upsert_operations[0].memory_fields["ranges"] for ops in moved] == ["0-3", "4-5"]
    # The requests themselves are not changed.
    assert second.operations.upsert_operations[0].memory_fields["ranges"] == "0-1"
