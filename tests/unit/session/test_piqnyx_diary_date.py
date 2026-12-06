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

The same numbers kept in a file (`ranges` is `immutable`: the numbers of the extraction that
made it) were counted, when the file was written again, in the messages of the extraction under
way: a diary of 04.12 patched from a later extraction whose messages 0-1 are of 03.12 got the
head of 03.12 (or `# None`, when there are no such places). Vit's decision of 06.12 (В2, «по
варианту (а)»): the head of a file there is drawn by the numbers of the patch itself -- kept
before the loop copies the file's fields over them; through the merge, by the numbers of the
extraction's patches of the same address, joined. The field in the file stays as it was; a
merge answer at an address no extraction patch had -- as it was.

Everything runs on the stand: the real compressor, extraction and merge loops, batcher and
write; the storage and the door are the stand's; the diary comes from a folder of own
templates, as on the server.
"""

from __future__ import annotations

import asyncio
import re

import pytest
from piqnyx_memory_stand import EXTRACTION, MERGE, Door, archive
from test_piqnyx_template_head import (
    DIARY_YAML,
    HEAD,
    ROOT,
    TemplateStand,
    answer,
    blocks,
    body,
    page_of,
    said,
    stored,
)

# `openviking.session` as the first import of the package fails on a circular import (PIQNYX.md).
from openviking import AsyncOpenViking  # noqa: F401
from openviking.session.memory import StreamingMemoryUpdaterConfig
from openviking_cli.utils.config.open_viking_config import OpenVikingConfigSingleton

D03 = f"{ROOT}/diary/2026/12/03.md"
D04 = f"{ROOT}/diary/2026/12/04.md"
_PATCH = re.compile(r"\nPatch \d+\n")
_RANGES = re.compile(r"\n  ranges:\n    @@ [^\n]*\n    \+([^\n]*)")
_TEXT = re.compile(r"\+(Ночь\.|Утро\.)")


# The diary of a kind that only adds (no merge): as the server's own kinds may be.
DAYS_YAML = (
    DIARY_YAML.replace("memory_type: diary", "memory_type: days")
    .replace("/memories/diary", "/memories/days")
    .replace("fields:", 'operation_mode: "add_only"\nfields:')
)
DAYS = f"{ROOT}/days/2026/12/04.md"


class DateStand(TemplateStand):
    POLICY = {
        "memory_types": ["diary", "days"],
        "working_memory": {"enabled": False},
    }

    def __init__(self, monkeypatch, tmp_path, *, door):
        super().__init__(monkeypatch, tmp_path, door=door)
        (tmp_path / "templates" / "days.yaml").write_text(DAYS_YAML, encoding="utf-8")
        OpenVikingConfigSingleton.reset_instance()


@pytest.fixture
def stands(monkeypatch, tmp_path):
    def make(door):
        return DateStand(monkeypatch, tmp_path, door=door)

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


# В2. The head of a file there: by the numbers of the patch, not by the file's old ones.

PATCH = blocks("Утро.", "Утро.\n\nВечер.")


def later_extraction():
    """An extraction of 04.12 whose first two messages are of the night of 03.12: the file's
    numbers "0-1" point at them here; the patch's own "2-3" -- at the day of the file."""
    return said(2, "ночь", at="2026-12-03T23:00:00") + said(3, "вечер")


def file_of(kind_uri, kind):
    return stored(kind_uri, f"{HEAD}\n\nУтро.", ranges="0-1", memory_type=kind)


def by_page_once_read(kind, uri, content):
    """The extraction's answer: by the file's page once the request shows the file, by the
    fields before -- with the patch's own numbers "2-3" either way."""

    def answer_of(request):
        try:
            page = page_of(request, uri)
            answer_of.by_page = True
        except AssertionError:
            page = 100
        return answer(**{kind: [{"page_id": page, "content": content, "ranges": "2-3"}]})

    answer_of.by_page = False
    return answer_of


def kept_ranges(storage, uri):
    from openviking.session.memory.utils.memory_file_utils import MemoryFileUtils

    return MemoryFileUtils.read(storage.files[uri]).extra_fields["ranges"]


@pytest.mark.asyncio
async def test_a_diary_patched_through_the_merge_from_a_later_extraction_keeps_its_date(stands):
    stand = stands(
        Door(
            extraction=lambda r: answer(
                diary=[{"page_id": 100, "content": PATCH, "ranges": "2-3"}]
            ),
            # The merge answers by the file's page with the numbers it reads in the file.
            merge=lambda r: answer(
                diary=[{"page_id": page_of(r, D04), "content": PATCH, "ranges": "0-1"}]
            ),
        )
    )
    stand.storage.files[D04] = file_of(D04, "diary")
    await stand.run(2, later_extraction(), "t2")
    await stand.close()

    [merge] = stand.door.of(MERGE)
    # The merge is shown the head of the file's own day, not one of 03.12.
    assert "2026-12-03" not in merge.text.split("# Memory File Patches", 1)[1]
    assert body(stand.storage, D04) == f"{HEAD}\n\nУтро.\n\nВечер."
    assert kept_ranges(stand.storage, D04) == "0-1"


@pytest.mark.asyncio
async def test_a_diary_patched_with_no_merge_keeps_its_date(stands):
    stand = stands(
        Door(
            extraction=lambda r: answer(days=[{"page_id": 100, "content": PATCH, "ranges": "2-3"}])
        )
    )
    stand.storage.files[DAYS] = file_of(DAYS, "days")
    await stand.run(2, later_extraction(), "t2")
    await stand.close()

    assert not stand.door.of(MERGE)
    assert body(stand.storage, DAYS) == f"{HEAD}\n\nУтро.\n\nВечер."
    assert kept_ranges(stand.storage, DAYS) == "0-1"


@pytest.mark.asyncio
async def test_a_patch_by_the_file_page_keeps_its_own_numbers_for_the_head(stands):
    """A patch by the file's page gets every field but the patched ones copied from the file
    (`extract_loop.py`, upstream -- not changed here): its own numbers are kept before."""
    extraction = by_page_once_read("days", DAYS, PATCH)
    stand = stands(Door(extraction=extraction))
    stand.storage.files[DAYS] = file_of(DAYS, "days")
    await stand.run(2, later_extraction(), "t2")
    await stand.close()

    assert extraction.by_page

    assert not stand.door.of(MERGE)
    assert body(stand.storage, DAYS) == f"{HEAD}\n\nУтро.\n\nВечер."
    assert kept_ranges(stand.storage, DAYS) == "0-1"


@pytest.mark.asyncio
async def test_a_merge_of_a_patch_by_the_file_page_takes_its_kept_numbers(stands):
    extraction = by_page_once_read("diary", D04, PATCH)
    stand = stands(
        Door(
            extraction=extraction,
            merge=lambda r: answer(
                diary=[{"page_id": page_of(r, D04), "content": PATCH, "ranges": "0-1"}]
            ),
        )
    )
    stand.storage.files[D04] = file_of(D04, "diary")
    await stand.run(2, later_extraction(), "t2")
    await stand.close()

    assert extraction.by_page and stand.door.of(MERGE)
    assert body(stand.storage, D04) == f"{HEAD}\n\nУтро.\n\nВечер."


# В2 on functions.


def op_at(uri, ranges, **kept):
    from openviking.session.memory.dataclass import ResolvedOperation

    op = ResolvedOperation(
        memory_fields={"content": "x", "ranges": ranges}, memory_type="diary", uris=[uri]
    )
    for value in kept.values():
        op._piqnyx_own_ranges = value
    return op


def test_the_merge_takes_the_numbers_of_the_extraction_patches_of_its_address():
    from openviking.session.memory.piqnyx_patch_ranges import (
        own_ranges,
        ranges_of_the_extraction,
    )

    inputs = [op_at(D04, "0-1", own="2-3"), op_at(D04, "4-5"), op_at(D04, "2-3"), op_at(D03, "7")]
    one, other, nowhere = (
        op_at(D04, "0-1", own="0-1"),
        op_at(D03, "0-1"),
        op_at(DAYS, "0-1", own="9"),
    )
    ranges_of_the_extraction(inputs, [one, other, nowhere])

    assert own_ranges(one) == "2-3,4-5"
    assert own_ranges(other) == "7"
    # An address no extraction patch had: as it was -- the numbers the merge answer carries.
    assert own_ranges(nowhere) == "0-1"


def test_the_numbers_kept_are_moved_in_a_batch_too():
    from types import SimpleNamespace

    from openviking.session.memory.dataclass import ResolvedOperations
    from openviking.session.memory.piqnyx_batch_ranges import operations_in_one_list
    from openviking.session.memory.piqnyx_patch_ranges import own_ranges

    def request(op):
        ops = ResolvedOperations(upsert_operations=[op], delete_file_contents=[], errors=[])
        return SimpleNamespace(operations=ops, messages=said(1, "x"))

    moved = operations_in_one_list(
        [request(op_at(D03, "0-1")), request(op_at(D04, "0-1", own="1"))]
    )

    assert own_ranges(moved[1].upsert_operations[0]) == "3"


def test_the_context_for_drawing_reads_the_patch_numbers_for_the_file_ones_alone():
    from openviking.session.memory.memory_updater import ExtractContext
    from openviking.session.memory.piqnyx_patch_ranges import context_for_drawing

    context = ExtractContext(later_extraction())
    drawing = context_for_drawing(context, stored="0-1", own="2-3")
    day = drawing.get_first_message_time_with_weekday_from_ranges
    assert (day("0-1"), day("2-3"), day("0")) == ("2026-12-04 (Friday)",) * 2 + (
        "2026-12-03 (Thursday)",
    )
    assert drawing.messages is context.messages
    # The context itself is not changed.
    assert context.get_first_message_time_with_weekday_from_ranges("0-1") == "2026-12-03 (Thursday)"
    # Nothing to read instead: the context as it is.
    for in_file, own in (("0-1", None), ("0-1", "0-1"), (None, "2-3"), ("", "2-3"), ("0-1", "x-y")):
        assert context_for_drawing(context, stored=in_file, own=own) is context
    assert context_for_drawing(None, stored="0-1", own="2-3") is None


# В2, доделка по проверяющему: the model is not shown the numbers a file keeps.


def shown_files(request, uri):
    """The read results of `uri` the request shows the model."""
    return [
        str(message.get("content") or "")
        for message in request.messages
        if f'"uri": "{uri}"' in str(message.get("content") or "")
    ]


@pytest.mark.asyncio
async def test_the_model_is_not_shown_the_numbers_the_file_keeps(stands):
    """Shown the file's `ranges`, a model answering by its page could give them back -- the
    places of another extraction's messages, by which the head would be drawn from the messages
    under way. The extraction reads the file without them (our loop). The merge is shown them,
    as before: the field is required in its answer and it has nothing else to fill it with; its
    numbers are not taken for the head anyway (`ranges_of_the_extraction`). (Changed 06.12 by
    the second reviewer: the merge was hidden them too.)"""
    extraction = by_page_once_read("diary", D04, PATCH)
    stand = stands(
        Door(
            extraction=extraction,
            merge=lambda r: answer(
                diary=[{"page_id": page_of(r, D04), "content": PATCH, "ranges": "0-1"}]
            ),
        )
    )
    stand.storage.files[D04] = file_of(D04, "diary")
    await stand.run(2, later_extraction(), "t2")
    await stand.close()

    assert extraction.by_page
    by_kind = {EXTRACTION: [], MERGE: []}
    for request in stand.door.requests:
        by_kind[request.kind] += shown_files(request, D04)
    assert by_kind[EXTRACTION] and by_kind[MERGE]
    assert all('"ranges"' not in text for text in by_kind[EXTRACTION])
    assert all('"ranges": "0-1"' in text for text in by_kind[MERGE])
    # The file keeps them, the head is the file's day.
    assert kept_ranges(stand.storage, D04) == "0-1"
    assert body(stand.storage, D04) == f"{HEAD}\n\nУтро.\n\nВечер."


@pytest.mark.asyncio
async def test_upstreams_read_shows_the_numbers_as_before():
    """The read tool with a context that hides nothing (upstream's way) shows every field."""
    from types import SimpleNamespace

    from openviking.server.identity import ToolContext
    from openviking.session.memory.tools import get_tool

    class Files:
        async def read_file(self, uri, ctx=None, **_kwargs):
            return file_of(D04, "diary")

    context = ToolContext(viking_fs=Files(), request_ctx=SimpleNamespace(), read_file_contents={})
    shown = await get_tool("read").execute(context, uri=D04)

    assert shown["ranges"] == "0-1"


def test_upstreams_context_provider_hides_nothing(stands):
    """A context provider no one gives the setting (upstream's loops) makes a tool context that
    hides nothing."""
    from openviking.session.memory.session_extract_context_provider import (
        SessionExtractContextProvider,
    )

    stands(Door())  # the stand's config
    provider = SessionExtractContextProvider(messages=[], ctx=None, viking_fs=object())
    assert not getattr(provider.create_tool_context(), "fields_hidden_from_the_model", ())
    provider.fields_hidden_from_the_model = ("ranges",)
    assert provider.create_tool_context().fields_hidden_from_the_model == ("ranges",)
