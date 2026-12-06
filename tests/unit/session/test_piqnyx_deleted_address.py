# piqnyx: what lies aside of an address the merge answer deletes, and of the same text of two
# patches (Вит 06.12, находки А-Ж повторной проверки Fable; пробы проверяющего -- в тесты).
# SPDX-License-Identifier: AGPL-3.0
"""The merge answer deletes an address the extraction changed: what the extraction changed
there -- its text and its fields -- lies in «unclassified» as an edit of the file it read, once,
told to every source; a field given back as read, or a count added 0, is no change; a delete
the extraction proposed at an address whose merge patch was taken out whole is still told of.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from piqnyx_memory_stand import Door, archive
from test_piqnyx_page_fields import PATCH, RUN, FieldsStand, habit, laid_aside
from test_piqnyx_template_head import ROOT, answer, blocks, page_of, said, stored

# `openviking.session` as the first import of the package fails on a circular import (PIQNYX.md).
from openviking import AsyncOpenViking  # noqa: F401
from openviking.session.memory import StreamingMemoryUpdaterConfig
from openviking_cli.utils.config.open_viking_config import OpenVikingConfigSingleton

WALK = f"{ROOT}/habits/walk.md"


@pytest.fixture
def stands(monkeypatch, tmp_path):
    def make(door):
        return FieldsStand(monkeypatch, tmp_path, door=door)

    yield make
    OpenVikingConfigSingleton.reset_instance()


def watch(monkeypatch):
    """The WARNING lines of the updater, as written."""
    from openviking.session.memory import streaming_memory_updater as updater

    told = []
    warning = updater.logger.warning

    def recording(message, *args, **kwargs):
        told.append(message % args if args else message)
        return warning(message, *args, **kwargs)

    monkeypatch.setattr(updater.logger, "warning", recording)
    return told


def laid_at(storage, uri):
    """The files laid aside whose intended address is `uri`."""
    return [
        file
        for file in laid_aside(storage).values()
        if file.extra_fields["unclassified"]["intended"]["uri"] == uri
    ]


def deletes(*uris):
    def merge(request):
        return json.dumps(
            {
                "habits": [],
                "delete_ids": [
                    {"delete_page_id": page_of(request, uri), "replacement_page_id": None}
                    for uri in uris
                ],
            }
        )

    return merge


async def two_sessions(stand, texts):
    """Two extractions of two sessions in one batch of the updater."""
    stand.compressor.streaming_memory_updater_config = StreamingMemoryUpdaterConfig(
        max_wait_seconds=0.3, timer_check_interval_seconds=0.01
    )

    async def one(index, text):
        return await stand.compressor.extract_long_term_memories(
            messages=said(index, text),
            ctx=stand.ctx,
            session_id=f"s{index}",
            strict_extract_errors=True,
            archive_uri=archive(index),
            allowed_memory_types={"habits"},
            agent_evolution_enabled=False,
        )

    outcomes = await asyncio.gather(*[one(i + 1, t) for i, t in enumerate(texts)])
    await stand.close()
    return outcomes


def page_or(request, uri, otherwise):
    try:
        return page_of(request, uri)
    except AssertionError:
        return otherwise


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "run_item, lines",
    [
        (
            {"status": "daily", "count": 2},
            ["Поле count. Было: 3. Стало: 5.", 'Поле status. Было: "weekly". Стало: "daily".'],
        ),
        ({"count": 0}, None),
        ({"status": "weekly"}, None),
    ],
    ids=["fields-alone", "count-zero", "status-as-read"],
)
async def test_the_fields_alone_of_an_address_the_merge_deletes(
    stands, run_item, lines, monkeypatch
):
    """(находки А, Ж, З) A patch of fields alone of the address the merge deletes lies aside as an
    edit, its words about the fields; a field given back as read and a count added 0 are no
    change -- nothing lies aside and nothing is told of them."""

    def extraction(request):
        return answer(
            habits=[
                {"page_id": page_or(request, RUN, 100), "name": "run", **run_item},
                {"page_id": page_or(request, WALK, 101), "name": "walk", "content": PATCH},
            ]
        )

    def merge(request):
        return json.dumps(
            {
                "habits": [{"page_id": page_of(request, WALK), "name": "walk", "content": PATCH}],
                "delete_ids": [
                    {"delete_page_id": page_of(request, RUN), "replacement_page_id": None}
                ],
            }
        )

    stand = stands(Door(extraction=extraction, merge=merge))
    told = watch(monkeypatch)
    stand.storage.files[RUN] = habit(RUN, memory_type="habits")
    stand.storage.files[WALK] = stored(
        WALK, "Бег.", name="walk", status="weekly", count=3, memory_type="habits"
    )
    await stand.run(2, said(2, "бег"), "t2")
    await stand.close()

    laid = laid_at(stand.storage, RUN)
    if lines is None:
        assert laid == []
        assert not [line for line in told if "changes nothing to lay aside" in line]
        return
    [file] = laid
    mark = file.extra_fields["unclassified"]
    assert (
        mark["why"] == "ответ слияния удалил этот адрес; поля правки вытаскивания в файл не легли"
    )
    assert mark["intended"]["action"] == "edit"
    for line in lines:
        assert line in file.content
    # (мелочи после проверки) the WARNING says fields, not text.
    [warning] = [line for line in told if "of the extraction's patch of" in line]
    assert "the merge brought no fields of the extraction's patch of" in warning


@pytest.mark.asyncio
async def test_the_same_patch_of_two_extractions_of_a_deleted_address_is_told_to_both(
    stands, monkeypatch
):
    """(находки В, Д) The very same patch of two extractions lies aside once; both sources are
    told of the file, the messages of both are where it came from, and the mark names the other
    archive and session too."""
    from openviking.session.memory import streaming_memory_updater as updater

    def extraction(request):
        return answer(
            habits=[
                {
                    "page_id": page_or(request, RUN, 100),
                    "name": "run",
                    "status": "daily",
                    "count": 2,
                    "content": PATCH,
                }
            ]
        )

    stand = stands(Door(extraction=extraction, merge=deletes(RUN)))
    told_entries = []
    real = updater.StreamingMemoryUpdater._lay_the_text_aside

    async def recording(self, text_aside, requests):
        entries = await real(self, text_aside, requests)
        told_entries.extend(dict(entry) for entry in entries)
        return entries

    monkeypatch.setattr(updater.StreamingMemoryUpdater, "_lay_the_text_aside", recording)
    stand.storage.files[RUN] = habit(RUN, memory_type="habits")
    await two_sessions(stand, ["бег утром", "бег вечером"])

    [file] = laid_at(stand.storage, RUN)
    mark = file.extra_fields["unclassified"]
    assert sorted(entry["archive_uri"] for entry in told_entries) == [archive(1), archive(2)]
    assert len({entry["uri"] for entry in told_entries}) == 1
    assert len(mark["message_ids"]) == 4
    [other] = mark["also_from"]
    assert {mark["archive_uri"], other["archive_uri"]} == {archive(1), archive(2)}
    assert {mark["session_id"], other["session_id"]} == {"s1", "s2"}
    origin = file.content.split("\n")[1]
    assert archive(1) in origin and archive(2) in origin
    # (находка З, мелочи после проверки) both the text and the fields did not reach the file.
    assert mark["why"] == (
        "ответ слияния удалил этот адрес; текст и поля правки вытаскивания в файл не легли"
    )


@pytest.mark.asyncio
async def test_the_same_text_with_other_fields_lies_aside_apart(stands, monkeypatch):
    """(находка А) The same text with other fields is not the same patch: each lies aside."""

    def extraction(request):
        status = "monthly" if "вечером" in request.text else "daily"
        return answer(
            habits=[
                {
                    "page_id": page_or(request, RUN, 100),
                    "name": "run",
                    "status": status,
                    "content": PATCH,
                }
            ]
        )

    stand = stands(Door(extraction=extraction, merge=deletes(RUN)))
    stand.storage.files[RUN] = habit(RUN, memory_type="habits")
    await two_sessions(stand, ["бег утром", "бег вечером"])

    laid = laid_at(stand.storage, RUN)
    assert len(laid) == 2
    assert sorted(
        file.extra_fields["unclassified"]["intended"]["fields"]["status"] for file in laid
    ) == [
        "daily",
        "monthly",
    ]


@pytest.mark.asyncio
async def test_a_delete_proposed_where_the_merge_patch_was_taken_out_whole_is_told_of(
    stands, monkeypatch
):
    """(находка Г) One extraction patches the file, another proposes to delete it; the merge gives
    the text back as it was (its patch is taken out whole) and says nothing of the delete: the
    proposed delete is told of, the file stays."""

    def extraction(request):
        page = page_or(request, RUN, None)
        if "вечером" in request.text and page is not None:
            return json.dumps(
                {
                    "habits": [],
                    "delete_ids": [{"delete_page_id": page, "replacement_page_id": None}],
                }
            )
        return answer(habits=[{"page_id": page or 100, "name": "run", "content": PATCH}])

    def merge(request):
        return json.dumps(
            {
                "habits": [
                    {
                        "page_id": page_of(request, RUN),
                        "name": "run",
                        "content": blocks("Бег.", "Бег."),
                    }
                ],
                "delete_ids": [],
            }
        )

    stand = stands(Door(extraction=extraction, merge=merge))
    stand.storage.files[RUN] = habit(RUN, memory_type="habits")
    await two_sessions(stand, ["бег утром", "бег вечером"])

    assert RUN in stand.storage.files
    contents = [file.content for file in laid_at(stand.storage, RUN)]
    assert any(f"Предлагалось удалить {RUN}; файл оставлен на месте." in text for text in contents)


def test_the_fields_of_a_deleted_address_of_a_kind_with_no_text_field():
    """(чтение до конца, 06.12) A kind with no «find and replace» field: the fields the extraction
    changed at an address the merge deletes lie aside all the same -- nothing of them is lost."""
    from test_piqnyx_page_fields import HABITS_YAML, schema_of

    from openviking.session.memory.dataclass import MemoryFile, ResolvedOperations
    from openviking.session.memory.piqnyx_page_fields import DELETED, texts_not_brought

    no_text = HABITS_YAML.split("  - name: content")[0]
    schema = schema_of(no_text)
    assert all(field.merge_op != "patch" for field in schema.fields)
    from openviking.session.memory.dataclass import ResolvedOperation

    extraction = ResolvedOperation(
        memory_fields={"name": "run", "status": "daily", "count": 2},
        memory_type="habits",
        uris=[RUN],
    )
    answer_of = ResolvedOperations(
        upsert_operations=[],
        delete_file_contents=[MemoryFile(uri=RUN, content="")],
        errors=[],
    )
    made = texts_not_brought([extraction], answer_of, [], [], schema)
    assert [(case, fields) for _, case, fields in made] == [(DELETED, ["status", "count"])]
    [(patch, _, _)] = made
    assert patch.memory_fields["status"] == "daily" and patch.memory_fields["count"] == 2


def test_the_mark_names_another_source_only_when_it_is_another():
    """(чтение до конца, 06.12) «Откуда» names the other sources of the same thing, and not the
    one already named again."""
    from openviking.session.memory.piqnyx_unclassified import Unclassified, _mark_words

    item = Unclassified(
        content="x",
        kind="memory_merge",
        step="слияние памяти",
        why="w",
        memory_root=ROOT,
        archive_uri="A1",
        session_id="s1",
        also_from=[
            {"archive_uri": "A1", "session_id": "s1", "extraction_id": "e2"},
            {"archive_uri": "A2", "session_id": "s2", "extraction_id": "e3"},
            {"archive_uri": "A2", "session_id": "s2", "extraction_id": "e4"},
        ],
    )
    origin = _mark_words(item).split("\n")[1]
    assert origin == "Откуда: архив A1; сессия s1; также архив A2, сессия s2."


def test_a_value_given_back_as_read_is_no_change_of_a_deleted_address():
    """(находка Е, порча X2) A field the extraction's patch gives back as it read it in the file is
    no change at an address the merge deletes -- checked by the patch's own read file, whatever
    loop made the patch."""
    from test_piqnyx_page_fields import HABITS_YAML, schema_of

    from openviking.session.memory.dataclass import (
        MemoryFile,
        ResolvedOperation,
        ResolvedOperations,
    )
    from openviking.session.memory.piqnyx_page_fields import texts_not_brought

    def extraction(status):
        op = ResolvedOperation(
            memory_fields={"name": "run", "status": status, "count": None, "content": None},
            memory_type="habits",
            uris=[RUN],
        )
        op.old_memory_file_content = MemoryFile(
            uri=RUN, content="Бег.", extra_fields={"name": "run", "status": "weekly", "count": 3}
        )
        return op

    deleted = ResolvedOperations(
        upsert_operations=[], delete_file_contents=[MemoryFile(uri=RUN, content="")], errors=[]
    )
    schema = schema_of(HABITS_YAML)
    assert texts_not_brought([extraction("weekly")], deleted, [], [], schema) == []
    [(patch, _, fields)] = texts_not_brought([extraction("daily")], deleted, [], [], schema)
    assert fields == ["status"] and patch.memory_fields["status"] == "daily"
