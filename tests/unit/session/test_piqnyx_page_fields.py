# piqnyx: a patch by a file's page keeps the values the model gives for the fields a template
# replaces or adds up (PLAN-forma, «Поля правки по странице»).
# SPDX-License-Identifier: AGPL-3.0
"""A patch the model addresses by a file's page (the merge's always are) got every field but
the «find and replace» ones copied from the file (`extract_loop.py`, upstream): a `replace`
field kept the file's value, the model's was thrown away; a `sum` field got the file's value
added to itself. Vit's decision of 06.12 (А): with the loop's setting `page_fields_from_the_model`
(our loops; upstream's way without it) only the `immutable` fields and the fields the address
is made of are taken from the file -- the merge counts the address from the fields again;
`replace` and `sum` are the model's. Through the merge the count is the sum of the additions of
the extraction's patches of the same address -- the merge model sees the total, not the
addition; an address no extraction patch had -- the merge model's number.

Everything runs on the stand: the real session, compressor, extraction and merge loops,
batcher and write; the storage and the door are the stand's; the kinds come from a folder of
own templates, as on the server.
"""

from __future__ import annotations

import re

import pytest
from piqnyx_memory_stand import MERGE, Door
from test_piqnyx_template_head import ROOT, TemplateStand, answer, blocks, page_of, said, stored

# `openviking.session` as the first import of the package fails on a circular import (PIQNYX.md).
from openviking import AsyncOpenViking  # noqa: F401
from openviking.session.memory.utils.memory_file_utils import MemoryFileUtils
from openviking_cli.utils.config.open_viking_config import OpenVikingConfigSingleton

HABITS_YAML = """memory_type: habits
description: Habits.
directory: "viking://user/{{ user_space }}/memories/habits"
filename_template: "{{ name }}.md"
fields:
  - name: name
    type: string
    description: Name.
    merge_op: immutable
  - name: status
    type: string
    description: Status.
    merge_op: replace
  - name: count
    type: int64
    description: Count.
    merge_op: sum
  - name: content
    type: string
    description: Text.
    merge_op: patch
"""
# The same kind, one that only adds (no merge).
HABITS_ADD_YAML = (
    HABITS_YAML.replace("memory_type: habits", "memory_type: habits_add")
    .replace("/memories/habits", "/memories/habits_add")
    .replace("fields:", 'operation_mode: "add_only"\nfields:')
)
# A field the template replaces, in the address.
TASKS_YAML = (
    HABITS_YAML.replace("memory_type: habits", "memory_type: tasks")
    .replace("/memories/habits", "/memories/tasks")
    .replace(
        'filename_template: "{{ name }}.md"', 'filename_template: "{{ status }}/{{ name }}.md"'
    )
)
RUN = f"{ROOT}/habits/run.md"
RUN_ADD = f"{ROOT}/habits_add/run.md"
TASK = f"{ROOT}/tasks/weekly/run.md"
PATCH = blocks("Бег.", "Бег.\nУтром.")


class FieldsStand(TemplateStand):
    POLICY = {
        "memory_types": ["habits", "habits_add", "tasks"],
        "working_memory": {"enabled": False},
    }

    def __init__(self, monkeypatch, tmp_path, *, door):
        super().__init__(monkeypatch, tmp_path, door=door)
        folder = tmp_path / "templates"
        (folder / "habits.yaml").write_text(HABITS_YAML, encoding="utf-8")
        (folder / "habits_add.yaml").write_text(HABITS_ADD_YAML, encoding="utf-8")
        (folder / "tasks.yaml").write_text(TASKS_YAML, encoding="utf-8")
        OpenVikingConfigSingleton.reset_instance()


@pytest.fixture
def stands(monkeypatch, tmp_path):
    def make(door):
        return FieldsStand(monkeypatch, tmp_path, door=door)

    yield make
    OpenVikingConfigSingleton.reset_instance()


def habit(uri, **fields):
    return stored(uri, "Бег.", name="run", status="weekly", count=3, **fields)


def by_page(kind, uri, **fields):
    """The extraction's answer: by the file's page once the request shows the file (by its
    fields before)."""

    def answer_of(request):
        try:
            page = page_of(request, uri)
            answer_of.by_page = True
        except AssertionError:
            page = 100
        return answer(**{kind: [{"page_id": page, "name": "run", "content": PATCH, **fields}]})

    answer_of.by_page = False
    return answer_of


_SHOWN_COUNT = re.compile(r"\n  count:\n    @@ [^\n]*\n    -[^\n]*\n    \+([^\n]*)")


def merge_as_shown(kind, uri, **fields):
    """The merge's answer by the file's page: the count it is shown -- the total after the
    patch -- and the fields given."""

    def answer_of(request):
        shown = _SHOWN_COUNT.search(request.text)
        count = int(shown.group(1)) if shown else None
        return answer(
            **{
                kind: [
                    {
                        "page_id": page_of(request, uri),
                        "name": "run",
                        "content": PATCH,
                        "count": count,
                        **fields,
                    }
                ]
            }
        )

    return answer_of


def fields_of(storage, uri):
    return MemoryFileUtils.read(storage.files[uri]).extra_fields


def text_of(storage, uri):
    return MemoryFileUtils.read(storage.files[uri]).content


@pytest.mark.asyncio
async def test_through_the_merge_the_model_value_lands_and_the_count_is_added(stands):
    extraction = by_page("habits", RUN, status="daily", count=2)
    stand = stands(Door(extraction=extraction, merge=merge_as_shown("habits", RUN, status="daily")))
    stand.storage.files[RUN] = habit(RUN, memory_type="habits")
    await stand.run(2, said(2, "бег"), "t2")
    await stand.close()

    assert extraction.by_page
    [merge] = stand.door.of(MERGE)
    # The merge is shown the change the extraction brings: the status and the count 3 -> 5.
    shown = merge.text.split("# Memory File Patches", 1)[1]
    assert "-weekly" in shown and "+daily" in shown
    assert _SHOWN_COUNT.search(merge.text).group(1) == "5"
    fields = fields_of(stand.storage, RUN)
    assert (fields["status"], fields["count"]) == ("daily", 5)
    assert text_of(stand.storage, RUN) == "Бег.\nУтром."


@pytest.mark.asyncio
async def test_with_no_merge_the_model_value_lands_and_the_count_is_added(stands):
    extraction = by_page("habits_add", RUN_ADD, status="daily", count=2)
    stand = stands(Door(extraction=extraction))
    stand.storage.files[RUN_ADD] = habit(RUN_ADD, memory_type="habits_add")
    await stand.run(2, said(2, "бег"), "t2")
    await stand.close()

    assert extraction.by_page and not stand.door.of(MERGE)
    fields = fields_of(stand.storage, RUN_ADD)
    assert (fields["status"], fields["count"]) == ("daily", 5)


@pytest.mark.asyncio
async def test_an_immutable_field_stays_as_the_file_has_it(stands):
    extraction = by_page("habits_add", RUN_ADD, status="daily", count=2)

    def renamed(request):
        """By the page the model names the file otherwise; by the fields -- as it is named."""
        body = extraction(request)
        return body.replace('"name": "run"', '"name": "walk"') if extraction.by_page else body

    stand = stands(Door(extraction=renamed))
    stand.storage.files[RUN_ADD] = habit(RUN_ADD, memory_type="habits_add")
    await stand.run(2, said(2, "бег"), "t2")
    await stand.close()

    assert extraction.by_page
    assert fields_of(stand.storage, RUN_ADD)["name"] == "run"
    assert [uri for uri in stand.storage.memories() if "/habits_add/" in uri] == [RUN_ADD]


@pytest.mark.asyncio
async def test_a_field_of_the_address_stays_as_the_file_has_it_and_so_does_the_address(stands):
    extraction = by_page("tasks", TASK, status="done", count=2)
    stand = stands(Door(extraction=extraction, merge=merge_as_shown("tasks", TASK, status="done")))
    stand.storage.files[TASK] = habit(TASK, memory_type="tasks")
    await stand.run(2, said(2, "бег"), "t2")
    await stand.close()

    assert extraction.by_page and stand.door.of(MERGE)
    assert [uri for uri in stand.storage.memories() if "/tasks/" in uri] == [TASK]
    fields = fields_of(stand.storage, TASK)
    assert (fields["status"], fields["count"]) == ("weekly", 5)


@pytest.mark.asyncio
async def test_fields_the_model_did_not_give_keep_the_file_values(stands):
    extraction = by_page("habits", RUN, status=None, count=None)
    stand = stands(Door(extraction=extraction, merge=merge_as_shown("habits", RUN, status=None)))
    stand.storage.files[RUN] = habit(RUN, memory_type="habits")
    await stand.run(2, said(2, "бег"), "t2")
    await stand.close()

    assert extraction.by_page
    fields = fields_of(stand.storage, RUN)
    assert (fields["status"], fields["count"]) == ("weekly", 3)
    assert text_of(stand.storage, RUN) == "Бег.\nУтром."


# On functions.


def schema_of(kind_yaml):
    import yaml

    from openviking.session.memory.memory_type_registry import MemoryTypeRegistry

    return MemoryTypeRegistry(load_schemas=False)._parse_memory_type(yaml.safe_load(kind_yaml))


def test_the_fields_taken_from_the_file_are_the_immutable_ones_and_those_of_the_address():
    from openviking.session.memory.piqnyx_page_fields import fields_kept_from_the_file

    assert fields_kept_from_the_file(schema_of(HABITS_YAML)) == {"name"}
    assert fields_kept_from_the_file(schema_of(TASKS_YAML)) == {"name", "status"}
    # An immutable field outside the address too.
    fixed = schema_of(HABITS_YAML.replace('"{{ name }}.md"', '"run.md"'))
    assert fields_kept_from_the_file(fixed) == {"name"}
    diary = schema_of(
        HABITS_YAML.replace('"{{ name }}.md"', '"{{ extract_context.get_year(count) }}/x.md"')
    )
    assert fields_kept_from_the_file(diary) == {"name", "count"}


def op_at(uri, count, page_id=None):
    from openviking.session.memory.dataclass import ResolvedOperation

    return ResolvedOperation(
        memory_fields={"name": "run", "count": count}, memory_type="habits", uris=[uri]
    )


def test_the_count_of_a_merge_is_the_sum_of_the_extraction_additions_of_its_address():
    from openviking.session.memory.piqnyx_page_fields import sums_of_the_extraction

    schema = schema_of(HABITS_YAML)
    other = f"{ROOT}/habits/walk.md"
    inputs = [
        op_at(RUN, 2),
        op_at(RUN, "3"),
        op_at(RUN, None),
        op_at(other, 1.5),
        op_at(other, 1),
        op_at(other, "0.5"),
    ]
    run, walk, nowhere = op_at(RUN, 99), op_at(other, 99), op_at(f"{ROOT}/habits/x.md", 7)
    sums_of_the_extraction(inputs, [run, walk, nowhere], schema)

    assert run.memory_fields["count"] == 5
    assert walk.memory_fields["count"] == 3.0
    # An address no extraction patch had: the merge model's number.
    assert nowhere.memory_fields["count"] == 7
    # The extraction's patches of the address gave no addition: none.
    empty = op_at(RUN, 4)
    sums_of_the_extraction([op_at(RUN, None)], [empty], schema)
    assert empty.memory_fields["count"] is None


def test_upstreams_loop_takes_every_field_but_the_patched_from_the_file_as_before():
    """Without the setting (upstream's way, our loops give it): the file's values over the
    model's for every field not `patch`."""
    import asyncio
    from types import SimpleNamespace

    from pydantic import BaseModel

    from openviking.session.memory.extract_loop import ExtractLoop
    from openviking.session.memory.memory_updater import ExtractContext

    class Answer(BaseModel):
        """An answer as the loop's model of operations gives it (the loop writes it down)."""

        habits: list
        delete_ids: list

    schema = schema_of(HABITS_YAML)
    old = MemoryFileUtils.read(habit(RUN, memory_type="habits"), uri=RUN)

    def resolved(**setting):
        provider = SimpleNamespace(
            read_file_contents={RUN: old}, get_memory_schemas=lambda ctx: [schema]
        )
        loop = ExtractLoop(
            vlm=SimpleNamespace(model="m"), viking_fs=object(), context_provider=provider, **setting
        )
        loop._isolation_handler = SimpleNamespace(
            get_read_scope=lambda: None, fill_identity_fields=lambda item, **_: None
        )
        loop._extract_context = ExtractContext([])
        page = loop._extract_context.page_id_map.get_page_id(RUN)
        answer_ = Answer(
            habits=[
                {
                    "page_id": page,
                    "name": "walk",
                    "status": "daily",
                    "count": 2,
                    "content": PATCH,
                }
            ],
            delete_ids=[],
        )
        operations, _ = asyncio.run(loop.resolve_operations(answer_))
        fields = operations.upsert_operations[0].memory_fields
        return fields["name"], fields["status"], fields["count"]

    assert resolved() == ("run", "weekly", 3)
    assert resolved(page_fields_from_the_model=True) == ("run", "daily", 2)


def test_patches_a_group_passes_on_unmerged_keep_their_own_additions():
    """A group with no merge (a kind that only adds, a new file, a patch that changes nothing)
    passes the extraction's patches on as they are: each keeps its own addition, or a file
    patched twice would be given each addition twice."""
    from openviking.session.memory.piqnyx_page_fields import sums_of_the_extraction

    schema = schema_of(HABITS_YAML)
    first, second = op_at(RUN, 2), op_at(RUN, 3)
    sums_of_the_extraction([first, second], [first, second], schema)

    assert (first.memory_fields["count"], second.memory_fields["count"]) == (2, 3)


def test_two_merge_patches_of_one_address_add_the_extraction_additions_once():
    from openviking.session.memory.piqnyx_page_fields import sums_of_the_extraction

    schema = schema_of(HABITS_YAML)
    one, two = op_at(RUN, 9), op_at(RUN, 9)
    sums_of_the_extraction([op_at(RUN, 2), op_at(RUN, 3)], [one, two], schema)

    assert (one.memory_fields["count"], two.memory_fields["count"]) == (5, None)


# Доделка по проверяющему (06.12): a `replace` field the merge answer does not give.


@pytest.mark.asyncio
async def test_a_value_the_merge_answer_does_not_give_comes_from_the_extraction(stands):
    """The extraction's patch by the file's page changes the status; the merge answer gives no
    status (None): the value of the extraction's patches of the address lands, as a count does."""
    extraction = by_page("habits", RUN, status="daily", count=2)
    stand = stands(Door(extraction=extraction, merge=merge_as_shown("habits", RUN, status=None)))
    stand.storage.files[RUN] = habit(RUN, memory_type="habits")
    await stand.run(2, said(2, "бег"), "t2")
    await stand.close()

    assert extraction.by_page and stand.door.of(MERGE)
    fields = fields_of(stand.storage, RUN)
    assert (fields["status"], fields["count"]) == ("daily", 5)


def status_at(uri, status):
    from openviking.session.memory.dataclass import ResolvedOperation

    return ResolvedOperation(
        memory_fields={"name": "run", "status": status}, memory_type="habits", uris=[uri]
    )


def test_a_value_the_merge_does_not_give_is_the_one_the_extraction_patches_agree_on():
    from openviking.session.memory.piqnyx_page_fields import replaced_of_the_extraction

    schema = schema_of(HABITS_YAML)
    other = f"{ROOT}/habits/walk.md"
    inputs = [status_at(RUN, "daily"), status_at(RUN, None), status_at(RUN, "daily")]
    inputs += [status_at(other, "daily"), status_at(other, "weekly")]
    run, walk, given = status_at(RUN, None), status_at(other, None), status_at(RUN, "monthly")
    nowhere = status_at(f"{ROOT}/habits/x.md", None)
    replaced_of_the_extraction(inputs, [run, walk, given, nowhere], schema)

    assert run.memory_fields["status"] == "daily"
    # The extraction's patches of the address disagree: as it was (the file's value stays).
    assert walk.memory_fields["status"] is None
    # A value the merge answer gives: its own.
    assert given.memory_fields["status"] == "monthly"
    assert nowhere.memory_fields["status"] is None
    # The patches a group passes on unmerged are not touched.
    first = status_at(RUN, None)
    replaced_of_the_extraction([first, status_at(RUN, "daily")], [first], schema)
    assert first.memory_fields["status"] is None


# (а2) и (б3), решение Вита 06.12.


@pytest.mark.asyncio
@pytest.mark.parametrize("merged, landed", [("weekly", "daily"), ("monthly", "monthly")])
async def test_a_merge_answer_giving_the_files_value_back_is_taken_for_silence(
    stands, merged, landed
):
    """(а2) The merge answer gives the status the file has (weekly) while the extraction's
    patches give another (daily): the extraction's lands. A value of the merge's own (monthly)
    stays its own."""
    extraction = by_page("habits", RUN, status="daily", count=2)
    stand = stands(Door(extraction=extraction, merge=merge_as_shown("habits", RUN, status=merged)))
    stand.storage.files[RUN] = habit(RUN, memory_type="habits")
    await stand.run(2, said(2, "бег"), "t2")
    await stand.close()

    assert extraction.by_page and stand.door.of(MERGE)
    assert fields_of(stand.storage, RUN)["status"] == landed


def warnings_of(monkeypatch):
    """The WARNINGs of the batcher, as written."""
    from openviking.session.memory import streaming_memory_updater as updater

    told = []
    warning = updater.logger.warning

    def recording(message, *args, **kwargs):
        # (волна 2) judged by the line as written: the case is one of its values now.
        line = message % args
        if "disagree on the field" in line or "taken out whole" in line:
            told.append(line)
        return warning(message, *args, **kwargs)

    monkeypatch.setattr(updater.logger, "warning", recording)
    return told


def laid_aside(storage):
    prefix = f"{ROOT}/unclassified/"
    return {
        uri: MemoryFileUtils.read(text, uri=uri)
        for uri, text in sorted(storage.files.items())
        if uri.startswith(prefix) and not uri.rsplit("/", 1)[-1].startswith(".")
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("merged", [None, "weekly"])
async def test_extraction_patches_disagreeing_go_aside_when_the_merge_gives_none(
    stands, merged, monkeypatch
):
    """(б3) Two extractions of one batch patch the file by its page, one with daily, one with
    monthly; the merge answer gives no status: the file keeps weekly, and each value lies in
    «unclassified» as the change of that field alone, once. (в2, Vit 06.12) The merge answer
    giving the file's value back (weekly) is silence too: the same."""
    import asyncio

    from piqnyx_memory_stand import archive

    from openviking.session.memory import StreamingMemoryUpdaterConfig

    def by_what_is_said(request):
        status = "monthly" if "вечером" in request.text else "daily"
        try:
            page = page_of(request, RUN)
        except AssertionError:
            page = 100
        return answer(habits=[{"page_id": page, "name": "run", "status": status, "content": PATCH}])

    stand = stands(
        Door(extraction=by_what_is_said, merge=merge_as_shown("habits", RUN, status=merged))
    )
    told = warnings_of(monkeypatch)
    stand.storage.files[RUN] = habit(RUN, memory_type="habits")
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

    outcomes = await asyncio.gather(
        one(1, "бег утром"), one(2, "бег вечером"), return_exceptions=True
    )
    await stand.close()

    assert not any(isinstance(outcome, BaseException) for outcome in outcomes), outcomes
    assert len(stand.door.of(MERGE)) == 1
    assert fields_of(stand.storage, RUN)["status"] == "weekly"
    laid = laid_aside(stand.storage)
    # (третий проверяющий, п. 2) and a WARNING tells of it: the file, the field, the answer.
    answer_told = "gives the file's value back" if merged else "does not give it"
    assert told == [
        f"[streaming_memory_updater] the extraction's patches of {RUN} disagree on the field "
        f"status, the merge answer {answer_told}; laid in unclassified: ['daily', 'monthly']"
    ]
    words = sorted(file.content.split("\n\n", 1)[1] for file in laid.values())
    assert words == [
        'Поле status. Было: "weekly". Стало: "daily".',
        'Поле status. Было: "weekly". Стало: "monthly".',
    ]
    # (второй проверяющий, п. 4) The mark says which: none given, or the file's value given back.
    answer_words = "его не дал" if merged is None else "повторил значение поля из файла"
    for file in laid.values():
        mark = file.extra_fields["unclassified"]
        assert mark["kind"] == "memory_merge"
        assert mark["why"] == (
            f"правки вытаскивания одного адреса дают разные значения поля status; "
            f"ответ слияния {answer_words}"
        )
        assert mark["details"]["field"] == "status"
        assert sorted(mark["details"]["values"]) == ["daily", "monthly"]


def test_replace_values_against_the_file_on_functions():
    from openviking.session.memory.dataclass import MemoryFile
    from openviking.session.memory.piqnyx_page_fields import replaced_of_the_extraction

    schema = schema_of(HABITS_YAML)
    old = MemoryFile(uri=RUN, content="Бег.", extra_fields={"name": "run", "status": "weekly"})

    def merged(status):
        op = status_at(RUN, status)
        op.old_memory_file_content = old
        return op

    # (а2): the file's value given back, the extraction agreeing on another.
    echoed = merged("weekly")
    apart = replaced_of_the_extraction([status_at(RUN, "daily")], [echoed], schema)
    assert echoed.memory_fields["status"] == "daily" and apart == []
    # (б3): none given, the extraction disagreeing -- one patch a value, the field alone.
    silent = merged(None)
    inputs = [status_at(RUN, "daily"), status_at(RUN, "monthly"), status_at(RUN, "daily")]
    apart = replaced_of_the_extraction(inputs, [silent], schema)
    assert silent.memory_fields["status"] is None
    assert [(op.memory_fields["status"], op.memory_fields["name"]) for op in apart] == [
        ("daily", None),
        ("monthly", None),
    ]
    assert all(op.uris == [RUN] for op in apart)
    # (в2, Vit 06.12) The file's value given back while the extraction disagrees -- silence
    # too: the field as the file has it, each value aside.
    border = merged("weekly")
    apart = replaced_of_the_extraction(inputs, [border], schema)
    assert border.memory_fields["status"] == "weekly"
    assert [op.memory_fields["status"] for op in apart] == ["daily", "monthly"]
    # A value of the merge's own while the extraction disagrees: its own, nothing aside.
    own = merged("yearly")
    assert replaced_of_the_extraction(inputs, [own], schema) == []
    assert own.memory_fields["status"] == "yearly"


# Второй проверяющий, п. 3: a value the extraction read in the file and gave back is no change.


def read_status(uri, read, status):
    """An extraction's patch of `status` that read the file with `read` in it."""
    from openviking.session.memory.dataclass import MemoryFile

    op = status_at(uri, status)
    op.old_memory_file_content = MemoryFile(
        uri=uri, content="Бег.", extra_fields={"name": "run", "status": read}
    )
    return op


def test_a_value_an_extraction_gave_back_as_it_read_it_is_no_change():
    from openviking.session.memory.piqnyx_page_fields import replaced_of_the_extraction

    schema = schema_of(HABITS_YAML)
    # 3а: the extraction read weekly and gave weekly back; another batch wrote daily since, the
    # merge read daily and gave it back: daily stays.
    newer = read_status(RUN, "daily", "daily")
    assert replaced_of_the_extraction([read_status(RUN, "weekly", "weekly")], [newer], schema) == []
    assert newer.memory_fields["status"] == "daily"
    # 3б: one patch gives back what it read, another changes it: no dispute, the change lands.
    silent = read_status(RUN, "weekly", None)
    inputs = [read_status(RUN, "weekly", "weekly"), read_status(RUN, "weekly", "daily")]
    assert replaced_of_the_extraction(inputs, [silent], schema) == []
    assert silent.memory_fields["status"] == "daily"


@pytest.mark.asyncio
async def test_one_patch_giving_the_files_value_back_and_another_changing_it_is_no_dispute(
    stands,
):
    """3б on the stand: two extractions of one batch, one gives back the status it read
    (weekly), the other changes it (daily); the merge gives none: daily, nothing aside."""
    import asyncio

    from piqnyx_memory_stand import archive

    from openviking.session.memory import StreamingMemoryUpdaterConfig

    def by_what_is_said(request):
        status = "daily" if "вечером" in request.text else "weekly"
        try:
            page = page_of(request, RUN)
        except AssertionError:
            page = 100
        return answer(habits=[{"page_id": page, "name": "run", "status": status, "content": PATCH}])

    stand = stands(
        Door(extraction=by_what_is_said, merge=merge_as_shown("habits", RUN, status=None))
    )
    stand.storage.files[RUN] = habit(RUN, memory_type="habits")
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

    outcomes = await asyncio.gather(
        one(1, "бег утром"), one(2, "бег вечером"), return_exceptions=True
    )
    await stand.close()

    assert not any(isinstance(outcome, BaseException) for outcome in outcomes), outcomes
    assert len(stand.door.of(MERGE)) == 1
    assert fields_of(stand.storage, RUN)["status"] == "daily"
    assert laid_aside(stand.storage) == {}


# Второй проверяющий, п. 4.


def test_the_values_of_a_dispute_are_gathered_by_the_file():
    """Two files of one kind in one batch, each with its own dispute over the status: each
    group holds the values of its own file."""
    from openviking.session.memory.piqnyx_page_fields import replaced_of_the_extraction
    from openviking.session.memory.streaming_memory_updater import _apart_by_field

    schema = schema_of(HABITS_YAML)
    walk = f"{ROOT}/habits/walk.md"
    inputs = [status_at(RUN, "daily"), status_at(RUN, "monthly")]
    inputs += [status_at(walk, "yearly"), status_at(walk, "hourly")]
    apart = replaced_of_the_extraction(
        inputs, [status_at(RUN, None), status_at(walk, None)], schema
    )
    groups = _apart_by_field(apart, schema)

    assert sorted((group.uri, group.field, tuple(group.values)) for group in groups) == [
        (RUN, "status", ("daily", "monthly")),
        (walk, "status", ("yearly", "hourly")),
    ]


def test_an_empty_value_is_no_value_from_either_side():
    """An extraction's "" gives no value (no dispute); a merge's "" is silence."""
    from openviking.session.memory.piqnyx_page_fields import replaced_of_the_extraction

    schema = schema_of(HABITS_YAML)
    silent = status_at(RUN, "")
    apart = replaced_of_the_extraction(
        [status_at(RUN, ""), status_at(RUN, "daily")], [silent], schema
    )
    assert apart == [] and silent.memory_fields["status"] == "daily"


# Второй проверяющий, п. 2, (А1): the merge's patch taken out whole -- the extraction's fields
# are written all the same.

MISSING_TEXT = "текста этого в файле нет"


def merge_that_does_not_land(status):
    """The merge's answer by the file's page: a text it will never find (every mend), the
    status given (None, or the file's value back), no count."""

    def answer_of(request):
        return answer(
            habits=[
                {
                    "page_id": page_of(request, RUN),
                    "name": "run",
                    "content": blocks(MISSING_TEXT, "что-то"),
                    "status": status,
                    "count": None,
                }
            ]
        )

    return answer_of


@pytest.mark.asyncio
@pytest.mark.parametrize("merged", [None, "weekly"])
async def test_a_merge_patch_taken_out_whole_keeps_the_extractions_fields(stands, merged):
    extraction = by_page("habits", RUN, status="daily", count=2)
    stand = stands(Door(extraction=extraction, merge=merge_that_does_not_land(merged)))
    stand.storage.files[RUN] = habit(RUN, memory_type="habits")
    await stand.run(2, said(2, "бег"), "t2")
    await stand.close()

    assert extraction.by_page and stand.door.of(MERGE)
    fields = fields_of(stand.storage, RUN)
    assert (fields["status"], fields["count"]) == ("daily", 5)
    # The text stays as it was; the blocks that did not land lie aside, as before -- and
    # nothing else (no field of the extraction twice).
    assert text_of(stand.storage, RUN) == "Бег."
    laid = list(laid_aside(stand.storage).values())
    assert len(laid) == 1 and MISSING_TEXT in laid[0].content


@pytest.mark.asyncio
async def test_a_dispute_over_a_merge_patch_taken_out_whole_goes_aside(stands):
    import asyncio

    from piqnyx_memory_stand import archive

    from openviking.session.memory import StreamingMemoryUpdaterConfig

    def by_what_is_said(request):
        status = "monthly" if "вечером" in request.text else "daily"
        try:
            page = page_of(request, RUN)
        except AssertionError:
            page = 100
        return answer(habits=[{"page_id": page, "name": "run", "status": status, "content": PATCH}])

    stand = stands(Door(extraction=by_what_is_said, merge=merge_that_does_not_land(None)))
    stand.storage.files[RUN] = habit(RUN, memory_type="habits")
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

    outcomes = await asyncio.gather(
        one(1, "бег утром"), one(2, "бег вечером"), return_exceptions=True
    )
    await stand.close()

    assert not any(isinstance(outcome, BaseException) for outcome in outcomes), outcomes
    assert fields_of(stand.storage, RUN)["status"] == "weekly"
    laid = list(laid_aside(stand.storage).values())
    fields_words = sorted(
        file.content.split("\n\n", 1)[1] for file in laid if MISSING_TEXT not in file.content
    )
    assert fields_words == [
        'Поле status. Было: "weekly". Стало: "daily".',
        'Поле status. Было: "weekly". Стало: "monthly".',
    ]
    assert any(MISSING_TEXT in file.content for file in laid)


# Третий проверяющий, п. 1: a merge patch that changes nothing (X -> X), taken out whole.


def merge_that_changes_nothing(status, delete=False):
    """The merge's answer by the file's page: the text given back as it is («Бег.» for
    «Бег.»), the status given (None or the file's value), no count; with `delete`, the file
    deleted too."""

    def answer_of(request):
        page = page_of(request, RUN)
        body = {
            "habits": [
                {
                    "page_id": page,
                    "name": "run",
                    "content": blocks("Бег.", "Бег."),
                    "status": status,
                    "count": None,
                }
            ],
            "delete_ids": (
                [{"delete_page_id": page, "replacement_page_id": None}] if delete else []
            ),
        }
        import json

        return json.dumps(body)

    return answer_of


@pytest.mark.asyncio
@pytest.mark.parametrize("delete", [False, True])
async def test_a_merge_patch_changing_nothing_keeps_the_extractions_fields_and_text(
    stands, delete, monkeypatch
):
    extraction = by_page("habits", RUN, status="daily", count=2)
    stand = stands(Door(extraction=extraction, merge=merge_that_changes_nothing(None, delete)))
    told = warnings_of(monkeypatch)
    stand.storage.files[RUN] = habit(RUN, memory_type="habits")
    await stand.run(2, said(2, "бег"), "t2")
    await stand.close()

    assert extraction.by_page
    # The main ask and its mends (the loop takes «Бег.» for «Бег.» for a block that does not
    # land), not four merges over again.
    assert len(stand.door.of(MERGE)) == 4
    fields = fields_of(stand.storage, RUN)
    assert (fields["status"], fields["count"]) == ("daily", 5)
    assert text_of(stand.storage, RUN) == "Бег."
    laid = list(laid_aside(stand.storage).values())
    texts = [file for file in laid if "Утром." in file.content]
    assert len(texts) == 1
    assert texts[0].extra_fields["unclassified"]["why"] == (
        "правку слияния этого адреса цикл вынул целиком; текст правки вытаскивания в файл не лёг"
    )
    # (третий проверяющий, п. 2) and a WARNING tells of it. (Changed by the second wave: a line
    # a patch, its address, fields and case.)
    assert told == [
        "[streaming_memory_updater] the merge brought no text of the extraction's patch of "
        f"{RUN} to the file (field(s) ['content']; its merge patch was taken out whole); laid in "
        f"unclassified: {next(iter(laid_aside(stand.storage)))}"
    ]


# Третий проверяющий, п. 2: the patch of the fields of a merge patch taken out whole, on
# functions; the three lines it goes through in `merge_memory_operations`; the dispute's values
# once; the WARNINGs.


def taken_whole(uri):
    """A merge patch its loop took out whole: no field given but the text's, the file read."""
    from openviking.session.memory.dataclass import MemoryFile, ResolvedOperation

    op = ResolvedOperation(
        memory_fields={"name": "run", "status": None, "count": None, "content": "Бег."},
        memory_type="habits",
        uris=[uri],
    )
    op.old_memory_file_content = MemoryFile(
        uri=uri, content="Бег.", extra_fields={"name": "run", "status": "weekly", "count": 3}
    )
    return op


def extraction_at(uri, status, count, text):
    from openviking.session.memory.dataclass import ResolvedOperation

    return ResolvedOperation(
        memory_fields={"name": "run", "status": status, "count": count, "content": text},
        memory_type="habits",
        uris=[uri],
    )


def test_the_fields_of_a_merge_patch_taken_out_whole_on_functions():
    from openviking.session.memory.piqnyx_page_fields import fields_of_taken_out

    schema = schema_of(HABITS_YAML)
    inputs = [extraction_at(RUN, "daily", 2, "Утром.")]
    # The same address taken out twice (the guard `seen`): one patch of the fields. (Волна 2:
    # the text goes by `texts_not_brought`.)
    written, apart = fields_of_taken_out(
        [taken_whole(RUN), taken_whole(RUN)], [], [], inputs, schema
    )
    assert apart == []
    assert [(op.uris, op.memory_fields["status"], op.memory_fields["count"]) for op in written] == [
        ([RUN], "daily", 2)
    ]
    assert written[0].memory_fields["content"] is None
    # An address the answer writes: nothing of it.
    assert fields_of_taken_out(
        [taken_whole(RUN)], [], [status_at(RUN, None)], inputs, schema
    ) == ([], [])
    # The extraction's fields change nothing: no patch of them.
    written, _ = fields_of_taken_out(
        [taken_whole(RUN)], [], [], [extraction_at(RUN, "weekly", None, "Утром.")], schema
    )
    assert written == []


def test_the_text_the_merge_does_not_bring_on_functions():
    """(волна 2) Field by field: the extraction's text not brought by the merge, once."""
    from openviking.session.memory.dataclass import MemoryFile, ResolvedOperations
    from openviking.session.memory.piqnyx_page_fields import (
        DELETED,
        NOT_GIVEN,
        TAKEN_OUT_WHOLE,
        texts_not_brought,
    )
    from openviking.session.memory.piqnyx_write_losses import SetAsidePatch

    schema = schema_of(HABITS_YAML)

    def answer_of(*ops, deleted=()):
        return ResolvedOperations(
            upsert_operations=list(ops),
            delete_file_contents=[MemoryFile(uri=uri, content="") for uri in deleted],
            errors=[],
        )

    def brought(made):
        return [
            (op.uris, op.memory_fields["content"], op.memory_fields["status"], case, fields)
            for op, case, fields in made
        ]

    extraction = extraction_at(RUN, "daily", 2, "Утром.")
    # Taken out whole: the text, once for two patches the same.
    assert brought(
        texts_not_brought(
            [extraction, extraction_at(RUN, "daily", 2, "Утром.")],
            answer_of(),
            [],
            [taken_whole(RUN)],
            schema,
        )
    ) == [([RUN], "Утром.", None, TAKEN_OUT_WHOLE, ["content"])]
    # The answer writes the address and does not give the field: the text.
    silent = status_at(RUN, "daily")
    silent.memory_fields["content"] = None
    assert brought(texts_not_brought([extraction], answer_of(silent), [], [], schema)) == [
        ([RUN], "Утром.", None, NOT_GIVEN, ["content"])
    ]
    # The answer gives the field: brought.
    given = status_at(RUN, None)
    given.memory_fields["content"] = "Бег. Утром."
    assert texts_not_brought([extraction], answer_of(given), [], [], schema) == []
    # The merge's blocks of the field laid aside: they lie on their own.
    laid = SetAsidePatch(
        operation=taken_whole(RUN), uri=RUN, field="content", value="x", reason="not found",
        attempts=4,
    )
    assert texts_not_brought([extraction], answer_of(), [laid], [taken_whole(RUN)], schema) == []
    # An address the answer does not name: the way «no address» lays the patch whole.
    assert texts_not_brought([extraction], answer_of(), [], [], schema) == []
    # An address the answer deletes and does not write (Vit 06.12, «согласен»: a copy rather
    # than a loss): the text, its case the delete; and (Вит 06.12, находка А) the fields the
    # extraction changed with it -- no other way keeps them.
    assert brought(texts_not_brought([extraction], answer_of(deleted=[RUN]), [], [], schema)) == [
        ([RUN], "Утром.", "daily", DELETED, ["content", "status", "count"])
    ]
    # Deleted and written by the answer (upstream's write keeps the file): as any written one.
    assert texts_not_brought([extraction], answer_of(given, deleted=[RUN]), [], [], schema) == []
    assert [
        case for _, case, _ in texts_not_brought(
            [extraction], answer_of(silent, deleted=[RUN]), [], [], schema
        )
    ] == [NOT_GIVEN]
    # A patch passed on unmerged writes its own text.
    assert texts_not_brought([extraction], answer_of(extraction), [], [], schema) == []
    # Blocks that put back what they search for, or no text: nothing to bring.
    echo = extraction_at(RUN, "daily", 2, {"blocks": [{"search": "Бег.", "replace": "Бег."}]})
    assert texts_not_brought([echo], answer_of(), [], [taken_whole(RUN)], schema) == []
    none = extraction_at(RUN, "daily", 2, None)
    assert texts_not_brought([none], answer_of(), [], [taken_whole(RUN)], schema) == []


PEER_RUN = "viking://user/default/peers/main/memories/habits/run.md"


def test_a_patch_of_the_fields_of_a_taken_out_merge_patch_gets_the_groups_peer_source_and_numbers(
    monkeypatch,
):
    """The patch of the fields goes the way of the merge's patches: the group's peer over the
    one the model gave, the extraction's source, the extraction's numbers of messages."""
    import asyncio
    from types import SimpleNamespace

    from openviking.session.memory import streaming_memory_updater as updater
    from openviking.session.memory.dataclass import ResolvedOperations
    from openviking.session.memory.memory_type_registry import MemoryTypeRegistry
    from openviking.session.memory.piqnyx_patch_ranges import keep_own_ranges, own_ranges

    registry = MemoryTypeRegistry(load_schemas=False)
    registry.register(schema_of(HABITS_YAML))
    extraction = extraction_at(PEER_RUN, "daily", 2, "Утром.")
    extraction.memory_fields.update(peer_id="main", source_extraction_id="ex1", ranges="0-1")
    keep_own_ranges(extraction)
    taken = taken_whole(PEER_RUN)
    taken.memory_fields["peer_id"] = "ghost"

    async def merge_of_the_group(**kwargs):
        kwargs["taken_out"][:] = [taken]
        return ResolvedOperations(upsert_operations=[], delete_file_contents=[], errors=[])

    monkeypatch.setattr(updater, "merge_one_memory_type_operations", merge_of_the_group)
    merged = asyncio.run(
        updater.merge_memory_operations(
            operations=ResolvedOperations(
                upsert_operations=[extraction], delete_file_contents=[], errors=[]
            ),
            messages=[],
            ctx=SimpleNamespace(user=SimpleNamespace(user_id="default")),
            registry=registry,
            patches_aside=[],
            silent_patches=[],
            fields_apart=[],
            text_aside=[],
        )
    )

    [written] = merged.upsert_operations
    assert written.uris == [PEER_RUN]
    assert written.memory_fields["peer_id"] == "main"
    assert written.memory_fields["source_extraction_id"] == "ex1"
    assert own_ranges(written) == "0-1"
    assert (written.memory_fields["status"], written.memory_fields["count"]) == ("daily", 2)


def test_two_merge_patches_of_one_address_lay_the_values_of_a_dispute_once():
    from openviking.session.memory.dataclass import MemoryFile
    from openviking.session.memory.piqnyx_page_fields import replaced_of_the_extraction
    from openviking.session.memory.streaming_memory_updater import _apart_by_field

    schema = schema_of(HABITS_YAML)
    old = MemoryFile(uri=RUN, content="Бег.", extra_fields={"name": "run", "status": "weekly"})
    one, two = status_at(RUN, None), status_at(RUN, None)
    one.old_memory_file_content = two.old_memory_file_content = old
    apart = replaced_of_the_extraction(
        [status_at(RUN, "daily"), status_at(RUN, "monthly")], [one, two], schema
    )

    assert [op.memory_fields["status"] for op in apart] == ["daily", "monthly"]
    [group] = _apart_by_field(apart, schema)
    assert group.values == ["daily", "monthly"]
    assert (one.memory_fields["status"], two.memory_fields["status"]) == (None, None)


# Третий проверяющий, п. 3: the race on the fast path. A kind that only adds (no merge): the
# extraction read the status weekly and gave it back; another write made it daily before this
# one -- the value given back as it was read wrote weekly over daily (the probe of 06.12).


@pytest.mark.asyncio
async def test_a_value_given_back_as_read_does_not_overwrite_a_newer_one_on_the_fast_path(stands):
    newer = {"written": False}

    def extraction(request):
        try:
            page = page_of(request, RUN_ADD)
        except AssertionError:
            page = 100
        if page != 100 and not newer["written"]:
            # Another write after this extraction read the file: daily.
            newer["written"] = True
            stand.storage.files[RUN_ADD] = habit(RUN_ADD, memory_type="habits_add").replace(
                '"status": "weekly"', '"status": "daily"'
            )
        return answer(
            habits_add=[{"page_id": page, "name": "run", "status": "weekly", "content": PATCH}]
        )

    stand = stands(Door(extraction=extraction, merge=None))
    stand.storage.files[RUN_ADD] = habit(RUN_ADD, memory_type="habits_add")
    await stand.run(2, said(2, "бег"), "t2")
    await stand.close()

    assert newer["written"] and stand.door.of(MERGE) == []
    fields = fields_of(stand.storage, RUN_ADD)
    assert (fields["status"], fields["count"]) == ("daily", 3)
    assert text_of(stand.storage, RUN_ADD) == "Бег.\nУтром."


def test_the_extraction_loop_takes_a_value_given_back_as_read_for_no_change():
    """With the setting `echo_is_no_change` (the extraction's loop, `compressor_v3.py`): a
    `replace` field the model gives as the file it read has it -- None, «no change»; another
    value stays; a field of the address stays as the file has it. Without -- as before."""
    import asyncio
    from types import SimpleNamespace

    from pydantic import BaseModel

    from openviking.session.memory.extract_loop import ExtractLoop
    from openviking.session.memory.memory_updater import ExtractContext

    class Answer(BaseModel):
        """An answer as the loop's model of operations gives it (the loop writes it down)."""

        habits: list = []
        tasks: list = []
        delete_ids: list = []

    def resolved(kind_yaml, kind, uri, status, **setting):
        schema = schema_of(kind_yaml)
        old = MemoryFileUtils.read(habit(uri, memory_type=kind), uri=uri)
        provider = SimpleNamespace(
            read_file_contents={uri: old}, get_memory_schemas=lambda ctx: [schema]
        )
        loop = ExtractLoop(
            vlm=SimpleNamespace(model="m"),
            viking_fs=object(),
            context_provider=provider,
            page_fields_from_the_model=True,
            **setting,
        )
        loop._isolation_handler = SimpleNamespace(
            get_read_scope=lambda: None, fill_identity_fields=lambda item, **_: None
        )
        loop._extract_context = ExtractContext([])
        page = loop._extract_context.page_id_map.get_page_id(uri)
        item = {"page_id": page, "name": "run", "status": status, "count": 2, "content": PATCH}
        operations, _ = asyncio.run(loop.resolve_operations(Answer(**{kind: [item]})))
        fields = operations.upsert_operations[0].memory_fields
        return fields["status"], fields["count"]

    echo = {"echo_is_no_change": True}
    assert resolved(HABITS_YAML, "habits", RUN, "weekly", **echo) == (None, 2)
    assert resolved(HABITS_YAML, "habits", RUN, "daily", **echo) == ("daily", 2)
    # The status of the address: as the file has it.
    assert resolved(TASKS_YAML, "tasks", TASK, "weekly", **echo) == ("weekly", 2)
    assert resolved(TASKS_YAML, "tasks", TASK, "daily", **echo) == ("weekly", 2)
    # Without the setting: the value given back is written as a value, as before.
    assert resolved(HABITS_YAML, "habits", RUN, "weekly") == ("weekly", 2)


# Третий проверяющий, волна 2 (Вит 06.12: «чинит всё»; п. 5 -- «да»): the text of the
# extraction's patches, field by field -- what the merge did not bring to the file lies in
# «unclassified», once.

TWOS_YAML = (
    HABITS_YAML.replace("memory_type: habits", "memory_type: twos").replace(
        "/memories/habits", "/memories/twos"
    )
    + """  - name: note
    type: string
    description: Note.
    merge_op: patch
"""
)
TWO = f"{ROOT}/twos/run.md"
NOTE_PATCH = blocks("Заметка.", "Заметка.\nНовое в заметке.")
NOT_THERE = "текста этого в файле нет"
NOT_BROUGHT = (
    "ответ слияния не дал поле {fields} этого адреса или вернул его как было; "
    "текст правки вытаскивания в файл не лёг"
)
TAKEN_OUT = "правку слияния этого адреса цикл вынул целиком; текст правки вытаскивания в файл не лёг"


class TwoStand(FieldsStand):
    POLICY = {"memory_types": ["twos"], "working_memory": {"enabled": False}}

    def __init__(self, monkeypatch, tmp_path, *, door):
        super().__init__(monkeypatch, tmp_path, door=door)
        (tmp_path / "templates" / "twos.yaml").write_text(TWOS_YAML, encoding="utf-8")
        OpenVikingConfigSingleton.reset_instance()


@pytest.fixture
def two_stands(monkeypatch, tmp_path):
    def make(door):
        return TwoStand(monkeypatch, tmp_path, door=door)

    yield make
    OpenVikingConfigSingleton.reset_instance()


def writes_aside(stand, monkeypatch):
    """Every write to «unclassified»: the file, its mark's why, its words."""
    writes = []
    write = stand.storage.write_file

    async def recording(uri, content, *args, **kwargs):
        if "/unclassified/" in uri and uri.rsplit("/", 1)[-1].startswith("memory_"):
            file = MemoryFileUtils.read(content, uri=uri)
            words = file.content.split("\n\n", 1)[1]
            writes.append((file.extra_fields["unclassified"]["why"], words))
        return await write(uri, content, *args, **kwargs)

    monkeypatch.setattr(stand.storage, "write_file", recording)
    return writes


def two_merge(content, note, status=None):
    def answer_of(request):
        return answer(
            twos=[
                {
                    "page_id": page_of(request, TWO),
                    "name": "run",
                    "content": content,
                    "note": note,
                    "status": status,
                    "count": None,
                }
            ]
        )

    return answer_of


def two_extraction(request):
    try:
        page = page_of(request, TWO)
    except AssertionError:
        page = 100
    return answer(twos=[{"page_id": page, "name": "run", "content": PATCH, "note": NOTE_PATCH}])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "merge, aside",
    [
        # Both given back: the patch taken out whole, nothing of the merge laid -- the text of
        # both fields, one record.
        (two_merge(blocks("Бег.", "Бег."), blocks("Заметка.", "Заметка.")), [(TAKEN_OUT, ("Утром.", "Новое в заметке."))]),
        # The merge's text of `content` laid aside (as it was, once), `note` given back: the
        # note's text.
        (
            two_merge(blocks(NOT_THERE, "что-то"), blocks("Заметка.", "Заметка.")),
            [(TAKEN_OUT, ("Новое в заметке.",)), ("не нашла текст", (NOT_THERE,))],
        ),
        # `content` lands, `note` given back or not given at all: the note's text.
        (
            two_merge(blocks("Бег.", "Бег.\nУтром."), blocks("Заметка.", "Заметка.")),
            [(NOT_BROUGHT.format(fields="note"), ("Новое в заметке.",))],
        ),
        (
            two_merge(blocks("Бег.", "Бег.\nУтром."), None),
            [(NOT_BROUGHT.format(fields="note"), ("Новое в заметке.",))],
        ),
        # Both given back and a status of the merge's own: the patch stays (not taken out
        # whole), the text of both fields, one record.
        (
            two_merge(blocks("Бег.", "Бег."), blocks("Заметка.", "Заметка."), status="daily"),
            [
                (
                    "ответ слияния не дал поля content, note этого адреса или вернул их как были; "
                    "текст правки вытаскивания в файл не лёг",
                    ("Утром.", "Новое в заметке."),
                )
            ],
        ),
    ],
    ids=[
        "both-given-back",
        "content-aside-note-given-back",
        "note-given-back",
        "note-not-given",
        "both-given-back-own-status",
    ],
)
async def test_the_text_of_each_patch_field_the_merge_does_not_bring_lies_aside_once(
    two_stands, monkeypatch, merge, aside
):
    stand = two_stands(Door(extraction=two_extraction, merge=merge))
    writes = writes_aside(stand, monkeypatch)
    stand.storage.files[TWO] = stored(
        TWO, "Бег.", name="run", status="weekly", count=3, note="Заметка.", memory_type="twos"
    )
    await stand.run(2, said(2, "бег"), "t2")
    await stand.close()

    assert stand.door.of(MERGE)
    assert len(writes) == len(aside), writes
    for why_words, words in aside:
        [(why, laid)] = [write for write in writes if why_words in write[0]]
        assert all(word in laid for word in words), laid
    assert sum("Новое в заметке." in laid for _, laid in writes) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "own", [{"status": "daily"}, {"count": 5}], ids=["own-status", "own-count"]
)
async def test_the_text_a_merge_patch_gives_back_lies_aside_when_the_patch_stays(
    stands, monkeypatch, own
):
    """The merge gives the text back as it is and a field of its own: the patch is written
    (not taken out whole), the extraction's text lies aside."""

    def merge(request):
        return answer(
            habits=[
                {
                    "page_id": page_of(request, RUN),
                    "name": "run",
                    "content": blocks("Бег.", "Бег."),
                    "status": None,
                    "count": None,
                    **own,
                }
            ]
        )

    stand = stands(Door(extraction=by_page("habits", RUN, status="daily", count=2), merge=merge))
    writes = writes_aside(stand, monkeypatch)
    stand.storage.files[RUN] = habit(RUN, memory_type="habits")
    await stand.run(2, said(2, "бег"), "t2")
    await stand.close()

    assert text_of(stand.storage, RUN) == "Бег."
    assert writes == [(NOT_BROUGHT.format(fields="content"), "Было:\n(ничего)\nСтало:\nУтром.")]


@pytest.mark.asyncio
async def test_one_extraction_with_no_fields_is_laid_once_with_one_warning(stands, monkeypatch):
    """(п. 2) The merge gives the text back, the extraction changes no field: one record (no
    second one by the way «no address»), one WARNING."""
    stand = stands(Door(extraction=by_page("habits", RUN), merge=merge_that_changes_nothing(None)))
    writes = writes_aside(stand, monkeypatch)
    told = every_warning(monkeypatch)
    stand.storage.files[RUN] = habit(RUN, memory_type="habits")
    await stand.run(2, said(2, "бег"), "t2")
    await stand.close()

    assert writes == [(TAKEN_OUT, "Было:\n(ничего)\nСтало:\nУтром.")]
    [line] = told
    assert line.startswith(
        f"[streaming_memory_updater] the merge brought no text of the extraction's patch of {RUN} "
        "to the file (field(s) ['content']; its merge patch was taken out whole); laid in "
        "unclassified: "
    )


@pytest.mark.asyncio
async def test_a_dispute_without_a_delete_lays_the_values_and_the_text_once(stands, monkeypatch):
    """(п. 2) Two extractions of one batch, the status disputed, the same text; the merge
    gives the text back: two values of the dispute and the text once, nothing «no address» --
    as with a delete of the file."""
    import asyncio

    from piqnyx_memory_stand import archive

    from openviking.session.memory import StreamingMemoryUpdaterConfig

    def by_what_is_said(request):
        status = "monthly" if "вечером" in request.text else "daily"
        try:
            page = page_of(request, RUN)
        except AssertionError:
            page = 100
        return answer(habits=[{"page_id": page, "name": "run", "status": status, "content": PATCH}])

    stand = stands(Door(extraction=by_what_is_said, merge=merge_that_changes_nothing(None)))
    writes = writes_aside(stand, monkeypatch)
    stand.storage.files[RUN] = habit(RUN, memory_type="habits")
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

    outcomes = await asyncio.gather(
        one(1, "бег утром"), one(2, "бег вечером"), return_exceptions=True
    )
    await stand.close()

    assert not any(isinstance(outcome, BaseException) for outcome in outcomes), outcomes
    assert sorted(words for _, words in writes) == sorted(
        [
            'Поле status. Было: "weekly". Стало: "daily".',
            'Поле status. Было: "weekly". Стало: "monthly".',
            "Было:\n(ничего)\nСтало:\nУтром.",
        ]
    )
    assert not any("нет адреса" in why for why, _ in writes)


def every_warning(monkeypatch):
    from openviking.session.memory import streaming_memory_updater as updater

    told = []
    warning = updater.logger.warning

    def recording(message, *args, **kwargs):
        told.append(message % args)
        return warning(message, *args, **kwargs)

    monkeypatch.setattr(updater.logger, "warning", recording)
    return told


# Третий проверяющий, волна 2, шаг Б (п. 3): a block that does not land on the file as it is
# now is no «nothing»: its words lie aside, whatever way lays the patch.

STALE_WORDS = (
    "Правка «найди и замени» поля content не нашла текст в файле:\nНайти:\nБег.\n"
    "Заменить на:\nБег.\nУтром."
)


def stale_extraction(stand_of):
    """The extraction reads «Бег.» and patches it; another write makes the file «Ходьба.»
    before the merge and the write."""
    state = {"rewritten": False}

    def answer_of(request):
        try:
            page = page_of(request, RUN)
        except AssertionError:
            page = 100
        if page != 100 and not state["rewritten"]:
            state["rewritten"] = True
            stand = stand_of()
            stand.storage.files[RUN] = habit(RUN, memory_type="habits").replace("Бег.", "Ходьба.")
        return answer(habits=[{"page_id": page, "name": "run", "content": PATCH}])

    answer_of.state = state
    return answer_of


def merge_of_the_new_text(request):
    return answer(
        habits=[
            {
                "page_id": page_of(request, RUN),
                "name": "run",
                "content": blocks("Ходьба.", "Ходьба."),
                "status": None,
                "count": None,
            }
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "merge, why, merges",
    [
        # The merge gives the new text back: its patch taken out whole.
        (merge_of_the_new_text, TAKEN_OUT, 4),
        # The merge answers nothing: the way «no address»; the answer is taken as it is (a
        # block that cannot land is no reason to ask the merge again).
        (
            lambda request: answer(habits=[]),
            "в ответе слияния нет адреса этой правки; возможно, она сведена в другой файл",
            1,
        ),
        # The merge's answer cannot be read: given up (4 attempts, each its ask and the ask to
        # mend the form), the group's patches aside.
        (lambda request: "это не JSON", "попыток: 4, годного ответа нет", 8),
    ],
    ids=["taken-out", "no-address", "given-up"],
)
async def test_a_block_of_the_extraction_that_does_not_land_lies_aside_in_its_words(
    stands, monkeypatch, merge, why, merges
):
    holder = {}
    extraction = stale_extraction(lambda: holder["stand"])
    stand = holder["stand"] = stands(Door(extraction=extraction, merge=merge))
    writes = writes_aside(stand, monkeypatch)
    told = every_warning(monkeypatch)
    stand.storage.files[RUN] = habit(RUN, memory_type="habits")
    await stand.run(2, said(2, "бег"), "t2")
    await stand.close()

    assert extraction.state["rewritten"]
    assert text_of(stand.storage, RUN) == "Ходьба."
    assert len(stand.door.of(MERGE)) == merges
    [(laid_why, words)] = writes
    assert laid_why.startswith(why)
    assert words == STALE_WORDS
    assert not any("nothing to lay aside" in line for line in told), told
    [file] = laid_aside(stand.storage).values()
    assert file.extra_fields["unclassified"]["details"]["blocks_not_laid"] == {
        "content": [{"search": "Бег.", "replace": "Бег.\nУтром."}]
    }


def test_the_words_of_blocks_that_do_not_land():
    """Every letter of each block, with why: a file that is there, a new file."""
    from openviking.session.memory.dataclass import MemoryFile
    from openviking.session.memory.merge_op.base import SearchReplaceBlock
    from openviking.session.memory.piqnyx_write_losses import NEW_FILE, NOT_FOUND
    from openviking.session.memory.streaming_memory_updater import _missed_words, _PatchEffect

    first = SearchReplaceBlock(search="Бег.", replace="Бег.\nУтром.")
    second = SearchReplaceBlock(search="Сон.", replace="Сон.\nРано.")
    there = MemoryFile(uri=RUN, content="Ходьба.")
    edit = _PatchEffect(None, "edit", RUN, there, there, [("content", [first, second], NOT_FOUND)], False)
    assert _missed_words(edit) == [
        "Правка «найди и замени» поля content не нашла текст в файле:\nНайти:\nБег.\n"
        "Заменить на:\nБег.\nУтром.\n\nНайти:\nСон.\nЗаменить на:\nСон.\nРано."
    ]
    new = _PatchEffect(None, "write", RUN, None, there, [("content", [second], NEW_FILE)], True)
    assert _missed_words(new) == [
        "Новый файл: взят только первый блок правки поля content:\nНайти:\nСон.\n"
        "Заменить на:\nСон.\nРано."
    ]


# Третий проверяющий, волна 2, п. 4: «nothing to lay aside» has its case -- a patch that
# changes only the blank at the end of the text (the judge of «the same» does not look at it:
# `_holds_the_same`) -- and its WARNING is written. Alone such a patch goes on unmerged
# (`classify_memory_merge_mode`); two of them in one batch go to the merge.

WALK = f"{ROOT}/habits/walk.md"
ONLY_THE_END = blocks("Бег.", "Бег.\n")


def both_given_back(request):
    return answer(
        habits=[
            {"page_id": page_of(request, uri), "name": name, "content": blocks("Бег.", "Бег.")}
            for uri, name in ((RUN, "run"), (WALK, "walk"))
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "merge, lines",
    [
        (
            both_given_back,
            [
                "[streaming_memory_updater] the merge brought no text of the extraction's patch "
                f"of {uri} to the file (field(s) ['content']; its merge patch was taken out "
                "whole), and it changes nothing to lay aside"
                for uri in (RUN, WALK)
            ],
        ),
        (
            lambda request: "это не JSON",
            [
                "[streaming_memory_updater] merge of habits (peer=self) gave up after 4 "
                "attempts, and none of its 2 patches changes the memory: nothing to lay aside"
            ],
        ),
    ],
    ids=["text", "given-up"],
)
async def test_a_patch_with_nothing_to_lay_aside_is_told_of(stands, monkeypatch, merge, lines):
    def extraction(request):
        items = []
        for uri, name in ((RUN, "run"), (WALK, "walk")):
            try:
                page = page_of(request, uri)
            except AssertionError:
                page = 100
            items.append({"page_id": page, "name": name, "content": ONLY_THE_END})
        return answer(habits=items)

    stand = stands(Door(extraction=extraction, merge=merge))
    writes = writes_aside(stand, monkeypatch)
    told = every_warning(monkeypatch)
    stand.storage.files[RUN] = habit(RUN, memory_type="habits")
    stand.storage.files[WALK] = stored(
        WALK, "Бег.", name="walk", status="weekly", count=3, memory_type="habits"
    )
    await stand.run(2, said(2, "бег"), "t2")
    await stand.close()

    assert stand.door.of(MERGE)
    assert writes == []
    assert [line for line in told if "nothing to lay aside" in line] == lines, told


# Вит 06.12, «согласен» (развилка волны 2): the merge answer deletes the address and writes
# nothing there -- the extraction's text of it lies aside, marked so.


@pytest.mark.asyncio
async def test_the_text_of_an_address_the_merge_deletes_lies_aside(stands, monkeypatch):
    import json

    def merge(request):
        page = page_of(request, RUN)
        return json.dumps(
            {"habits": [], "delete_ids": [{"delete_page_id": page, "replacement_page_id": None}]}
        )

    stand = stands(Door(extraction=by_page("habits", RUN), merge=merge))
    writes = writes_aside(stand, monkeypatch)
    told = every_warning(monkeypatch)
    stand.storage.files[RUN] = habit(RUN, memory_type="habits")
    await stand.run(2, said(2, "бег"), "t2")
    await stand.close()

    assert RUN not in stand.storage.files
    [(why, words)] = writes
    assert why == "ответ слияния удалил этот адрес; текст правки вытаскивания в файл не лёг"
    assert "Утром." in words
    [file] = laid_aside(stand.storage).values()
    assert file.extra_fields["unclassified"]["details"]["answer"] == "address deleted"
    [line] = [line for line in told if "brought no text" in line]
    assert line.startswith(
        f"[streaming_memory_updater] the merge brought no text of the extraction's patch of {RUN} "
        "to the file (field(s) ['content']; the merge answer deletes the address); laid in "
        "unclassified: "
    )
