# piqnyx: what the merge of memory could not lay down goes to the folder «unclassified» (PLAN-neraz).
# SPDX-License-Identifier: AGPL-3.0
"""A merge whose answer cannot be used is asked again, the merge alone -- the main run and three
more, the step's own numbers. When it still cannot be used, the patches of its group are not
lost and the extraction is not repeated: each patch that changes the memory is laid into
`<memory root>/unclassified/` with a mark of why and from where -- a new file as it is, an edit
as what was and what becomes, a delete as a short record of it -- and the search finds it as it
finds any memory. An answer that can be read and holds nothing is a failure only when the
group's patches change the memory; when they change nothing, it is the success it was.

The seam: phase 2 of a real `Session` (or the compressor the step calls) over the real loop,
updater and memory updater (`piqnyx_memory_stand`); the stands are the storage, the client of
the door, and the vector index, which keeps the records our code hands it the way Qdrant keeps
them and is searched through the filters of upstream's backend by upstream's retriever.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Dict, List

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
    entities,
    honest,
    remember,
    user,
    write_config,
)

from openviking.core.retrieval_targets import resolve_retrieval_targets
from openviking.retrieve.hierarchical_retriever import HierarchicalRetriever, RetrieverMode
from openviking.server.identity import RequestContext, Role
from openviking.service.task_tracker import TaskStatus
from openviking.session.memory import StreamingMemoryUpdaterConfig
from openviking.session.memory.utils.memory_file_utils import MemoryFileUtils
from openviking.storage.expr import And, Eq, In, Or, PathScope, RawDSL
from openviking.storage.vectordb_adapters.qdrant_adapter import QdrantCollectionAdapter
from openviking.storage.viking_vector_index_backend import VikingVectorIndexBackend
from openviking.utils.search_filters import merge_search_filter
from openviking_cli.retrieve.types import TypedQuery
from openviking_cli.session.user_id import UserIdentifier
from openviking_cli.utils.config.open_viking_config import OpenVikingConfigSingleton

STEP = "long_term_memory_extraction"
USER_MEMORIES = "viking://user/default/memories"
PEER_MEMORIES = "viking://user/default/peers/main/memories"
# A merge loop asks twice before it gives up (one round and one more for the format); the merge
# is run four times: the main run and the step's three quick repeats (`_MEMORY_EXTRACTION_MAX_RETRIES`).
ASKS_OF_A_MERGE = 2
RUNS_OF_A_MERGE = 4
FILE_NAME = re.compile(r"^memory_merge_[0-9a-f]{16}\.md$")


@pytest.fixture(autouse=True)
def config_of_its_own(monkeypatch, tmp_path):
    config = tmp_path / "ov.conf"
    monkeypatch.setenv("OPENVIKING_CONFIG_FILE", str(config))
    write_config(config, tmp_path / "data")
    yield
    OpenVikingConfigSingleton.reset_instance()


@pytest.fixture
def no_waiting(monkeypatch):
    """The pauses between the quick repeats pass at once for a stand without a session."""
    real_sleep = asyncio.sleep

    async def no_time(_seconds, *_args, **_kwargs):
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", no_time)


def entity(name: str, root: str = USER_MEMORIES) -> str:
    return f"{root}/entities/person/{name}.md"


def laid_aside(storage, root: str = USER_MEMORIES) -> Dict[str, Any]:
    """The files of the folder «unclassified» under one memory root, read as memory files."""
    prefix = f"{root}/unclassified/"
    return {
        uri: MemoryFileUtils.read(text, uri=uri)
        for uri, text in sorted(storage.files.items())
        if uri.startswith(prefix) and not uri.rsplit("/", 1)[-1].startswith(".")
    }


def by_intended(storage, root: str = USER_MEMORIES) -> Dict[str, Any]:
    """The same files, by the address their patch was going to."""
    return {
        file.extra_fields["unclassified"]["intended"]["uri"]: file
        for file in laid_aside(storage, root).values()
    }


def placed(storage) -> List[str]:
    """The memory files in the tree of the kinds: everything but the folder «unclassified»."""
    return [uri for uri in storage.memories() if "/unclassified/" not in uri]


def refused(stand, index: int = 1):
    return (stand.storage.marker(archive(index), ".meta.json") or {}).get("refused_messages") or []


def done_ids(stand, index: int = 1):
    done = stand.storage.marker(archive(index), ".done")
    return None if done is None else done["completed_memory_steps"].get("long_term")


def kinds(stand) -> List[str]:
    return [request.kind for request in stand.door.requests]


def flaky(bad_answer: str, times: int):
    answers = [bad_answer] * times

    def answer(request: Request):
        return answers.pop(0) if answers else honest(request)

    return answer


# --- the merge that cannot be used, on the session's step ---


@pytest.mark.asyncio
async def test_a_merge_that_never_answers_lays_its_patches_aside_and_closes_the_archive(
    monkeypatch, tmp_path
):
    stand = SessionStand(monkeypatch, tmp_path, door=Door(merge=lambda request: GARBAGE))
    turn = [remember(1, "anna", "boris"), assistant(1)]
    await stand.run(1, turn, "t1")
    await stand.close()

    # One extraction, never repeated; the merge alone is asked again.
    assert kinds(stand) == [EXTRACTION] + [MERGE] * (RUNS_OF_A_MERGE * ASKS_OF_A_MERGE)
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
    assert done_ids(stand) == ["a1", "u1"]
    assert refused(stand) == []
    assert placed(stand.storage) == []

    files = by_intended(stand.storage)
    assert sorted(files) == [entity("anna"), entity("boris")]
    assert all(FILE_NAME.match(uri.rsplit("/", 1)[-1]) for uri in laid_aside(stand.storage))
    for name in ("anna", "boris"):
        file = files[entity(name)]
        mark = file.extra_fields["unclassified"]
        assert mark["kind"] == "memory_merge"
        assert mark["step"] == "слияние памяти"
        assert mark["archive_uri"] == archive(1)
        assert mark["session_id"] == "s1"
        assert mark["message_ids"] == ["u1", "a1"]
        assert mark["intended"]["memory_type"] == "entities"
        assert mark["intended"]["action"] == "write"
        assert mark["intended"]["fields"]["name"] == name
        assert mark["details"]["attempts"] == RUNS_OF_A_MERGE
        assert mark["details"]["error"].startswith(
            "memory merge: the model's final answer could not be used"
        )
        # The body: the mark Eva reads, then the content as it is.
        body = file.content
        assert body.startswith("Неразобранное. Шаг: слияние памяти. Что не удалось: ")
        assert f"Откуда: архив {archive(1)}; сессия s1; сообщения u1…a1 (2)." in body
        assert f"Задумано: новый файл entities, {entity(name)}." in body
        assert body.endswith(f"\n\n# {name}\n{name} was spoken of.")
    # The folder is made by the code, with the descriptions a search goes down by.
    assert stand.storage.files[f"{USER_MEMORIES}/unclassified/.abstract.md"]
    assert stand.storage.files[f"{USER_MEMORIES}/unclassified/.overview.md"]


@pytest.mark.asyncio
async def test_a_merge_that_fails_once_is_asked_again_and_the_patches_lie_in_place(
    monkeypatch, tmp_path
):
    stand = SessionStand(monkeypatch, tmp_path, door=Door(merge=flaky(GARBAGE, ASKS_OF_A_MERGE)))
    await stand.run(1, [remember(1, "anna", "boris"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, MERGE, MERGE, MERGE]
    assert placed(stand.storage) == [entity("anna"), entity("boris")]
    assert laid_aside(stand.storage) == {}
    assert refused(stand) == []
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_an_empty_merge_of_patches_that_change_the_memory_is_a_failure(monkeypatch, tmp_path):
    # The answer can be read and holds nothing, while both patches make new files: upstream
    # lays nothing and calls it a success.
    stand = SessionStand(monkeypatch, tmp_path, door=Door(merge=lambda request: NOTHING))
    await stand.run(1, [remember(1, "anna", "boris"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] + [MERGE] * RUNS_OF_A_MERGE
    assert placed(stand.storage) == []
    files = by_intended(stand.storage)
    assert sorted(files) == [entity("anna"), entity("boris")]
    for file in files.values():
        assert "laid none of the patches" in file.extra_fields["unclassified"]["details"]["error"]
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_an_empty_merge_once_is_asked_again(monkeypatch, tmp_path):
    stand = SessionStand(monkeypatch, tmp_path, door=Door(merge=flaky(NOTHING, 1)))
    await stand.run(1, [remember(1, "anna", "boris"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, MERGE, MERGE]
    assert placed(stand.storage) == [entity("anna"), entity("boris")]
    assert laid_aside(stand.storage) == {}


def _page_ids(request: Request) -> Dict[str, int]:
    """The page of every memory file the request shows read."""
    pages = {}
    for message in request.messages:
        try:
            shown = json.loads(message.get("content") or "")
        except (TypeError, ValueError):
            continue
        if isinstance(shown, dict) and shown.get("tool_call_name") == "read":
            result = shown.get("result") or {}
            if "page_id" in result:
                pages[shown["args"]["uri"]] = result["page_id"]
    return pages


def _edits(**contents: str):
    """An extraction that edits the files of these entities, giving each its content."""

    def answer(request: Request):
        pages = _page_ids(request)
        return json.dumps(
            {
                "entities": [
                    {
                        "category": "person",
                        "name": name,
                        "content": content,
                        "page_id": pages[entity(name)],
                    }
                    for name, content in contents.items()
                ],
                "delete_ids": [],
            }
        )

    return answer


async def _two_entities_written(monkeypatch, tmp_path) -> SessionStand:
    stand = SessionStand(monkeypatch, tmp_path, door=Door())
    await stand.run(1, [remember(1, "anna", "boris"), assistant(1)], "t1")
    assert placed(stand.storage) == [entity("anna"), entity("boris")]
    stand.door.requests.clear()
    return stand


@pytest.mark.asyncio
async def test_an_empty_merge_of_patches_that_change_nothing_stays_a_success(monkeypatch, tmp_path):
    # Both patches give the files what they already hold: there is nothing to lose, and the
    # answer with no operations is lawful -- asked once, nothing laid aside.
    stand = await _two_entities_written(monkeypatch, tmp_path)
    before = {uri: stand.storage.files[uri] for uri in placed(stand.storage)}
    stand.door.extraction = _edits(
        anna="# anna\nanna was spoken of.", boris="# boris\nboris was spoken of."
    )
    stand.door.merge = lambda request: NOTHING
    await stand.run(2, [user(2, "anna and boris again"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, MERGE]
    assert laid_aside(stand.storage) == {}
    assert {uri: stand.storage.files[uri] for uri in placed(stand.storage)} == before
    assert (await stand.task("t2")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_an_empty_merge_of_an_edit_lays_aside_what_was_and_what_becomes(
    monkeypatch, tmp_path
):
    # An edit of a file that is there lies aside as the edit itself, not as a copy of the whole
    # file as it would become: what was and what becomes, under a mark that says it is an edit
    # and of which file. The lines it leaves as they were are not copied; the file stays.
    stand = await _two_entities_written(monkeypatch, tmp_path)
    stand.door.extraction = _edits(
        anna="# anna\nanna moved to Berlin.", boris="# boris\nboris was spoken of."
    )
    stand.door.merge = lambda request: NOTHING
    await stand.run(2, [user(2, "anna moved"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] + [MERGE] * RUNS_OF_A_MERGE
    # Only the patch that changes a file is laid aside; boris's changes nothing.
    files = by_intended(stand.storage)
    assert list(files) == [entity("anna")]
    anna = files[entity("anna")]
    assert anna.extra_fields["unclassified"]["intended"]["action"] == "edit"
    assert anna.extra_fields["unclassified"]["archive_uri"] == archive(2)
    mark, edit = anna.content.split("\n\n", 1)
    assert mark.endswith(f"Задумано: правка файла entities, {entity('anna')}.")
    assert edit == "Было:\nanna was spoken of.\nСтало:\nanna moved to Berlin."
    assert "anna was spoken of." in stand.storage.files[entity("anna")]


@pytest.mark.asyncio
async def test_an_empty_merge_is_judged_against_the_file_as_it_now_is(monkeypatch, tmp_path):
    # Between the extraction and its merge another commit lays the same edit (the write reads
    # the file from its address first, `_apply_upsert`). Against what the extraction read the
    # patch is a change; against the file as it now is, it changes nothing, and the empty
    # answer is lawful.
    stand = await _two_entities_written(monkeypatch, tmp_path)
    edits = _edits(anna="# anna\nanna moved to Berlin.", boris="# boris\nboris was spoken of.")

    def extraction(request: Request):
        answer = edits(request)
        stand.storage.files[entity("anna")] = stand.storage.files[entity("anna")].replace(
            "anna was spoken of.", "anna moved to Berlin."
        )
        return answer

    stand.door.extraction = extraction
    stand.door.merge = lambda request: NOTHING
    await stand.run(2, [user(2, "anna moved"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, MERGE]
    assert laid_aside(stand.storage) == {}
    assert "anna moved to Berlin." in stand.storage.files[entity("anna")]


@pytest.mark.asyncio
async def test_a_delete_of_a_group_that_gave_up_is_written_down_and_the_file_stays(
    monkeypatch, tmp_path
):
    # The extraction edits anna and deletes boris; the merge of the two never answers. The
    # edit lies aside as what was and what becomes; the delete as a short record that it was
    # proposed -- not as a copy of boris, who stays in his place.
    stand = await _two_entities_written(monkeypatch, tmp_path)
    edits = _edits(anna="# anna\nanna moved to Berlin.")

    def extraction(request: Request):
        answer = json.loads(edits(request))
        answer["delete_ids"] = [
            {"delete_page_id": _page_ids(request)[entity("boris")], "replacement_page_id": None}
        ]
        return json.dumps(answer)

    stand.door.extraction = extraction
    stand.door.merge = lambda request: GARBAGE
    await stand.run(2, [user(2, "anna moved, forget boris"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] + [MERGE] * (RUNS_OF_A_MERGE * ASKS_OF_A_MERGE)
    files = by_intended(stand.storage)
    assert sorted(files) == [entity("anna"), entity("boris")]
    anna, boris = files[entity("anna")], files[entity("boris")]
    assert anna.extra_fields["unclassified"]["intended"]["action"] == "edit"
    assert anna.content.endswith("\n\nБыло:\nanna was spoken of.\nСтало:\nanna moved to Berlin.")
    assert boris.extra_fields["unclassified"]["intended"]["action"] == "delete"
    assert boris.extra_fields["unclassified"]["intended"]["fields"] == {}
    mark, record = boris.content.split("\n\n", 1)
    assert mark.endswith(f"Задумано: удаление файла entities, {entity('boris')}.")
    assert record == f"Предлагалось удалить {entity('boris')}; файл оставлен на месте."
    # Nothing of boris is copied into the record, not even into its hidden fields.
    assert "was spoken of" not in stand.storage.files[boris.uri]
    assert placed(stand.storage) == [entity("anna"), entity("boris")]
    assert "boris was spoken of." in stand.storage.files[entity("boris")]
    assert "anna was spoken of." in stand.storage.files[entity("anna")]


@pytest.mark.asyncio
async def test_an_edit_of_a_file_gone_before_the_merge_lies_aside_whole_as_a_new_file(
    monkeypatch, tmp_path
):
    # The file is gone from disk by the time of the merge: the write would make it again from
    # what the extraction read, so the edit lies aside as that file, whole -- what it keeps of
    # the old text is nowhere else any more.
    stand = await _two_entities_written(monkeypatch, tmp_path)
    edits = _edits(anna="# anna\nanna moved to Berlin.", boris="# boris\nboris was spoken of.")

    def extraction(request: Request):
        answer = edits(request)
        stand.storage.files.pop(entity("anna"))
        return answer

    stand.door.extraction = extraction
    stand.door.merge = lambda request: GARBAGE
    await stand.run(2, [user(2, "anna moved"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] + [MERGE] * (RUNS_OF_A_MERGE * ASKS_OF_A_MERGE)
    files = by_intended(stand.storage)
    assert list(files) == [entity("anna")]
    anna = files[entity("anna")]
    assert anna.extra_fields["unclassified"]["intended"]["action"] == "write"
    mark, content = anna.content.split("\n\n", 1)
    assert mark.endswith(f"Задумано: новый файл entities, {entity('anna')}.")
    assert content == "# anna\nanna moved to Berlin."


MOODS = """memory_type: notes
description: Notes with a mood, as a server's own template may keep a field beside the text.
directory: "viking://user/{{ user_space }}/memories/notes"
filename_template: "{{ note_name }}.md"
enabled: true
fields:
  - name: note_name
    type: string
    description: The name of the note.
    merge_op: immutable
  - name: mood
    type: string
    description: The mood of the note.
    merge_op: patch
  - name: content
    type: string
    description: The note.
"""


def _config_with_templates(tmp_path, **templates: str) -> None:
    """The test's own config, as `write_config` writes it, with templates of the server's own."""
    folder = tmp_path / "templates"
    folder.mkdir(exist_ok=True)
    for name, text in templates.items():
        (folder / f"{name}.yaml").write_text(text)
    config = tmp_path / "ov.conf"
    write_config(config, tmp_path / "data")
    data = json.loads(config.read_text())
    data["memory"] = {"custom_templates_dir": str(folder)}
    config.write_text(json.dumps(data))
    OpenVikingConfigSingleton.reset_instance()


def note(name: str) -> str:
    return f"{USER_MEMORIES}/notes/{name}.md"


def _notes(moods: Dict[str, str], pages: Dict[str, int] | None = None) -> str:
    """An answer with one note a name, its text the same every time, its mood as given."""
    return json.dumps(
        {
            "notes": [
                {
                    "note_name": name,
                    "mood": mood,
                    "content": f"{name} is a note.",
                    "page_id": (pages or {}).get(note(name), 100 + index),
                }
                for index, (name, mood) in enumerate(moods.items())
            ],
            "delete_ids": [],
        }
    )


@pytest.mark.asyncio
async def test_an_edit_of_a_field_alone_is_a_change_and_lies_aside_as_that_field(
    monkeypatch, tmp_path, no_waiting
):
    # The text stays and one field changes: the write would change the file, so an answer that
    # lays nothing is a failure, and the edit lies aside as that field, what was and what becomes.
    # The field is a `patch` one: of a file that is there the extraction keeps every other field
    # as it was (`ExtractLoop.resolve_operations`), so only such a field can change alone.
    _config_with_templates(tmp_path, notes=MOODS)
    stand = MemoryStand(monkeypatch, tmp_path, door=Door(), write_the_config=False)

    async def extract(index: int):
        return await stand.compressor.extract_long_term_memories(
            messages=[user(index, "notes"), assistant(index)],
            ctx=stand.ctx,
            session_id="s1",
            strict_extract_errors=True,
            archive_uri=archive(index),
            allowed_memory_types={"notes"},
            agent_evolution_enabled=False,
        )

    calm = {"alpha": "calm", "beta": "calm"}
    stand.door.extraction = lambda request: _notes(calm)
    stand.door.merge = lambda request: _notes(calm)
    await extract(1)
    assert placed(stand.storage) == [note("alpha"), note("beta")]
    before = {uri: stand.storage.files[uri] for uri in placed(stand.storage)}
    stand.door.requests.clear()

    stand.door.extraction = lambda request: _notes(
        {"alpha": "glad", "beta": "calm"}, _page_ids(request)
    )
    stand.door.merge = lambda request: json.dumps({"notes": [], "delete_ids": []})
    await extract(2)
    await stand.close()

    assert kinds(stand) == [EXTRACTION] + [MERGE] * RUNS_OF_A_MERGE
    files = by_intended(stand.storage)
    assert list(files) == [note("alpha")]
    alpha = files[note("alpha")]
    assert alpha.extra_fields["unclassified"]["intended"]["action"] == "edit"
    mark, edit = alpha.content.split("\n\n", 1)
    assert mark.endswith(f"Задумано: правка файла notes, {note('alpha')}.")
    assert edit == 'Поле mood. Было: "calm". Стало: "glad".'
    assert {uri: stand.storage.files[uri] for uri in placed(stand.storage)} == before


@pytest.mark.asyncio
async def test_a_delete_of_a_file_already_gone_changes_nothing(monkeypatch, tmp_path):
    # Two edits that change nothing, and a delete of a file that is gone by the time of the
    # merge: nothing of it can be lost, so the answer that lays nothing is lawful, asked once.
    stand = SessionStand(monkeypatch, tmp_path, door=Door())
    await stand.run(1, [remember(1, "anna", "boris", "vera"), assistant(1)], "t1")
    assert placed(stand.storage) == [entity("anna"), entity("boris"), entity("vera")]
    stand.door.requests.clear()
    edits = _edits(anna="# anna\nanna was spoken of.", boris="# boris\nboris was spoken of.")

    def extraction(request: Request):
        answer = json.loads(edits(request))
        answer["delete_ids"] = [
            {"delete_page_id": _page_ids(request)[entity("vera")], "replacement_page_id": None}
        ]
        stand.storage.files.pop(entity("vera"))
        return json.dumps(answer)

    stand.door.extraction = extraction
    stand.door.merge = lambda request: NOTHING
    await stand.run(2, [user(2, "forget vera"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, MERGE]
    # The delete did reach the merge, as a patch of the group.
    assert "vera was spoken of." in stand.door.of(MERGE)[0].text
    assert laid_aside(stand.storage) == {}
    assert placed(stand.storage) == [entity("anna"), entity("boris")]
    assert (await stand.task("t2")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_a_merge_answer_with_deletes_alone_is_not_an_empty_one(monkeypatch, tmp_path):
    # Both edits change their files, and the merge answers by deleting boris and laying nothing
    # else. That is an answer, not an empty one: applied as it is, asked once, nothing aside.
    stand = await _two_entities_written(monkeypatch, tmp_path)
    stand.door.extraction = _edits(
        anna="# anna\nanna moved to Berlin.", boris="# boris\nboris moved to Paris."
    )

    def merge(request: Request):
        page = _page_ids(request)[entity("boris")]
        return json.dumps(
            {"entities": [], "delete_ids": [{"delete_page_id": page, "replacement_page_id": None}]}
        )

    stand.door.merge = merge
    await stand.run(2, [user(2, "anna moved, boris is gone"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, MERGE]
    assert placed(stand.storage) == [entity("anna")]
    assert "anna was spoken of." in stand.storage.files[entity("anna")]
    assert (await stand.task("t2")).status == TaskStatus.COMPLETED
    # piqnyx (PLAN-forma, кусок 4, три дыры; Vit, 06.12, «да, делаем Б»): the answer said nothing
    # of anna's edit, which changes the memory -- it lies aside, marked so, not asked again.
    # (Changed 06.12 by Vit's decision, «согласен»: the merge deleted boris and wrote nothing
    # there -- the extraction's text of boris lies aside too, a copy rather than a loss.)
    laid = sorted(
        laid_aside(stand.storage).values(),
        key=lambda file: file.extra_fields["unclassified"]["intended"]["uri"],
    )
    marks = [file.extra_fields["unclassified"] for file in laid]
    assert [(mark["why"], mark["intended"]["uri"], mark["intended"]["action"]) for mark in marks] == [
        (
            "в ответе слияния нет адреса этой правки; возможно, она сведена в другой файл",
            entity("anna"),
            "edit",
        ),
        (
            "ответ слияния удалил этот адрес; текст правки вытаскивания в файл не лёг",
            entity("boris"),
            # (Вит 06.12, находка Б) an edit of the file the extraction read: the change lies
            # aside, not the file whole as a new one.
            "edit",
        ),
    ]
    assert "anna moved to Berlin." in laid[0].content
    assert "boris moved to Paris." in laid[1].content


@pytest.mark.asyncio
async def test_an_action_the_folder_does_not_know_is_refused_before_anything_is_written(
    monkeypatch, tmp_path
):
    # The mark says what was intended: a new file, an edit or a delete. A thing with any other
    # action would lie aside with a mark that says nothing of it.
    from openviking.session.memory.piqnyx_unclassified import Unclassified, put_unclassified

    stand = MemoryStand(monkeypatch, tmp_path, door=Door())
    known = Unclassified(content="a", kind="topic", step="s", why="w", memory_root=USER_MEMORIES)
    odd = Unclassified(
        content="b",
        kind="topic",
        step="s",
        why="w",
        memory_root=USER_MEMORIES,
        intended_action="move",
    )
    with pytest.raises(ValueError, match="move"):
        await put_unclassified([known, odd], ctx=stand.ctx, viking_fs=stand.storage)
    await stand.close()

    assert not any("/unclassified" in uri for uri in stand.storage.files)


class EventsStand(SessionStand):
    POLICY = {"memory_types": ["entities", "events"], "working_memory": {"enabled": False}}


@pytest.mark.asyncio
async def test_events_are_written_once_when_the_merge_never_answers(monkeypatch, tmp_path):
    # Events are written at once, before any merge. Upstream's way with a merge that fails
    # under the session's step repeats the extraction, and the event is written again under
    # whatever name the model gives it this time.
    names = iter(["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"] * 8)

    def extraction(request: Request):
        answer = json.loads(entities("anna", "boris"))
        answer["events"] = [
            {
                "page_id": 300,
                "event_name": f"meeting_{next(names)}",
                "goal": "meet",
                "summary": "anna and boris agreed to meet.",
                "ranges": "0-1",
            }
        ]
        return json.dumps(answer)

    stand = EventsStand(
        monkeypatch, tmp_path, door=Door(extraction=extraction, merge=lambda request: GARBAGE)
    )
    await stand.run(1, [remember(1, "anna", "boris"), assistant(1)], "t1")
    await stand.close()

    events = [uri for uri in placed(stand.storage) if "/memories/events/" in uri]
    assert len(events) == 1, events
    assert kinds(stand).count(EXTRACTION) == 1
    assert sorted(by_intended(stand.storage)) == [entity("anna"), entity("boris")]
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED


# --- the batch, the manual way, the peer, the door ---


async def _two_commits_in_one_batch(monkeypatch, tmp_path, door: Door):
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


def _diff(storage, index: int) -> Dict[str, Any]:
    return json.loads(storage.files[f"{archive(index)}/memory_diff.json"])


@pytest.mark.asyncio
async def test_every_commit_of_a_batch_keeps_its_own_patches_aside(
    monkeypatch, tmp_path, no_waiting
):
    stand, outcomes = await _two_commits_in_one_batch(
        monkeypatch, tmp_path, Door(merge=lambda request: GARBAGE)
    )

    assert not any(isinstance(outcome, BaseException) for outcome in outcomes), outcomes
    merges = stand.door.of(MERGE)
    assert len(merges) == RUNS_OF_A_MERGE * ASKS_OF_A_MERGE
    assert sorted(merges[0].names) == ["anna", "boris"]
    files = by_intended(stand.storage)
    anna, boris = files[entity("anna")], files[entity("boris")]
    assert anna.extra_fields["unclassified"]["archive_uri"] == archive(1)
    assert anna.extra_fields["unclassified"]["message_ids"] == ["u1", "a1"]
    assert boris.extra_fields["unclassified"]["archive_uri"] == archive(2)
    assert boris.extra_fields["unclassified"]["message_ids"] == ["u2", "a2"]
    # Each commit is told of its own file and of nothing of the other's.
    assert [context.uri for context in outcomes[0]] == [anna.uri]
    assert [context.uri for context in outcomes[1]] == [boris.uri]
    for index, file in ((1, anna), (2, boris)):
        adds = _diff(stand.storage, index)["operations"]["adds"]
        assert [(add["uri"], add["memory_type"]) for add in adds] == [(file.uri, "unclassified")]


@pytest.mark.asyncio
async def test_the_manual_extraction_lays_the_patches_aside_too(monkeypatch, tmp_path, no_waiting):
    # `POST /sessions/{id}/extract`: no step around, `strict_extract_errors` off. One rule for
    # both ways: the patches go to «unclassified», not unmerged to their own addresses.
    stand = MemoryStand(monkeypatch, tmp_path, door=Door(merge=lambda request: GARBAGE))
    outcome = await stand.compressor.extract_long_term_memories(
        messages=[remember(1, "anna", "boris"), assistant(1)],
        ctx=stand.ctx,
        session_id="s1",
        archive_uri=f"{archive(1)}/manual_extract",
        allowed_memory_types={"entities"},
        agent_evolution_enabled=False,
    )
    await stand.close()

    assert kinds(stand) == [EXTRACTION] + [MERGE] * (RUNS_OF_A_MERGE * ASKS_OF_A_MERGE)
    assert placed(stand.storage) == []
    files = by_intended(stand.storage)
    assert sorted(files) == [entity("anna"), entity("boris")]
    assert sorted(context.uri for context in outcome) == sorted(file.uri for file in files.values())


def _self_and_peer(request: Request) -> str:
    """Two entities of the user's own memory and two of the memory about the peer `main`."""
    answer = json.loads(entities("anna", "boris", "vera", "gleb"))
    for item in answer["entities"][2:]:
        item["peer_id"] = "main"
    return json.dumps(answer)


async def _extract_self_and_peer(stand: MemoryStand):
    return await stand.compressor.extract_long_term_memories(
        messages=[remember(1, "anna", "boris", "vera", "gleb"), assistant(1)],
        ctx=stand.ctx,
        session_id="s1",
        strict_extract_errors=True,
        archive_uri=archive(1),
        allowed_memory_types={"entities"},
        agent_evolution_enabled=False,
        allowed_peer_ids={"main"},
    )


@pytest.mark.asyncio
async def test_the_patches_of_a_peer_are_laid_aside_in_the_peer_s_memory(
    monkeypatch, tmp_path, no_waiting
):
    stand = MemoryStand(
        monkeypatch, tmp_path, door=Door(extraction=_self_and_peer, merge=lambda request: GARBAGE)
    )
    outcome = await _extract_self_and_peer(stand)
    await stand.close()

    # Two groups, the user's and the peer's, each merged on its own and asked again on its own.
    assert kinds(stand) == [EXTRACTION] + [MERGE] * (2 * RUNS_OF_A_MERGE * ASKS_OF_A_MERGE)
    mine = by_intended(stand.storage, USER_MEMORIES)
    peers = by_intended(stand.storage, PEER_MEMORIES)
    assert sorted(mine) == [entity("anna"), entity("boris")]
    assert sorted(peers) == [entity("gleb", PEER_MEMORIES), entity("vera", PEER_MEMORIES)]
    assert stand.storage.files[f"{PEER_MEMORIES}/unclassified/.abstract.md"]
    # The commit is told of all four: the two groups' results are put together and scoped.
    laid = sorted(file.uri for file in [*mine.values(), *peers.values()])
    assert sorted(context.uri for context in outcome) == laid
    adds = _diff(stand.storage, 1)["operations"]["adds"]
    assert sorted(add["uri"] for add in adds) == laid


@pytest.mark.asyncio
async def test_an_error_of_the_merge_that_is_no_answer_goes_as_it_went(monkeypatch, tmp_path):
    # Not an answer that cannot be used: the door itself fails. The merge is not asked again
    # for it, nothing is laid aside, and the step treats it as it always did.
    class Broken(Door):
        async def _create(self, **body):
            request = Request(body, len(self.requests) + 1)
            if request.kind == MERGE:
                self.requests.append(request)
                raise RuntimeError("the stand's door broke")
            return await super()._create(**body)

    stand = SessionStand(monkeypatch, tmp_path, door=Broken())
    await stand.run(1, [remember(1, "anna", "boris"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, MERGE]
    assert laid_aside(stand.storage) == {}
    failed = stand.storage.marker(archive(1), ".failed.json")
    assert failed is not None and "the stand's door broke" in failed["error"]
    assert (await stand.task("t1")).status == TaskStatus.FAILED


# --- the model that writes memory does not see the folder ---


NOTES = """memory_type: notes
description: Notes kept at the root of the memory, as a server's own template may keep them.
directory: "viking://user/{{ user_space }}/memories"
filename_template: "{{ note_name }}.md"
enabled: true
fields:
  - name: note_name
    type: string
    description: The name of the note.
    merge_op: immutable
  - name: content
    type: string
    description: The note.
"""


@pytest.mark.asyncio
async def test_the_extraction_does_not_see_the_folder_whatever_the_templates(monkeypatch, tmp_path):
    # Upstream's kinds never search the root of the memory; a kind of the server's own may.
    templates = tmp_path / "templates"
    templates.mkdir()
    (templates / "notes.yaml").write_text(NOTES)
    config = tmp_path / "ov.conf"
    config.write_text(
        json.dumps(
            {
                "storage": {"workspace": str(tmp_path / "data")},
                "embedding": {
                    "dense": {
                        "provider": "openai",
                        "api_key": "none",
                        "api_base": "http://127.0.0.1:9/v1",
                        "model": "none",
                        "dimension": 1024,
                    }
                },
                "vlm": {
                    "provider": "openai",
                    "api_key": "none",
                    "api_base": "http://127.0.0.1:9/v1",
                    "model": "none",
                },
                "memory": {"custom_templates_dir": str(templates)},
            }
        )
    )
    OpenVikingConfigSingleton.reset_instance()
    stand = MemoryStand(
        monkeypatch,
        tmp_path,
        door=Door(extraction=lambda request: NOTHING),
        write_the_config=False,
    )
    stand.storage.files[entity("anna")] = "# anna\nanna was spoken of."
    stand.storage.files[f"{USER_MEMORIES}/unclassified/memory_merge_0123456789abcdef.md"] = (
        "Неразобранное.\n\nsomething laid aside"
    )
    await stand.compressor.extract_long_term_memories(
        messages=[user(1, "hello"), assistant(1)],
        ctx=stand.ctx,
        session_id="s1",
        strict_extract_errors=True,
        archive_uri=archive(1),
        allowed_memory_types={"entities", "notes"},
        agent_evolution_enabled=False,
    )
    await stand.close()

    [request] = stand.door.requests
    # The root of the memory was searched and what lies there was shown ...
    assert entity("anna") in request.text
    # ... but nothing of the folder «unclassified».
    assert "unclassified" not in request.text
    assert "something laid aside" not in request.text


# --- the search finds what was laid aside ---


_Q = QdrantCollectionAdapter


def _path(value: Any) -> Any:
    return _Q._normalize_path(_Q._encode_uri_field_value(value))


def _holds(expr: Any, record: Dict[str, Any]) -> bool:
    """A filter of upstream's backend over one record, as Qdrant reads it: the parent and the
    ancestors are computed from the address (`qdrant_adapter`), the rest is taken as stored."""
    if expr is None:
        return True
    if isinstance(expr, And):
        return all(_holds(cond, record) for cond in expr.conds if cond)
    if isinstance(expr, Or):
        return any(_holds(cond, record) for cond in expr.conds if cond)
    if isinstance(expr, Eq):
        if expr.field == "uri":
            return _path(record["uri"]) == _path(expr.value)
        if expr.field == "parent_uri":
            return _Q._compute_parent_uri(_path(record["uri"])) == _path(expr.value)
        return record.get(expr.field) == expr.value
    if isinstance(expr, In):
        return record.get(expr.field) in list(expr.values)
    if isinstance(expr, PathScope):
        uri, target = _path(record["uri"]), _path(expr.path)
        if expr.depth == 0:
            return uri == target
        if expr.depth == 1:
            return _Q._compute_parent_uri(uri) == target
        if expr.depth == -1:
            return target in _Q._compute_scope_roots(uri)
        raise AssertionError(f"Qdrant knows no depth {expr.depth}")
    if isinstance(expr, RawDSL):
        return _holds_dsl(expr.payload, record)
    raise AssertionError(f"the stand does not know this filter: {expr!r}")


def _holds_dsl(payload: Dict[str, Any], record: Dict[str, Any]) -> bool:
    op = payload.get("op")
    if op == "and":
        return all(_holds_dsl(cond, record) for cond in payload.get("conds") or [])
    if op == "or":
        return any(_holds_dsl(cond, record) for cond in payload.get("conds") or [])
    if op == "must":
        return record.get(payload["field"]) in list(payload.get("conds") or [])
    raise AssertionError(f"the stand does not know this filter: {payload!r}")


class IndexStand(VikingVectorIndexBackend):
    """The vector index: the records our code hands it, one a (address, level) as the record's
    number is made (`collection_schemas`), searched through upstream's own `search_in_tenant`
    and `search_children_in_tenant`, which build the filters; only the evaluation is the stand's."""

    collection_name = "context"

    def __init__(self):  # no engine behind it
        self.records: Dict[tuple, Dict[str, Any]] = {}
        # The text each record's vector is made of, as the message hands it to the embedder.
        self.vector_texts: Dict[tuple, Any] = {}

    @property
    def has_queue_manager(self) -> bool:
        return True

    async def enqueue_embedding_msg(self, embedding_msg) -> bool:
        data = dict(embedding_msg.context_data)
        self.records[(data["uri"], int(data["level"]))] = data
        self.vector_texts[(data["uri"], int(data["level"]))] = embedding_msg.message
        return True

    async def get_context_by_uri(self, uri, owner_space=None, level=None, limit=1, *, ctx=None):
        found = [
            record
            for (address, record_level), record in self.records.items()
            if address == uri and (level is None or record_level == level)
        ]
        return found[:limit]

    async def collection_exists_bound(self) -> bool:
        return True

    async def search(
        self,
        query_vector=None,
        sparse_query_vector=None,
        filter=None,
        limit=10,
        offset=0,
        output_fields=None,
        **_kwargs,
    ):
        hits = [
            dict(record, _score=0.9) for record in self.records.values() if _holds(filter, record)
        ]
        return hits[offset : offset + limit]


def _index_texts(index: IndexStand, uri: str) -> tuple:
    """The three texts a file's record carries for the search: the abstract the plugin shows and
    ranks by, the text of the full-text field, and the text its vector is made of."""
    record = index.records[(uri, 2)]
    return record["abstract"], record["content"], index.vector_texts[(uri, 2)]


def _content_of(storage, uri: str) -> str:
    """What a file of the folder holds after its mark and the empty line under it."""
    return MemoryFileUtils.read(storage.files[uri], uri=uri).content.split("\n\n", 1)[1]


class _Embedder:
    def prepare_embedding_input(self, text):
        return text

    async def embed_async(self, _text, is_query: bool = False):
        return type("Embedded", (), {"dense_vector": [1.0], "sparse_vector": {}})()


async def _found(index: IndexStand, actor_peer: str, mode: Any) -> List[str]:
    """What the plugin's recall finds: `/search/find` with no target, the kind `memory`, the
    level 2, under the header of the actor peer (`auto-recall.ts`, `VikingFS.find`)."""
    ctx = RequestContext(
        user=UserIdentifier("default", "default"), role=Role.USER, actor_peer_id=actor_peer
    )
    targets = resolve_retrieval_targets("", ctx)
    query = TypedQuery(
        query="anna", context_type=None, intent="", target_directories=targets.target_directories
    )
    retriever = HierarchicalRetriever(storage=index, embedder=_Embedder(), rerank_config=None)
    result = await retriever.retrieve(
        query,
        ctx=ctx,
        limit=20,
        mode=mode,
        scope_dsl=merge_search_filter(None, context_type="memory"),
        level=[2],
    )
    return sorted(context.uri for context in result.matched_contexts)


@pytest.mark.asyncio
async def test_what_was_laid_aside_is_found_by_the_search_and_only_by_its_own_peer(
    monkeypatch, tmp_path, no_waiting
):
    index = IndexStand()
    stand = MemoryStand(
        monkeypatch,
        tmp_path,
        door=Door(extraction=_self_and_peer, merge=lambda request: GARBAGE),
        vikingdb=index,
    )
    await _extract_self_and_peer(stand)
    await stand.close()

    mine = sorted(file.uri for file in laid_aside(stand.storage, USER_MEMORIES).values())
    peers = sorted(file.uri for file in laid_aside(stand.storage, PEER_MEMORIES).values())
    assert len(mine) == 2 and len(peers) == 2
    # Every file as a leaf of the memory, found by its content alone: the mark is for whoever
    # reads the file, not for what the search goes by. Each folder by its two descriptions, the
    # way a search goes down into it.
    for uri in mine + peers:
        record = index.records[(uri, 2)]
        assert record["context_type"] == "memory"
        content = _content_of(stand.storage, uri)
        assert content.endswith("was spoken of.")
        assert _index_texts(index, uri) == (content, content, content)
    for root in (USER_MEMORIES, PEER_MEMORIES):
        for level in (0, 1):
            assert index.records[(f"{root}/unclassified", level)]["context_type"] == "memory"

    # The server without a reranker searches flat; with one it goes down folder by folder.
    for mode in (None, RetrieverMode.THINKING):
        assert await _found(index, "main", mode) == sorted(mine + peers)
        assert await _found(index, "igor", mode) == mine

    # Going down needs the folder's own record: without it the files are not reached.
    for root in (USER_MEMORIES, PEER_MEMORIES):
        for level in (0, 1):
            del index.records[(f"{root}/unclassified", level)]
    assert await _found(index, "main", RetrieverMode.THINKING) == []
    assert await _found(index, "main", None) == sorted(mine + peers)


@pytest.mark.asyncio
async def test_an_edit_is_found_by_what_it_changes_and_a_delete_is_not_in_the_index(
    monkeypatch, tmp_path, no_waiting
):
    # The edit's record of the search carries the edit alone, what was and what becomes, and no
    # word of the mark. The record of a delete holds no fact: it is not indexed, the search does
    # not bring it up, and the file it speaks of stays and is found as it always was.
    # The compressor, as the step calls it: a session's phase 2 would wait for the index to take
    # its records (`wait_for_request`), and the stand of the index never does.
    index = IndexStand()
    stand = MemoryStand(monkeypatch, tmp_path, door=Door(), vikingdb=index)
    await stand.extract([remember(1, "anna", "boris"), assistant(1)], archive_index=1)
    assert placed(stand.storage) == [entity("anna"), entity("boris")]
    edits = _edits(anna="# anna\nanna moved to Berlin.")

    def extraction(request: Request):
        answer = json.loads(edits(request))
        answer["delete_ids"] = [
            {"delete_page_id": _page_ids(request)[entity("boris")], "replacement_page_id": None}
        ]
        return json.dumps(answer)

    stand.door.extraction = extraction
    stand.door.merge = lambda request: GARBAGE
    await stand.extract([user(2, "anna moved, forget boris"), assistant(2)], archive_index=2)
    await stand.close()

    files = by_intended(stand.storage)
    anna, boris = files[entity("anna")], files[entity("boris")]
    edit = "Было:\nanna was spoken of.\nСтало:\nanna moved to Berlin."
    assert _content_of(stand.storage, anna.uri) == edit
    assert _index_texts(index, anna.uri) == (edit, edit, edit)
    assert [key for key in index.records if key[0] == boris.uri] == []
    for mode in (None, RetrieverMode.THINKING):
        found = await _found(index, "main", mode)
        assert anna.uri in found
        assert boris.uri not in found
    assert entity("boris") in await _found(index, "main", None)


@pytest.mark.asyncio
async def test_any_path_lays_its_own_thing_aside_with_a_mark_and_an_index(monkeypatch, tmp_path):
    # The next pieces of the silent losses put their own here through the same door, with
    # what they know of it and nothing else; the folder and the search do not care who.
    from openviking.session.memory.piqnyx_unclassified import Unclassified, put_unclassified

    index = IndexStand()
    stand = MemoryStand(monkeypatch, tmp_path, door=Door(), vikingdb=index)
    topic = Unclassified(
        content="anna and boris spoke of a trip, and nobody could say of what kind.",
        kind="topic",
        step="разбор по темам",
        why="тему не удалось отнести ни к одному виду",
        memory_root=PEER_MEMORIES,
        archive_uri=archive(3),
        message_ids=["u7"],
        details={"topic": "trip"},
    )
    [uri] = await put_unclassified([topic], ctx=stand.ctx, viking_fs=stand.storage, vikingdb=index)
    again = await put_unclassified([topic], ctx=stand.ctx, viking_fs=stand.storage, vikingdb=index)
    await stand.close()

    assert again == [uri] and re.match(r"^topic_[0-9a-f]{16}\.md$", uri.rsplit("/", 1)[-1])
    assert list(laid_aside(stand.storage, PEER_MEMORIES)) == [uri]
    file = MemoryFileUtils.read(stand.storage.files[uri], uri=uri)
    assert file.content == (
        "Неразобранное. Шаг: разбор по темам. Что не удалось: тему не удалось отнести ни к "
        "одному виду.\n"
        f"Откуда: архив {archive(3)}; сообщение u7.\n\n"
        "anna and boris spoke of a trip, and nobody could say of what kind."
    )
    mark = file.extra_fields["unclassified"]
    assert mark["kind"] == "topic" and mark["details"] == {"topic": "trip"}
    assert mark["intended"] == {"memory_type": None, "uri": None, "action": "write", "fields": {}}
    assert index.records[(uri, 2)]["context_type"] == "memory"
    assert _index_texts(index, uri) == (topic.content, topic.content, topic.content)
    assert await _found(index, "main", RetrieverMode.THINKING) == [uri]


@pytest.mark.asyncio
async def test_the_folder_s_records_for_the_search_are_set_at_every_write_into_it(
    monkeypatch, tmp_path
):
    # The records of levels 0 and 1 a search goes down by are set whenever something is laid
    # into the folder, not only when the folder is made: one lost after that comes back with
    # the next thing laid there.
    from openviking.session.memory.piqnyx_unclassified import Unclassified, put_unclassified

    index = IndexStand()
    stand = MemoryStand(monkeypatch, tmp_path, door=Door(), vikingdb=index)
    folder = f"{PEER_MEMORIES}/unclassified"

    def thing(text: str) -> Unclassified:
        return Unclassified(
            content=text, kind="topic", step="s", why="w", memory_root=PEER_MEMORIES
        )

    await put_unclassified([thing("first")], ctx=stand.ctx, viking_fs=stand.storage, vikingdb=index)
    assert stand.storage.files[f"{folder}/.abstract.md"]
    for level in (0, 1):
        del index.records[(folder, level)]
    [uri] = await put_unclassified(
        [thing("second")], ctx=stand.ctx, viking_fs=stand.storage, vikingdb=index
    )
    await stand.close()

    for level in (0, 1):
        assert index.records[(folder, level)]["context_type"] == "memory"
    assert uri in await _found(index, "main", RetrieverMode.THINKING)


@pytest.mark.asyncio
async def test_any_path_s_record_of_a_delete_lies_in_the_folder_and_out_of_the_index(
    monkeypatch, tmp_path
):
    # Through the same door: a delete that was proposed and not done is written down for whoever
    # reads the folder, and stays out of the search -- there is no fact in it.
    from openviking.session.memory.piqnyx_unclassified import Unclassified, put_unclassified

    index = IndexStand()
    stand = MemoryStand(monkeypatch, tmp_path, door=Door(), vikingdb=index)
    record = Unclassified(
        content=f"Предлагалось удалить {entity('anna')}; файл оставлен на месте.",
        kind="topic",
        step="разбор по темам",
        why="удаление не подтверждено",
        memory_root=USER_MEMORIES,
        intended_memory_type="entities",
        intended_uri=entity("anna"),
        intended_action="delete",
    )
    [uri] = await put_unclassified([record], ctx=stand.ctx, viking_fs=stand.storage, vikingdb=index)
    await stand.close()

    assert _content_of(stand.storage, uri) == record.content
    assert f"Задумано: удаление файла entities, {entity('anna')}." in stand.storage.files[uri]
    assert [key for key in index.records if key[0] == uri] == []
    assert await _found(index, "main", None) == []
