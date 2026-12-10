# piqnyx: a patch that does not land when memory is written is not lost silently (PLAN-forma, кусок 4).
# SPDX-License-Identifier: AGPL-3.0
"""Three ways a patch failed to land in a memory file without a word (Vit's decisions of 03.12
and 05.12):

1. A «find and replace» patch whose text is not in the file. The loop asked the model to mend it
   once and then wrote it anyway: the file was written again with nothing changed. Now our two
   loops (the extraction and the merge) ask the main time and three more, by the step's own
   numbers, and then take the patch out of the operations and lay it into «unclassified»: what
   was searched, what was to replace it, the address. The file is not written for nothing.
2. One field of a patch that the write could not lay (the merge of its value failed): it stayed
   as it was, with a line of the trace. Now it is laid into «unclassified» as well; the other
   fields are written as before.
3. A whole patch, or a delete, that the write failed on: the error went to a list nobody reads.
   Now the patch goes to «unclassified» whole, with the error in its mark and a WARNING; the
   step is not repeated (its events would be written twice).

Upstream's paths stay as they were: the loop and the write take the new settings only when
given (`patch_repairs_then_aside`, `write_failures`). Everything runs on the stand: the real
session, compressor, loop, batcher and write; the storage and the door are the stand's.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
from typing import List

import pytest
from piqnyx_memory_stand import (
    EXTRACTION,
    MERGE,
    Door,
    MemoryStand,
    SessionStand,
    archive,
    assistant,
    entities,
    honest,
    remember,
)

# `openviking.session` as the first import of the package fails on a circular import (PIQNYX.md).
from openviking import AsyncOpenViking  # noqa: F401
from openviking.message import Message, TextPart
from openviking.service.task_tracker import TaskStatus
from openviking.session import compressor_v3
from openviking.session.compressor_v3 import SessionCompressorV3
from openviking.session.memory import StreamingMemoryUpdaterConfig
from openviking.session.memory import streaming_memory_updater as streaming_module
from openviking.session.memory.dataclass import (
    MemoryFile,
    MemoryOperationSource,
    ResolvedOperation,
    ResolvedOperations,
)
from openviking.session.memory.extract_loop import ExtractLoop
from openviking.session.memory.memory_type_registry import create_default_registry
from openviking.session.memory.memory_updater import (
    ExtractContext,
    MemoryUpdater,
    MemoryUpdateResult,
)
from openviking.session.memory.merge_op.base import SearchReplaceBlock, StrPatch
from openviking.session.memory.streaming_memory_updater import (
    MemoryUpdateRequest,
    StreamingMemoryUpdater,
    StreamingMemoryUpdateResult,
    combine_streaming_memory_results,
)
from openviking.session.memory.utils.memory_file_utils import MemoryFileUtils
from openviking_cli.utils.config.open_viking_config import OpenVikingConfigSingleton

USER_ROOT = "viking://user/default/memories"
ANNA = f"{USER_ROOT}/entities/person/anna.md"
BOB = f"{USER_ROOT}/entities/person/bob.md"
CARL = f"{USER_ROOT}/entities/person/carl.md"
MEND = "Regenerate the complete operations JSON"
# The main answer and three more (`session._MEMORY_EXTRACTION_MAX_RETRIES`).
ATTEMPTS = 4
MISSING = "words the card does not have"
NEW_WORDS = "anna has a cat"
EXTRACTION_ID = re.compile(r"^[0-9a-f]{32}$")
NOT_FOUND_FILE = re.compile(r"^memory_patch_not_found_[0-9a-f]{16}\.md$")
FIELD_FILE = re.compile(r"^memory_write_field_[0-9a-f]{16}\.md$")
WRITE_FILE = re.compile(r"^memory_write_[0-9a-f]{16}\.md$")
FROM_2 = f"Откуда: архив {archive(2)}; сессия s1; сообщения u2…a2 (2)."
FROM_1 = f"Откуда: архив {archive(1)}; сессия s1; сообщения u1…a1 (2)."
NOT_FOUND_WHY = f"правка «найди и замени» поля content не нашла текст в файле; попыток: {ATTEMPTS}"
EXTRACTION_LINE = "[v3_patch_merge] memory extraction"
WRITE_LINE = "[streaming_memory_updater] the write of memory"


def patch_words(search: str, replace: str, field: str = "content") -> str:
    return f"Поле {field}, правка «найди и замени»:\nНайти:\n{search}\nЗаменить на:\n{replace}"


def file_name(uri: str) -> str:
    return uri.rsplit("/", 1)[-1]


def laid_in(storage, root: str = USER_ROOT) -> dict:
    """The files of the folder «unclassified» under one memory root, read as memory files."""
    prefix = f"{root}/unclassified/"
    return {
        uri: MemoryFileUtils.read(text, uri=uri)
        for uri, text in sorted(storage.files.items())
        if uri.startswith(prefix) and not file_name(uri).startswith(".")
    }


def everything_laid(storage) -> List[str]:
    return [uri for uri in storage.memories() if "/unclassified/" in uri]


def placed(storage) -> List[str]:
    return [uri for uri in storage.memories() if "/unclassified/" not in uri]


def diff(storage, archive_uri: str) -> dict:
    return json.loads(storage.files[f"{archive_uri}/memory_diff.json"])["operations"]


def diff_adds(storage, archive_uri: str) -> list:
    return sorted((add["uri"], add["memory_type"]) for add in diff(storage, archive_uri)["adds"])


def kinds(stand) -> List[str]:
    return [request.kind for request in stand.door.requests]


def body(storage, uri: str) -> str:
    return MemoryFileUtils.read(storage.files[uri], uri=uri).content


def first_honest_then(*answers):
    """A door that answers the first extraction honestly and the next ones as given, the last
    of them for ever after."""
    asked: list = []

    def answer(request):
        asked.append(request)
        if len(asked) == 1:
            return honest(request)
        return answers[min(len(asked) - 2, len(answers) - 1)](request)

    return answer


def patching(search: str = MISSING, replace: str = NEW_WORDS):
    """The honest answer, anna's card patched: `search` for `replace`."""

    def answer(request):
        body_ = json.loads(honest(request))
        body_["entities"][0]["content"] = {"blocks": [{"search": search, "replace": replace}]}
        return json.dumps(body_)

    return answer


def anna_and_bob(request) -> str:
    """The second extraction: anna's card written anew, and bob -- a merge of two patches."""
    body_ = json.loads(entities("anna", "bob"))
    body_["entities"][0]["content"] = "# anna\nanna likes tea."
    return json.dumps(body_)


def merge_answer(anna_content) -> str:
    """The merge's answer: anna (the file read for it as page 1) with `anna_content`, and bob."""
    return json.dumps(
        {
            "entities": [
                {"page_id": 1, "category": "person", "name": "anna", "content": anna_content},
                {
                    "page_id": 100,
                    "category": "person",
                    "name": "bob",
                    "content": "# bob\nbob was spoken of.",
                },
            ],
            "delete_ids": [],
        }
    )


def blocks(search: str, replace: str) -> dict:
    return {"blocks": [{"search": search, "replace": replace}]}


@pytest.fixture
def sessions(monkeypatch, tmp_path):
    def make(door: Door, kind=SessionStand) -> SessionStand:
        return kind(monkeypatch, tmp_path, door=door)

    yield make
    OpenVikingConfigSingleton.reset_instance()


@pytest.fixture
def stands(monkeypatch, tmp_path):
    def make(door: Door) -> MemoryStand:
        return MemoryStand(monkeypatch, tmp_path, door=door)

    yield make
    OpenVikingConfigSingleton.reset_instance()


@pytest.fixture
def no_waiting(monkeypatch):
    real_sleep = asyncio.sleep

    async def no_time(_seconds, *_args, **_kwargs):
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", no_time)


def _wrapped_journal(monkeypatch, module) -> list:
    """The warnings a module writes to its log, as written. Its logger is wrapped, not given a
    handler: reading the config sets the package's loggers anew and drops handlers."""
    lines: list = []
    real = module.logger

    class Written:
        def __getattr__(self, name):
            return getattr(real, name)

        def warning(self, message, *args, **kwargs):
            lines.append(("WARNING", message % args))
            return real.warning(message, *args, **kwargs)

    monkeypatch.setattr(module, "logger", Written())
    return lines


@pytest.fixture
def journal(monkeypatch):
    return _wrapped_journal(monkeypatch, compressor_v3)


@pytest.fixture
def merge_journal(monkeypatch):
    return _wrapped_journal(monkeypatch, streaming_module)


class EventsStand(SessionStand):
    POLICY = {"memory_types": ["entities", "events"], "working_memory": {"enabled": False}}


def failing_writes(storage, failing):
    """The storage's writes fail with `OSError("disk is gone")` for every address `failing`
    takes while `armed` holds."""
    armed = {"on": False}
    real = storage.write_file

    async def write_file(uri, content, ctx=None, lease_ref=None, **kwargs):
        if armed["on"] and failing(uri):
            raise OSError("disk is gone")
        return await real(uri, content, ctx=ctx, lease_ref=lease_ref, **kwargs)

    storage.write_file = write_file
    return armed


# 1. A patch that does not find its text -- the extraction.


@pytest.mark.asyncio
async def test_an_extraction_patch_that_never_finds_its_text_is_mended_three_times_and_laid_aside(
    sessions, journal
):
    stand = sessions(Door(extraction=first_honest_then(patching())))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    before = stand.storage.files[ANNA]
    await stand.run(2, [remember(2, "anna"), assistant(2)], "t2")
    await stand.close()

    # The main answer and three asks to mend it; nothing goes to a merge.
    assert kinds(stand) == [EXTRACTION] + [EXTRACTION] * ATTEMPTS
    assert stand.door.requests[1].text.count(MEND) == 0
    assert stand.door.requests[-1].text.count(MEND) == ATTEMPTS - 1
    # The file is not written for nothing.
    assert stand.storage.files[ANNA] == before
    [(uri, file)] = laid_in(stand.storage).items()
    assert everything_laid(stand.storage) == [uri]
    assert NOT_FOUND_FILE.match(file_name(uri))
    assert file.content == (
        f"Неразобранное. Шаг: вытаскивание памяти. Что не удалось: {NOT_FOUND_WHY}.\n{FROM_2}\n"
        f"Задумано: правка файла entities, {ANNA}.\n\n{patch_words(MISSING, NEW_WORDS)}"
    )
    mark = file.extra_fields["unclassified"]
    assert (mark["kind"], mark["step"], mark["why"]) == (
        "memory_patch_not_found",
        "вытаскивание памяти",
        NOT_FOUND_WHY,
    )
    assert mark["intended"] == {
        "memory_type": "entities",
        "uri": ANNA,
        "action": "edit",
        "fields": {"content": blocks(MISSING, NEW_WORDS)},
    }
    details = mark["details"]
    assert (details["field"], details["reason"], details["attempts"], details["peer_id"]) == (
        "content",
        "not_found",
        ATTEMPTS,
        None,
    )
    assert details["found_in_other_uris"] == []
    assert EXTRACTION_ID.match(details["extraction_id"]) and "trace_id" in details
    # The archive is told of the file as of anything written, and of no update of anna.
    assert diff_adds(stand.storage, archive(2)) == [(uri, "unclassified")]
    assert diff(stand.storage, archive(2))["updates"] == []
    assert (await stand.task("t2")).status == TaskStatus.COMPLETED
    assert [line for line in journal if line[1].startswith(f"{EXTRACTION_LINE}:")] == [
        (
            "WARNING",
            f"{EXTRACTION_LINE}: 1 patch(es) found no text to replace after {ATTEMPTS} "
            f"attempts; laid in unclassified: {[uri]}",
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [1, 3])
async def test_an_extraction_patch_mended_in_time_is_written_and_nothing_is_laid(sessions, failed):
    mended = patching("anna was spoken of.", "anna has a cat.")
    stand = sessions(
        Door(
            extraction=first_honest_then(*[patching()] * failed, mended),
            merge=lambda request: merge_answer("# anna\nanna has a cat."),
        )
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [remember(2, "anna"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand)[: 2 + failed] == [EXTRACTION] * (2 + failed)
    assert kinds(stand)[2 + failed :] == [MERGE]
    assert body(stand.storage, ANNA) == "# anna\nanna has a cat."
    assert everything_laid(stand.storage) == []


@pytest.mark.asyncio
async def test_an_extraction_patch_whose_text_is_in_another_file_says_so(sessions):
    def answer(request):
        body_ = json.loads(entities("anna", "bob"))
        body_["entities"][0]["content"] = blocks("# bob", NEW_WORDS)
        del body_["entities"][1]
        return json.dumps(body_)

    def first_two_honest(request, asked=[]):  # noqa: B006 -- the door's own count
        asked.append(request)
        return honest(request) if len(asked) <= 2 else answer(request)

    stand = sessions(Door(extraction=first_two_honest))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [remember(2, "bob"), assistant(2)], "t2")
    await stand.run(3, [remember(3, "anna", "bob"), assistant(3)], "t3")
    await stand.close()

    [file] = laid_in(stand.storage).values()
    assert file.extra_fields["unclassified"]["details"]["found_in_other_uris"] == [BOB]
    assert f"этот текст есть в другом файле: {BOB}" in file.extra_fields["unclassified"]["why"]


@pytest.mark.asyncio
async def test_an_extraction_patch_found_twice_says_so(sessions, journal):
    stand = sessions(Door(extraction=first_honest_then(patching("anna", NEW_WORDS))))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    before = stand.storage.files[ANNA]
    await stand.run(2, [remember(2, "anna"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] + [EXTRACTION] * ATTEMPTS
    assert stand.storage.files[ANNA] == before
    [(uri, file)] = laid_in(stand.storage).items()
    why = (
        f"правка «найди и замени» поля content нашла текст в файле не один раз; попыток: {ATTEMPTS}"
    )
    assert file.extra_fields["unclassified"]["why"] == why
    assert file.extra_fields["unclassified"]["details"]["reason"] == "many"
    # piqnyx (кусок 4, починка): the line says what was so, not «found no text».
    assert [line for line in journal if line[1].startswith(f"{EXTRACTION_LINE}:")] == [
        (
            "WARNING",
            f"{EXTRACTION_LINE}: 1 patch(es) found their text more than once after {ATTEMPTS} "
            f"attempts; laid in unclassified: {[uri]}",
        )
    ]


@pytest.mark.asyncio
async def test_a_patch_that_changes_nothing_is_not_laid_and_not_written(sessions):
    stand = sessions(
        Door(extraction=first_honest_then(patching("anna was spoken of.", "anna was spoken of.")))
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    before = stand.storage.files[ANNA]
    await stand.run(2, [remember(2, "anna"), assistant(2)], "t2")
    await stand.close()

    # Upstream's check takes it for a patch that did not land and asks to mend it; there is
    # nothing of it to lose, and nothing to write.
    assert kinds(stand) == [EXTRACTION] + [EXTRACTION] * ATTEMPTS
    assert stand.storage.files[ANNA] == before
    assert everything_laid(stand.storage) == []


@pytest.fixture
def upstream_loops(monkeypatch):
    """The extraction's loop made as upstream makes its loops: without the setting."""
    made: list = []
    make = SessionCompressorV3._get_or_create_react

    def upstreams(self, *args, **kwargs):
        loop = make(self, *args, **kwargs)
        loop.patch_repairs_then_aside = None
        made.append(loop)
        return loop

    monkeypatch.setattr(SessionCompressorV3, "_get_or_create_react", upstreams)
    return made


@pytest.mark.asyncio
async def test_a_loop_without_the_setting_mends_once_and_sets_nothing_aside(
    sessions, upstream_loops
):
    stand = sessions(Door(extraction=first_honest_then(patching())))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [remember(2, "anna"), assistant(2)], "t2")
    await stand.close()

    # As before: one ask to mend, and the patch goes on to the write as it is.
    assert kinds(stand) == [EXTRACTION] * 3
    assert stand.door.requests[-1].text.count(MEND) == 1
    assert [loop.patches_set_aside for loop in upstream_loops] == [[], []]
    # The write cannot lay it: the field stays as it was, the file is written anew (as before),
    # and the field is laid aside by the write (case 2).
    file = MemoryFileUtils.read(stand.storage.files[ANNA], uri=ANNA)
    assert file.content == "# anna\nanna was spoken of." and file.extra_fields["version"] == 2
    [laid] = laid_in(stand.storage)
    assert FIELD_FILE.match(file_name(laid))


# 1. A patch that does not find its text -- the merge.


def merge_by(*answers):
    """A merge door answering as given, the last answer for ever after."""
    asked: list = []

    def answer(request):
        asked.append(request)
        return answers[min(len(asked) - 1, len(answers) - 1)](request)

    return answer


def merging(anna_content):
    return lambda request: merge_answer(anna_content)


@pytest.mark.asyncio
async def test_a_merge_patch_that_never_finds_its_text_is_mended_three_times_and_laid_aside(
    sessions, merge_journal
):
    stand = sessions(
        Door(
            extraction=first_honest_then(anna_and_bob),
            merge=merging(blocks(MISSING, NEW_WORDS)),
        )
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    before = stand.storage.files[ANNA]
    await stand.run(2, [remember(2, "anna", "bob"), assistant(2)], "t2")
    await stand.close()

    # The merge is asked once and mended three times; it is not run again as a whole.
    assert kinds(stand) == [EXTRACTION, EXTRACTION] + [MERGE] * ATTEMPTS
    assert stand.door.requests[-1].text.count(MEND) == ATTEMPTS - 1
    assert stand.storage.files[ANNA] == before
    assert BOB in placed(stand.storage)
    [(uri, file)] = laid_in(stand.storage).items()
    assert NOT_FOUND_FILE.match(file_name(uri))
    assert file.content == (
        f"Неразобранное. Шаг: слияние памяти. Что не удалось: {NOT_FOUND_WHY}.\n{FROM_2}\n"
        f"Задумано: правка файла entities, {ANNA}.\n\n{patch_words(MISSING, NEW_WORDS)}"
    )
    mark = file.extra_fields["unclassified"]
    assert (mark["kind"], mark["step"]) == ("memory_patch_not_found", "слияние памяти")
    assert mark["details"]["attempts"] == ATTEMPTS
    assert EXTRACTION_ID.match(mark["details"]["extraction_id"])
    assert diff_adds(stand.storage, archive(2)) == [(BOB, "entities"), (uri, "unclassified")]
    assert diff(stand.storage, archive(2))["updates"] == []
    assert (await stand.task("t2")).status == TaskStatus.COMPLETED
    assert [line for line in merge_journal if "found no text to replace" in line[1]] == [
        (
            "WARNING",
            "[streaming_memory_updater] memory merge of entities (peer=self): 1 patch(es) found "
            f"no text to replace after {ATTEMPTS} attempts; laid in unclassified: {[uri]}",
        )
    ]


@pytest.mark.asyncio
async def test_a_merge_patch_mended_in_time_is_written_and_nothing_is_laid(sessions):
    stand = sessions(
        Door(
            extraction=first_honest_then(anna_and_bob),
            merge=merge_by(
                merging(blocks(MISSING, NEW_WORDS)),
                merging(blocks("anna was spoken of.", "anna has a cat.")),
            ),
        )
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [remember(2, "anna", "bob"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, EXTRACTION, MERGE, MERGE]
    assert body(stand.storage, ANNA) == "# anna\nanna has a cat."
    assert everything_laid(stand.storage) == []


@pytest.mark.asyncio
async def test_a_merge_answer_of_one_patch_set_aside_is_no_empty_answer(sessions, merge_journal):
    def only_anna(request):
        answer = json.loads(merge_answer(blocks(MISSING, NEW_WORDS)))
        del answer["entities"][1]
        return json.dumps(answer)

    stand = sessions(Door(extraction=first_honest_then(anna_and_bob), merge=only_anna))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [remember(2, "anna", "bob"), assistant(2)], "t2")
    await stand.close()

    # The answer laid its patch (aside): it is not one that holds nothing, asked again four
    # times and given up (stage 9).
    assert kinds(stand) == [EXTRACTION, EXTRACTION] + [MERGE] * ATTEMPTS
    assert not any("gave up" in line[1] for line in merge_journal)
    # It said nothing of bob (кусок 4, три дыры): bob lies aside too, marked so.
    laid = laid_in(stand.storage)
    assert sorted(file.extra_fields["unclassified"]["kind"] for file in laid.values()) == [
        "memory_merge",
        "memory_patch_not_found",
    ]
    [silent] = [
        file
        for file in laid.values()
        if file.extra_fields["unclassified"]["kind"] == "memory_merge"
    ]
    assert silent.extra_fields["unclassified"]["why"] == SILENT_WHY
    assert silent.extra_fields["unclassified"]["intended"]["uri"] == BOB


# 2. A field the write could not lay.


@pytest.mark.asyncio
async def test_a_field_the_write_cannot_lay_is_laid_aside_and_the_rest_is_written(
    sessions, merge_journal
):
    def changed_on_disk_then_answer(request):
        # Another write changes anna after the merge read it: the patch, good against what the
        # merge read, finds nothing on the disk.
        stand.storage.files[ANNA] = stand.storage.files[ANNA].replace(
            "anna was spoken of.", "anna moved away."
        )
        return merge_answer(blocks("anna was spoken of.", "anna likes tea."))

    stand = sessions(
        Door(extraction=first_honest_then(anna_and_bob), merge=changed_on_disk_then_answer)
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [remember(2, "anna", "bob"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, EXTRACTION, MERGE]
    # The field stays as it was on the disk, the file is written as before; bob is written.
    assert body(stand.storage, ANNA) == "# anna\nanna moved away."
    assert BOB in placed(stand.storage)
    [(uri, file)] = laid_in(stand.storage).items()
    assert FIELD_FILE.match(file_name(uri))
    why = "поле content не легло при записи: текст для поиска не найден в файле"
    assert file.content == (
        f"Неразобранное. Шаг: запись памяти. Что не удалось: {why}.\n{FROM_2}\n"
        f"Задумано: правка файла entities, {ANNA}.\n\n"
        f"{patch_words('anna was spoken of.', 'anna likes tea.')}"
    )
    mark = file.extra_fields["unclassified"]
    assert (mark["kind"], mark["step"], mark["why"]) == ("memory_write_field", "запись памяти", why)
    assert mark["intended"]["fields"] == {
        "content": blocks("anna was spoken of.", "anna likes tea.")
    }
    assert mark["details"]["field"] == "content"
    assert EXTRACTION_ID.match(mark["details"]["extraction_id"])
    assert (uri, "unclassified") in diff_adds(stand.storage, archive(2))
    assert (await stand.task("t2")).status == TaskStatus.COMPLETED
    assert [line for line in merge_journal if line[1].startswith(WRITE_LINE)] == [
        (
            "WARNING",
            f"{WRITE_LINE}: the field content of {ANNA} did not land ({why}); laid in "
            f"unclassified: {uri}",
        )
    ]


EVENT_ROOT = f"{USER_ROOT}/events/"


def an_event(summary) -> dict:
    return {
        "page_id": 300,
        "event_name": "meeting",
        "goal": "meet",
        "summary": summary,
        "ranges": "0-1",
    }


def with_an_event(summary="anna was met."):
    def answer(request):
        body_ = json.loads(honest(request))
        body_["events"] = [an_event(summary)]
        return json.dumps(body_)

    return answer


@pytest.mark.asyncio
async def test_an_event_patch_that_never_finds_its_text_is_laid_aside_and_the_event_kept(sessions):
    # The second extraction names the same event: the loop reads the file it would write over
    # and asks again; the patch of its summary then finds nothing, mended three times.
    stand = sessions(
        Door(
            extraction=lambda request, asked=[]: (  # noqa: B006 -- the door's own count
                asked.append(request)
                or (
                    with_an_event()
                    if len(asked) == 1
                    else with_an_event(blocks(MISSING, NEW_WORDS))
                )(request)
            )
        ),
        kind=EventsStand,
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    [event] = [uri for uri in placed(stand.storage) if uri.startswith(EVENT_ROOT)]
    before = stand.storage.files[event]
    await stand.run(2, [remember(2, "anna"), assistant(2)], "t2")
    await stand.close()

    second = kinds(stand)[1:]
    assert stand.door.requests[-1].text.count(MEND) == ATTEMPTS - 1
    assert second.count(EXTRACTION) == 1 + 1 + ATTEMPTS - 1
    assert stand.storage.files[event] == before
    [(uri, file)] = laid_in(stand.storage).items()
    assert NOT_FOUND_FILE.match(file_name(uri))
    mark = file.extra_fields["unclassified"]
    assert (mark["step"], mark["intended"]["uri"], mark["details"]["field"]) == (
        "вытаскивание памяти",
        event,
        "summary",
    )
    assert file.content.endswith(patch_words(MISSING, NEW_WORDS, "summary"))
    assert (await stand.task("t2")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_a_field_of_an_event_the_write_cannot_lay_is_laid_aside(monkeypatch, tmp_path):
    stand = MemoryStand(monkeypatch, tmp_path, door=Door())
    event = f"{EVENT_ROOT}2026/12/01/meeting.md"
    old = MemoryFile(
        uri=event,
        content="# Summary\nanna was met.",
        extra_fields={
            "event_name": "meeting",
            "goal": "meet",
            "summary": "anna was met.",
            "ranges": "0-1",
            "version": 1,
        },
    )
    stand.storage.files[event] = MemoryFileUtils.write(old)
    op = ResolvedOperation(
        old_memory_file_content=old,
        memory_fields={
            "event_name": "meeting",
            "summary": StrPatch(
                blocks=[SearchReplaceBlock(search="was seen", replace="was met twice")]
            ),
            "ranges": "0-1",
        },
        memory_type="events",
        uris=[event],
        source=MemoryOperationSource(extraction_id="ex1", archive_uri=archive(1), session_id="s1"),
    )
    updater = StreamingMemoryUpdater(
        config=StreamingMemoryUpdaterConfig(
            max_wait_seconds=0.05, timer_check_interval_seconds=0.01
        )
    )
    result = await updater.submit(
        MemoryUpdateRequest(
            operations=ResolvedOperations(
                upsert_operations=[op], delete_file_contents=[], errors=[]
            ),
            messages=[remember(1, "anna"), assistant(1)],
            ctx=stand.ctx,
            metadata={"source_extraction_id": "ex1", "archive_uri": archive(1), "session_id": "s1"},
        )
    )
    await updater.close()
    OpenVikingConfigSingleton.reset_instance()

    [(uri, file)] = laid_in(stand.storage).items()
    assert FIELD_FILE.match(file_name(uri))
    why = "поле summary не легло при записи: текст для поиска не найден в файле"
    assert file.content == (
        f"Неразобранное. Шаг: запись памяти. Что не удалось: {why}.\n{FROM_1}\n"
        f"Задумано: правка файла events, {event}.\n\n"
        f"{patch_words('was seen', 'was met twice', 'summary')}"
    )
    assert uri in result.apply_result.written_uris
    assert [entry["uri"] for entry in result.metadata["unclassified"]] == [uri]


# 3. A whole patch, or a delete, the write failed on.


@pytest.mark.asyncio
async def test_a_patch_the_write_fails_on_is_laid_aside_whole_and_the_step_is_not_repeated(
    sessions, merge_journal
):
    def fail_then_answer(request):
        armed["on"] = True
        return merge_answer("# anna\nanna likes tea.")

    stand = sessions(Door(extraction=first_honest_then(anna_and_bob), merge=fail_then_answer))
    armed = failing_writes(stand.storage, lambda uri: uri == ANNA)
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    before = stand.storage.files[ANNA]
    await stand.run(2, [remember(2, "anna", "bob"), assistant(2)], "t2")
    await stand.close()

    # No repeat: the step's extraction once, the merge once.
    assert kinds(stand) == [EXTRACTION, EXTRACTION, MERGE]
    assert stand.storage.files[ANNA] == before
    assert BOB in placed(stand.storage)
    [(uri, file)] = laid_in(stand.storage).items()
    assert WRITE_FILE.match(file_name(uri))
    why = "правка не легла при записи: OSError: disk is gone"
    assert file.content == (
        f"Неразобранное. Шаг: запись памяти. Что не удалось: {why}.\n{FROM_2}\n"
        f"Задумано: правка файла entities, {ANNA}.\n\n"
        "Поле category:\nperson\n\nПоле name:\nanna\n\nПоле content:\n# anna\nanna likes tea."
    )
    mark = file.extra_fields["unclassified"]
    assert (mark["kind"], mark["step"], mark["why"]) == ("memory_write", "запись памяти", why)
    assert mark["details"]["error"] == "OSError: disk is gone"
    assert (uri, "unclassified") in diff_adds(stand.storage, archive(2))
    assert (await stand.task("t2")).status == TaskStatus.COMPLETED
    assert [line for line in merge_journal if line[1].startswith(WRITE_LINE)] == [
        (
            "WARNING",
            f"{WRITE_LINE}: the operation on {ANNA} did not land ({why}); laid in "
            f"unclassified: {uri}",
        )
    ]


@pytest.mark.asyncio
async def test_a_patch_failing_whole_is_laid_once_with_its_field_that_failed_too(sessions):
    def changed_on_disk_then_answer(request):
        stand.storage.files[ANNA] = stand.storage.files[ANNA].replace(
            "anna was spoken of.", "anna moved away."
        )
        armed["on"] = True
        return merge_answer(blocks("anna was spoken of.", "anna likes tea."))

    stand = sessions(
        Door(extraction=first_honest_then(anna_and_bob), merge=changed_on_disk_then_answer)
    )
    armed = failing_writes(stand.storage, lambda uri: uri == ANNA)
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [remember(2, "anna", "bob"), assistant(2)], "t2")
    await stand.close()

    # The field failed first, then the patch whole: one file, the patch whole.
    [(uri, file)] = laid_in(stand.storage).items()
    assert WRITE_FILE.match(file_name(uri))
    assert file.content.endswith(
        f"Поле category:\nperson\n\nПоле name:\nanna\n\n"
        f"{patch_words('anna was spoken of.', 'anna likes tea.')}"
    )


@pytest.mark.asyncio
async def test_an_event_the_write_fails_on_is_laid_aside_and_written_once(sessions):
    stand = sessions(Door(extraction=with_an_event()), kind=EventsStand)
    armed = failing_writes(
        stand.storage,
        lambda uri: uri.startswith(EVENT_ROOT) and not file_name(uri).startswith("."),
    )
    armed["on"] = True
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION]
    assert [uri for uri in placed(stand.storage) if uri.startswith(EVENT_ROOT)] == []
    assert ANNA in placed(stand.storage)
    [(uri, file)] = laid_in(stand.storage).items()
    assert WRITE_FILE.match(file_name(uri))
    mark = file.extra_fields["unclassified"]
    assert mark["intended"]["action"] == "write"
    assert re.match(
        rf"^{re.escape(EVENT_ROOT)}\d{{4}}/\d\d/\d\d/meeting\.md$", mark["intended"]["uri"]
    )
    assert file.content.endswith(
        "\n\nПоле event_name:\nmeeting\n\nПоле goal:\nmeet\n\nПоле summary:\nanna was met.\n\n"
        "Поле ranges:\n0-1"
    )
    assert (uri, "unclassified") in diff_adds(stand.storage, archive(1))
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_a_delete_the_write_fails_on_is_laid_aside_as_a_record(monkeypatch, tmp_path):
    stand = MemoryStand(monkeypatch, tmp_path, door=Door())
    anna = MemoryFile(
        uri=ANNA,
        memory_type="entities",
        content="# anna\nanna was spoken of.",
        extra_fields={"category": "person", "name": "anna", "source_extraction_id": "ex1"},
    )
    stand.storage.files[ANNA] = MemoryFileUtils.write(anna)

    async def rm(uri, recursive=False, ctx=None, lease_ref=None, **_kwargs):
        raise OSError("disk is gone")

    stand.storage.rm = rm
    updater = StreamingMemoryUpdater(
        config=StreamingMemoryUpdaterConfig(
            max_wait_seconds=0.05, timer_check_interval_seconds=0.01
        )
    )
    result = await updater.submit(
        MemoryUpdateRequest(
            operations=ResolvedOperations(
                upsert_operations=[], delete_file_contents=[anna], errors=[]
            ),
            messages=[remember(1, "anna"), assistant(1)],
            ctx=stand.ctx,
            metadata={"source_extraction_id": "ex1", "archive_uri": archive(1), "session_id": "s1"},
        )
    )
    await updater.close()
    OpenVikingConfigSingleton.reset_instance()

    assert ANNA in stand.storage.files
    [(uri, file)] = laid_in(stand.storage).items()
    assert WRITE_FILE.match(file_name(uri))
    why = "удаление не удалось: OSError: disk is gone"
    assert file.content == (
        f"Неразобранное. Шаг: запись памяти. Что не удалось: {why}.\n{FROM_1}\n"
        f"Задумано: удаление файла entities, {ANNA}.\n\n"
        f"Предлагалось удалить {ANNA}; файл оставлен на месте."
    )
    assert file.extra_fields["unclassified"]["intended"]["action"] == "delete"
    assert uri in result.apply_result.written_uris


@pytest.mark.asyncio
async def test_each_commit_of_a_batch_is_told_only_of_its_own_patch_laid_aside(stands, no_waiting):
    def merge(request):
        armed["on"] = True
        return json.dumps(
            {
                "entities": [
                    {"page_id": 100, "category": "person", "name": n, "content": f"# {n}\n{n}."}
                    for n in ("anna", "bob")
                ],
                "delete_ids": [],
            }
        )

    stand = stands(Door(merge=merge))
    armed = failing_writes(stand.storage, lambda uri: uri == BOB)
    stand.compressor.streaming_memory_updater_config = StreamingMemoryUpdaterConfig(
        max_wait_seconds=0.3, timer_check_interval_seconds=0.01
    )
    outcomes = await asyncio.gather(
        stand.extract([remember(1, "anna"), assistant(1)], archive_index=1, session_id="s1"),
        stand.extract([remember(2, "bob"), assistant(2)], archive_index=2, session_id="s2"),
        return_exceptions=True,
    )
    await stand.close()

    assert not any(isinstance(outcome, BaseException) for outcome in outcomes), outcomes
    assert kinds(stand).count(MERGE) == 1
    assert placed(stand.storage) == [ANNA]
    [(uri, file)] = laid_in(stand.storage).items()
    assert file.extra_fields["unclassified"]["archive_uri"] == archive(2)
    assert [add for add in diff_adds(stand.storage, archive(1)) if add[1] == "unclassified"] == []
    assert [add for add in diff_adds(stand.storage, archive(2)) if add[1] == "unclassified"] == [
        (uri, "unclassified")
    ]
    assert uri in [context.uri for context in outcomes[1]]
    assert uri not in [context.uri for context in outcomes[0]]


# The write without a collector, and with one.


def _write_stand(monkeypatch, tmp_path):
    stand = MemoryStand(monkeypatch, tmp_path, door=Door())
    for name in ("anna", "carl"):
        uri = f"{USER_ROOT}/entities/person/{name}.md"
        stand.storage.files[uri] = MemoryFileUtils.write(
            MemoryFile(
                uri=uri,
                content=f"# {name}\n{name} was spoken of.",
                extra_fields={"category": "person", "name": name},
            )
        )
    return stand


def _troubled_operations(storage) -> ResolvedOperations:
    anna = MemoryFileUtils.read(storage.files[ANNA], uri=ANNA)
    carl = MemoryFileUtils.read(storage.files[CARL], uri=CARL)
    carl.memory_type = "entities"
    return ResolvedOperations(
        upsert_operations=[
            ResolvedOperation(
                old_memory_file_content=anna,
                memory_fields={
                    "category": "person",
                    "name": "anna",
                    "content": StrPatch(
                        blocks=[SearchReplaceBlock(search=MISSING, replace=NEW_WORDS)]
                    ),
                },
                memory_type="entities",
                uris=[ANNA],
            ),
            ResolvedOperation(
                memory_fields={"category": "person", "name": "bob", "content": "# bob"},
                memory_type="entities",
                uris=[BOB],
            ),
        ],
        delete_file_contents=[carl],
        errors=[],
    )


async def _troubled_write(monkeypatch, tmp_path, collector):
    tmp_path.mkdir()
    stand = _write_stand(monkeypatch, tmp_path)
    failing_writes(stand.storage, lambda uri: uri == BOB)["on"] = True

    async def rm(uri, recursive=False, ctx=None, lease_ref=None, **_kwargs):
        raise OSError("cannot remove")

    stand.storage.rm = rm
    kwargs = {} if collector is None else {"write_failures": collector}
    updater = MemoryUpdater(registry=create_default_registry(), **kwargs)
    result = await updater.apply_operations(
        _troubled_operations(stand.storage), stand.ctx, extract_context=ExtractContext([])
    )
    OpenVikingConfigSingleton.reset_instance()
    return stand, result


def _seen(stand, result) -> tuple:
    files = {uri: text for uri, text in stand.storage.files.items() if "/memories/" in uri}
    return (
        files,
        result.written_uris,
        result.edited_uris,
        result.deleted_uris,
        [(uri, type(error).__name__, str(error)) for uri, error in result.errors],
    )


@pytest.mark.asyncio
async def test_the_collector_tells_every_failure_and_changes_nothing_of_the_write(
    monkeypatch, tmp_path
):
    plain_stand, plain = await _troubled_write(monkeypatch, tmp_path / "plain", None)
    collector: list = []
    told_stand, told = await _troubled_write(monkeypatch, tmp_path / "told", collector)

    assert _seen(told_stand, told) == _seen(plain_stand, plain)
    assert [(entry["what"], entry.get("uri"), entry.get("field")) for entry in collector] == [
        ("field", ANNA, "content"),
        ("operation", None, None),
        ("delete", CARL, None),
    ]
    field, operation, delete = collector
    assert field["value"] == StrPatch(
        blocks=[SearchReplaceBlock(search=MISSING, replace=NEW_WORDS)]
    )
    assert type(field["error"]).__name__ == "PatchParseError"
    assert operation["operation"].uris == [BOB]
    assert str(operation["error"]) == "disk is gone"
    assert delete["file"].uri == CARL and str(delete["error"]) == "cannot remove"


def test_the_write_and_the_loop_take_no_setting_by_default():
    assert MemoryUpdater()._write_failures is None
    setting = inspect.signature(ExtractLoop.__init__).parameters["patch_repairs_then_aside"]
    assert setting.default is None


# Step 2: blocks of a patch that did not land -- a part of them, an empty search, a new file.


def patching_blocks(*pairs):
    """The honest answer, anna's card patched with the blocks given."""

    def answer(request):
        body_ = json.loads(honest(request))
        body_["entities"][0]["content"] = {
            "blocks": [{"search": search, "replace": replace} for search, replace in pairs]
        }
        return json.dumps(body_)

    return answer


def only_anna(anna_content) -> str:
    return json.dumps(
        {
            "entities": [
                {"page_id": 1, "category": "person", "name": "anna", "content": anna_content}
            ],
            "delete_ids": [],
        }
    )


def blocks_of(*pairs) -> dict:
    return {"blocks": [{"search": search, "replace": replace} for search, replace in pairs]}


LANDS = ("anna was spoken of.", "anna has a cat.")
DOES_NOT = (MISSING, "anna likes tea.")
PART_WHY = (
    "правка «найди и замени» поля content не нашла текст в файле; не легло блоков: 1 из 2; "
    f"попыток: {ATTEMPTS}"
)


@pytest.mark.asyncio
async def test_an_extraction_patch_whose_one_block_never_lands_writes_the_rest_and_lays_it_aside(
    sessions,
):
    stand = sessions(
        Door(
            extraction=first_honest_then(patching_blocks(LANDS, DOES_NOT)),
            merge=lambda request: only_anna("# anna\nanna has a cat."),
        )
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [remember(2, "anna"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] + [EXTRACTION] * ATTEMPTS + [MERGE]
    assert body(stand.storage, ANNA) == "# anna\nanna has a cat."
    [(uri, file)] = laid_in(stand.storage).items()
    assert NOT_FOUND_FILE.match(file_name(uri))
    assert file.content == (
        f"Неразобранное. Шаг: вытаскивание памяти. Что не удалось: {PART_WHY}.\n{FROM_2}\n"
        f"Задумано: правка файла entities, {ANNA}.\n\n{patch_words(*DOES_NOT)}"
    )
    assert file.extra_fields["unclassified"]["intended"]["fields"] == {
        "content": blocks_of(DOES_NOT)
    }


@pytest.mark.asyncio
async def test_a_merge_patch_whose_one_block_never_lands_writes_the_rest_and_lays_it_aside(
    sessions,
):
    stand = sessions(
        Door(
            extraction=first_honest_then(anna_and_bob),
            merge=merging(blocks_of(LANDS, DOES_NOT)),
        )
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [remember(2, "anna", "bob"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, EXTRACTION] + [MERGE] * ATTEMPTS
    assert body(stand.storage, ANNA) == "# anna\nanna has a cat."
    assert BOB in placed(stand.storage)
    [(uri, file)] = laid_in(stand.storage).items()
    assert NOT_FOUND_FILE.match(file_name(uri))
    assert file.extra_fields["unclassified"]["why"] == PART_WHY
    assert file.extra_fields["unclassified"]["step"] == "слияние памяти"
    assert file.content.endswith(f"\n\n{patch_words(*DOES_NOT)}")


@pytest.mark.asyncio
async def test_a_block_with_no_text_to_search_is_mended_three_times_and_laid_aside(
    sessions, journal
):
    stand = sessions(Door(extraction=first_honest_then(patching_blocks(("", NEW_WORDS)))))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    before = stand.storage.files[ANNA]
    await stand.run(2, [remember(2, "anna"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] + [EXTRACTION] * ATTEMPTS
    assert stand.door.requests[-1].text.count(MEND) == ATTEMPTS - 1
    assert stand.storage.files[ANNA] == before
    [(uri, file)] = laid_in(stand.storage).items()
    assert NOT_FOUND_FILE.match(file_name(uri))
    why = f"в правке «найди и замени» поля content нет текста для поиска; попыток: {ATTEMPTS}"
    assert file.content == (
        f"Неразобранное. Шаг: вытаскивание памяти. Что не удалось: {why}.\n{FROM_2}\n"
        f"Задумано: правка файла entities, {ANNA}.\n\n{patch_words('', NEW_WORDS)}"
    )
    assert file.extra_fields["unclassified"]["details"]["reason"] == "empty"
    # piqnyx (кусок 4, починка): the line says what was so, not «found no text».
    assert [line for line in journal if line[1].startswith(f"{EXTRACTION_LINE}:")] == [
        (
            "WARNING",
            f"{EXTRACTION_LINE}: 1 patch(es) had no text to search after {ATTEMPTS} attempts; "
            f"laid in unclassified: {[uri]}",
        )
    ]


@pytest.mark.asyncio
async def test_a_new_file_of_two_blocks_keeps_the_first_and_lays_the_second_aside(sessions):
    def answer(request):
        body_ = json.loads(honest(request))
        body_["entities"][0]["content"] = blocks_of(("", "# anna\nfirst."), ("", "second."))
        return json.dumps(body_)

    stand = sessions(Door(extraction=answer))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.close()

    # Nothing to mend: one request, the first block as the write takes it, the rest aside.
    assert kinds(stand) == [EXTRACTION]
    assert body(stand.storage, ANNA) == "# anna\nfirst."
    [(uri, file)] = laid_in(stand.storage).items()
    assert NOT_FOUND_FILE.match(file_name(uri))
    why = "новый файл: взят только первый блок правки поля content; не легло блоков: 1 из 2"
    assert file.content == (
        f"Неразобранное. Шаг: вытаскивание памяти. Что не удалось: {why}.\n{FROM_1}\n"
        f"Задумано: новый файл entities, {ANNA}.\n\n{patch_words('', 'second.')}"
    )
    mark = file.extra_fields["unclassified"]
    assert (mark["intended"]["action"], mark["details"]["reason"]) == ("write", "new_file")
    assert (uri, "unclassified") in diff_adds(stand.storage, archive(1))


@pytest.mark.asyncio
async def test_a_new_event_of_two_blocks_keeps_the_first_and_lays_the_second_aside(sessions):
    stand = sessions(
        Door(extraction=with_an_event(blocks_of(("", "anna was met."), ("", "at noon.")))),
        kind=EventsStand,
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION]
    [event] = [uri for uri in placed(stand.storage) if uri.startswith(EVENT_ROOT)]
    file = MemoryFileUtils.read(stand.storage.files[event], uri=event)
    assert file.extra_fields["summary"] == "anna was met."
    [(uri, laid)] = laid_in(stand.storage).items()
    assert laid.extra_fields["unclassified"]["details"]["field"] == "summary"
    assert laid.content.endswith(f"\n\n{patch_words('', 'at noon.', 'summary')}")


@pytest.mark.asyncio
async def test_blocks_the_write_cannot_lay_are_laid_aside_and_the_rest_is_written(
    sessions, merge_journal
):
    def changed_on_disk_then_answer(request):
        stand.storage.files[ANNA] = stand.storage.files[ANNA].replace(
            "anna was spoken of.", "anna moved away."
        )
        return merge_answer(
            blocks_of(("# anna", "# Anna"), ("anna was spoken of.", "anna likes tea."))
        )

    stand = sessions(
        Door(extraction=first_honest_then(anna_and_bob), merge=changed_on_disk_then_answer)
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [remember(2, "anna", "bob"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, EXTRACTION, MERGE]
    assert body(stand.storage, ANNA) == "# Anna\nanna moved away."
    [(uri, file)] = laid_in(stand.storage).items()
    assert FIELD_FILE.match(file_name(uri))
    why = (
        "в поле content не легли блоки правки при записи: текст для поиска не найден в файле; "
        "не легло блоков: 1 из 2"
    )
    assert file.content == (
        f"Неразобранное. Шаг: запись памяти. Что не удалось: {why}.\n{FROM_2}\n"
        f"Задумано: правка файла entities, {ANNA}.\n\n"
        f"{patch_words('anna was spoken of.', 'anna likes tea.')}"
    )
    assert [line for line in merge_journal if line[1].startswith(WRITE_LINE)] == [
        (
            "WARNING",
            f"{WRITE_LINE}: blocks of the field content of {ANNA} did not land ({why}); laid in "
            f"unclassified: {uri}",
        )
    ]


@pytest.mark.asyncio
async def test_a_loop_without_the_setting_does_not_mend_a_part_that_did_not_land(
    sessions, upstream_loops
):
    stand = sessions(
        Door(
            extraction=first_honest_then(patching_blocks(LANDS, DOES_NOT)),
            merge=lambda request: only_anna("# anna\nanna has a cat."),
        )
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [remember(2, "anna"), assistant(2)], "t2")
    await stand.close()

    # As before: no ask to mend it, nothing set aside by the loop.
    assert kinds(stand) == [EXTRACTION, EXTRACTION, MERGE]
    assert [loop.patches_set_aside for loop in upstream_loops] == [[], []]


def test_an_empty_field_of_a_file_that_is_there_keeps_the_first_block_at_once(stands):
    from openviking.session.memory.piqnyx_write_losses import (
        Source,
        blocks_errors,
        set_patches_aside,
        unclassified_of_set_aside,
    )

    stands(Door())
    schemas = {"events": create_default_registry().get("events")}
    event = f"{EVENT_ROOT}2026/12/01/meeting.md"
    old = MemoryFile(
        uri=event,
        content="# Summary\nanna was met.",
        extra_fields={"event_name": "meeting", "summary": "anna was met.", "ranges": "0-1"},
    )
    op = ResolvedOperation(
        old_memory_file_content=old,
        memory_fields={
            "event_name": "meeting",
            "goal": StrPatch(
                blocks=[
                    SearchReplaceBlock(search="", replace="meet"),
                    SearchReplaceBlock(search="", replace="talk"),
                ]
            ),
            "ranges": "0-1",
        },
        memory_type="events",
        uris=[event],
        page_id=3,
    )
    operations = ResolvedOperations(upsert_operations=[op], delete_file_contents=[], errors=[])

    # Nothing to mend: no error for the asks, the second block aside at once.
    assert blocks_errors(operations, [], schemas=schemas, read_files={event: old}) == []
    [item] = set_patches_aside(operations, [], schemas=schemas, attempts=1)
    assert op.memory_fields["goal"] == StrPatch(
        blocks=[SearchReplaceBlock(search="", replace="meet")]
    )
    assert (item.field, item.reason, item.attempts, item.out_of) == ("goal", "new_file", None, 2)
    laid = unclassified_of_set_aside(
        item, step="вытаскивание памяти", memory_root=USER_ROOT, source=Source()
    )
    assert (
        laid.why == "поле goal было пустым: взят только первый блок правки; не легло блоков: 1 из 2"
    )
    assert laid.content == patch_words("", "talk", "goal")
    assert laid.intended_action == "edit"


# Step 3: a patch the rule of isolation gave no place, and the deletes of its batch.


def stranger_and_a_delete(request) -> str:
    """The second extraction: boris of a peer nobody may write, and anna (page 1) deleted."""
    return json.dumps(
        {
            "entities": [
                {
                    "page_id": 100,
                    "category": "person",
                    "name": "boris",
                    "content": "# boris\nboris was spoken of.",
                    "peer_id": "stranger",
                }
            ],
            "delete_ids": [{"delete_page_id": 1, "replacement_page_id": None}],
        }
    )


NO_PLACE_WHY = "место в памяти не определилось: модель указала собеседника «stranger»"


def peer_message(i: int, text: str) -> Message:
    """A user's message from the peer `main`: the session may write that peer's memory, and the
    model is shown the field `peer_id`."""
    return Message(id=f"u{i}", role="user", parts=[TextPart(text)], peer_id="main")


SKIPPED_WHY = "удаление не исполнено: в той же пачке правка без места в памяти"


@pytest.mark.asyncio
async def test_a_patch_with_no_place_lies_in_the_own_memory_and_the_delete_goes_as_before(
    sessions, merge_journal
):
    stand = sessions(Door(extraction=first_honest_then(stranger_and_a_delete)))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [peer_message(2, "remember boris"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, EXTRACTION]
    # The delete goes as it went: our path writes it in a batch of its own, apart from the
    # patch with no place (`split_request_by_merge_group`), and upstream's guard does not hold it.
    assert ANNA not in stand.storage.files
    assert [item["uri"] for item in diff(stand.storage, archive(2))["deletes"]] == [ANNA]
    [(uri, patch)] = laid_in(stand.storage).items()
    assert everything_laid(stand.storage) == [uri]
    assert WRITE_FILE.match(file_name(uri))
    assert patch.content == (
        f"Неразобранное. Шаг: запись памяти. Что не удалось: {NO_PLACE_WHY}.\n{FROM_2}\n"
        "Задумано: новый файл entities.\n\n"
        "Поле category:\nperson\n\nПоле name:\nboris\n\nПоле content:\n# boris\nboris was spoken of."
    )
    mark = patch.extra_fields["unclassified"]
    assert (mark["details"]["place"], mark["details"]["named_peer"]) == (
        "not determined",
        "stranger",
    )
    assert (mark["intended"]["uri"], mark["intended"]["action"]) == (None, "write")
    assert (uri, "unclassified") in diff_adds(stand.storage, archive(2))
    assert (await stand.task("t2")).status == TaskStatus.COMPLETED
    assert [line[1] for line in merge_journal if line[1].startswith(WRITE_LINE)] == [
        f"{WRITE_LINE}: the operation with no place (entities) did not land ({NO_PLACE_WHY}); "
        f"laid in unclassified: {uri}"
    ]


@pytest.mark.asyncio
async def test_a_loop_without_the_setting_keeps_no_name_of_the_peer(sessions, upstream_loops):
    stand = sessions(Door(extraction=first_honest_then(stranger_and_a_delete)))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [peer_message(2, "remember boris"), assistant(2)], "t2")
    await stand.close()

    whys = [file.extra_fields["unclassified"]["why"] for file in laid_in(stand.storage).values()]
    assert whys == ["место в памяти не определилось: модель собеседника не указала"]


@pytest.mark.asyncio
async def test_a_delete_upstreams_guard_holds_back_is_laid_on_record(monkeypatch, tmp_path):
    # A file of no kind is deleted in the very batch of the patch with no place (both of the
    # group of no peer and no kind): upstream's guard holds the delete back.
    stand = MemoryStand(monkeypatch, tmp_path, door=Door())
    carl = MemoryFile(
        uri=CARL,
        content="# carl\ncarl was spoken of.",
        extra_fields={"category": "person", "name": "carl", "source_extraction_id": "ex1"},
    )
    stand.storage.files[CARL] = MemoryFileUtils.write(carl)
    boris = ResolvedOperation(
        memory_fields={"category": "person", "name": "boris", "content": "# boris"},
        memory_type="entities",
        uris=[],
        source=MemoryOperationSource(extraction_id="ex1", archive_uri=archive(1), session_id="s1"),
    )
    updater = StreamingMemoryUpdater(
        config=StreamingMemoryUpdaterConfig(
            max_wait_seconds=0.05, timer_check_interval_seconds=0.01
        )
    )
    result = await updater.submit(
        MemoryUpdateRequest(
            operations=ResolvedOperations(
                upsert_operations=[boris], delete_file_contents=[carl], errors=[]
            ),
            messages=[remember(1, "carl"), assistant(1)],
            ctx=stand.ctx,
            metadata={"source_extraction_id": "ex1", "archive_uri": archive(1), "session_id": "s1"},
        )
    )
    await updater.close()
    OpenVikingConfigSingleton.reset_instance()

    assert CARL in stand.storage.files
    laid = laid_in(stand.storage)
    record = next(
        file
        for file in laid.values()
        if file.extra_fields["unclassified"]["intended"]["action"] == "delete"
    )
    assert record.content == (
        f"Неразобранное. Шаг: запись памяти. Что не удалось: {SKIPPED_WHY}.\n"
        f"{FROM_1}\n"
        f"Задумано: удаление файла {CARL}.\n\n"
        f"Предлагалось удалить {CARL}; файл оставлен на месте."
    )
    assert len(laid) == 2
    assert set(laid) <= set(result.apply_result.written_uris)


@pytest.mark.asyncio
async def test_the_collector_tells_a_patch_with_no_place_and_the_deletes_it_kept_back(
    monkeypatch, tmp_path
):
    async def write(place, collector):
        place.mkdir()
        stand = _write_stand(monkeypatch, place)
        carl = MemoryFileUtils.read(stand.storage.files[CARL], uri=CARL)
        carl.memory_type = "entities"
        operations = ResolvedOperations(
            upsert_operations=[
                ResolvedOperation(
                    memory_fields={"category": "person", "name": "boris", "content": "# boris"},
                    memory_type="entities",
                    uris=[],
                )
            ],
            delete_file_contents=[carl],
            errors=[],
        )
        kwargs = {} if collector is None else {"write_failures": collector}
        result = await MemoryUpdater(registry=create_default_registry(), **kwargs).apply_operations(
            operations, stand.ctx, extract_context=ExtractContext([])
        )
        OpenVikingConfigSingleton.reset_instance()
        return stand, result

    plain_stand, plain = await write(tmp_path / "plain", None)
    collector: list = []
    told_stand, told = await write(tmp_path / "told", collector)

    assert _seen(told_stand, told) == _seen(plain_stand, plain)
    assert CARL in told_stand.storage.files
    assert [entry["what"] for entry in collector] == ["unplaced", "delete_skipped"]
    assert collector[0]["operation"].memory_fields["name"] == "boris"
    assert (collector[1]["uri"], collector[1]["file"].uri) == (CARL, CARL)


# Кусок 4, починка после проверяющего (06.12): four troubles of the pieces above.

NOT_FOUND_WORDS = f"patch(es) found no text to replace after {ATTEMPTS} attempts"
NEW_FILE_WORDS = "patch(es) of a new file: the write takes the first block alone"
HELD_WORDS = "delete(s) held back: the replacement lies in unclassified"
HELD_WHY = "удаление не исполнено: замена не легла и лежит в «неразобранном»"
MERGE_LINE = "[streaming_memory_updater] memory merge of entities (peer=self)"


def laid_by_reason(storage) -> dict:
    """The files of «unclassified» by the reason of their mark (`details.reason`), a list each."""
    found: dict = {}
    for uri, file in laid_in(storage).items():
        found.setdefault(file.extra_fields["unclassified"]["details"].get("reason"), []).append(uri)
    return found


def page_of(request, name: str) -> int:
    """The page_id the request shows the file of the entity `name` under (its read result)."""
    return int(re.search(rf'"name": "{name}",[^{{}}]*?"page_id": (\d+)', request.text).group(1))


# 1. Laying aside does not fail the task on any mix of what a loop set aside, and its line
#    says what was so: attempts only of the patches that searched their text.


@pytest.mark.asyncio
async def test_an_extraction_setting_aside_a_patch_mended_and_a_new_file_lays_both(
    sessions, journal
):
    def answer(request):
        body_ = json.loads(honest(request))
        for item in body_["entities"]:
            if item["name"] == "anna":
                item["content"] = blocks(MISSING, NEW_WORDS)
            else:
                item["content"] = blocks_of(("", "# bob\nfirst."), ("", "second."))
        return json.dumps(body_)

    stand = sessions(Door(extraction=first_honest_then(answer)))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    before = stand.storage.files[ANNA]
    await stand.run(2, [remember(2, "anna", "bob"), assistant(2)], "t2")
    await stand.close()

    assert (await stand.task("t2")).status == TaskStatus.COMPLETED
    assert kinds(stand) == [EXTRACTION] + [EXTRACTION] * ATTEMPTS
    assert stand.storage.files[ANNA] == before
    assert body(stand.storage, BOB) == "# bob\nfirst."
    by_reason = laid_by_reason(stand.storage)
    assert sorted(by_reason) == ["new_file", "not_found"]
    uris = by_reason["not_found"] + by_reason["new_file"]
    assert all(uri in [add[0] for add in diff_adds(stand.storage, archive(2))] for uri in uris)
    assert [line for line in journal if line[1].startswith(f"{EXTRACTION_LINE}:")] == [
        (
            "WARNING",
            f"{EXTRACTION_LINE}: 1 {NOT_FOUND_WORDS}; 1 {NEW_FILE_WORDS}; laid in unclassified: "
            f"{uris}",
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("names", [("anna",), ("anna", "bob")])
async def test_an_extraction_setting_aside_only_new_files_lays_them_and_says_so(
    sessions, journal, names
):
    def answer(request):
        body_ = json.loads(entities(*names))
        for item in body_["entities"]:
            name = item["name"]
            item["content"] = blocks_of(("", f"# {name}\nfirst."), ("", "second."))
        return json.dumps(body_)

    def merge(request):
        body_ = json.loads(entities(*names))
        for item in body_["entities"]:
            item["content"] = f"# {item['name']}\nfirst."
        return json.dumps(body_)

    stand = sessions(Door(extraction=answer, merge=merge))
    await stand.run(1, [remember(1, *names), assistant(1)], "t1")
    await stand.close()

    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
    for name in names:
        uri = f"{USER_ROOT}/entities/person/{name}.md"
        assert body(stand.storage, uri) == f"# {name}\nfirst."
    laid = laid_in(stand.storage)
    by_target = {
        file.extra_fields["unclassified"]["intended"]["uri"]: uri for uri, file in laid.items()
    }
    uris = [by_target[f"{USER_ROOT}/entities/person/{name}.md"] for name in names]
    assert [line for line in journal if line[1].startswith(f"{EXTRACTION_LINE}:")] == [
        (
            "WARNING",
            f"{EXTRACTION_LINE}: {len(names)} {NEW_FILE_WORDS}; laid in unclassified: {uris}",
        )
    ]


@pytest.mark.asyncio
async def test_a_merge_setting_aside_a_patch_mended_and_a_new_file_lays_both(
    sessions, merge_journal
):
    def merge(request):
        answer = json.loads(merge_answer(blocks(MISSING, NEW_WORDS)))
        answer["entities"][1]["content"] = blocks_of(("", "# bob\nfirst."), ("", "second."))
        return json.dumps(answer)

    stand = sessions(Door(extraction=first_honest_then(anna_and_bob), merge=merge))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    before = stand.storage.files[ANNA]
    await stand.run(2, [remember(2, "anna", "bob"), assistant(2)], "t2")
    await stand.close()

    assert (await stand.task("t2")).status == TaskStatus.COMPLETED
    assert kinds(stand) == [EXTRACTION, EXTRACTION] + [MERGE] * ATTEMPTS
    assert stand.storage.files[ANNA] == before
    assert body(stand.storage, BOB) == "# bob\nfirst."
    by_reason = laid_by_reason(stand.storage)
    assert sorted(by_reason) == ["new_file", "not_found"]
    uris = by_reason["not_found"] + by_reason["new_file"]
    assert [line for line in merge_journal if line[1].startswith(f"{MERGE_LINE}:")] == [
        (
            "WARNING",
            f"{MERGE_LINE}: 1 {NOT_FOUND_WORDS}; 1 {NEW_FILE_WORDS}; laid in unclassified: {uris}",
        )
    ]


def test_the_words_of_the_line_for_a_patch_of_an_empty_field():
    from openviking.session.memory.piqnyx_write_losses import (
        NEW_FILE,
        SetAsidePatch,
        set_aside_words,
    )

    old = MemoryFile(uri=ANNA, content="# anna", extra_fields={"name": "anna"})
    item = SetAsidePatch(
        operation=ResolvedOperation(
            old_memory_file_content=old, memory_fields={}, memory_type="events", uris=[ANNA]
        ),
        uri=ANNA,
        field="goal",
        value=StrPatch(blocks=[SearchReplaceBlock(search="", replace="talk")]),
        reason=NEW_FILE,
        attempts=None,
        out_of=2,
    )
    assert set_aside_words([item, item]) == (
        "2 patch(es) of an empty field: the write takes the first block alone"
    )
    item.attempts = ATTEMPTS
    assert set_aside_words([item]) == (
        f"1 patch(es) of an empty field after {ATTEMPTS} attempts: the write takes the first "
        "block alone"
    )


# 2. A field that did not land stays in the file as it was when the patch is written for
#    another field: taken out as «no change», the way the model leaves a field it does not send.


def an_event_answer(summary, goal):
    def answer(request):
        body_ = json.loads(honest(request))
        event = an_event(summary)
        event["goal"] = goal
        body_["events"] = [event]
        return json.dumps(body_)

    return answer


@pytest.mark.asyncio
async def test_an_event_whose_summary_never_lands_keeps_it_and_takes_the_new_goal(sessions):
    asked: list = []

    def door(request):
        asked.append(request)
        if len(asked) == 1:
            return an_event_answer("anna was met.", "meet")(request)
        return an_event_answer(blocks(MISSING, NEW_WORDS), "meet again")(request)

    stand = sessions(Door(extraction=door), kind=EventsStand)
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    [event] = [uri for uri in placed(stand.storage) if uri.startswith(EVENT_ROOT)]
    await stand.run(2, [remember(2, "anna"), assistant(2)], "t2")
    await stand.close()

    # The first run, then the second: the main answer, the read of the event it names, and
    # three asks to mend its summary.
    assert kinds(stand) == [EXTRACTION] * (1 + 1 + ATTEMPTS)
    after = MemoryFileUtils.read(stand.storage.files[event], uri=event)
    assert (after.extra_fields["summary"], after.extra_fields["goal"]) == (
        "anna was met.",
        "meet again",
    )
    assert after.content.startswith("# Summary\nanna was met.\n")
    [(uri, file)] = laid_in(stand.storage).items()
    assert NOT_FOUND_FILE.match(file_name(uri))
    assert file.extra_fields["unclassified"]["details"]["field"] == "summary"
    assert file.content.endswith(patch_words(MISSING, NEW_WORDS, "summary"))
    assert (await stand.task("t2")).status == TaskStatus.COMPLETED


IDENTITY = f"{USER_ROOT}/identity.md"


class IdentityStand(SessionStand):
    POLICY = {"memory_types": ["entities", "identity"], "working_memory": {"enabled": False}}


def identity_answer(**fields):
    """An answer of the extraction or of the merge: the agent's identity with `fields`."""

    def answer(request):
        return json.dumps(
            {"entities": [], "identity": [{"name": "Eva", **fields}], "delete_ids": []}
        )

    return answer


def identity_of(storage) -> dict:
    return MemoryFileUtils.read(storage.files[IDENTITY], uri=IDENTITY).extra_fields


@pytest.mark.asyncio
async def test_an_identity_merge_whose_vibe_never_lands_keeps_it_and_takes_the_creature(
    sessions,
):
    stand = sessions(
        Door(
            extraction=identity_answer(page_id=100, creature="AI", vibe="calm"),
            merge=merge_by(
                identity_answer(page_id=1, creature="AI", vibe="calm"),
                identity_answer(page_id=1, creature="robot", vibe=blocks(MISSING, "stormy")),
            ),
        ),
        kind=IdentityStand,
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    assert (identity_of(stand.storage)["creature"], identity_of(stand.storage)["vibe"]) == (
        "AI",
        "calm",
    )
    stand.door.extraction = identity_answer(page_id=100, creature="robot")
    await stand.run(2, [remember(2, "anna"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, MERGE, EXTRACTION] + [MERGE] * ATTEMPTS
    after = identity_of(stand.storage)
    assert (after["creature"], after["vibe"]) == ("robot", "calm")
    [(uri, file)] = laid_in(stand.storage).items()
    mark = file.extra_fields["unclassified"]
    assert (mark["step"], mark["details"]["field"]) == ("слияние памяти", "vibe")
    assert file.content.endswith(patch_words(MISSING, "stormy", "vibe"))
    assert (await stand.task("t2")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_an_identity_extraction_whose_vibe_never_lands_shows_the_merge_no_erased_vibe(
    sessions,
):
    stand = sessions(
        Door(
            extraction=identity_answer(page_id=100, creature="AI", vibe="calm"),
            merge=merge_by(
                identity_answer(page_id=1, creature="AI", vibe="calm"),
                identity_answer(page_id=1, creature="robot"),
            ),
        ),
        kind=IdentityStand,
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    stand.door.extraction = identity_answer(
        page_id=100, creature="robot", vibe=blocks(MISSING, "stormy")
    )
    await stand.run(2, [remember(2, "anna"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, MERGE] + [EXTRACTION] * ATTEMPTS + [MERGE]
    # What the merge is told the patch does: the creature changes; the vibe is not erased.
    patches = stand.door.of(MERGE)[-1].text.split("# Memory File Patches", 1)[1]
    assert "+robot" in patches
    assert not re.search(r"(?m)^    -.*calm", patches)
    after = identity_of(stand.storage)
    assert (after["creature"], after["vibe"]) == ("robot", "calm")
    [(uri, file)] = laid_in(stand.storage).items()
    mark = file.extra_fields["unclassified"]
    assert (mark["step"], mark["details"]["field"]) == ("вытаскивание памяти", "vibe")


def test_a_field_left_unchanged_does_not_keep_a_patch_that_changes_nothing(stands):
    from openviking.session.memory.piqnyx_write_losses import set_patches_aside

    stands(Door())
    schemas = {"events": create_default_registry().get("events")}
    event = f"{EVENT_ROOT}2026/12/01/meeting.md"
    # The file has no goal; the patch of the goal puts back what it searches for.
    old = MemoryFile(
        uri=event,
        content="# Summary\nanna was met.",
        extra_fields={"event_name": "meeting", "summary": "anna was met.", "ranges": "0-1"},
    )
    op = ResolvedOperation(
        old_memory_file_content=old,
        memory_fields={
            "event_name": "meeting",
            "goal": StrPatch(blocks=[SearchReplaceBlock(search="meet", replace="meet")]),
            "summary": None,
            "ranges": "0-1",
        },
        memory_type="events",
        uris=[event],
        page_id=3,
    )
    operations = ResolvedOperations(upsert_operations=[op], delete_file_contents=[], errors=[])
    error = {"uri": event, "page_id": 3, "field": "goal", "search": "meet"}

    # Nothing to lay aside, and nothing left that changes the file: not written.
    assert set_patches_aside(operations, [error], schemas=schemas, attempts=ATTEMPTS) == []
    assert operations.upsert_operations == []


# 3. Two same blocks of a patch the write lays have landed: no asks to mend, the patch is
#    written.


@pytest.mark.asyncio
async def test_two_same_blocks_of_an_extraction_patch_land_without_asks(sessions):
    stand = sessions(
        Door(
            extraction=first_honest_then(patching_blocks(LANDS, LANDS)),
            merge=lambda request: only_anna("# anna\nanna has a cat."),
        )
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [remember(2, "anna"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, EXTRACTION, MERGE]
    assert stand.door.requests[1].text.count(MEND) == 0
    assert body(stand.storage, ANNA) == "# anna\nanna has a cat."
    assert everything_laid(stand.storage) == []


@pytest.mark.asyncio
async def test_two_same_blocks_of_a_merge_patch_land_without_asks(sessions):
    stand = sessions(
        Door(
            extraction=first_honest_then(anna_and_bob),
            merge=merging(blocks_of(LANDS, LANDS)),
        )
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [remember(2, "anna", "bob"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, EXTRACTION, MERGE]
    assert stand.door.requests[-1].text.count(MEND) == 0
    assert body(stand.storage, ANNA) == "# anna\nanna has a cat."
    assert BOB in placed(stand.storage)
    assert everything_laid(stand.storage) == []


@pytest.mark.asyncio
async def test_a_new_file_of_two_same_blocks_lays_nothing_aside(sessions):
    def answer(request):
        body_ = json.loads(honest(request))
        body_["entities"][0]["content"] = blocks_of(("", "# anna\nfirst."), ("", "# anna\nfirst."))
        return json.dumps(body_)

    stand = sessions(Door(extraction=answer))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION]
    assert body(stand.storage, ANNA) == "# anna\nfirst."
    assert everything_laid(stand.storage) == []


@pytest.mark.asyncio
async def test_two_same_blocks_that_do_not_land_are_mended_and_laid_as_before(sessions):
    stand = sessions(Door(extraction=first_honest_then(patching_blocks(DOES_NOT, DOES_NOT))))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    before = stand.storage.files[ANNA]
    await stand.run(2, [remember(2, "anna"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] + [EXTRACTION] * ATTEMPTS
    assert stand.storage.files[ANNA] == before
    [(uri, file)] = laid_in(stand.storage).items()
    assert file.extra_fields["unclassified"]["why"] == NOT_FOUND_WHY
    assert file.content.endswith(
        f"\n\nПоле content, правка «найди и замени»:\nНайти:\n{MISSING}\nЗаменить на:\n"
        f"anna likes tea.\n\nНайти:\n{MISSING}\nЗаменить на:\nanna likes tea."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "other",
    [("anna was spoken of.", "anna likes tea."), (MISSING, "anna has a cat.")],
    ids=["the same search", "the same replace"],
)
async def test_two_blocks_alike_in_one_half_only_are_not_the_same(sessions, other):
    # The second block does not land; it shares only its search, or only its replace, with the
    # first: not a copy of it -- mended and laid as before.
    stand = sessions(
        Door(
            extraction=first_honest_then(patching_blocks(LANDS, other)),
            merge=lambda request: only_anna("# anna\nanna has a cat."),
        )
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [remember(2, "anna"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] + [EXTRACTION] * ATTEMPTS + [MERGE]
    [(uri, file)] = laid_in(stand.storage).items()
    assert file.extra_fields["unclassified"]["why"] == PART_WHY
    assert file.content.endswith(f"\n\n{patch_words(*other)}")


# 4. A delete of a file whose patch of the same answer was taken out whole is not done: the old
#    file stays, the patch lies in «unclassified», and so does a record of the delete.


@pytest.mark.asyncio
async def test_an_extraction_delete_of_a_file_whose_new_patch_never_lands_is_held_back(
    sessions, journal
):
    def answer(request):
        return json.dumps(
            {
                "entities": [
                    {
                        "page_id": 100,
                        "category": "person",
                        "name": "anna",
                        "content": blocks(MISSING, NEW_WORDS),
                    }
                ],
                "delete_ids": [
                    {"delete_page_id": page_of(request, "anna"), "replacement_page_id": None},
                    {"delete_page_id": page_of(request, "bob"), "replacement_page_id": None},
                ],
            }
        )

    stand = sessions(Door(extraction=first_honest_then(answer)))
    await stand.run(1, [remember(1, "anna", "bob"), assistant(1)], "t1")
    before = stand.storage.files[ANNA]
    await stand.run(2, [remember(2, "anna", "bob"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, MERGE] + [EXTRACTION] * ATTEMPTS
    # anna stays as it was; the delete of bob, which nothing replaced, goes as it went.
    assert stand.storage.files[ANNA] == before
    assert BOB not in stand.storage.files
    assert [item["uri"] for item in diff(stand.storage, archive(2))["deletes"]] == [BOB]
    by_reason = laid_by_reason(stand.storage)
    [patch] = by_reason["not_found"]
    [record] = by_reason[None]
    assert WRITE_FILE.match(file_name(record))
    held = laid_in(stand.storage)[record]
    assert held.content == (
        f"Неразобранное. Шаг: вытаскивание памяти. Что не удалось: {HELD_WHY}.\n{FROM_2}\n"
        f"Задумано: удаление файла entities, {ANNA}.\n\n"
        f"Предлагалось удалить {ANNA}; файл оставлен на месте."
    )
    assert held.extra_fields["unclassified"]["intended"]["action"] == "delete"
    adds = [add[0] for add in diff_adds(stand.storage, archive(2))]
    assert patch in adds and record in adds
    assert (await stand.task("t2")).status == TaskStatus.COMPLETED
    assert [line for line in journal if line[1].startswith(f"{EXTRACTION_LINE}:")] == [
        (
            "WARNING",
            f"{EXTRACTION_LINE}: 1 {NOT_FOUND_WORDS}; 1 {HELD_WORDS}; laid in unclassified: "
            f"{[patch, record]}",
        )
    ]


@pytest.mark.asyncio
async def test_a_merge_delete_of_a_file_whose_new_patch_never_lands_is_held_back(
    sessions, merge_journal
):
    def merge(request):
        return json.dumps(
            {
                "entities": [
                    {
                        "page_id": 100,
                        "category": "person",
                        "name": "anna",
                        "content": blocks(MISSING, NEW_WORDS),
                    },
                    {"page_id": 101, "category": "person", "name": "bob", "content": "# bob\nbob."},
                ],
                "delete_ids": [{"delete_page_id": 1, "replacement_page_id": None}],
            }
        )

    stand = sessions(Door(extraction=first_honest_then(anna_and_bob), merge=merge))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    before = stand.storage.files[ANNA]
    await stand.run(2, [remember(2, "anna", "bob"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, EXTRACTION] + [MERGE] * ATTEMPTS
    assert stand.storage.files[ANNA] == before
    assert body(stand.storage, BOB) == "# bob\nbob."
    assert diff(stand.storage, archive(2))["deletes"] == []
    by_reason = laid_by_reason(stand.storage)
    [patch] = by_reason["not_found"]
    [record] = by_reason[None]
    held = laid_in(stand.storage)[record]
    assert held.content == (
        f"Неразобранное. Шаг: слияние памяти. Что не удалось: {HELD_WHY}.\n{FROM_2}\n"
        f"Задумано: удаление файла entities, {ANNA}.\n\n"
        f"Предлагалось удалить {ANNA}; файл оставлен на месте."
    )
    assert (await stand.task("t2")).status == TaskStatus.COMPLETED
    assert [line for line in merge_journal if line[1].startswith(f"{MERGE_LINE}:")] == [
        (
            "WARNING",
            f"{MERGE_LINE}: 1 {NOT_FOUND_WORDS}; 1 {HELD_WORDS}; laid in unclassified: "
            f"{[patch, record]}",
        )
    ]


@pytest.mark.asyncio
async def test_a_delete_of_a_file_whose_patch_changes_nothing_is_held_back_quietly(
    sessions, journal
):
    def answer(request):
        return json.dumps(
            {
                "entities": [
                    {
                        "page_id": 100,
                        "category": "person",
                        "name": "anna",
                        "content": blocks("anna was spoken of.", "anna was spoken of."),
                    }
                ],
                "delete_ids": [
                    {"delete_page_id": page_of(request, "anna"), "replacement_page_id": None}
                ],
            }
        )

    stand = sessions(Door(extraction=first_honest_then(answer)))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    before = stand.storage.files[ANNA]
    await stand.run(2, [remember(2, "anna"), assistant(2)], "t2")
    await stand.close()

    # As on the base, where the patch was written for nothing and upstream's guard held the
    # delete: the file stays; there is nothing to lose, nothing is laid.
    assert kinds(stand) == [EXTRACTION] + [EXTRACTION] * ATTEMPTS
    assert stand.storage.files[ANNA] == before
    assert diff(stand.storage, archive(2))["deletes"] == []
    assert everything_laid(stand.storage) == []
    assert [line for line in journal if line[1].startswith(f"{EXTRACTION_LINE}:")] == []
    assert (await stand.task("t2")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_a_merge_delete_of_a_file_whose_patch_changes_nothing_is_held_back_quietly(
    sessions, merge_journal
):
    def merge(request):
        return json.dumps(
            {
                "entities": [
                    {
                        "page_id": 100,
                        "category": "person",
                        "name": "anna",
                        "content": blocks("anna was spoken of.", "anna was spoken of."),
                    },
                    {"page_id": 101, "category": "person", "name": "bob", "content": "# bob\nbob."},
                ],
                "delete_ids": [{"delete_page_id": 1, "replacement_page_id": None}],
            }
        )

    stand = sessions(Door(extraction=first_honest_then(anna_and_bob), merge=merge))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    before = stand.storage.files[ANNA]
    await stand.run(2, [remember(2, "anna", "bob"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, EXTRACTION] + [MERGE] * ATTEMPTS
    assert stand.storage.files[ANNA] == before
    assert body(stand.storage, BOB) == "# bob\nbob."
    assert diff(stand.storage, archive(2))["deletes"] == []
    # (Changed 06.12 by the third reviewer: the extraction's text of anna -- «anna likes tea.»
    # -- went nowhere, the merge's patch giving its text back and taken out whole. It lies in
    # «unclassified» now; the delete is held back as before.)
    [(uri, file)] = laid_in(stand.storage).items()
    assert "anna likes tea." in file.content
    assert file.extra_fields["unclassified"]["why"] == (
        "правку слияния этого адреса цикл вынул целиком; текст правки вытаскивания в файл не лёг"
    )
    assert [line for line in merge_journal if line[1].startswith(f"{MERGE_LINE}:")] == []
    assert (await stand.task("t2")).status == TaskStatus.COMPLETED


def _anna_and_a_delete(stands, *other_patches):
    from openviking.session.memory.piqnyx_write_losses import set_patches_aside

    stands(Door())
    schemas = {"entities": create_default_registry().get("entities")}
    old = MemoryFile(
        uri=ANNA,
        memory_type="entities",
        content="# anna\nanna was spoken of.",
        extra_fields={"category": "person", "name": "anna"},
    )
    taken = ResolvedOperation(
        old_memory_file_content=old,
        memory_fields={
            "category": "person",
            "name": "anna",
            "content": StrPatch(blocks=[SearchReplaceBlock(search=MISSING, replace=NEW_WORDS)]),
        },
        memory_type="entities",
        uris=[ANNA],
        page_id=1,
    )
    operations = ResolvedOperations(
        upsert_operations=[taken, *other_patches],
        delete_file_contents=[old],
        errors=[],
        delete_replacements={ANNA: BOB},
    )
    error = {"uri": ANNA, "page_id": 1, "field": "content", "search": MISSING}
    aside = set_patches_aside(operations, [error], schemas=schemas, attempts=ATTEMPTS)
    return operations, aside, old


def test_a_held_delete_leaves_the_operations_and_its_replacement_with_it(stands):
    from openviking.session.memory.piqnyx_write_losses import HeldDelete, SetAsidePatch

    operations, aside, old = _anna_and_a_delete(stands)

    assert operations.upsert_operations == []
    assert operations.delete_file_contents == []
    assert operations.delete_replacements == {}
    assert [type(item) for item in aside] == [SetAsidePatch, HeldDelete]
    assert (aside[1].uri, aside[1].file is old, aside[1].replacement_laid_aside) == (
        ANNA,
        True,
        True,
    )


def test_a_delete_of_an_address_another_patch_still_writes_is_left_to_upstreams_guard(stands):
    from openviking.session.memory.piqnyx_write_losses import SetAsidePatch

    other = ResolvedOperation(
        memory_fields={"category": "person", "name": "anna", "content": "# anna\nanna anew."},
        memory_type="entities",
        uris=[ANNA.upper().replace("VIKING://", "viking://")],
        page_id=100,
    )
    operations, aside, old = _anna_and_a_delete(stands, other)

    assert operations.upsert_operations == [other]
    assert operations.delete_file_contents == [old]
    assert operations.delete_replacements == {ANNA: BOB}
    assert [type(item) for item in aside] == [SetAsidePatch]


def test_two_patches_of_one_page_that_never_land_are_each_set_aside(stands):
    # A field left «no change» stays in its patch (None): the error of the second patch of the
    # same page is still matched with the second patch, as when the field was taken out.
    from openviking.session.memory.piqnyx_write_losses import set_patches_aside

    stands(Door())
    schemas = {"entities": create_default_registry().get("entities")}
    old = MemoryFile(
        uri=ANNA,
        content="# anna\nanna was spoken of.",
        extra_fields={"category": "person", "name": "anna"},
    )

    def patch(replace):
        return ResolvedOperation(
            old_memory_file_content=old,
            memory_fields={
                "category": "person",
                "name": "anna",
                "content": StrPatch(blocks=[SearchReplaceBlock(search=MISSING, replace=replace)]),
            },
            memory_type="entities",
            uris=[ANNA],
            page_id=1,
        )

    operations = ResolvedOperations(
        upsert_operations=[patch(NEW_WORDS), patch("anna likes tea.")],
        delete_file_contents=[],
        errors=[],
    )
    error = {"uri": ANNA, "page_id": 1, "field": "content", "search": MISSING}
    aside = set_patches_aside(operations, [error, dict(error)], schemas=schemas, attempts=ATTEMPTS)

    assert [item.value.blocks[0].replace for item in aside] == [NEW_WORDS, "anna likes tea."]
    assert operations.upsert_operations == []


# Кусок 4, три дыры из раздела 7 (06.12).

# 1. A patch that still changes its file after a field of it was set aside -- by any field, a
#    sum among them -- is written; the field set aside stays as it was.

SKILL = f"{USER_ROOT}/skills/cook.md"


class SkillsStand(SessionStand):
    POLICY = {"memory_types": ["entities", "skills"], "working_memory": {"enabled": False}}


def skill_answer(**fields):
    """An answer of the extraction or of the merge: the skill cook with `fields`."""

    def answer(request):
        return json.dumps(
            {"entities": [], "skills": [{"skill_name": "cook", **fields}], "delete_ids": []}
        )

    return answer


def skill_of(storage) -> dict:
    return MemoryFileUtils.read(storage.files[SKILL], uri=SKILL).extra_fields


@pytest.mark.asyncio
async def test_an_extraction_patch_of_a_skill_keeps_its_count_when_a_field_never_lands(sessions):
    stand = sessions(
        Door(
            extraction=skill_answer(page_id=100, total_executions=3, best_for="soup"),
            merge=skill_answer(page_id=100, total_executions=1),
        ),
        kind=SkillsStand,
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    assert (skill_of(stand.storage)["total_executions"], skill_of(stand.storage)["best_for"]) == (
        3,
        "soup",
    )
    stand.door.extraction = skill_answer(
        page_id=100, total_executions=1, best_for=blocks(MISSING, "stew")
    )
    await stand.run(2, [remember(2, "anna"), assistant(2)], "t2")
    await stand.close()

    # The patch is mended three times, its best_for set aside; it still adds to the count, so
    # it goes on to the merge and is written.
    assert kinds(stand) == [EXTRACTION] + [EXTRACTION] * ATTEMPTS + [MERGE]
    after = skill_of(stand.storage)
    assert (after["total_executions"], after["best_for"]) == (4, "soup")
    [(uri, file)] = laid_in(stand.storage).items()
    assert file.extra_fields["unclassified"]["details"]["field"] == "best_for"
    assert (await stand.task("t2")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_a_merge_patch_of_a_skill_keeps_its_count_when_a_field_never_lands(sessions):
    stand = sessions(
        Door(
            extraction=skill_answer(page_id=100, total_executions=3, best_for="soup"),
            merge=skill_answer(page_id=100, total_executions=1, best_for=blocks(MISSING, "stew")),
        ),
        kind=SkillsStand,
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    stand.door.extraction = skill_answer(page_id=100, total_executions=1)
    await stand.run(2, [remember(2, "anna"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, EXTRACTION] + [MERGE] * ATTEMPTS
    after = skill_of(stand.storage)
    assert (after["total_executions"], after["best_for"]) == (4, "soup")
    [(uri, file)] = laid_in(stand.storage).items()
    mark = file.extra_fields["unclassified"]
    assert (mark["step"], mark["details"]["field"]) == ("слияние памяти", "best_for")
    assert (await stand.task("t2")).status == TaskStatus.COMPLETED


# 2. A delete of an address whose patch failed on the write in the same batch is not done when
#    our path gives the collector: the file stays, the patch and a record of the delete lie in
#    «unclassified». Without the collector -- as before.


@pytest.mark.asyncio
async def test_a_delete_of_a_file_whose_patch_fails_on_the_write_is_held_back(
    sessions, merge_journal
):
    def fail_then_answer(request):
        armed["on"] = True
        return json.dumps(
            {
                "entities": [
                    {
                        "page_id": 100,
                        "category": "person",
                        "name": "anna",
                        "content": "# anna\nnew.",
                    },
                    {"page_id": 101, "category": "person", "name": "bob", "content": "# bob\nbob."},
                ],
                "delete_ids": [{"delete_page_id": 1, "replacement_page_id": None}],
            }
        )

    stand = sessions(Door(extraction=first_honest_then(anna_and_bob), merge=fail_then_answer))
    armed = failing_writes(stand.storage, lambda uri: uri == ANNA)
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    before = stand.storage.files[ANNA]
    await stand.run(2, [remember(2, "anna", "bob"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, EXTRACTION, MERGE]
    assert stand.storage.files[ANNA] == before
    assert BOB in placed(stand.storage)
    assert diff(stand.storage, archive(2))["deletes"] == []
    laid = laid_in(stand.storage)
    [record] = [
        uri
        for uri, file in laid.items()
        if file.extra_fields["unclassified"]["intended"]["action"] == "delete"
    ]
    assert laid[record].content == (
        f"Неразобранное. Шаг: запись памяти. Что не удалось: {HELD_WHY}.\n{FROM_2}\n"
        f"Задумано: удаление файла entities, {ANNA}.\n\n"
        f"Предлагалось удалить {ANNA}; файл оставлен на месте."
    )
    assert len(laid) == 2
    assert (await stand.task("t2")).status == TaskStatus.COMPLETED
    assert (
        f"{WRITE_LINE}: the delete of {ANNA} did not land ({HELD_WHY}); laid in unclassified: "
        in ("\n".join(line[1] for line in merge_journal))
    )


@pytest.mark.asyncio
async def test_the_collector_holds_a_delete_whose_replacement_failed_and_nothing_else(
    monkeypatch, tmp_path
):
    async def write(place, collector):
        place.mkdir()
        stand = _write_stand(monkeypatch, place)
        failing_writes(stand.storage, lambda uri: uri == ANNA)["on"] = True
        anna = MemoryFileUtils.read(stand.storage.files[ANNA], uri=ANNA)
        anna.memory_type = "entities"
        carl = MemoryFileUtils.read(stand.storage.files[CARL], uri=CARL)
        carl.memory_type = "entities"
        operations = ResolvedOperations(
            upsert_operations=[
                ResolvedOperation(
                    memory_fields={"category": "person", "name": "anna", "content": "# anna"},
                    memory_type="entities",
                    uris=[ANNA],
                )
            ],
            delete_file_contents=[anna, carl],
            errors=[],
        )
        kwargs = {} if collector is None else {"write_failures": collector}
        result = await MemoryUpdater(registry=create_default_registry(), **kwargs).apply_operations(
            operations, stand.ctx, extract_context=ExtractContext([])
        )
        OpenVikingConfigSingleton.reset_instance()
        return stand, result

    plain_stand, plain = await write(tmp_path / "plain", None)
    collector: list = []
    told_stand, told = await write(tmp_path / "told", collector)

    # Without the collector, as before: anna's patch fails and anna is deleted; carl, whom no
    # patch replaced, is deleted both ways.
    assert ANNA not in plain_stand.storage.files and plain.deleted_uris == [ANNA, CARL]
    assert ANNA in told_stand.storage.files and told.deleted_uris == [CARL]
    assert CARL not in told_stand.storage.files
    assert [(entry["what"], entry.get("uri")) for entry in collector] == [
        ("operation", None),
        ("delete_skipped", ANNA),
    ]
    assert collector[1]["because"] == "replacement_set_aside"
    assert collector[1]["file"].uri == ANNA


# 3. A merge answer silent of some of its group's patches: those that change the memory lie in
#    «unclassified», without asking again, marked so.

SILENT_WHY = "в ответе слияния нет адреса этой правки; возможно, она сведена в другой файл"


@pytest.mark.asyncio
async def test_a_patch_the_merge_answer_is_silent_of_is_laid_aside(sessions, merge_journal):
    stand = sessions(
        Door(
            extraction=first_honest_then(anna_and_bob),
            merge=lambda request: only_anna("# anna\nanna likes tea."),
        )
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [remember(2, "anna", "bob"), assistant(2)], "t2")
    await stand.close()

    # Asked once; anna is written as the answer says; bob, of whom it said nothing, is laid.
    assert kinds(stand) == [EXTRACTION, EXTRACTION, MERGE]
    assert body(stand.storage, ANNA) == "# anna\nanna likes tea."
    assert BOB not in stand.storage.files
    [(uri, file)] = laid_in(stand.storage).items()
    mark = file.extra_fields["unclassified"]
    assert (mark["kind"], mark["step"], mark["why"]) == (
        "memory_merge",
        "слияние памяти",
        SILENT_WHY,
    )
    assert (mark["intended"]["uri"], mark["intended"]["action"]) == (BOB, "write")
    assert mark["details"]["answer"] == "address not named"
    assert file.content == (
        f"Неразобранное. Шаг: слияние памяти. Что не удалось: {SILENT_WHY}.\n{FROM_2}\n"
        f"Задумано: новый файл entities, {BOB}.\n\n# bob\nbob was spoken of."
    )
    assert (uri, "unclassified") in diff_adds(stand.storage, archive(2))
    assert (await stand.task("t2")).status == TaskStatus.COMPLETED
    assert [line[1] for line in merge_journal if "names no address" in line[1]] == [
        "[streaming_memory_updater] the merge answer names no address of 1 patch(es) that change "
        f"the memory, perhaps merged into another file; laid in unclassified: {[uri]}"
    ]


@pytest.mark.asyncio
async def test_a_delete_the_merge_answer_is_silent_of_is_laid_on_record(sessions):
    # Two new files and a delete: a group the model merges (one new file alone goes past it).
    def answer(request):
        body_ = json.loads(entities("bob", "carl"))
        body_["delete_ids"] = [
            {"delete_page_id": page_of(request, "anna"), "replacement_page_id": None}
        ]
        return json.dumps(body_)

    def merge(request):
        return json.dumps(
            {
                "entities": [
                    {"page_id": 100, "category": "person", "name": "bob", "content": "# bob\nbob."},
                    {"page_id": 101, "category": "person", "name": "carl", "content": "# carl"},
                ],
                "delete_ids": [],
            }
        )

    stand = sessions(Door(extraction=first_honest_then(answer), merge=merge))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    before = stand.storage.files[ANNA]
    await stand.run(2, [remember(2, "anna", "bob"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, EXTRACTION, MERGE]
    assert stand.storage.files[ANNA] == before
    [(uri, file)] = laid_in(stand.storage).items()
    assert file.extra_fields["unclassified"]["why"] == SILENT_WHY
    assert file.content.endswith(f"Предлагалось удалить {ANNA}; файл оставлен на месте.")


@pytest.mark.asyncio
async def test_a_patch_that_changes_nothing_the_merge_answer_is_silent_of_is_not_laid(sessions):
    def answer(request):
        body_ = json.loads(entities("anna", "bob"))
        body_["entities"][0]["content"] = "# anna\nanna was spoken of."
        return json.dumps(body_)

    stand = sessions(
        Door(
            extraction=first_honest_then(answer),
            merge=lambda request: json.dumps(
                {
                    "entities": [
                        {"page_id": 100, "category": "person", "name": "bob", "content": "# bob"}
                    ],
                    "delete_ids": [],
                }
            ),
        )
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [remember(2, "anna", "bob"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, EXTRACTION, MERGE]
    assert body(stand.storage, BOB) == "# bob"
    assert everything_laid(stand.storage) == []


# PLAN-razliv (разлив 1, 11.12): the merge gives a new file a name of its own -- upstream sends
# several new files through the merge to even their names out (`classify_memory_merge_mode`).
# Only the name changed, the rest word for word: the same patch, not a silent one. Before, the
# patch was laid in «unclassified» beside the file (a copy), and a link to it was lost.

BOBBY = f"{USER_ROOT}/entities/person/bobby.md"


def bob_and_carl(request) -> str:
    """The second extraction: two new files, bob and carl."""
    return entities("bob", "carl")


def bob_and_carl_linked(request) -> str:
    """The second extraction: bob and carl, and a link from bob to carl."""
    body_ = json.loads(entities("bob", "carl"))
    body_["links"] = [
        {
            "f": 100,
            "t": 101,
            "link_type": "related_to",
            "weight": 0.9,
            "match_text": None,
            "description": "bob knows carl",
        }
    ]
    return json.dumps(body_)


def bob_renamed(bob_content="# bob\nbob was spoken of."):
    """The merge's answer: bob under the name bobby, carl as he was."""

    def answer(request) -> str:
        return json.dumps(
            {
                "entities": [
                    {"page_id": 100, "category": "person", "name": "bobby", "content": bob_content},
                    {
                        "page_id": 101,
                        "category": "person",
                        "name": "carl",
                        "content": "# carl\ncarl was spoken of.",
                    },
                ],
                "delete_ids": [],
            }
        )

    return answer


def with_links() -> None:
    """The stand's config with the links between memories on, as the server has them."""
    path = os.environ["OPENVIKING_CONFIG_FILE"]
    with open(path) as file:
        config = json.load(file)
    config.setdefault("memory", {})["link_enabled"] = True
    with open(path, "w") as file:
        json.dump(config, file)
    OpenVikingConfigSingleton.reset_instance()


@pytest.mark.asyncio
async def test_a_new_file_the_merge_only_renamed_is_not_laid_aside(sessions, merge_journal):
    stand = sessions(Door(extraction=first_honest_then(bob_and_carl), merge=bob_renamed()))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [remember(2, "bob", "carl"), assistant(2)], "t2")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, EXTRACTION, MERGE]
    # The merge's name stays; the file is bob's, written once.
    assert body(stand.storage, BOBBY) == "# bob\nbob was spoken of."
    assert BOB not in stand.storage.files
    assert everything_laid(stand.storage) == []
    assert (BOBBY, "entities") in diff_adds(stand.storage, archive(2))
    assert not [line for line in merge_journal if "names no address" in line[1]]
    assert (await stand.task("t2")).status == TaskStatus.COMPLETED


def bob_kept(request) -> str:
    """The merge's answer: bob and carl as the extraction gave them."""
    return entities("bob", "carl")


@pytest.mark.asyncio
async def test_a_link_between_new_files_the_merge_keeps_is_written(sessions):
    # The stand's guard: with the links on, a link between two new files lands on bob.
    stand = sessions(Door(extraction=first_honest_then(bob_and_carl_linked), merge=bob_kept))
    with_links()
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [remember(2, "bob", "carl"), assistant(2)], "t2")
    await stand.close()

    bob = MemoryFileUtils.read(stand.storage.files[BOB], uri=BOB)
    assert [(link["to_uri"], link["link_type"]) for link in bob.links or []] == [
        (CARL, "related_to")
    ]


@pytest.mark.asyncio
async def test_a_link_to_a_new_file_the_merge_only_renamed_is_kept(sessions):
    stand = sessions(Door(extraction=first_honest_then(bob_and_carl_linked), merge=bob_renamed()))
    with_links()
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [remember(2, "bob", "carl"), assistant(2)], "t2")
    await stand.close()

    bobby = MemoryFileUtils.read(stand.storage.files[BOBBY], uri=BOBBY)
    assert [(link["to_uri"], link["link_type"]) for link in bobby.links or []] == [
        (CARL, "related_to")
    ]


def test_the_renames_of_each_memory_type_reach_the_links_of_the_whole_request():
    # A request's memory types merge apart and their results are put together before its links
    # are written: a link from one type's file to another type's renamed file follows it.
    def result_of(renamed):
        return StreamingMemoryUpdateResult(
            operations=ResolvedOperations(
                upsert_operations=[], delete_file_contents=[], errors=[], piqnyx_renamed=renamed
            ),
            apply_result=MemoryUpdateResult(),
            request_count=1,
        )

    combined = combine_streaming_memory_results(
        result_of({BOB: BOBBY}), result_of({CARL: f"{USER_ROOT}/entities/person/karl.md"})
    )
    assert combined.operations.piqnyx_renamed == {
        BOB: BOBBY,
        CARL: f"{USER_ROOT}/entities/person/karl.md",
    }


@pytest.mark.asyncio
async def test_a_new_file_the_merge_renamed_and_reworded_is_laid_aside_as_before(sessions):
    stand = sessions(
        Door(
            extraction=first_honest_then(bob_and_carl),
            merge=bob_renamed("# bobby\nbobby, as the merge words him."),
        )
    )
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.run(2, [remember(2, "bob", "carl"), assistant(2)], "t2")
    await stand.close()

    # Not only the name changed: not known for the same patch -- laid aside, as before.
    assert body(stand.storage, BOBBY) == "# bobby\nbobby, as the merge words him."
    [(uri, file)] = laid_in(stand.storage).items()
    mark = file.extra_fields["unclassified"]
    assert (mark["why"], mark["intended"]["uri"]) == (SILENT_WHY, BOB)


# Кусок 4, правки по общему проверяющему (06.12): «нет адреса» судится по адресам, которые ответу
# поставила группа (`enforce_merge_group_peer_id`), -- у группы собеседника тоже.


def _self_and_peer(request) -> str:
    answer = json.loads(entities("anna", "boris", "vera", "gleb"))
    for item in answer["entities"][2:]:
        item["peer_id"] = "main"
    return json.dumps(answer)


def _merge_by_names(request) -> str:
    """An honest merge: the entities it is shown, worded its own way, no `peer_id` in them."""
    answer = json.loads(entities(*request.names))
    for item in answer["entities"]:
        item["content"] = item["content"] + " Merged wording."
    return json.dumps(answer)


@pytest.mark.asyncio
async def test_a_peer_groups_merge_answer_without_peer_id_names_its_addresses(stands):
    stand = stands(Door(extraction=_self_and_peer, merge=_merge_by_names))
    await stand.compressor.extract_long_term_memories(
        messages=[remember(1, "anna", "boris", "vera", "gleb"), assistant(1)],
        ctx=stand.ctx,
        session_id="s1",
        strict_extract_errors=True,
        archive_uri=archive(1),
        allowed_memory_types={"entities"},
        agent_evolution_enabled=False,
        allowed_peer_ids={"main"},
    )
    await stand.close()

    # Two groups, each merged once: the user's own and the peer's.
    assert kinds(stand) == [EXTRACTION, MERGE, MERGE]
    written = {uri.rsplit("/", 1)[-1]: uri for uri in placed(stand.storage)}
    assert sorted(written) == ["anna.md", "boris.md", "gleb.md", "vera.md"]
    assert "/peers/main/" in written["vera.md"] and "/peers/main/" in written["gleb.md"]
    assert "Merged wording." in body(stand.storage, written["vera.md"])
    assert everything_laid(stand.storage) == []
