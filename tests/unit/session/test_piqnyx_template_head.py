# piqnyx: the header a memory template draws above the text is not copied anew on every write
# (PLAN-forma, «Заголовки шаблона»).
# SPDX-License-Identifier: AGPL-3.0
"""A kind whose `content_template` draws text above `{{ content }}` (the diary's date, the
title and frequency of a complaint) got one more copy of it on every write: the read put the
whole body, header and all, into the field `content`, the patch was laid on it, and the write
drew the template over it once more. The model writing the date into the text itself made the
first copy. Vit's decision of 06.12 (variant 2): after the patch is laid, the write and its
preview take off the top every block that is exactly the header the template draws now -- with
the fields of the new file or of the old one -- as many as stand there, and the same at the
bottom for the text the template draws below; nothing else is touched.

Everything runs on the stand: the real session, compressor, extraction and merge loops,
batcher and write; the storage and the door are the stand's; the kinds come from a folder of
own templates, as on the server.
"""

from __future__ import annotations

import json
import re

import pytest
import yaml
from piqnyx_memory_stand import MERGE, Door, SessionStand, honest

# `openviking.session` as the first import of the package fails on a circular import (PIQNYX.md).
from openviking import AsyncOpenViking  # noqa: F401
from openviking.message import Message, TextPart
from openviking.service.task_tracker import TaskStatus
from openviking.session.memory.dataclass import MemoryFile, ResolvedOperation
from openviking.session.memory.memory_type_registry import MemoryTypeRegistry
from openviking.session.memory.memory_updater import ExtractContext
from openviking.session.memory.streaming_memory_updater import classify_memory_merge_mode
from openviking.session.memory.utils.memory_file_utils import MemoryFileUtils
from openviking_cli.utils.config.open_viking_config import OpenVikingConfigSingleton

ROOT = "viking://user/default/memories"
DIARY = f"{ROOT}/diary/2026/12/04.md"
HEAD = "# 2026-12-04 (Friday)"
NOISE = f"{ROOT}/complaints/noise.md"
NOTE = f"{ROOT}/notes/walk.md"
ANNA = f"{ROOT}/entities/person/anna.md"
TAIL = "— конец записи —"

DIARY_YAML = """memory_type: diary
description: One file a day, what the day was.
directory: "viking://user/{{ user_space }}/memories/diary"
filename_template: "{{ extract_context.get_year(ranges) }}/{{ extract_context.get_month(ranges) }}/{{ extract_context.get_day(ranges) }}.md"
content_template: |
  # {{ extract_context.get_first_message_time_with_weekday_from_ranges(ranges|default(''))|default('N/A') }}

  {{ content }}
fields:
  - name: content
    type: string
    description: What the day was.
    merge_op: patch
  - name: ranges
    type: string
    description: Message index ranges.
    merge_op: immutable
"""

COMPLAINTS_YAML = """memory_type: complaints
description: What the user complains of.
directory: "viking://user/{{ user_space }}/memories/complaints"
filename_template: "{{ subject }}.md"
content_template: |
  # {{ title|default(subject, true) }}

  **Частота:** {{ frequency }}

  {{ content }}
fields:
  - name: subject
    type: string
    description: Short name of the complaint.
    merge_op: immutable
  - name: title
    type: string
    description: Title.
    merge_op: replace
  - name: frequency
    type: string
    description: How often.
    merge_op: replace
  - name: content
    type: string
    description: The complaint.
    merge_op: patch
"""

# Text below `{{ content }}`: none of the server's templates has it, the fix holds for it too.
NOTES_YAML = """memory_type: notes
description: Notes with a closing line.
directory: "viking://user/{{ user_space }}/memories/notes"
filename_template: "{{ topic }}.md"
content_template: |
  {{ content }}

  — конец записи —
fields:
  - name: topic
    type: string
    description: Topic.
    merge_op: immutable
  - name: content
    type: string
    description: The note.
    merge_op: patch
"""


class TemplateStand(SessionStand):
    POLICY = {
        "memory_types": ["entities", "diary", "complaints", "notes"],
        "working_memory": {"enabled": False},
    }

    def __init__(self, monkeypatch, tmp_path, *, door):
        super().__init__(monkeypatch, tmp_path, door=door)
        templates = tmp_path / "templates"
        templates.mkdir()
        (templates / "diary.yaml").write_text(DIARY_YAML, encoding="utf-8")
        (templates / "complaints.yaml").write_text(COMPLAINTS_YAML, encoding="utf-8")
        (templates / "notes.yaml").write_text(NOTES_YAML, encoding="utf-8")
        config_path = tmp_path / "ov.conf"
        config = json.loads(config_path.read_text())
        config["memory"] = {**config.get("memory", {}), "custom_templates_dir": str(templates)}
        config_path.write_text(json.dumps(config))
        OpenVikingConfigSingleton.reset_instance()


@pytest.fixture
def stands(monkeypatch, tmp_path):
    def make(door):
        return TemplateStand(monkeypatch, tmp_path, door=door)

    yield make
    OpenVikingConfigSingleton.reset_instance()


def said(i, text, at="2026-12-04T10:00:00"):
    return [
        Message(id=f"u{i}", role="user", parts=[TextPart(text)], created_at=at),
        Message(id=f"a{i}", role="assistant", parts=[TextPart("ok")], created_at=at),
    ]


def answer(**kinds):
    """An answer of the extraction or of the merge: these items of these kinds."""
    return json.dumps({**kinds, "delete_ids": []})


def blocks(search, replace):
    return {"blocks": [{"search": search, "replace": replace}]}


def page_of(request, uri) -> int:
    """The page_id the request shows the file at `uri` under (its read result)."""
    for message in request.messages:
        words = str(message.get("content") or "")
        if f'"uri": "{uri}"' in words:
            return int(re.search(r'"page_id": (\d+)', words).group(1))
    raise AssertionError(f"the request does not show {uri}")


def in_turn(*answers):
    """A door answering as given, the last answer for ever after."""
    asked: list = []

    def given(request):
        asked.append(request)
        return answers[min(len(asked) - 1, len(answers) - 1)](request)

    return given


def body(storage, uri):
    return MemoryFileUtils.read(storage.files[uri], uri=uri).content


def stored(uri, content, **fields) -> str:
    """A file as the write lays it, its body given as it is."""
    return MemoryFileUtils.write(MemoryFile(uri=uri, content=content, extra_fields=fields))


def diary(content, ranges="0-1"):
    return lambda request: answer(diary=[{"page_id": 100, "content": content, "ranges": ranges}])


def diary_merge(content, ranges="0-1"):
    """The merge's answer: the diary file read for it, `content` laid on it."""
    return lambda request: answer(
        diary=[{"page_id": page_of(request, DIARY), "content": content, "ranges": ranges}]
    )


async def edited(stand, run_index, messages, task_id):
    await stand.run(run_index, messages, task_id)
    assert (await stand.task(task_id)).status == TaskStatus.COMPLETED


# 1. The diary: one date header, the day's text whole.


@pytest.mark.asyncio
async def test_a_diary_made_with_the_date_written_into_its_text_has_one_header(stands):
    stand = stands(Door(extraction=diary(f"{HEAD}\n\nУтро.")))
    await edited(stand, 1, said(1, "утро"), "t1")
    await stand.close()

    assert body(stand.storage, DIARY) == f"{HEAD}\n\nУтро."


@pytest.mark.asyncio
async def test_a_diary_patched_the_same_day_keeps_one_header_and_its_whole_text(stands):
    patch = blocks("Утро.", "Утро.\n\nВечер.")
    stand = stands(
        Door(
            extraction=in_turn(diary(f"{HEAD}\n\nУтро."), diary(patch)),
            merge=diary_merge(patch),
        )
    )
    await edited(stand, 1, said(1, "утро"), "t1")
    await edited(stand, 2, said(2, "вечер"), "t2")
    await stand.close()

    assert [request.kind for request in stand.door.requests][-1] == MERGE
    assert body(stand.storage, DIARY) == f"{HEAD}\n\nУтро.\n\nВечер."


@pytest.mark.asyncio
async def test_a_diary_spoiled_already_is_mended_by_its_first_patch(stands):
    patch = blocks("Утро.", "Утро.\n\nВечер.")
    stand = stands(Door(extraction=diary(patch), merge=diary_merge(patch)))
    stand.storage.files[DIARY] = stored(
        DIARY, f"{HEAD}\n\n{HEAD}\n\n{HEAD}\n\nУтро.", ranges="0-1", memory_type="diary"
    )
    await edited(stand, 2, said(2, "вечер"), "t2")
    await stand.close()

    assert body(stand.storage, DIARY) == f"{HEAD}\n\nУтро.\n\nВечер."


@pytest.mark.asyncio
async def test_a_file_made_with_the_head_alone_keeps_one_head_after_its_first_patch(stands):
    """A file made empty by the registry (`memory_type_registry.py`, a kind with initial
    values: its body is the head alone) gets a patch that finds the head and writes after it:
    one head, the text after it."""
    patch = blocks(HEAD, f"{HEAD}\n\nУтро.")
    stand = stands(Door(extraction=diary(patch), merge=diary_merge(patch)))
    stand.storage.files[DIARY] = stored(DIARY, HEAD, ranges="0-1", memory_type="diary")
    await edited(stand, 2, said(2, "утро"), "t2")
    await stand.close()

    assert body(stand.storage, DIARY) == f"{HEAD}\n\nУтро."


@pytest.mark.asyncio
async def test_a_patch_that_finds_its_text_only_with_the_header_still_lands(stands):
    patch = blocks(f"{HEAD}\n\nУтро.", f"{HEAD}\n\nУтро. Днём дождь.")
    stand = stands(Door(extraction=diary(patch), merge=diary_merge(patch)))
    stand.storage.files[DIARY] = stored(
        DIARY, f"{HEAD}\n\nУтро.", ranges="0-1", memory_type="diary"
    )
    await edited(stand, 2, said(2, "днём"), "t2")
    await stand.close()

    assert body(stand.storage, DIARY) == f"{HEAD}\n\nУтро. Днём дождь."
    assert not [uri for uri in stand.storage.memories() if "/unclassified/" in uri]


# 2. Two lines above the text (as the complaints' template draws).


def noise(content, frequency, page_id=100):
    return {
        "page_id": page_id,
        "subject": "noise",
        "title": "Шум",
        "frequency": frequency,
        "content": content,
    }


def complaint_stand(stands, merge_page):
    """A complaint made with its head written into the text by the model, then patched with a
    new frequency; the merge answers on the page `merge_page(request)` gives."""
    patch = blocks("Соседи шумят.", "Соседи шумят.\nОпять ночью.")
    return stands(
        Door(
            extraction=in_turn(
                lambda r: answer(
                    complaints=[noise("# Шум\n\n**Частота:** редко\n\nСоседи шумят.", "редко")]
                ),
                lambda r: answer(complaints=[noise(patch, "часто")]),
            ),
            merge=lambda r: answer(complaints=[noise(patch, "часто", merge_page(r))]),
        )
    )


@pytest.mark.asyncio
async def test_a_complaint_patched_on_its_page_keeps_one_head(stands):
    """A patch addressed by the file's page: the head is one, the new frequency in it.
    (Changed 06.12 with «Поля правки по странице»: before it, such a patch took every field but
    the patched ones from the file, and the frequency stayed.)"""
    stand = complaint_stand(stands, lambda r: page_of(r, NOISE))
    await edited(stand, 1, said(1, "шумят"), "t1")
    assert body(stand.storage, NOISE) == "# Шум\n\n**Частота:** редко\n\nСоседи шумят."
    await edited(stand, 2, said(2, "опять"), "t2")
    await stand.close()

    assert body(stand.storage, NOISE) == (
        "# Шум\n\n**Частота:** часто\n\nСоседи шумят.\nОпять ночью."
    )


@pytest.mark.asyncio
async def test_a_complaint_given_a_new_frequency_keeps_one_head_the_new_one(stands):
    """A patch addressed by its fields (a page of its own) changes the frequency: the head the
    file had, drawn with its old fields, comes off; the new one is drawn."""
    stand = complaint_stand(stands, lambda r: 100)
    await edited(stand, 1, said(1, "шумят"), "t1")
    await edited(stand, 2, said(2, "опять"), "t2")
    await stand.close()

    assert MemoryFileUtils.read(stand.storage.files[NOISE]).extra_fields["frequency"] == "часто"
    assert body(stand.storage, NOISE) == (
        "# Шум\n\n**Частота:** часто\n\nСоседи шумят.\nОпять ночью."
    )


@pytest.mark.asyncio
async def test_a_head_drawn_with_a_field_the_file_does_not_keep_comes_off(stands):
    """A complaint made with no frequency: the write drew `**Частота:** None` (the field was
    None), but a field of no value is not written into the file -- read back, the file has no
    frequency. The head of the old file is drawn as the write drew it, and comes off (по
    проверяющему, 06.12)."""
    patch = blocks("Соседи шумят.", "Соседи шумят.\nОпять ночью.")
    stand = stands(
        Door(
            extraction=in_turn(
                lambda r: answer(complaints=[noise("Соседи шумят.", None)]),
                lambda r: answer(complaints=[noise(patch, "часто")]),
            ),
            merge=lambda r: answer(complaints=[noise(patch, "часто")]),
        )
    )
    await edited(stand, 1, said(1, "шумят"), "t1")
    assert body(stand.storage, NOISE) == "# Шум\n\n**Частота:** None\n\nСоседи шумят."
    assert "frequency" not in MemoryFileUtils.read(stand.storage.files[NOISE]).extra_fields
    await edited(stand, 2, said(2, "опять"), "t2")
    await stand.close()

    assert body(stand.storage, NOISE) == (
        "# Шум\n\n**Частота:** часто\n\nСоседи шумят.\nОпять ночью."
    )


# 3. Text below the content.


def note(content, page_id=100):
    return {"page_id": page_id, "topic": "walk", "content": content}


@pytest.mark.asyncio
async def test_the_text_a_template_draws_below_the_content_is_not_copied_either(stands):
    patch = blocks("Гуляли.", "Гуляли.\nДолго.")
    stand = stands(
        Door(
            extraction=in_turn(
                lambda r: answer(notes=[note(f"Гуляли.\n\n{TAIL}")]),
                lambda r: answer(notes=[note(patch)]),
            ),
            merge=lambda r: answer(notes=[note(patch, page_of(r, NOTE))]),
        )
    )
    await edited(stand, 1, said(1, "гуляли"), "t1")
    await edited(stand, 2, said(2, "долго"), "t2")
    await stand.close()

    assert body(stand.storage, NOTE) == f"Гуляли.\nДолго.\n\n{TAIL}"


# 4. Guards: nothing but exact copies of what the template draws is taken.


@pytest.mark.asyncio
async def test_a_kind_without_a_template_keeps_its_header_line(stands):
    stand = stands(Door(extraction=honest))
    await edited(stand, 1, [Message(id="u1", role="user", parts=[TextPart("remember anna")])], "t1")
    await stand.close()

    assert body(stand.storage, ANNA) == "# anna\nanna was spoken of."


@pytest.mark.asyncio
async def test_a_copy_of_the_header_not_exact_is_kept(stands):
    stand = stands(Door(extraction=diary("# 2026-12-04\n\nУтро.")))
    await edited(stand, 1, said(1, "утро"), "t1")
    await stand.close()

    assert body(stand.storage, DIARY) == f"{HEAD}\n\n# 2026-12-04\n\nУтро."


@pytest.mark.asyncio
async def test_a_header_drawn_otherwise_before_is_not_taken_by_a_guess(stands):
    """A head a write drew wrong before (the diary's date was counted in the messages of a
    later extraction -- `# None` where it had no such places; mended by «Дата шапки
    дневника», В2) is not exactly the head drawn now: it stays -- no letter is lost.
    (Changed 06.12 with В2: before it, this test held the wrong head drawn anew on top.)"""
    patch = blocks("Утро.", "Утро.\n\nВечер.")
    stand = stands(Door(extraction=diary(patch, ranges="2-3"), merge=diary_merge(patch)))
    stand.storage.files[DIARY] = stored(DIARY, "# None\n\nУтро.", ranges="0-1", memory_type="diary")
    messages = said(2, "ночь", at="2026-12-03T23:00:00") + said(3, "вечер")
    await edited(stand, 2, messages, "t2")
    await stand.close()

    assert body(stand.storage, DIARY) == f"{HEAD}\n\n# None\n\nУтро.\n\nВечер."


# 5. The preview the merge decides by.


def complaints_schema():
    """The kind as the registry reads it from the server's folder."""
    return MemoryTypeRegistry(load_schemas=False)._parse_memory_type(
        yaml.safe_load(COMPLAINTS_YAML)
    )


def test_a_patch_changing_nothing_is_seen_as_changing_nothing():
    schema = complaints_schema()
    old = MemoryFileUtils.read(
        stored(
            NOISE,
            "# Шум\n\n**Частота:** редко\n\nСоседи шумят.",
            subject="noise",
            title="Шум",
            frequency="редко",
            memory_type="complaints",
        ),
        uri=NOISE,
    )
    op = ResolvedOperation(
        old_memory_file_content=old,
        memory_fields={
            "subject": "noise",
            "title": "Шум",
            "frequency": "редко",
            "content": blocks("Соседи шумят.", "Соседи шумят."),
        },
        memory_type="complaints",
        uris=[NOISE],
    )

    assert classify_memory_merge_mode([op], schema=schema) == (
        True,
        "single_existing_content_unchanged",
    )


# 6. The frame: what the template draws around the text, and what is taken off.


def diary_ctx(at="2026-12-04T10:00:00"):
    return ExtractContext(said(1, "x", at=at))


WITH_EVERY_VARIABLE = """content_template: |
  # {{ uri_basename(source_uri) }} -> {{ link_target(links[0].to_uri) }} ({{ backlinks|length }})

  {{ content }}
"""


def test_the_frame_is_what_the_write_draws_around_the_text():
    from openviking.session.memory.piqnyx_template_head import template_frame

    links = [{"to_uri": ANNA, "match_text": "anna", "weight": 1}]
    cases = [
        (DIARY, DIARY_YAML, {"ranges": "0-1"}, diary_ctx()),
        (
            NOISE,
            COMPLAINTS_YAML,
            {"subject": "noise", "title": "Шум about anna", "frequency": "редко"},
            None,
        ),
        (NOTE, NOTES_YAML, {"topic": "walk"}, None),
        # Every variable the write gives a template besides the fields.
        (NOTE, WITH_EVERY_VARIABLE, {"topic": "walk"}, None),
    ]

    for uri, kind, fields, ctx in cases:
        template = yaml.safe_load(kind)["content_template"]
        file = MemoryFile(uri=uri, content="Текст записи.", extra_fields=fields, links=links)
        head, tail = template_frame(file, template, extract_context=ctx)
        written = MemoryFileUtils.write(
            file, content_template=template, extract_context=ctx, render_links=False
        )
        assert written.split("\n\n<!-- MEMORY_FIELDS")[0] == f"{head}Текст записи.{tail}"
    assert template_frame(
        MemoryFile(uri=DIARY, content="x", extra_fields={"ranges": "0-1"}),
        yaml.safe_load(DIARY_YAML)["content_template"],
        extract_context=diary_ctx(),
    ) == (f"{HEAD}\n\n", "")


def test_no_frame_when_the_template_does_not_hold_the_text_once_or_cannot_be_drawn():
    from openviking.session.memory.piqnyx_template_head import template_frame

    file = MemoryFile(uri=DIARY, content="x", extra_fields={"ranges": "0-1", "name": "Eva"})
    assert template_frame(file, "# {{ name }}\nno text here", extract_context=None) is None
    assert template_frame(file, "{{ content }}\n{{ content }}", extract_context=None) is None
    assert template_frame(file, "{{ content }}", extract_context=None) == ("", "")
    # The diary's template with no context: the write falls back to the bare text.
    assert (
        template_frame(file, yaml.safe_load(DIARY_YAML)["content_template"], extract_context=None)
        is None
    )
    assert template_frame(file, None, extract_context=None) is None
    # The text used for anything but being put in its place: the two marks draw differently.
    assert (
        template_frame(
            file, "{% if content|length > 21 %}long{% endif %}\n{{ content }}", extract_context=None
        )
        is None
    )


def test_the_old_frame_is_drawn_with_the_fields_the_file_does_not_keep_as_none():
    from openviking.session.memory.piqnyx_template_head import text_without_frames

    template = yaml.safe_load(COMPLAINTS_YAML)["content_template"]
    old = MemoryFile(uri=NOISE, content="x", extra_fields={"subject": "noise", "title": "Шум"})
    new = MemoryFile(
        uri=NOISE,
        content="# Шум\n\n**Частота:** None\n\nСоседи.",
        extra_fields={"subject": "noise", "title": "Шум", "frequency": "часто"},
    )
    assert text_without_frames(new, template, extract_context=None, old_file=old) == "Соседи."
    # A head drawn with the field undefined (a write whose fields lacked it) comes off too.
    new.content = "# Шум\n\n**Частота:** {{ frequency }}\n\nСоседи."
    assert text_without_frames(new, template, extract_context=None, old_file=old) == "Соседи."


def test_only_whole_exact_copies_at_the_top_and_bottom_are_taken_off():
    from openviking.session.memory.piqnyx_template_head import without_frames

    two = ("# Шум\n\n**Частота:** редко\n\n", "")
    one = (f"{HEAD}\n\n", f"\n\n{TAIL}")
    # Copies one after another, blank lines between and after.
    assert without_frames(f"{HEAD}\n\n{HEAD}\n{HEAD}\n\n\nУтро.", [one]) == "Утро."
    # Either frame, in any order.
    other = ("# Шум\n\n**Частота:** часто\n\n", "")
    text = "# Шум\n\n**Частота:** часто\n\n# Шум\n\n**Частота:** редко\n\nСоседи."
    assert without_frames(text, [two, other]) == "Соседи."
    # The bottom.
    assert without_frames(f"Гуляли.\n\n{TAIL}\n{TAIL}", [one]) == "Гуляли."
    # Nothing taken: the very same text, byte for byte.
    for kept in (
        "# Шум\nСоседи.",  # half of a two-line head
        f"Утро.\n\n{HEAD}\n\nВечер.",  # in the middle
        "# 2026-12-04\n\nУтро.",  # not exact
        "\n\nУтро.\n\n",  # blank lines alone
        f" {HEAD}\n\nУтро.",
    ):
        assert without_frames(kept, [one, two]) == kept
    assert without_frames(f"{HEAD}", [one]) == ""
    assert without_frames("Утро.", []) == "Утро."
    assert without_frames("Утро.", [("", "")]) == "Утро."
