# piqnyx: what a mini extraction takes of a memory template is read by Viking's own loader
# (TZ-mini 5.5, 14.3).
# SPDX-License-Identifier: AGPL-3.0
"""A template of a kind of memory carries five keys of ours beside the upstream ones:
`extract_notes` (what is special about the kind, a line of the request), `neighbours` (which
kinds of other groups the request lists at its end), `doubt` (whether the request asks for the
mark of doubt), `extract_prompt` (a request of the kind's own in place of the common one) and
`name_hint` (what that request adds while the file of the kind holds no name yet).
The upstream loader read none of them and said nothing. They are read where every other key of
the template is read -- one loader, one truth of a template -- and stand in the schema of the
kind under names of ours.

Everything goes through the real seam: a folder of YAML files and
`MemoryTypeRegistry.load_from_directory`, as the server loads its own templates.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

# `openviking.session` as the first import of the package fails on a circular import (PIQNYX.md).
from openviking import AsyncOpenViking  # noqa: F401
from openviking.prompts.manager import PromptManager
from openviking.session.memory.dataclass import MemoryTypeSchema
from openviking.session.memory.memory_type_registry import MemoryTypeRegistry

OURS = (
    "piqnyx_extract_notes",
    "piqnyx_neighbours",
    "piqnyx_doubt",
    "piqnyx_extract_prompt",
    "piqnyx_name_hint",
)
# What a template without the keys has: what the request was measured with.
DEFAULTS = ["", "all", True, "", ""]

VALUES = {
    "memory_type": "values",
    "description": "What the person holds dear.",
    "directory": "viking://user/{{ user_space }}/memories/person/character/values",
    "filename_template": "{{ category }}/{{ value }}.md",
    "enabled": True,
    "content_template": "# {{ title }}\n\n{{ detail }}\n",
    "fields": [
        {
            "name": "category",
            "type": "string",
            "description": "The folder of the list.",
            "merge_op": "immutable",
        },
        {
            "name": "value",
            "type": "string",
            "description": "The name of the file.",
            "merge_op": "immutable",
        },
        {"name": "title", "type": "string", "description": "The title.", "merge_op": "replace"},
        {"name": "detail", "type": "string", "description": "The text.", "merge_op": "patch"},
    ],
}


def _load(folder: Path, **more):
    """The kind as the loader gives it from a folder with one template, and how many it loaded."""
    text = yaml.safe_dump({**VALUES, **more}, allow_unicode=True, sort_keys=False)
    (folder / "values.yaml").write_text(text, encoding="utf-8")
    registry = MemoryTypeRegistry(load_schemas=False)
    loaded = registry.load_from_directory(str(folder))
    return registry.get("values"), loaded


def test_the_five_keys_of_a_mini_extraction_are_read_from_the_template(tmp_path):
    kind, loaded = _load(
        tmp_path,
        extract_notes="  Проверка: это о нём самом?\n",
        neighbours=["diary", "schedule"],
        doubt=False,
        extract_prompt="\nТебе дана переписка.\n\nВот файл сейчас:\n{file}\n",
        name_hint="\n  Имени в файле ещё нет: запиши имя.\n",
    )

    assert loaded == 1
    assert kind.piqnyx_extract_notes == "Проверка: это о нём самом?"
    assert kind.piqnyx_neighbours == ["diary", "schedule"]
    assert kind.piqnyx_doubt is False
    assert kind.piqnyx_extract_prompt == "Тебе дана переписка.\n\nВот файл сейчас:\n{file}"
    assert kind.piqnyx_name_hint == "Имени в файле ещё нет: запиши имя."


def test_a_template_without_the_keys_has_what_the_request_takes_for_granted(tmp_path):
    # No notes, every kind of the other groups at the end of the request, the mark of doubt asked
    # for, the common request: what the request was measured with.
    kind, loaded = _load(tmp_path)

    assert loaded == 1
    assert [getattr(kind, name) for name in OURS] == DEFAULTS


@pytest.mark.parametrize("neighbours", ["all", "none", ["diary"], []])
def test_the_neighbours_are_all_none_or_a_list_of_names(tmp_path, neighbours):
    kind, loaded = _load(tmp_path, neighbours=neighbours)

    assert loaded == 1
    assert kind.piqnyx_neighbours == neighbours


@pytest.mark.parametrize("neighbours", ["al", "", 7, None, {"diary": True}, ["diary", 7]])
def test_a_template_with_neighbours_nobody_can_read_is_not_loaded(tmp_path, neighbours):
    # A slip in a template must not pass for «none»: the file fails as any broken template does
    # (a line in the log and no such kind), and is seen at the first look into the log.
    kind, loaded = _load(tmp_path, neighbours=neighbours)

    assert loaded == 0
    assert kind is None


@pytest.mark.parametrize(
    "written, read",
    [(False, False), (True, True), ("нет", True), (0, True), (None, True)],
)
def test_only_a_plain_false_turns_the_mark_of_doubt_off(tmp_path, written, read):
    kind, _loaded = _load(tmp_path, doubt=written)

    assert kind.piqnyx_doubt is read


@pytest.mark.parametrize("empty", [None, "", "  \n"])
def test_an_empty_text_of_notes_of_the_request_or_of_the_hint_is_no_text(tmp_path, empty):
    kind, _loaded = _load(tmp_path, extract_notes=empty, extract_prompt=empty, name_hint=empty)

    texts = (kind.piqnyx_extract_notes, kind.piqnyx_extract_prompt, kind.piqnyx_name_hint)
    assert texts == ("", "", "")


def test_the_keys_of_ours_change_nothing_of_what_upstream_reads(tmp_path):
    plain, _one = _load(tmp_path)
    with_ours, _two = _load(
        tmp_path,
        extract_notes="Проверка.",
        neighbours="none",
        doubt=False,
        extract_prompt="Свой.",
        name_hint="Имени нет.",
    )

    assert plain.model_dump(exclude=set(OURS)) == with_ours.model_dump(exclude=set(OURS))
    assert (
        plain.model_dump(exclude=set(OURS))["filename_template"] == "{{ category }}/{{ value }}.md"
    )


def test_a_kind_made_without_the_loader_has_the_same_defaults():
    # A stand or a test builds a kind by hand: what it does not say is what a template without the
    # keys says.
    kind = MemoryTypeSchema(memory_type="values")

    assert [getattr(kind, name) for name in OURS] == DEFAULTS


def test_the_templates_that_come_with_viking_load_as_before_and_have_the_defaults():
    folder = PromptManager._get_bundled_templates_dir() / "memory"
    files = sorted(folder.glob("*.yaml")) + sorted(folder.glob("*.yml"))
    registry = MemoryTypeRegistry(load_schemas=False)

    assert registry.load_from_directory(str(folder)) == len(files) > 0
    for kind in registry.list_all(include_disabled=True):
        assert [getattr(kind, name) for name in OURS] == DEFAULTS, kind.memory_type
