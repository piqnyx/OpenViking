# piqnyx: the kinds of memory by groups and the shape of the path of every kind (TZ-mini 3.1.1).
# SPDX-License-Identifier: AGPL-3.0
"""A mini extraction is one request for one group of kinds of memory. The group of a kind is the
top folder of its template's `directory`, as it is: the code does not know what a folder means, a
new template in a new folder is a new group by itself. A kind whose one file lies in the root of
memory (profile, identity, soul) is a group of its own.

Beside the group the request and the normalizer need the shape of the kind's path -- which part
the model picks from the list, which it may invent, which the code writes from the date. Both take
it from one place, as the normalizer's `Kind`.

Everything goes through the real seam: a folder of YAML files, Viking's own loader, and what the
loader gives.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

# `openviking.session` as the first import of the package fails on a circular import (PIQNYX.md).
from openviking import AsyncOpenViking  # noqa: F401
from openviking.prompts.manager import PromptManager
from openviking.session.memory.memory_type_registry import MemoryTypeRegistry
from openviking.session.memory.piqnyx_mini_groups import fields_of, group_of, groups_of, place_of
from openviking.session.memory.piqnyx_mini_normalizer import (
    DAY,
    FREE,
    LISTED,
    MONTH,
    NAME,
    YEAR,
    Kind,
)

ROOT = "viking://user/{{ user_space }}/memories"
ONE_OF_THE_LIST = "Категория. Выбери РОВНО ОДНО значение из списка: work, home, other."
DATE = (
    "{{ extract_context.get_year(ranges) }}/{{ extract_context.get_month(ranges) }}"
    "/{{ extract_context.get_day(ranges) }}"
)


def _template(name: str, directory: str, filename: str, **described) -> dict:
    """A template of a kind: its place, the name of its file, and the fields with what they say."""
    fields = [
        {"name": field, "type": "string", "description": text, "merge_op": "immutable"}
        for field, text in described.items()
    ]
    return {
        "memory_type": name,
        "description": f"What {name} is.",
        "directory": directory,
        "filename_template": filename,
        "fields": fields,
    }


def _loaded(folder: Path, *templates: dict):
    """What Viking's loader gives from a folder with these templates."""
    for template in templates:
        text = yaml.safe_dump(template, allow_unicode=True, sort_keys=False)
        (folder / f"{template['memory_type']}.yaml").write_text(text, encoding="utf-8")
    registry = MemoryTypeRegistry(load_schemas=False)
    assert registry.load_from_directory(str(folder)) == len(templates)
    return registry.list_all(include_disabled=True)


def _place(folder: Path, directory: str, filename: str, **described) -> Kind:
    (schema,) = _loaded(folder, _template("thing", directory, filename, **described))
    return place_of(schema)


VALUES = _template(
    "values",
    f"{ROOT}/person/character/values",
    "{{ category }}/{{ value }}.md",
    category=ONE_OF_THE_LIST,
    value="The name of the file.",
)
GOALS = _template(
    "goals",
    f"{ROOT}/person/drive/goals",
    "{{ horizon }}/{{ goal }}.md",
    horizon=ONE_OF_THE_LIST,
    goal="The name of the file.",
)
NOTES = _template(
    "project_notes",
    f"{ROOT}/world/work/project_notes",
    "{{ project }}/{{ note }}.md",
    project="The project: a folder of the list, or a new one.",
    note="The name of the file.",
)
DIARY = _template("diary", f"{ROOT}/life/days/diary", DATE + ".md")
EVENTS = _template(
    "events", f"{ROOT}/events", DATE + "/{{ event_name }}.md", event_name="The name of the file."
)
PROFILE = _template("profile", ROOT, "profile.md")


def test_the_path_of_a_kind_has_one_of_the_five_shapes_the_templates_have(tmp_path):
    schemas = _loaded(tmp_path, VALUES, NOTES, DIARY, EVENTS, PROFILE)

    assert {schema.memory_type: place_of(schema) for schema in schemas} == {
        "values": Kind("values", base="person/character/values", parts=(LISTED, NAME)),
        "project_notes": Kind("project_notes", base="world/work/project_notes", parts=(FREE, NAME)),
        "diary": Kind("diary", base="life/days/diary", parts=(YEAR, MONTH, DAY)),
        "events": Kind("events", base="events", parts=(YEAR, MONTH, DAY, NAME)),
        "profile": Kind("profile", file="profile.md"),
    }


def test_the_group_of_a_kind_is_the_top_folder_of_its_place(tmp_path):
    places = {s.memory_type: place_of(s) for s in _loaded(tmp_path, VALUES, GOALS, EVENTS)}

    assert group_of(places["values"]) == group_of(places["goals"]) == "person"
    assert group_of(places["events"]) == "events"


def test_a_kind_of_one_file_in_the_root_of_memory_is_a_group_of_its_own(tmp_path):
    (profile,) = _loaded(tmp_path, PROFILE)

    assert group_of(place_of(profile)) == "profile"


def test_the_kinds_stand_by_groups_with_the_names_in_order(tmp_path):
    schemas = _loaded(tmp_path, VALUES, GOALS, NOTES, DIARY, EVENTS, PROFILE)

    groups = groups_of(schemas)

    assert {group: list(kinds) for group, kinds in groups.items()} == {
        "events": ["events"],
        "life": ["diary"],
        "person": ["goals", "values"],
        "profile": ["profile"],
        "world": ["project_notes"],
    }
    assert list(groups) == ["events", "life", "person", "profile", "world"]
    assert groups["person"]["goals"] == Kind(
        "goals", base="person/drive/goals", parts=(LISTED, NAME)
    )


def test_the_order_does_not_follow_the_order_the_loader_gives(tmp_path):
    # The loader gives the kinds as the disk lists the files: the text of a request made from
    # them must not differ from machine to machine.
    schemas = _loaded(tmp_path, VALUES, GOALS, NOTES, DIARY, EVENTS, PROFILE)
    by_name = sorted(schemas, key=lambda schema: schema.memory_type)

    one, other = groups_of(by_name), groups_of(reversed(by_name))

    assert list(one) == list(other)
    assert [list(kinds) for kinds in one.values()] == [list(kinds) for kinds in other.values()]


def test_blanks_inside_the_braces_change_nothing(tmp_path):
    place = _place(
        tmp_path,
        "viking://user/{{user_space}}/memories/person/character/values/",
        "{{category}}/{{  value  }}.md",
        category=ONE_OF_THE_LIST,
        value="The name of the file.",
    )

    assert place == Kind("thing", base="person/character/values", parts=(LISTED, NAME))


@pytest.mark.parametrize(
    "directory, filename",
    [
        ("viking://agent/{{ agent_space }}/memories/thing", "{{ category }}/{{ value }}.md"),
        ("viking://user/{{ user_space }}/memories_of_old/thing", "{{ category }}/{{ value }}.md"),
        (f"{ROOT}/thing", "notes/{{ value }}.md"),
        (f"{ROOT}/thing", "{{ category }}/notes/{{ value }}.md"),
        (f"{ROOT}/thing", "{{ category }}/note_{{ value }}.md"),
        (f"{ROOT}/thing", "{{ category }}/{{ value }}_{{ category }}.md"),
        (f"{ROOT}/thing", "{{ category }}/{{ value }}"),
        (f"{ROOT}/thing", "{{ category }}/{{ value }}.txt"),
        (f"{ROOT}/thing", "{{ value }}.md"),
        (f"{ROOT}/thing", "{{ category }}/{{ category }}/{{ value }}.md"),
        (f"{ROOT}/thing", DATE.rsplit("/", 1)[0] + "/{{ value }}.md"),
        (f"{ROOT}/thing", "thing.md"),
        (ROOT, "{{ value }}.md"),
    ],
)
def test_a_path_of_no_known_shape_is_told_aloud_with_the_name_of_the_kind(
    tmp_path, directory, filename
):
    # A shape the rules of the normalizer do not know would give a wrong address without a word.
    (schema,) = _loaded(
        tmp_path,
        _template(
            "thing", directory, filename, category=ONE_OF_THE_LIST, value="The name of the file."
        ),
    )

    # The name stands in the folder too: the error must name the kind, not only quote its place.
    with pytest.raises(ValueError, match="the kind 'thing'"):
        place_of(schema)
    with pytest.raises(ValueError, match="the kind 'thing'"):
        groups_of([schema])


def test_the_templates_that_come_with_viking_as_they_are():
    # What stands beside the templates of ours on a server. A file named straight in the folder
    # of its kind (tools, skills, cases, experiences) is a shape nobody has measured or decided:
    # with such a kind among those given, the groups are not made (TZ-mini 14.3).
    folder = PromptManager._get_bundled_templates_dir() / "memory"
    registry = MemoryTypeRegistry(load_schemas=False)
    registry.load_from_directory(str(folder))
    schemas = {s.memory_type: s for s in registry.list_all(include_disabled=True)}
    dated = (YEAR, MONTH, DAY, NAME)
    of_identity = ("creature", "name", "vibe", "emoji", "avatar", "introduction")
    of_soul = ("core_truths", "boundaries", "vibe", "continuity")
    known = {
        "entities": Kind("entities", base="entities", parts=(FREE, NAME), fields=("content",)),
        "events": Kind("events", base="events", parts=dated, fields=("goal", "summary")),
        "identity": Kind("identity", file="identity.md", fields=of_identity),
        "preferences": Kind(
            "preferences", base="preferences", parts=(FREE, NAME), fields=("content",)
        ),
        "profile": Kind("profile", file="profile.md", fields=("content",)),
        "soul": Kind("soul", file="soul.md", fields=of_soul),
    }
    unknown = {"cases", "experiences", "skills", "tools", "trajectories"}

    assert set(schemas) == set(known) | unknown
    assert {name: place_of(schemas[name]) for name in known} == known
    for name in sorted(unknown):
        with pytest.raises(ValueError, match=f"the kind '{name}'"):
            place_of(schemas[name])


# A new record of a kind holds the fields of the kind, and the code makes the file of them
# (TZ-mini 5.3.2): the request shows those fields and the normalizer takes them by this list.
def test_a_kind_knows_the_fields_a_new_record_of_it_fills(tmp_path):
    # Not what the path is made of -- the model gives that in `path` -- and not the numbers of the
    # messages, which are a key of the record. In the order of the template.
    thing = _template(
        "thing",
        f"{ROOT}/person/character/values",
        "{{ category }}/{{ value }}.md",
        category=ONE_OF_THE_LIST,
        value="The name of the file.",
        title="The title.",
        ranges="The numbers of the messages.",
        detail="What\n  is said.",
    )
    (schema,) = _loaded(tmp_path, thing)

    assert place_of(schema).fields == ("title", "detail")
    assert fields_of(schema) == [("title", "The title."), ("detail", "What is said.")]


def test_a_kind_with_nothing_but_its_path_has_no_fields_to_fill(tmp_path):
    (schema,) = _loaded(tmp_path, VALUES)

    assert place_of(schema).fields == ()
    assert fields_of(schema) == []


def test_a_kind_with_a_date_and_a_kind_of_one_file_have_their_fields_too(tmp_path):
    diary = _template("diary", f"{ROOT}/life/days/diary", DATE + ".md", content="The day.")
    profile = _template("profile", ROOT, "profile.md", title="The name.", content="The text.")
    schemas = {schema.memory_type: schema for schema in _loaded(tmp_path, diary, profile)}

    assert place_of(schemas["diary"]).fields == ("content",)
    assert place_of(schemas["profile"]).fields == ("title", "content")
