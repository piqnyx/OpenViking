# piqnyx: what a spill of mini extractions is made of (TZ-mini 3.1.1, 3.3).
# SPDX-License-Identifier: AGPL-3.0
"""A spill asks every group of kinds about the talk, and before it asks it must know two things.

Which kinds it can ask about: a group is made by the shape of a kind's path, and a kind whose
path has a shape the groups do not know -- Viking's own `tools` and `skills` have one -- is left
out of the spill, with the reason, instead of bringing the whole spill down.

How to call the two sides of the talk: the name of the human stands in the field `name` of the
profile, the name of the assistant in that of its card (`identity`). A file that is not there, a
file without the field (the profile as it was kept before the field) and an empty field are «no
name»; a storage that failed is not -- taken for «no name» it would send the spill the way of the
first time without a word.

The seam: Viking's own loader over the small templates of the samples and over the templates
Viking ships; Viking's storage over a folder of the test, the files as the storage keeps them.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from piqnyx_mini_samples import templates

# `openviking.session` as the first import of the package fails on a circular import (PIQNYX.md).
from openviking import AsyncOpenViking  # noqa: F401
from openviking.prompts.manager import PromptManager
from openviking.server.identity import RequestContext, Role
from openviking.session.memory import piqnyx_mini_spill as spill
from openviking.session.memory.memory_type_registry import MemoryTypeRegistry
from openviking.session.memory.piqnyx_mini_groups import groups_of
from openviking.session.memory.utils.memory_file_utils import MemoryFileUtils
from openviking.storage.viking_fs import VikingFS
from openviking.utils.agfs_utils import RagfsBindingConfig, create_agfs_client
from openviking_cli.session.user_id import UserIdentifier
from openviking_cli.utils.config.agfs_config import AGFSConfig

ACCOUNT, USER = "home", "vit"
ROOT = f"viking://user/{USER}/memories"
CTX = RequestContext(user=UserIdentifier(ACCOUNT, USER), role=Role.USER)
OURS = templates()
KINDS = {name: kind for kinds in groups_of(OURS.values()).values() for name, kind in kinds.items()}
NOT_OURS = ("tools", "skills", "cases")


def _shipped():
    """The kinds Viking ships whose path the groups do not know, as its loader gives them."""
    registry = MemoryTypeRegistry(load_schemas=False)
    folder = Path(PromptManager._get_bundled_templates_dir()) / "memory"
    for name in NOT_OURS:
        registry.load_from_yaml(str(folder / f"{name}.yaml"))
    return {schema.memory_type: schema for schema in registry.list_all(include_disabled=True)}


def _file(text: str, kind: str, **fields) -> str:
    """A file of memory as the storage keeps it: the text, then the hidden block of its fields."""
    block = ",\n".join(
        f'  "{key}": {value}'
        for key, value in {**fields, "version": 1, "memory_type": f'"{kind}"'}.items()
    )
    return f"{text}\n\n<!-- MEMORY_FIELDS\n{{\n{block}\n}}\n-->"


@pytest.fixture
def storage(tmp_path):
    """Viking's storage over a folder of the test; `laid` puts the files of a user's memory in."""

    def over(**laid: str) -> VikingFS:
        data = tmp_path / "data"
        place = data / "viking" / ACCOUNT / "user" / USER / "memories"
        place.mkdir(parents=True, exist_ok=True)
        for name, raw in laid.items():
            (place / f"{name}.md").write_text(raw, encoding="utf-8")
        agfs = create_agfs_client(
            RagfsBindingConfig(agfs=AGFSConfig(path=str(data), backend="local"))
        )
        return VikingFS(agfs=agfs)

    return over


# --- the kinds a spill can ask about ---


def test_a_kind_whose_path_the_groups_do_not_know_is_left_out_with_the_reason():
    shipped = _shipped()
    given = [shipped["tools"], *OURS.values(), shipped["skills"], shipped["cases"]]

    taken, left_out = spill.known_to_the_groups(given)

    # The order is the one they were given in.
    assert [schema.memory_type for schema in taken] == list(OURS)
    assert list(left_out) == ["tools", "skills", "cases"]
    for name in NOT_OURS:
        assert (
            left_out[name]
            == f"the kind {name!r} has none of the forms of a path the templates have"
        )


def test_the_kinds_that_are_taken_make_groups_and_the_others_would_not():
    shipped = _shipped()
    given = [*OURS.values(), *shipped.values()]

    taken, _left_out = spill.known_to_the_groups(given)

    assert groups_of(taken) == groups_of(OURS.values())
    with pytest.raises(ValueError, match="has none of the forms of a path"):
        groups_of(given)


def test_a_kind_that_lies_outside_a_users_memory_is_left_out_too():
    elsewhere = OURS["values"].model_copy(
        update={"memory_type": "agent_notes", "directory": "viking://agent/{{ agent_space }}/notes"}
    )

    taken, left_out = spill.known_to_the_groups([OURS["values"], elsewhere])

    assert [schema.memory_type for schema in taken] == ["values"]
    assert list(left_out) == ["agent_notes"]
    assert "lies outside a user's memory" in left_out["agent_notes"]


def test_nothing_is_left_out_of_kinds_the_groups_know():
    assert spill.known_to_the_groups(OURS.values()) == (list(OURS.values()), {})
    assert spill.known_to_the_groups([]) == ([], {})


# --- the names of the two sides ---


def test_the_files_of_the_test_are_as_the_storage_keeps_them():
    read = MemoryFileUtils.read(_file("- живёт у моря", "profile", name='"Вит"'))

    assert (read.content, read.memory_type, read.extra_fields) == (
        "- живёт у моря",
        "profile",
        {"name": "Вит", "version": 1},
    )


async def test_the_names_of_the_sides_are_read_from_their_files(storage):
    files = storage(
        profile=_file("# Вит\n\n- живёт у моря", "profile", name='"Вит"'),
        identity=_file("# Эва\n\n- рыжая", "identity", name='"Эва"'),
    )

    assert await spill.names_of(KINDS, ROOT, files, CTX) == ("Вит", "Эва")
    assert await spill.names_of(KINDS, ROOT + "/", files, CTX) == ("Вит", "Эва")


@pytest.mark.parametrize(
    "fields",
    [
        {"name": '""'},
        {"name": '"  "'},
        {"name": "7"},
        {"name": "null"},
        {"name": '["Вит"]'},
        {},  # the profile as it was kept before the field: the name is a heading in the text
    ],
)
async def test_a_file_that_holds_no_name_gives_none(storage, fields):
    files = storage(
        profile=_file("# Вит\n\n- живёт у моря", "profile", **fields),
        identity=_file("- рыжая", "identity", name='"Эва"'),
    )

    assert await spill.names_of(KINDS, ROOT, files, CTX) == ("", "Эва")


async def test_a_file_that_is_not_there_gives_no_name(storage):
    only_the_card = storage(identity=_file("- рыжая", "identity", name='"Эва"'))

    assert await spill.names_of(KINDS, ROOT, only_the_card, CTX) == ("", "Эва")


async def test_an_empty_memory_gives_no_names(storage):
    assert await spill.names_of(KINDS, ROOT, storage(), CTX) == ("", "")


async def test_the_name_goes_without_the_blanks_at_its_edges(storage):
    files = storage(profile=_file("- живёт у моря", "profile", name='"  Вит \\n"'))

    assert await spill.names_of(KINDS, ROOT, files, CTX) == ("Вит", "")


class _Asked:
    """A storage that writes down what it is asked to read and answers by `read`."""

    def __init__(self, read):
        self.read = read
        self.asked = []

    async def read_file(self, uri, ctx=None):
        self.asked.append((uri, ctx))
        return self.read(uri)


async def test_a_side_whose_kind_is_not_among_the_kinds_has_no_name_and_no_file_is_read():
    files = _Asked(lambda uri: _file("- рыжая", "identity", name='"Эва"'))
    without_the_profile = {name: kind for name, kind in KINDS.items() if name != "profile"}

    assert await spill.names_of(without_the_profile, ROOT, files, CTX) == ("", "Эва")
    assert files.asked == [(f"{ROOT}/identity.md", CTX)]
    assert await spill.names_of({}, ROOT, files, CTX) == ("", "")
    assert len(files.asked) == 1


async def test_the_files_are_read_under_the_root_of_the_users_memory():
    files = _Asked(lambda uri: _file("x", "profile", name='"' + uri.rsplit("/", 1)[1] + '"'))

    assert await spill.names_of(KINDS, ROOT, files, CTX) == ("profile.md", "identity.md")
    assert files.asked == [(f"{ROOT}/profile.md", CTX), (f"{ROOT}/identity.md", CTX)]
    # A root given with a slash at its end is the same root.
    assert await spill.names_of(KINDS, ROOT + "/", files, CTX) == ("profile.md", "identity.md")
    assert files.asked[2:] == files.asked[:2]


async def test_a_kind_called_so_that_is_not_of_one_file_holds_no_name():
    # A name is read from the one file of a kind; a kind in a folder has no such file.
    files = _Asked(lambda uri: _file("- рыжая", "identity", name='"Эва"'))
    in_a_folder = {**KINDS, "profile": KINDS["values"]}

    assert await spill.names_of(in_a_folder, ROOT, files, CTX) == ("", "Эва")
    assert files.asked == [(f"{ROOT}/identity.md", CTX)]


async def test_a_storage_that_failed_is_not_a_memory_without_names():
    def broken(_uri):
        raise RuntimeError("the disk is gone")

    with pytest.raises(RuntimeError, match="the disk is gone"):
        await spill.names_of(KINDS, ROOT, _Asked(broken), CTX)
