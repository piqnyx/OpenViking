# piqnyx: a spill of mini extractions -- every group of kinds asked about one talk (TZ-mini 3).
# SPDX-License-Identifier: AGPL-3.0
"""A spill of mini extractions: what it is made of.

A spill asks every group of kinds of memory about the talk of a session, a chain a group
(`piqnyx_mini_chain`). Before it asks, it must know which kinds it can ask about and how to call
the two sides of the talk.

The kinds. A group is made by the shape of a kind's path (`piqnyx_mini_groups.place_of`), and a
kind whose path has a shape the groups do not know -- Viking's own `tools` and `skills` have one
-- cannot stand in a group. Such a kind is left out of the spill, with the reason, and the rest
goes on (TZ-mini 3.1.1): one kind does not bring down the extraction of all the others. The price
is that a template of ours with a slip in its path is left out the same way, so whoever runs the
spill tells of every kind left out.

The names. The request of a group calls the human and the assistant by their names (TZ-mini 3.3).
The name of the human stands in the field `name` of the profile, that of the assistant in the
field `name` of its card (`identity`); the fields are kept in the hidden block of the file. No
file, no such field -- the profile as it was kept before the field -- or an empty field: no name,
and the side is called by its role. A reading that failed in any other way goes up to the caller:
taken for «no name», it would send the spill the way of the first time without a word.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Iterable, List, Mapping, Tuple

from openviking.session.memory.dataclass import MemoryTypeSchema
from openviking.session.memory.piqnyx_mini_groups import place_of
from openviking.session.memory.piqnyx_mini_normalizer import Kind
from openviking.session.memory.utils.memory_file_utils import MemoryFileUtils
from openviking_cli.exceptions import NotFoundError

if TYPE_CHECKING:
    from openviking.server.identity import RequestContext
    from openviking.storage.viking_fs import VikingFS

# The kinds whose one file holds the name of a side of the talk (TZ-mini 3.3).
USER_KIND = "profile"
ASSISTANT_KIND = "identity"
_NAME = "name"


def known_to_the_groups(
    schemas: Iterable[MemoryTypeSchema],
) -> Tuple[List[MemoryTypeSchema], Dict[str, str]]:
    """The kinds a spill can ask about, in the order given, and the kinds it leaves out.

    A kind is left out when the groups cannot place it (`place_of` raises): its name and what
    was said of it. Whoever runs the spill tells of them.
    """
    taken: List[MemoryTypeSchema] = []
    left_out: Dict[str, str] = {}
    for schema in schemas:
        try:
            place_of(schema)
        except ValueError as reason:
            left_out[schema.memory_type] = str(reason)
        else:
            taken.append(schema)
    return taken, left_out


async def names_of(
    kinds: Mapping[str, Kind], root: str, viking_fs: "VikingFS", ctx: "RequestContext"
) -> Tuple[str, str]:
    """The names of the human and of the assistant, each «» when memory holds none.

    `kinds` are the kinds of the spill by their names, `root` the address of the user's memory
    («viking://user/<space>/memories»). A side whose kind is not among the kinds has no name, and
    no file is read for it.
    """
    return (
        await _name_in(kinds.get(USER_KIND), root, viking_fs, ctx),
        await _name_in(kinds.get(ASSISTANT_KIND), root, viking_fs, ctx),
    )


async def _name_in(
    kind: Kind | None, root: str, viking_fs: "VikingFS", ctx: "RequestContext"
) -> str:
    """The name the one file of a kind holds in its field `name`, without the blanks at its edges."""
    if kind is None or not kind.file:
        return ""
    try:
        raw = await viking_fs.read_file(f"{root.rstrip('/')}/{kind.file}", ctx=ctx)
    except NotFoundError:
        return ""
    name = MemoryFileUtils.read(raw).extra_fields.get(_NAME)
    return name.strip() if isinstance(name, str) else ""
