# piqnyx: what memory holds for a group, read from Viking's storage (TZ-mini 5.1).
# SPDX-License-Identifier: AGPL-3.0
"""What memory holds for a group of kinds, read from Viking's storage.

The request of a group shows the model the folders and the files of that group that are there
already -- a folder with its note, a file with its title -- and for a kind of one file the file
itself. `held_of` reads all that for one group of one user and gives it as `Held`, in the words
the request shows; the request itself is made elsewhere, by a pure function. Beside the words goes
the time every file of the list was written last, as the storage tells it with the tree.

Only the storage's own readings are called (`tree`, `read_file`, `abstract`). «There is no such
folder» and «there is no such file» are answers of the storage (`NotFoundError`); any other failure
of a reading goes up to the caller -- taken for an empty memory, it would have the model told that
nothing is there and write it anew. One softness is the storage's own: the notes of the folders
come with the tree, and there a note that could not be read is a note that is not there.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import TYPE_CHECKING, Dict, List, Mapping

from openviking.session.memory.piqnyx_mini_normalizer import Kind
from openviking.session.memory.piqnyx_mini_request import Held
from openviking.session.memory.utils.memory_file_utils import MemoryFileUtils
from openviking.utils.time_utils import parse_iso_datetime
from openviking_cli.exceptions import NotFoundError

if TYPE_CHECKING:
    from openviking.server.identity import RequestContext
    from openviking.storage.viking_fs import VikingFS

# The storage cuts the note of a folder at a length it is given; the first line is all we take.
_NO_LIMIT = 10**9
# What the storage says in place of a note that is not there.
_NOT_READY = ("[Directory abstract is not ready]", "[.abstract.md is not ready]")
# The beginning every note of a folder of a list has; the request shows what follows it.
_COMMON_BEGINNING = re.compile(r"Категория «[^»]+» типа памяти \S+\. Здесь (.*)$")
# The contents of a folder, written by Viking by the kind's template: «- [title](./file.md)».
_CONTENTS = ".overview.md"
_TITLE = re.compile(r"- \[(.+?)\]\(\./([^)]+\.md)\)")


async def held_of(
    kinds: Mapping[str, Kind], root: str, viking_fs: "VikingFS", ctx: "RequestContext"
) -> Held:
    """What the memory of a user holds for the kinds of one group.

    `kinds` are the kinds of the group (`groups_of`), `root` the address of the user's memory
    («viking://user/<space>/memories»). A folder that is not there and a file that is not there
    are not errors: the memory holds nothing for them.
    """
    whole: Dict[str, str] = {}
    bases: List[str] = []
    for kind in kinds.values():
        if not kind.file:
            bases.append(kind.base)
            continue
        try:
            raw = await viking_fs.read_file(f"{root}/{kind.file}", ctx=ctx)
        except NotFoundError:
            continue
        whole[kind.name] = MemoryFileUtils.read(raw).content
    if not bases:
        return Held(whole=whole)

    group = bases[0].split("/", 1)[0]
    top = f"{root}/{group}"
    try:
        # Everything under the folder of the group at once, hidden files too; the storage stops
        # at a thousand entries and at the third level unless told otherwise.
        entries = await viking_fs.tree(
            top,
            output="agent",
            abs_limit=_NO_LIMIT,
            show_all_hidden=True,
            node_limit=None,
            level_limit=None,
            ctx=ctx,
        )
    except NotFoundError:
        return Held(whole=whole)
    note = shown_note(await viking_fs.abstract(top, ctx=ctx))

    under = tuple(f"{base}/" for base in bases)
    folders: Dict[str, str] = {}
    found: List[str] = []
    changed: Dict[str, datetime] = {}
    with_contents: List[str] = []
    for entry in entries:
        path = f"{group}/{entry['rel_path']}"
        if not path.startswith(under):
            continue
        if entry["isDir"]:
            folders[path] = shown_note(entry.get("abstract") or "")
            continue
        folder, name = path.rsplit("/", 1)
        if name == _CONTENTS:
            with_contents.append(folder)
        elif name.endswith(".md") and not name.startswith("."):
            found.append(path)
            # The time of the file on the disk, as every entry of the tree carries it.
            changed[path] = parse_iso_datetime(entry["modTime"])

    titles: Dict[str, str] = {}
    for folder in with_contents:
        contents = await viking_fs.read_file(f"{root}/{folder}/{_CONTENTS}", ctx=ctx)
        for title, name in _TITLE.findall(contents):
            titles[f"{folder}/{name}"] = title
    files: Dict[str, str] = {}
    for path in found:
        # The title Viking wrote into the contents of the folder; else the file's own heading.
        files[path] = titles.get(path) or _heading(
            await viking_fs.read_file(f"{root}/{path}", ctx=ctx)
        )
    return Held(note=note, folders=folders, files=files, whole=whole, changed=changed)


def shown_note(abstract: str) -> str:
    """What a request shows of the note of a folder: its first line, less the common beginning."""
    text = abstract.strip()
    if not text or text.endswith(_NOT_READY):
        return ""
    first = text.splitlines()[0]
    found = _COMMON_BEGINNING.match(first)
    return found.group(1) if found else first


def _heading(raw: str) -> str:
    """The first heading of a file, or nothing."""
    for line in raw.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return ""
