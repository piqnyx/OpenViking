# piqnyx: the list of what memory holds, narrowed to the room a request has for it (TZ-mini 5.4.20).
# SPDX-License-Identifier: AGPL-3.0
"""The list of what memory holds, narrowed to the room a request has for it.

The request of a group shows the folders and the files of the group that are there. The list grows
with memory, and one day it does not fit the request. `narrowed` then says what of it to show:

- always: every folder of a kind without a date -- by them the model lays a new file and the code
  checks where it lays; the one file of a kind; of a kind with a date in its path, the files of
  the days of the talk, with the folders over them;
- then, while there is room: the files of the kinds without a date, those written last first (the
  time the storage keeps; the path decides between equal times, a file without a time is last);
  then the files of the kinds with a date, the newest dates first -- the date of the path, not the
  time of writing (a path that has no date in its form is last);
- one after another, up to the first that does not fit: «all that is newer than this is shown»,
  and nothing small is picked from behind it;
- the folders of the dates stand only over what is shown.

The size of a list is the length of the very lines the request shows (`shown_of_memory`), not a
count of our own -- with the line that tells of the files left out, when some are. How many of the
files fit is found by halving: while a file is left out, every file more makes the list longer
(its line is longer than the sign the number in that line may lose). A list that fits whole is
given back as it is, and the request stays the same to the letter.

None of these rules was measured on a model: a memory large enough is years away. They are here to
be ready and are to be set by a measurement before they are needed (TZ-mini 5.4.20). Pure
functions: no storage and no model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import (
    Collection,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from openviking.session.memory.dataclass import MemoryTypeSchema
from openviking.session.memory.piqnyx_mini_normalizer import DAY, MONTH, YEAR, Kind
from openviking.session.memory.piqnyx_mini_request import Held, asked_kinds, shown_of_memory

_A_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass(frozen=True)
class Narrowed:
    """What of the memory of a group a request shows in the room it has.

    `held` is what to show: the picture itself when all of it fits. `hidden` are the files left
    out, by the name of their kind, in the order of the paths -- they are there in memory all the
    same. `fits` is false when even what must always be shown does not fit: `held` is that least
    then, and whoever asked decides what to do.
    """

    held: Held
    hidden: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)
    fits: bool = True


def narrowed(
    group: str, every: Iterable[MemoryTypeSchema], held: Held, room: int, days: Iterable[str]
) -> Narrowed:
    """What of `held` the request of the group shows when its list may take `room` characters.

    `every` are all the kinds of the extraction and `held` what memory holds for the group, as for
    `request`; `days` are the days of the talk the request goes with («YYYY-MM-DD», «» for a
    message without a time). Raises `ValueError` for a group no kind stands in.

    A group asked in parts of its kinds (TZ-mini 5.4.20) is narrowed part by part: `held` is the
    picture of the part then (`of_the_kinds`), and all here goes by it -- the files of the other
    kinds of the group are not in it, neither shown nor left out.
    """
    every = list(every)

    def size(of: Held, left_out: int) -> int:
        return len("\n".join(shown_of_memory(group, every, of, left_out)))

    if size(held, 0) <= room:
        return Narrowed(held=held)
    kinds = asked_kinds(group, every)
    of_the_talk = frozenset(day for day in days if day)
    always, later = _in_turn(kinds, held, of_the_talk)

    def with_the_first(count: int) -> Held:
        return _picture(kinds, held, always | set(later[:count]))

    # Every file, without the folders of the dates that hold none: the line of what is left out
    # is not there then, and the list may be shorter than with one file left out.
    every_file = with_the_first(len(later))
    if size(every_file, 0) <= room:
        return Narrowed(held=every_file)
    least = with_the_first(0)
    if not later or size(least, len(later)) > room:
        return Narrowed(held=least, hidden=_left_out(kinds, held, least), fits=False)
    fit, over = 0, len(later)  # `fit` of them fit with the rest left out; `over` of them do not
    while over - fit > 1:
        middle = (fit + over) // 2
        if size(with_the_first(middle), len(later) - middle) <= room:
            fit = middle
        else:
            over = middle
    shown = with_the_first(fit)
    return Narrowed(held=shown, hidden=_left_out(kinds, held, shown))


def of_the_kinds(
    group: str, every: Iterable[MemoryTypeSchema], held: Held, only: Collection[str]
) -> Held:
    """What of the memory of a group lies under the kinds `only` names: their folders and files,
    the one file of a kind of them. Raises `ValueError` when they are not a part of the kinds of
    the group."""
    kinds = asked_kinds(group, every, only)
    under = tuple(f"{kind.base}/" for kind in kinds if kind.base)
    with_one_file = {kind.name for kind in kinds if kind.file}
    return Held(
        note=held.note,
        folders={path: note for path, note in held.folders.items() if path.startswith(under)},
        files={path: title for path, title in held.files.items() if path.startswith(under)},
        whole={name: text for name, text in held.whole.items() if name in with_one_file},
        changed={path: time for path, time in held.changed.items() if path.startswith(under)},
    )


def in_two(
    group: str,
    every: Iterable[MemoryTypeSchema],
    held: Held,
    only: Optional[Collection[str]] = None,
) -> Tuple[List[str], List[str]]:
    """The kinds of a group -- or of the part of it `only` names -- cut in two parts to be asked
    about apart (TZ-mini 5.4.20). The cut goes along the tree: the kinds stand by the paths of
    their folders, and the border stands between two folders -- where the lists of the two parts
    are nearest in length, the earliest of such borders; the kinds of one folder are parted only
    when that folder is all there is. The names of the two parts come in that order. Raises `ValueError` for one kind and for an `only` that is not a
    part of the kinds of the group.
    """
    every = list(every)
    along_the_tree = sorted(
        asked_kinds(group, every, only), key=lambda kind: (kind.base or kind.file, kind.name)
    )
    names = [kind.name for kind in along_the_tree]
    if len(names) < 2:
        raise ValueError(f"one kind of the group {group!r} cannot be asked about in parts")
    lists = [
        len("\n".join(shown_of_memory(group, every, of_the_kinds(group, every, held, [name]))))
        for name in names
    ]
    # A border between two folders, while there is one: the kinds of one folder are parted only
    # when the folder is all there is to part.
    folders = [(kind.base or kind.file).rsplit("/", 1)[0] for kind in along_the_tree]
    between = [at for at in range(1, len(names)) if folders[at - 1] != folders[at]]
    border = min(
        between or range(1, len(names)),
        key=lambda at: (abs(sum(lists[:at]) - sum(lists[at:])), at),
    )
    return names[:border], names[border:]


def name_of_the_part(
    group: str, every: Iterable[MemoryTypeSchema], only: Optional[Collection[str]] = None
) -> str:
    """How a group asked about the kinds `only` names is called: the group and those kinds, by
    their names («life[activities,diary]») -- the name says what was asked and means the same a
    year on. Asked about all its kinds, a group is called by its own name. Raises `ValueError`
    for an `only` that is not a part of the kinds of the group."""
    every = list(every)
    asked = [kind.name for kind in asked_kinds(group, every, only)]
    if len(asked) == len(asked_kinds(group, every)):
        return group
    return f"{group}[{','.join(asked)}]"


def _in_turn(
    kinds: Sequence[Kind], held: Held, of_the_talk: FrozenSet[str]
) -> Tuple[Set[str], List[str]]:
    """The files that are always shown, and the others in the turn they are given room in."""
    always: Set[str] = set()
    plain: List[str] = []
    dated: List[Tuple[str, str]] = []
    for path in held.files:
        kind = _kind_of(path, kinds)
        if kind is None:
            always.add(path)  # under no kind of the group: no request shows it, nothing to weigh
        elif YEAR not in kind.parts:
            plain.append(path)
        else:
            day = _day_of(path, kind)
            if day and day in of_the_talk:
                always.add(path)
            else:
                dated.append((day, path))

    def written(path: str) -> Tuple[bool, float, str]:
        time = held.changed.get(path)
        return (time is None, -time.timestamp() if time is not None else 0.0, path)

    # The newest dates first and the paths in their order within a date; «» -- no date -- is last.
    by_the_date = sorted(
        sorted(dated, key=lambda one: one[1]), key=lambda one: one[0], reverse=True
    )
    return always, sorted(plain, key=written) + [path for _day, path in by_the_date]


def _picture(kinds: Sequence[Kind], held: Held, files: Set[str]) -> Held:
    """The picture of memory with these files alone: every folder of the kinds without a date, and
    of the folders of the dates those that stand over a file shown."""
    over: Set[str] = set()
    for path in files:
        kind = _kind_of(path, kinds)
        if kind is not None and YEAR in kind.parts:
            folder = path.rsplit("/", 1)[0]
            while len(folder) > len(kind.base):
                over.add(folder)
                folder = folder.rsplit("/", 1)[0]
    folders: Dict[str, str] = {}
    for path, note in held.folders.items():
        kind = _kind_of(path, kinds)
        if kind is None or YEAR not in kind.parts or path in over:
            folders[path] = note
    return Held(
        note=held.note,
        folders=folders,
        files={path: title for path, title in held.files.items() if path in files},
        whole=held.whole,
        changed={path: time for path, time in held.changed.items() if path in files},
    )


def _left_out(kinds: Sequence[Kind], held: Held, shown: Held) -> Dict[str, Tuple[str, ...]]:
    """The files of `held` that `shown` has not, by the name of their kind."""
    hidden: Dict[str, List[str]] = {}
    for path in sorted(held.files):
        if path not in shown.files:
            kind = _kind_of(path, kinds)
            hidden.setdefault(kind.name if kind is not None else "", []).append(path)
    return {name: tuple(paths) for name, paths in hidden.items()}


def _kind_of(path: str, kinds: Sequence[Kind]) -> Optional[Kind]:
    """The kind under whose folder the path lies: the deepest one, or None."""
    owners = [kind for kind in kinds if kind.base and path.startswith(kind.base + "/")]
    return max(owners, key=lambda kind: len(kind.base)) if owners else None


def _day_of(path: str, kind: Kind) -> str:
    """The day («YYYY-MM-DD») a file of a kind with a date is of, by its path; «» when the path is
    not of the kind's form."""
    pieces = path[len(kind.base) + 1 :].split("/")
    if len(pieces) != len(kind.parts):
        return ""
    date = dict(zip(kind.parts, pieces, strict=True))
    last = date.get(DAY, "")
    day = "-".join(
        (date.get(YEAR, ""), date.get(MONTH, ""), last[:-3] if last.endswith(".md") else last)
    )
    return day if _A_DAY.fullmatch(day) else ""
