# piqnyx: the list of what memory holds, narrowed to the room a request has for it (TZ-mini 5.4.20).
# SPDX-License-Identifier: AGPL-3.0
"""The list of the folders and the files of a group grows with memory, and one day it does not fit
the request. `narrowed` says what of it to show in the room there is: the folders always, the files
of the days of the talk always, then the files written last, then the newest of the other days --
one after another, up to the first that does not fit. What it leaves out it names.

The size of a list is the length of the very lines the request shows (`shown_of_memory`); the tests
take it the same way and no other. The kinds are the small templates of the samples: a group of
kinds without a date (person), one of a kind with a date and a name (events), one where a kind of a
day stands beside kinds without a date (life), a kind of one file in the common request (motto),
and a kind with a request of its own (profile).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from piqnyx_mini_samples import HELD, templates

# `openviking.session` as the first import of the package fails on a circular import (PIQNYX.md).
from openviking import AsyncOpenViking  # noqa: F401
from openviking.session.memory.piqnyx_mini_groups import groups_of
from openviking.session.memory.piqnyx_mini_narrowing import (
    Narrowed,
    in_two,
    name_of_the_part,
    narrowed,
    of_the_kinds,
)
from openviking.session.memory.piqnyx_mini_request import Held, shown_of_memory

KINDS = list(templates().values())
GROUPS = groups_of(KINDS)
VALUES, HEALTH = "person/character/values", "person/body/health"
DIARY, NOTES, DOING = "life/days/diary", "life/work/project_notes", "life/doing/activities"


def _at(day: int) -> datetime:
    return datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(days=day)


def _size(group: str, held: Held, left_out: int = 0) -> int:
    """The length of the list a request shows, with the line of what is left out when it is."""
    return len("\n".join(shown_of_memory(group, KINDS, held, not_shown=left_out)))


def _long(held: Held) -> Held:
    """The same memory with titles longer than the line of what is left out: leaving one file out
    makes the list shorter then. (With short titles it does not, and a list a sign too long loses
    several files at once -- there is a test of that below.)"""
    tail = " — " + "длинное название, " * 9
    return Held(
        note=held.note,
        folders=held.folders,
        files={path: title + tail for path, title in held.files.items()},
        whole=held.whole,
        changed=held.changed,
    )


def _with(held: Held, files) -> Held:
    """The same memory with these files alone."""
    return Held(
        note=held.note,
        folders=held.folders,
        files={path: held.files[path] for path in files},
        whole=held.whole,
        changed={path: held.changed[path] for path in files if path in held.changed},
    )


# A group of kinds without a date. Written last first: chestnost; uyut and svoboda in one second
# (the path decides); spina; zametka has no time at all and comes last.
SHORT_PERSON = Held(
    note="всё о самом человеке.",
    folders={
        f"{HEALTH}/other": "Прочее о здоровье",
        f"{VALUES}/home": "",
        f"{VALUES}/other": "",
        f"{VALUES}/work": "ценности в работе.",
    },
    files={
        f"{HEALTH}/other/spina.md": "Спина",
        f"{VALUES}/zametka.md": "Прямо в папке вида",
        f"{VALUES}/home/uyut.md": "",
        f"{VALUES}/work/chestnost.md": "Честность в делах",
        f"{VALUES}/work/svoboda.md": "Свобода выбора",
    },
    changed={
        f"{HEALTH}/other/spina.md": _at(1),
        f"{VALUES}/home/uyut.md": _at(3),
        f"{VALUES}/work/chestnost.md": _at(5),
        f"{VALUES}/work/svoboda.md": _at(3),
    },
)
PERSON = _long(SHORT_PERSON)
BY_THE_TIME = [
    f"{VALUES}/work/chestnost.md",
    f"{VALUES}/home/uyut.md",
    f"{VALUES}/work/svoboda.md",
    f"{HEALTH}/other/spina.md",
    f"{VALUES}/zametka.md",
]


def test_a_list_that_fits_is_given_back_as_it_is():
    # Below the room the request stays the same to the letter: the very picture, nothing hidden.
    for group, held in {**HELD, "person": PERSON}.items():
        for room in (_size(group, held), _size(group, held) + 1000):
            assert narrowed(group, KINDS, held, room, ()) == Narrowed(held=held), group
            assert narrowed(group, KINDS, held, room, ()).held is held, group
    assert narrowed("person", KINDS, Held(), 0, ()) == Narrowed(held=Held())


@pytest.mark.parametrize("shown", range(len(BY_THE_TIME)))
def test_the_files_written_last_are_shown_first_up_to_the_first_that_does_not_fit(shown):
    wanted = _with(PERSON, BY_THE_TIME[:shown])
    room = _size("person", wanted, len(BY_THE_TIME) - shown)

    just, tight = (narrowed("person", KINDS, PERSON, at, ()) for at in (room, room - 1))

    assert just.fits and just.held == wanted
    assert just.held.folders == PERSON.folders
    # A sign less, and the last of them is out: only the folders do not fit at all then.
    assert tight.held == _with(PERSON, BY_THE_TIME[: max(shown - 1, 0)])
    assert tight.fits is (shown > 0)


def test_what_is_left_out_is_named_by_its_kind_in_the_order_of_the_paths():
    room = _size("person", _with(PERSON, BY_THE_TIME[:1]), 4)

    result = narrowed("person", KINDS, PERSON, room, ())

    assert result.hidden == {
        "health": (f"{HEALTH}/other/spina.md",),
        "values": (
            f"{VALUES}/home/uyut.md",
            f"{VALUES}/work/svoboda.md",
            f"{VALUES}/zametka.md",
        ),
    }
    assert set(result.held.changed) == {f"{VALUES}/work/chestnost.md"}
    assert result.held.note == PERSON.note


def test_the_folders_of_kinds_without_a_date_are_never_left_out():
    # By them the model lays a new file and the code checks where it lays: a folder left out would
    # send a good record to «other». When they alone do not fit, that is said.
    folders_alone = _with(PERSON, [])
    room = _size("person", folders_alone, 5)

    result = narrowed("person", KINDS, PERSON, room - 1, ())

    assert (result.fits, result.held) == (False, folders_alone)
    assert sum(len(paths) for paths in result.hidden.values()) == 5
    assert narrowed("person", KINDS, PERSON, 0, ()).held.folders == PERSON.folders


def test_a_small_file_is_not_picked_from_behind_one_that_does_not_fit():
    # «All that was written later than this is shown»: a border, not a sieve.
    held = Held(
        folders={"notes/misc/other": ""},
        files={
            "notes/misc/other/a.md": "А",
            "notes/misc/other/dlinnoe.md": "Очень длинное название, которое не влезает. " * 5,
            "notes/misc/other/z.md": "Я",
        },
        changed={
            "notes/misc/other/a.md": _at(9),
            "notes/misc/other/dlinnoe.md": _at(8),
            "notes/misc/other/z.md": _at(7),
        },
    )
    room = _size("notes", _with(held, ["notes/misc/other/a.md", "notes/misc/other/z.md"]), 1)

    result = narrowed("notes", KINDS, held, room, ())

    assert result.held == _with(held, ["notes/misc/other/a.md"])
    assert result.hidden == {"misc": ("notes/misc/other/dlinnoe.md", "notes/misc/other/z.md")}


# A kind with a date and a name. The times of writing run against the dates on purpose: the date
# of the path decides, not the time the file was written.
EVENTS = Held(
    folders={
        "events/2025": "",
        "events/2025/12": "",
        "events/2025/12/31": "",
        "events/2026": "",
        "events/2026/08": "",
        "events/2026/08/02": "",
        "events/2026/09": "",
        "events/2026/09/20": "",
    },
    files={
        "events/2025/12/31/novyy_god.md": "2025-12-31 Новый год",
        "events/2026/08/02/dozhd.md": "2026-08-02 Дождь",
        "events/2026/09/20/avtobus.md": "2026-09-20 Автобус",
        "events/2026/09/20/vstrecha.md": "2026-09-20 Встреча у моря",
        "events/ne_po_forme.md": "Без даты в пути",
    },
    changed={
        "events/2025/12/31/novyy_god.md": _at(50),
        "events/2026/08/02/dozhd.md": _at(40),
        "events/2026/09/20/avtobus.md": _at(10),
        "events/2026/09/20/vstrecha.md": _at(20),
        "events/ne_po_forme.md": _at(99),
    },
)
EVENTS = _long(EVENTS)
THE_OLD_DAY = ["events/2025/12/31/novyy_god.md"]
BY_THE_DATE = [
    "events/2026/09/20/avtobus.md",
    "events/2026/09/20/vstrecha.md",
    "events/2026/08/02/dozhd.md",
    "events/ne_po_forme.md",
]


def _events(files) -> Held:
    """The events with these files and the folders of the dates that stand over them."""
    over = {path.rsplit("/", up)[0] for path in files for up in (1, 2, 3)} - {"events", ""}
    held = _with(EVENTS, files)
    folders = {path: note for path, note in EVENTS.folders.items() if path in over}
    return Held(folders=folders, files=held.files, changed=held.changed)


@pytest.mark.parametrize("shown", range(len(BY_THE_DATE)))
def test_the_days_of_the_talk_are_always_shown_and_then_the_newest_dates(shown):
    # The talk is of an old day: its files stand first, whatever the dates of the others.
    wanted = _events(THE_OLD_DAY + BY_THE_DATE[:shown])
    room = _size("events", wanted, len(BY_THE_DATE) - shown)

    just, tight = (
        narrowed("events", KINDS, EVENTS, at, ["2025-12-31", "", "2025-12-31"])
        for at in (room, room - 1)
    )

    assert just.fits and just.held == wanted
    assert tight.held == _events(THE_OLD_DAY + BY_THE_DATE[: max(shown - 1, 0)])
    assert tight.fits is (shown > 0)
    assert just.hidden == ({"events": tuple(sorted(BY_THE_DATE[shown:]))})


def test_the_folders_of_the_dates_stand_only_over_what_is_shown():
    room = _size("events", _events(THE_OLD_DAY), 4)

    result = narrowed("events", KINDS, EVENTS, room, ["2025-12-31"])

    assert set(result.held.folders) == {"events/2025", "events/2025/12", "events/2025/12/31"}


def test_without_the_days_of_a_talk_no_day_is_shown_before_the_others():
    wanted = _events(BY_THE_DATE[:2])

    result = narrowed("events", KINDS, EVENTS, _size("events", wanted, 3), ())

    assert result.held == wanted
    # Nothing must be shown then but the line of what is left out; and it has its length.
    the_line_alone = _size("events", _events([]), 5)
    at_the_line = narrowed("events", KINDS, EVENTS, the_line_alone, ())
    assert (at_the_line.fits, at_the_line.held) == (True, _events([]))
    assert narrowed("events", KINDS, EVENTS, the_line_alone - 1, ()).fits is False


def test_an_empty_folder_of_a_date_is_not_shown_when_the_list_is_narrowed():
    # The whole list does not fit by the line of a folder that holds nothing: every file is shown.
    held = Held(
        folders={**EVENTS.folders, "events/2024": ""}, files=EVENTS.files, changed=EVENTS.changed
    )

    result = narrowed("events", KINDS, held, _size("events", held) - 1, ())

    assert (result.fits, result.hidden) == (True, {})
    assert result.held.files == EVENTS.files and "events/2024" not in result.held.folders


# A kind of a day beside kinds without a date: the old days go first, then what was written long
# ago; the day of the talk stays to the end.
LIFE = Held(
    folders={
        f"{DIARY}/2026": "",
        f"{DIARY}/2026/08": "",
        f"{DIARY}/2026/09": "",
        f"{DOING}/sport": "Спорт",
        f"{NOTES}/viking": "Заметки по Викингу",
    },
    files={
        f"{DIARY}/2026/08/01.md": "01.md",
        f"{DIARY}/2026/09/19.md": "19.md",
        f"{DIARY}/2026/09/20.md": "20.md",
        f"{DOING}/sport/beg.md": "Бег",
        f"{NOTES}/viking/razliv.md": "Разлив",
    },
    changed={
        f"{DIARY}/2026/08/01.md": _at(90),
        f"{DIARY}/2026/09/19.md": _at(80),
        f"{DIARY}/2026/09/20.md": _at(70),
        f"{DOING}/sport/beg.md": _at(9),
        f"{NOTES}/viking/razliv.md": _at(2),
    },
)
LIFE = _long(LIFE)
THE_DAY = [f"{DIARY}/2026/09/20.md"]
THEN = [
    f"{DOING}/sport/beg.md",
    f"{NOTES}/viking/razliv.md",
    f"{DIARY}/2026/09/19.md",
    f"{DIARY}/2026/08/01.md",
]


def _life(files) -> Held:
    held = _with(LIFE, files)
    over = {path.rsplit("/", up)[0] for path in files if path.startswith(DIARY) for up in (1, 2)}
    folders = {
        path: note
        for path, note in LIFE.folders.items()
        if not path.startswith(DIARY) or path in over
    }
    return Held(folders=folders, files=held.files, changed=held.changed)


@pytest.mark.parametrize("shown", range(len(THEN) + 1))
def test_beside_kinds_without_a_date_the_old_days_are_the_first_to_go(shown):
    wanted = _life(THE_DAY + THEN[:shown])

    room = _size("life", wanted, len(THEN) - shown)
    result = narrowed("life", KINDS, LIFE, room, ["2026-09-20"])

    assert result.fits and result.held == wanted
    if shown < len(THEN):
        assert result.hidden  # something is left out, and it is named
    else:
        assert result.held == LIFE and not result.hidden


def test_a_group_with_nothing_to_leave_out_is_said_not_to_fit():
    # A kind with a request of its own shows its one file; a kind of one file in the common
    # request, too. There is nothing to narrow there.
    profile = Held(whole={"profile": "- живёт у моря\n- пьёт кофе"})
    motto = HELD["motto"]

    for group, held in (("profile", profile), ("motto", motto)):
        result = narrowed(group, KINDS, held, _size(group, held) - 1, ())
        assert (result.fits, result.hidden) == (False, {}), group
        assert result.held == held, group


@pytest.mark.parametrize(
    "group, held, days",
    [
        ("person", PERSON, ()),
        ("person", SHORT_PERSON, ()),
        ("events", EVENTS, ("2025-12-31",)),
        ("life", LIFE, ("2026-09-20",)),
    ],
)
def test_whatever_the_room_the_list_keeps_to_it_and_grows_with_it(group, held, days):
    whole = _size(group, held)
    least = narrowed(group, KINDS, held, 0, days).held
    most_left_out = len(held.files) - len(least.files)
    before = set(least.files)

    for room in range(whole + 2):
        result = narrowed(group, KINDS, held, room, days)
        shown = set(result.held.files)
        left_out = {path for paths in result.hidden.values() for path in paths}

        # The line of what is left out is of the list: the size is taken with it.
        size = _size(group, result.held, len(left_out))
        assert result.fits is (whole <= room or _size(group, least, most_left_out) <= room), room
        assert size <= room or (not result.fits and result.held == least), room
        assert shown >= before, room  # more room never hides what less room showed
        assert shown | left_out == set(held.files) and not shown & left_out, room
        assert set(result.held.changed) == shown & set(held.changed), room
        before = shown
    assert before == set(held.files)


def test_a_group_nobody_has_a_kind_of_is_refused_as_its_request_is():
    with pytest.raises(ValueError, match="no kind of memory stands in the group 'no_such_group'"):
        narrowed("no_such_group", KINDS, Held(), 100, ())


def test_the_line_of_what_is_left_out_takes_room_of_its_own():
    # With short titles one file left out costs more than it saves -- the line that says so is
    # longer than the line of the file: a list a sign too long loses files until that is paid for.
    whole = _size("person", SHORT_PERSON)

    result = narrowed("person", KINDS, SHORT_PERSON, whole - 1, ())

    left_out = sum(len(paths) for paths in result.hidden.values())
    assert result.fits and left_out > 1
    assert _size("person", result.held, left_out) <= whole - 1
    # One file more would not fit with its line.
    more = _with(SHORT_PERSON, BY_THE_TIME[: len(result.held.files) + 1])
    assert _size("person", more, left_out - 1) > whole - 1


def test_a_list_that_fits_whole_is_shown_whole_though_a_part_with_its_line_would_fit_too():
    # The room for «all but one and the line» is more than the whole list takes: all is shown.
    all_but_one = _with(SHORT_PERSON, BY_THE_TIME[:4])
    room = _size("person", all_but_one, 1)

    assert room > _size("person", SHORT_PERSON)
    assert narrowed("person", KINDS, SHORT_PERSON, room, ()).held is SHORT_PERSON


# A group asked in parts of its kinds (the second rung): the list of a part is narrowed by the
# picture of the part -- what lies under its kinds alone; the files of the other kinds of the
# group are neither shown nor hidden.
OF_VALUES = [path for path in BY_THE_TIME if path.startswith(VALUES)]


def _part_size(held: Held, only, left_out: int = 0) -> int:
    return len("\n".join(shown_of_memory("person", KINDS, held, not_shown=left_out, only=only)))


def test_the_picture_of_a_part_holds_what_lies_under_its_kinds_alone():
    part = of_the_kinds("person", KINDS, PERSON, ["values"])

    assert set(part.files) == set(OF_VALUES) and set(part.changed) == set(OF_VALUES) - {
        f"{VALUES}/zametka.md"
    }
    assert set(part.folders) == {f"{VALUES}/home", f"{VALUES}/other", f"{VALUES}/work"}
    assert part.note == PERSON.note
    assert of_the_kinds("person", KINDS, PERSON, ["goals", "health", "values"]) == PERSON
    # The one file of a kind goes with its kind.
    motto = Held(whole={"motto": "Делай хорошо.", "profile": "чужой"})
    assert of_the_kinds("motto", KINDS, motto, ["motto"]).whole == {"motto": "Делай хорошо."}


@pytest.mark.parametrize("shown", range(len(OF_VALUES)))
def test_the_list_of_a_part_is_narrowed_by_the_files_of_its_kinds(shown):
    part = of_the_kinds("person", KINDS, PERSON, ["values"])
    wanted = _with(part, OF_VALUES[:shown])
    room = _part_size(wanted, ["values"], len(OF_VALUES) - shown)

    result = narrowed("person", KINDS, part, room, ())

    assert result.fits and result.held == wanted
    assert result.hidden == (
        {"values": tuple(sorted(OF_VALUES[shown:]))} if shown < len(OF_VALUES) else {}
    )
    # The file of the other kind of the group is nowhere: not this part's to show or to hide.
    assert f"{HEALTH}/other/spina.md" not in result.held.files
    assert "health" not in result.hidden


def test_the_list_of_a_part_that_fits_is_the_picture_of_the_part():
    part = of_the_kinds("person", KINDS, PERSON, ["values"])
    room = _part_size(part, ["values"])

    assert narrowed("person", KINDS, part, room, ()) == Narrowed(held=part)
    # The room of the part is less than the list of the group takes: asked whole, it is narrowed.
    assert room < _size("person", PERSON)
    assert narrowed("person", KINDS, PERSON, room, ()).hidden


def test_the_days_of_the_talk_are_kept_in_the_list_of_a_part():
    part = of_the_kinds("life", KINDS, LIFE, ["diary"])
    least = Held(
        folders={f"{DIARY}/2026": "", f"{DIARY}/2026/09": ""},
        files={THE_DAY[0]: LIFE.files[THE_DAY[0]]},
        changed={THE_DAY[0]: LIFE.changed[THE_DAY[0]]},
    )
    room = len("\n".join(shown_of_memory("life", KINDS, least, not_shown=2, only=["diary"])))

    result = narrowed("life", KINDS, part, room, ["2026-09-20"])

    assert len(part.files) == 3
    assert result.fits and result.held == least and set(result.hidden) == {"diary"}


@pytest.mark.parametrize("only", [[], ["diary"], ["values", "no_such_kind"]])
def test_a_picture_of_a_part_that_is_not_of_the_kinds_of_the_group_is_refused(only):
    with pytest.raises(ValueError, match="of the group 'person'"):
        of_the_kinds("person", KINDS, PERSON, only)


# A group that is asked in parts is cut in two along the tree: its kinds by the paths of their
# folders -- the kinds of one folder stand together -- the border where the lists of the two parts
# are nearest in length. A part is called by the group and its kinds. In the samples the paths
# run health (body), values (character), goals (drive).
def _list_of_the_kinds(group: str, held: Held, only) -> int:
    part = of_the_kinds(group, KINDS, held, only)
    return len("\n".join(shown_of_memory(group, KINDS, part)))


def test_a_group_is_cut_where_the_lists_of_its_parts_are_nearest_in_length():
    # Three kinds; the values hold nearly all and the goals nothing: the health stands alone.
    assert in_two("person", KINDS, PERSON) == (["health"], ["values", "goals"])
    assert _list_of_the_kinds("person", PERSON, ["goals"]) == 0
    assert _list_of_the_kinds("person", PERSON, ["values"]) > (
        _list_of_the_kinds("person", PERSON, ["health"])
    )
    # With the goals the heaviest of the three, the border moves: by the number of kinds it
    # would stand after the first; by the lists the goals stand alone.
    heavy_goals = Held(
        folders={**PERSON.folders, "person/drive/goals/now": ""},
        files={
            **PERSON.files,
            **{f"person/drive/goals/now/tsel_{n}.md": "Цель, о которой сказано" for n in range(40)},
        },
    )
    assert in_two("person", KINDS, heavy_goals) == (["health", "values"], ["goals"])


def test_the_kinds_of_one_folder_are_not_parted_by_the_names_of_the_kinds():
    # A kind whose folder lies beside the goals' and whose name comes last: by the names the two
    # of the folder «drive» would fall into different parts; by the paths they stand together.
    zeal = templates()["goals"]
    zeal = zeal.model_copy(
        update={
            "memory_type": "zeal",
            "directory": zeal.directory.replace("drive/goals", "drive/zeal"),
        }
    )
    kinds = [*KINDS, zeal]
    held = Held(
        files={
            f"{HEALTH}/other/a.md": "Здоровье",
            f"{VALUES}/work/a.md": "Ценность",
            "person/drive/goals/now/a.md": "Цель",
            "person/drive/zeal/now/a.md": "Рвение",
        }
    )

    assert in_two("person", kinds, held) == (["health", "values"], ["goals", "zeal"])
    assert name_of_the_part("person", kinds, ["zeal", "goals"]) == "person[goals,zeal]"


def test_the_border_stands_between_folders_while_there_is_one_to_stand_between():
    # The two kinds of the folder «drive» hold all there is, alike: by the lengths alone the
    # border would stand between them. It stands between folders -- the first there is -- and a
    # folder is cut only when it is all that is left.
    zeal = templates()["goals"]
    zeal = zeal.model_copy(
        update={
            "memory_type": "zeal",
            "directory": zeal.directory.replace("drive/goals", "drive/zeal"),
        }
    )
    kinds = [*KINDS, zeal]
    held = Held(
        files={
            **{f"person/drive/goals/now/tsel_{n}.md": "Цель, о которой сказано" for n in range(30)},
            **{f"person/drive/zeal/now/tsel_{n}.md": "Цель, о которой сказано" for n in range(30)},
        }
    )

    assert in_two("person", kinds, held) == (["health"], ["values", "goals", "zeal"])
    assert in_two("person", kinds, held, ["values", "goals", "zeal"]) == (
        ["values"],
        ["goals", "zeal"],
    )
    assert in_two("person", kinds, held, ["goals", "zeal"]) == (["goals"], ["zeal"])
    # With nothing in memory either: neither part is empty.
    assert in_two("person", kinds, Held(), ["goals", "zeal"]) == (["goals"], ["zeal"])


@pytest.mark.parametrize(
    "group, held", [("person", PERSON), ("person", SHORT_PERSON), ("life", LIFE), ("life", Held())]
)
def test_no_other_border_makes_the_two_lists_nearer_in_length(group, held):
    kinds = sorted(GROUPS[group], key=lambda name: (GROUPS[group][name].base, name))
    first, second = in_two(group, KINDS, held)

    assert first + second == kinds and first and second

    def apart(border: int) -> int:
        return abs(
            sum(_list_of_the_kinds(group, held, [name]) for name in kinds[:border])
            - sum(_list_of_the_kinds(group, held, [name]) for name in kinds[border:])
        )

    borders = range(1, len(kinds))
    assert apart(len(first)) == min(apart(border) for border in borders)
    # Of the borders that are as good, the earliest.
    assert len(first) == min(b for b in borders if apart(b) == apart(len(first)))


def test_with_nothing_to_tell_the_borders_apart_the_first_kind_stands_alone():
    assert in_two("person", KINDS, Held()) == (["health"], ["values", "goals"])


def test_a_part_of_a_group_is_cut_in_two_as_the_group_is():
    assert in_two("person", KINDS, PERSON, ["values", "health"]) == (["health"], ["values"])
    assert in_two("person", KINDS, PERSON, ["goals", "values"]) == (["values"], ["goals"])


@pytest.mark.parametrize("group, only", [("notes", None), ("person", ["values"]), ("events", None)])
def test_one_kind_cannot_be_cut_in_two(group, only):
    with pytest.raises(ValueError, match="one kind"):
        in_two(group, KINDS, Held(), only)


def test_a_part_is_called_by_the_group_and_its_kinds_and_a_group_by_itself():
    assert name_of_the_part("person", KINDS) == "person"
    assert name_of_the_part("person", KINDS, ["values", "goals", "health"]) == "person"
    assert name_of_the_part("person", KINDS, ["values", "goals"]) == "person[goals,values]"
    assert name_of_the_part("life", KINDS, ["diary"]) == "life[diary]"
    assert name_of_the_part("profile", KINDS, ["profile"]) == "profile"
    with pytest.raises(ValueError, match="of the group 'person'"):
        name_of_the_part("person", KINDS, ["diary"])
