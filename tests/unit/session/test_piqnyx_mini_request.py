# piqnyx: the text of the request of a mini extraction, made from the templates (TZ-mini 5.5).
# SPDX-License-Identifier: AGPL-3.0
"""The request of a mini extraction is made of the templates of the kinds and of what memory holds;
nothing of it is written for one talk or one person. Every word of it was measured on probes with
a builder of our own outside Viking; here the same text is made by Viking's code.

The texts to compare with (`fixtures/piqnyx_mini_request/expected`) were made by that measured
builder from the same small templates and memory that lie beside them: the code under test did not
write its own answers. A text is compared whole, to the letter.

A kind with a request of its own in its template (profile, identity, soul) gets that text with
its one file put in, the rule of what to write, the form of the answer and the other kinds.
Every other group gets the common request: who speaks in the talk, the kinds of the group with
the shape of their paths, the rule of the mark of doubt, the folders and the files that are there,
how to answer, and the other kinds.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

import pytest
from piqnyx_mini_samples import HELD, SAMPLES, templates

# `openviking.session` as the first import of the package fails on a circular import (PIQNYX.md).
from openviking import AsyncOpenViking  # noqa: F401
from openviking.session.memory.piqnyx_mini_groups import group_of, place_of
from openviking.session.memory.piqnyx_mini_normalizer import (
    DAY,
    FREE,
    LISTED,
    MONTH,
    NAME,
    YEAR,
    Kind,
)
from openviking.session.memory.piqnyx_mini_request import (
    Held,
    _listing,
    own_request,
    request,
    shown_of_memory,
)

OWN = sorted(
    path.stem
    for path in (SAMPLES / "expected").glob("*.txt")
    if path.stem.split("__")[0] in ("profile", "identity", "soul")
)


def _file(memory: str, kind: str) -> Optional[str]:
    """What is seen of the one file of a kind: its text without the hidden block, or None."""
    path = SAMPLES / "memory" / memory / f"{kind}.md"
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8").split("<!-- MEMORY_FIELDS")[0].strip()


def _asked(kind: str, memory: str = "full", **how) -> str:
    kinds = templates()
    return own_request(kinds[kind], kinds.values(), _file(memory, kind), **how)


def test_the_measured_texts_are_all_there():
    # Without them the comparison below would pass over nothing.
    assert len(OWN) == 14


@pytest.mark.parametrize("sample", OWN)
def test_a_request_of_a_kinds_own_reads_as_the_measured_one_to_the_letter(sample):
    kind, memory, mode = sample.split("__")

    asked = _asked(kind, memory, ranges=mode == "ranges")

    assert asked == (SAMPLES / "expected" / f"{sample}.txt").read_text(encoding="utf-8")


def test_the_file_of_the_kind_stands_wherever_the_template_asks_for_it():
    asked = _asked("soul")

    assert asked.splitlines()[0] == (
        "Характер ассистента: Спокойная и прямая. — и ещё раз: Спокойная и прямая."
    )


def test_a_kind_without_its_file_is_told_so_and_the_hidden_block_is_never_shown():
    assert "Вот профиль сейчас:\n(файла пока нет)\n" in _asked("profile", "none")
    assert "MEMORY_FIELDS" not in _asked("profile", "full")
    assert "Вот профиль сейчас:\n# Вит\n\n- живёт у моря\n" in _asked("profile", "full")


def _others(asked: str):
    lines = asked.split("\nДругие виды памяти:\n")
    return [line.split(" — ")[0] for line in lines[1].splitlines()] if len(lines) == 2 else None


def test_the_other_kinds_are_those_the_template_names():
    # All: every kind of the other groups, by name. A list: those of it that are kinds of other
    # groups, once each, in its order. None: the request ends with the form of the answer.
    every_other = ["activities", "diary", "events", "goals", "health", "identity", "misc", "motto"]
    every_other = [f"- {name}" for name in every_other + ["project_notes", "soul", "values"]]
    assert _others(_asked("profile")) == every_other
    assert _others(_asked("identity")) == ["- values", "- diary", "- soul"]
    assert _others(_asked("soul")) is None
    assert _asked("soul").endswith('"content": "…"}\n]}')


def test_a_line_of_another_kind_is_the_first_sentence_of_what_its_template_says():
    # Without the block of common rules, the line about the language and the names of kinds in
    # brackets.
    lines = _asked("profile").split("\nДругие виды памяти:\n")[1].splitlines()

    assert lines == [
        "- activities — Чем человек занят.",
        "- diary — Дневник дня без точки в конце",
        "- events — Событие с датой.",
        "- goals — Цели человека (не мечты): к чему он идёт?",
        "- health — Здоровье человека.",
        "- identity — Образ ассистента: кто он и как выглядит.",
        "- misc — Разное, что не подошло никуда.",
        "- motto — Девиз человека.",
        "- project_notes — Заметки по проектам человека.",
        "- soul — Характер ассистента.",
        "- values — Что человек ценит и чем дорожит!",
    ]


def test_the_numbers_of_the_messages_are_asked_for_only_when_told_to():
    without, with_them = _asked("profile"), _asked("profile", ranges=True)

    assert "ranges" not in without
    assert (
        "\nranges — номера сообщений, откуда взято, например 12-15 или 3,7; ставь их у" in with_them
    )
    assert '"target": "profile.md", "ranges": "12-15", "content": "…"}' in with_them


def test_the_text_does_not_follow_the_order_the_loader_gives_the_kinds_in():
    kinds = templates()
    by_name = sorted(kinds.values(), key=lambda schema: schema.memory_type)
    measured = (SAMPLES / "expected" / "profile__full__plain.txt").read_text(encoding="utf-8")

    for every in (by_name, reversed(by_name), iter(by_name)):
        assert own_request(kinds["profile"], every, _file("full", "profile")) == measured


@pytest.mark.parametrize("kind", ["values", "diary", "events"])
def test_a_kind_that_is_not_of_one_file_with_a_request_of_its_own_is_refused(kind):
    # Only a kind of one file with its own text was measured so: anything else is told aloud.
    kinds = templates()

    with pytest.raises(ValueError, match=f"the kind '{kind}'"):
        own_request(kinds[kind], kinds.values(), None)


def test_each_half_of_that_is_needed():
    kinds = templates()
    many_files = kinds["values"].model_copy(update={"piqnyx_extract_prompt": "Вот файл: {file}"})
    no_text = kinds["soul"].model_copy(update={"piqnyx_extract_prompt": ""})

    with pytest.raises(ValueError, match="the kind 'values'"):
        own_request(many_files, [*kinds.values()], None)
    with pytest.raises(ValueError, match="the kind 'soul'"):
        own_request(no_text, [*kinds.values()], None)


# A group of one file in the root has no folder of its own: a note has nowhere to come from, and
# one handed in all the same is not shown.
ASKED = {**HELD, "motto": replace(HELD["motto"], note="Нет такой папки.")}
COMMON = sorted(
    path.stem for path in (SAMPLES / "expected").glob("*.txt") if path.stem.split("__")[0] in HELD
)


def _common(sample: str, held: Optional[Held] = None, every=None) -> str:
    """The request of the group a measured text is named after, asked for as the name says."""
    group, memory, mode, sides = sample.split("__")
    named = sides == "names"
    return request(
        group,
        templates().values() if every is None else every,
        held or (ASKED[group] if memory == "full" else Held()),
        user="Вит" if named else "",
        assistant="Эва" if named else "",
        ranges=mode == "ranges",
    )


def _measured(sample: str) -> str:
    return (SAMPLES / "expected" / f"{sample}.txt").read_text(encoding="utf-8")


def test_the_measured_texts_of_the_common_request_are_all_there():
    assert len(COMMON) == 10


@pytest.mark.parametrize("sample", COMMON)
def test_the_request_of_a_group_reads_as_the_measured_one_to_the_letter(sample):
    assert _common(sample) == _measured(sample)


@pytest.mark.parametrize("sample", OWN)
def test_a_group_of_one_kind_with_a_request_of_its_own_gets_that_request(sample):
    kind, memory, mode = sample.split("__")
    file = _file(memory, kind)
    held = Held(note="Не для этого запроса.", whole={} if file is None else {kind: file})

    asked = request(kind, templates().values(), held, user="Вит", ranges=mode == "ranges")

    assert asked == _measured(sample)


@pytest.mark.parametrize("sample", ["person__full__plain__names", "life__full__ranges__names"])
def test_the_text_of_a_group_does_not_follow_the_order_it_was_given_things_in(sample):
    # Neither the order the loader gives the kinds in, nor the order the storage lists memory in.
    group = sample.split("__")[0]
    held = HELD[group]
    backwards = Held(
        note=held.note,
        folders=dict(reversed(held.folders.items())),
        files=dict(reversed(held.files.items())),
    )
    by_name = sorted(templates().values(), key=lambda schema: schema.memory_type)

    assert _common(sample, backwards, reversed(by_name)) == _measured(sample)


def test_each_side_without_a_name_is_called_by_its_role():
    asked = request("notes", templates().values(), Held(), user="  ", assistant="Эва")

    assert "в записях называй «человек», того, кто пишет с ролью assistant, — «Эва»." in asked
    assert "**Что о том, кого ты называешь «человек», говорит не он сам" in asked


def test_a_file_is_listed_though_nobody_listed_its_folder():
    # Whoever lists memory gives every folder; should one be missing, its file is not lost.
    held = Held(files={"notes/misc/other/klyuchi.md": "Ключи"})

    asked = request("notes", templates().values(), held)

    assert "уже есть:\nnotes/misc/other/\nnotes/misc/other/klyuchi.md — Ключи\n\nКак" in asked


def test_what_lies_under_another_kind_is_not_listed():
    # Neither what lies in another group, nor a folder whose name only begins like the kind's.
    alien = {"notes/miscellany/chuzhoe.md": "Чужое", **HELD["person"].files}
    held = Held(
        files={**HELD["notes"].files, **alien},
        folders={"notes/miscellany": "", **HELD["person"].folders},
    )

    asked = request("notes", templates().values(), held)

    listed = asked.split("уже есть:\n")[1].split("\n\nКак ответить.")[0]
    assert listed == "notes/misc/other/\nnotes/misc/other/klyuchi.md — Ключи"


def test_an_empty_file_of_a_kind_of_one_file_is_shown_as_it_is():
    asked = request("motto", templates().values(), Held(whole={"motto": ""}))

    assert "уже есть:\nmotto.md — файл целиком:\n\n\nКак ответить." in asked


def test_a_request_of_its_own_is_only_for_a_kind_alone_in_its_group():
    kinds = templates()
    kinds["goals"] = kinds["goals"].model_copy(update={"piqnyx_extract_prompt": "Свой: {file}"})

    asked = _common("person__full__plain__names", every=kinds.values())

    assert asked == _measured("person__full__plain__names")


def test_the_note_of_the_group_is_left_out_when_its_first_sixty_letters_repeat_a_kind():
    # A folder of a group with one kind is noted with the words of that kind's description.
    said = "Разное, что не подошло никуда, и ещё много слов, чтобы описание вышло длиннее."
    kinds = templates()
    kinds["misc"] = kinds["misc"].model_copy(update={"description": said})
    repeats = said[:60] + " А дальше подпись говорит совсем другое."
    differs = said[:59] + "! А дальше подпись говорит совсем другое."

    assert len(said) > 60 and not said[59].isspace()
    assert "за группу notes. В группе" in request("notes", kinds.values(), Held(note=repeats))
    assert f"за группу notes — {differs.rstrip('.')}. В группе" in request(
        "notes", kinds.values(), Held(note=differs)
    )


def test_the_sample_with_a_date_is_of_the_first_dated_kind_by_name():
    kinds = templates()
    place = kinds["diary"].directory.replace("days/diary", "days/weeks")
    weeks = kinds["diary"].model_copy(update={"memory_type": "weeks", "directory": place})

    asked = request("life", [weeks, *kinds.values()], Held())

    samples = asked.split('{"records": [\n')[1].split("\n]}")[0].splitlines()
    assert [line.split('"kind": "')[1].split('"')[0] for line in samples] == [
        "activities",
        "activities",
        "activities",
        "diary",
    ]


def test_a_group_nobody_has_a_kind_of_is_refused():
    with pytest.raises(ValueError, match="no_such_group"):
        request("no_such_group", templates().values(), Held())


# While the file of a kind holds no name, its request asks for the name (TZ-mini 3.3): the words are
# the template's own (`name_hint`), and whether the name is there the caller knows.
UNNAMED = sorted(path.stem for path in (SAMPLES / "expected" / "unnamed").glob("*.txt"))


def _unnamed(sample: str) -> str:
    return (SAMPLES / "expected" / "unnamed" / f"{sample}.txt").read_text(encoding="utf-8")


def test_the_measured_texts_of_a_request_for_a_file_without_a_name_are_all_there():
    assert len(UNNAMED) == 11


@pytest.mark.parametrize("sample", UNNAMED)
def test_a_request_for_a_file_without_a_name_reads_as_the_measured_one_to_the_letter(sample):
    kind, memory, mode = sample.split("__")

    asked = _asked(kind, memory, ranges=mode == "ranges", unnamed=True)

    assert asked == _unnamed(sample)


@pytest.mark.parametrize("sample", UNNAMED)
def test_a_group_with_a_request_of_its_own_passes_on_that_the_name_is_not_there(sample):
    kind, memory, mode = sample.split("__")
    file = _file(memory, kind)
    held = Held(whole={} if file is None else {kind: file})

    asked = request(kind, templates().values(), held, ranges=mode == "ranges", unnamed=True)

    assert asked == _unnamed(sample)


def test_the_hints_about_the_name_are_the_ones_that_were_measured():
    # The name comes as a record of its own, with a field: the code lays it into the file with no
    # merge (TZ-mini 3.3; proba-2512n).
    assert templates()["profile"].piqnyx_name_hint == (
        "Имени человека в профиле ещё нет. Имя — только то, как к нему обращаются в самих репликах "
        "или как он сам себя назвал. Подпись отправителя в служебных строках и шапках сообщений — "
        "не имя, даже если другого имени в переписке нет; полное имя по краткому не достраивай; "
        "ласковые прозвища и шутливые клички именем не считай. Нашлось такое имя — отдай его "
        'отдельной записью, где вместо content стоит "fields": {"name": "<имя>"}: только само имя, '
        "буква в букву, как оно там написано, без пояснений и дат; отдельной строкой в content имя "
        "не пиши. Не нашлось — такой записи не делай."
    )
    assert templates()["identity"].piqnyx_name_hint == (
        "Имени ассистента в карточке ещё нет: если он назвался сам или человек его назвал, отдай "
        'имя отдельной записью, где вместо content стоит "fields": {"name": "<имя>"}: только само '
        "имя, без пояснений. Ласковые прозвища и шутливые клички именем не считай. Отдельной "
        "строкой в content имя не пиши."
    )


def test_the_hint_stands_right_after_the_file_with_an_empty_line_between():
    hint = templates()["identity"].piqnyx_name_hint

    assert f"Файл сейчас:\n# Эва\n\nРыжая, с веснушками.\n\n{hint}\n" in _asked(
        "identity", unnamed=True
    )
    assert f"Файл сейчас:\n(файла пока нет)\n\n{hint}\n" in _asked("identity", "none", unnamed=True)


def test_a_kind_whose_template_has_no_hint_is_asked_as_ever():
    assert templates()["soul"].piqnyx_name_hint == ""
    assert _asked("soul", unnamed=True) == _asked("soul")


def test_the_hint_goes_wherever_the_file_goes():
    # The file is put in wherever the template says `{file}`, and the hint is said of the file.
    kinds = templates()
    soul = kinds["soul"].model_copy(update={"piqnyx_name_hint": "Имени нет."})

    asked = own_request(soul, kinds.values(), "Спокойная.", unnamed=True)

    assert asked.splitlines()[:3] == [
        "Характер ассистента: Спокойная.",
        "",
        "Имени нет. — и ещё раз: Спокойная.",
    ]


@pytest.mark.parametrize("sample", OWN)
def test_a_request_is_not_given_the_hint_unless_told_that_the_name_is_not_there(sample):
    kind, memory, mode = sample.split("__")

    assert _asked(kind, memory, ranges=mode == "ranges", unnamed=False) == _measured(sample)


@pytest.mark.parametrize("sample", COMMON)
def test_the_common_request_has_no_hint_to_give(sample):
    group, memory, mode, sides = sample.split("__")
    named = sides == "names"

    asked = request(
        group,
        templates().values(),
        ASKED[group] if memory == "full" else Held(),
        user="Вит" if named else "",
        assistant="Эва" if named else "",
        ranges=mode == "ranges",
        unnamed=True,
    )

    assert asked == _measured(sample)


# A new record holds the fields of its kind, not a text: the code makes the file of them with no
# request to a model (TZ-mini 5.3.2, 5.5; measured on the probes of 25.12).
THE_FIELDS = "Поля новой записи (fields): "


def _said_of(asked: str, kind: str) -> list:
    """The lines a request says of a kind of its group, from the line after its heading on."""
    return asked.split(f"\n### {kind}\n")[1].split("\n\n")[0].splitlines()


def test_a_kind_shows_the_fields_of_a_new_record_after_all_else_it_says_of_itself():
    # Each with what its template says of it, in one line; the fields in the template's order.
    asked = request("person", templates().values(), Held())

    assert _said_of(asked, "values")[-2:] == [
        "Особенности: Проверка: это о нём самом?",
        f"{THE_FIELDS}detail — Что именно ценит.",
    ]
    assert _said_of(asked, "health")[-2:] == [
        "Путь файла: person/body/health/<папка из списка>/<имя файла>.md",
        f"{THE_FIELDS}detail — Подробности.; status — active или resolved.",
    ]
    assert not any(line.startswith(THE_FIELDS) for line in _said_of(asked, "goals"))


def test_what_the_path_is_made_of_and_the_numbers_of_the_messages_are_not_fields_to_fill():
    # The parts of the path the model gives in `path`; the numbers are a key of the record.
    templates_ = templates()
    assert [f.name for f in templates_["events"].fields] == ["event_name", "summary", "ranges"]

    events = request("events", templates_.values(), Held())
    life = request("life", templates_.values(), Held())

    assert _said_of(events, "events")[-1] == f"{THE_FIELDS}summary — Что случилось."
    assert _said_of(life, "diary")[-1] == f"{THE_FIELDS}content — Что было за день."


def test_a_kind_with_nothing_but_its_path_shows_no_fields_and_its_new_record_keeps_the_text():
    asked = request("notes", templates().values(), Held())

    assert THE_FIELDS not in asked
    assert '"path": "notes/misc/<папка из списка>/<имя файла>.md", "content": "…"}' in asked
    assert '"fields"' not in asked


def test_the_rules_of_the_fields_stand_right_after_the_rule_of_a_new_record():
    lines = request("events", templates().values(), Held(), ranges=True).splitlines()
    (at,) = [n for n, line in enumerate(lines) if line.startswith("- new — новое, для чего")]

    assert lines[at + 1] == (
        "У new вместо content — fields: каждое поле из «Поля новой записи» своего вида, по его "
        "описанию, по-русски; поле, о котором в переписке ничего нет, — пустая строка."
    )
    assert lines[at + 2] == (
        "Сначала найди находки: одна находка — одна запись; потом заполняй поля. Запись заводи и "
        "тогда, когда известно мало: заполни поля тем, что есть в переписке, остальные оставь "
        "пустыми. Из-за пустых полей запись не пропускай, разные предметы в одну запись не собирай."
    )
    assert lines[at + 3] == (
        "Слова «накапливается», «обновляй», «при обновлении» в описаниях полей — про будущие "
        "дополнения файла; сейчас пиши только то, что принесла эта переписка."
    )
    assert lines[at + 4].startswith("Дату в путь подставит код по ranges; ranges — номера")


def test_the_answer_is_asked_for_with_the_fields_in_mind():
    asked = request("person", templates().values(), Held())

    assert (
        "\nОтвет — только JSON, без текста до и после, только с полями из образца; content и "
        'значения fields — по этому же правилу:\n{"records": [\n' in asked
    )


def test_a_new_record_is_shown_with_every_field_of_its_kind_and_the_others_as_they_were():
    # Without goals the first kind of the group is one with two fields.
    every = [schema for schema in templates().values() if schema.memory_type != "goals"]

    asked = request("person", every, Held(), ranges=True)

    samples = asked.split('{"records": [\n')[1].split("\n]}")[0].splitlines()
    path = '"path": "person/body/health/<папка из списка>/<имя файла>.md", "ranges": "12-15"'
    assert samples[0] == (
        ' {"kind": "health", "intent": "add", "target": "<путь файла из списка>", '
        '"ranges": "12-15", "content": "…"},'
    )
    assert samples[1] == (
        ' {"kind": "health", "intent": "new", "target": "new", '
        + path
        + ', "fields": {"detail": "…", "status": "…"}},'
    )
    assert samples[2].endswith(
        '"fields": {"detail": "…"}, "doubt": "<имя другого вида, если находка подходит и под него>"}'
    )


# The table of the days of a talk, as `talk_of` gives it (TZ-mini 5.5).
DAYS = (
    "Дни переписки: 2026-11-18, среда — сообщения 0–120; 2026-11-19, четверг — сообщения 121–255."
)
ONE_DAY = "Запись с датой в пути делай из сообщений одного дня."
OF_ONE_DAY = [sample for sample in COMMON if sample.startswith("life__")]


def _with_the_days(sample: str, days: str = DAYS) -> str:
    """The request of the group a measured text is named after, the days of the talk handed in."""
    group, memory, mode, sides = sample.split("__")
    named = sides == "names"
    return request(
        group,
        templates().values(),
        ASKED[group] if memory == "full" else Held(),
        user="Вит" if named else "",
        assistant="Эва" if named else "",
        ranges=mode == "ranges",
        days=days,
    )


def test_the_samples_of_a_group_that_keeps_a_file_a_day_are_there():
    assert len(OF_ONE_DAY) == 2


@pytest.mark.parametrize("sample", OF_ONE_DAY)
def test_a_group_that_keeps_a_file_a_day_is_told_the_days_of_the_talk(sample):
    # Right after the line about the date in the path: the days with the numbers of their
    # messages, and the rule. The model cut the days by the sense of the talk before -- an evening
    # digest about «morning coffee» began the next day for it -- and a day lost its page.
    measured = _measured(sample).split("\n")
    (at,) = [n for n, line in enumerate(measured) if line.startswith("Дату в путь подставит")]
    told = measured[: at + 1] + [f"{DAYS} {ONE_DAY}"] + measured[at + 1 :]

    assert _with_the_days(sample) == "\n".join(told)


@pytest.mark.parametrize("sample", OF_ONE_DAY)
def test_a_talk_with_no_days_to_tell_of_leaves_the_request_as_it_was(sample):
    assert _with_the_days(sample, days="") == _measured(sample)


@pytest.mark.parametrize("sample", [sample for sample in COMMON if sample not in OF_ONE_DAY])
def test_no_other_group_is_told_the_days(sample):
    # Events too: their file has a date and a name, not a day -- their days were right without it.
    assert _with_the_days(sample) == _measured(sample)


@pytest.mark.parametrize("sample", OWN)
def test_a_request_of_a_kinds_own_is_not_told_the_days(sample):
    kind, memory, mode = sample.split("__")
    file = _file(memory, kind)
    held = Held(whole={} if file is None else {kind: file})

    asked = request(kind, templates().values(), held, ranges=mode == "ranges", days=DAYS)

    assert asked == _measured(sample)


# What a request shows of memory is also told apart from the request (TZ-mini 5.4.20): the spill
# writes the size of it into its journal, and the size is true only if the lines are the very ones
# the request shows.
def _listed_in(asked: str) -> str:
    return asked.split("уже есть:\n")[1].split("\n\nКак ответить.")[0]


@pytest.mark.parametrize("group", sorted(HELD))
def test_the_lines_that_show_memory_are_the_ones_the_request_of_the_group_shows(group):
    shown = shown_of_memory(group, templates().values(), ASKED[group])

    assert shown
    assert "\n".join(shown) == _listed_in(request(group, templates().values(), ASKED[group]))


@pytest.mark.parametrize("group", sorted(HELD))
def test_an_empty_memory_is_shown_with_no_lines(group):
    # The request says so in words of its own: they are not what memory holds.
    assert shown_of_memory(group, templates().values(), Held()) == []
    assert _listed_in(request(group, templates().values(), Held())) == "(пока ничего нет)"


@pytest.mark.parametrize("kind", ["profile", "identity", "soul"])
def test_a_request_of_a_kinds_own_shows_of_memory_the_file_of_the_kind(kind):
    file = _file("full", kind)
    alien = {
        name: "чужой файл" for name in ("profile", "identity", "soul", "motto") if name != kind
    }
    held = Held(note="Не для этого запроса.", whole={kind: file, **alien})

    assert file
    assert shown_of_memory(kind, templates().values(), held) == [file]
    assert file in request(kind, templates().values(), held)
    assert shown_of_memory(kind, templates().values(), Held(whole=alien)) == []


def test_the_lines_show_nothing_of_what_lies_under_another_kind():
    alien = {"notes/miscellany/chuzhoe.md": "Чужое", **HELD["person"].files}
    held = Held(
        files={**HELD["notes"].files, **alien},
        folders={"notes/miscellany": "", **HELD["person"].folders},
        whole={"motto": "Чужой девиз."},
    )

    assert shown_of_memory("notes", templates().values(), held) == [
        "notes/misc/other/",
        "notes/misc/other/klyuchi.md — Ключи",
    ]


def test_the_lines_do_not_follow_the_order_things_were_given_in():
    held = HELD["person"]
    backwards = Held(
        note=held.note,
        folders=dict(reversed(held.folders.items())),
        files=dict(reversed(held.files.items())),
    )
    by_name = sorted(templates().values(), key=lambda schema: schema.memory_type)

    assert shown_of_memory("person", reversed(by_name), backwards) == shown_of_memory(
        "person", by_name, held
    )


def test_the_lines_of_a_group_nobody_has_a_kind_of_are_refused_as_its_request_is():
    with pytest.raises(ValueError, match="no kind of memory stands in the group 'no_such_group'"):
        shown_of_memory("no_such_group", templates().values(), Held())


# The list is drawn in one pass over the files (TZ-mini 5.4.20, step С4а): drawn folder by folder
# over all the files, a large memory took seconds. What is drawn is the same to the letter -- the
# slow way stands here as the sample, plain to read.
def _listed_the_slow_way(kinds, held):
    lines = []
    for kind in kinds:
        if kind.file:
            whole = held.whole.get(kind.name)
            if whole is not None:
                lines += [f"{kind.file} — файл целиком:", whole]
            continue
        under = f"{kind.base}/"
        files = {path: title for path, title in held.files.items() if path.startswith(under)}
        folders = {path for path in held.folders if path.startswith(under)}
        folders |= {path.rsplit("/", 1)[0] for path in files}
        for folder in sorted(folders | {kind.base}):
            if folder != kind.base:
                note = held.folders.get(folder, "")
                lines.append(f"{folder}/" + (f" — {note}" if note else ""))
            lines += [
                f"{path} — {title}"
                for path, title in sorted(files.items())
                if path.rsplit("/", 1)[0] == folder
            ]
    return lines


_VALUES = Kind("values", base="person/character/values", parts=(LISTED, NAME))
_HEALTH = Kind("health", base="person/body/health", parts=(LISTED, NAME))
_DIARY = Kind("diary", base="life/days/diary", parts=(YEAR, MONTH, DAY))
_EVENTS = Kind("events", base="events", parts=(YEAR, MONTH, DAY, NAME))
_THINGS = Kind("things", base="things", parts=(FREE, NAME))
_INNER = Kind("inner", base="things/inner", parts=(LISTED, NAME))  # a folder inside another kind's
_MOTTO = Kind("motto", file="motto.md")
_MEMORIES = {
    "nothing at all": Held(),
    "folders and no files": Held(
        folders={"person/character/values/work": "о работе", "events/2026": ""}
    ),
    "a file in the folder of the kind itself": Held(
        files={"person/character/values/zametka.md": "Прямо в папке", "things/veshch.md": ""}
    ),
    "a file whose folder nobody listed": Held(
        folders={"person/character/values/home": ""},
        files={"person/character/values/work/chestnost.md": "Честность"},
    ),
    "folders that sort between the files of other folders": Held(
        folders={"things/a": "", "things/a_b": "вторая", "things/a/b": "глубже"},
        files={
            "things/a/z.md": "Я",
            "things/a/a.md": "А",
            "things/a_b/m.md": "М",
            "things/a/b/k.md": "К",
            "things/a.md": "файл с именем папки",
        },
    ),
    "days and events": Held(
        folders={
            "life/days/diary/2026": "",
            "life/days/diary/2026/09": "",
            "events/2026/09/20": "",
        },
        files={
            "life/days/diary/2026/09/20.md": "20.md",
            "life/days/diary/2026/09/03.md": "03.md",
            "life/days/diary/2025/12/31.md": "31.md",
            "events/2026/09/20/vstrecha.md": "2026-09-20 Встреча у моря",
            "events/2026/09/20/avtobus.md": "2026-09-20 Автобус",
            "events/2026/08/02/dozhd.md": "",
        },
    ),
    "a kind inside another kind": Held(
        folders={"things/inner/deep": "глубокая", "things/outer": "", "things/inner": "папка вида"},
        files={
            "things/inner/deep/x.md": "Икс",
            "things/outer/y.md": "Игрек",
            "things/inner/w.md": "В",
        },
    ),
    "a file of one kind, other groups' things, a name that only begins alike": Held(
        folders={"person/character/values_old/x": "", "elsewhere/a": ""},
        files={"person/character/values_old/x/f.md": "Чужой", "elsewhere/a/g.md": "Чужой"},
        whole={"motto": "Делай хорошо.", "profile": "чужой файл"},
    ),
}
_ALL = (_VALUES, _HEALTH, _DIARY, _EVENTS, _THINGS, _INNER, _MOTTO)


@pytest.mark.parametrize("memory", sorted(_MEMORIES))
@pytest.mark.parametrize("backwards", [False, True])
def test_the_list_is_drawn_as_the_slow_way_draws_it(memory, backwards):
    held = _MEMORIES[memory]
    if backwards:
        held = Held(
            note=held.note,
            folders=dict(reversed(held.folders.items())),
            files=dict(reversed(held.files.items())),
            whole=held.whole,
        )

    for kinds in (_ALL, tuple(reversed(_ALL)), (_THINGS,), (_INNER,), (_EVENTS, _DIARY)):
        assert _listing(kinds, held) == _listed_the_slow_way(kinds, _MEMORIES[memory]), kinds


def test_the_memories_the_list_is_compared_on_hold_what_they_are_named_after():
    # A sample that drew nothing would compare nothing.
    drawn = {name: _listed_the_slow_way(_ALL, held) for name, held in _MEMORIES.items()}
    assert drawn["nothing at all"] == []
    assert all(lines for name, lines in drawn.items() if name != "nothing at all")
    assert drawn["a file whose folder nobody listed"] == [
        "person/character/values/home/",
        "person/character/values/work/",
        "person/character/values/work/chestnost.md — Честность",
    ]
    assert drawn["a kind inside another kind"].count("things/inner/deep/x.md — Икс") == 2
    assert drawn["folders that sort between the files of other folders"][:3] == [
        "things/a.md — файл с именем папки",
        "things/a/",
        "things/a/a.md — А",
    ]


@pytest.mark.parametrize("sample", COMMON)
def test_the_lists_of_the_samples_are_drawn_as_the_slow_way_draws_them(sample):
    group = sample.split("__")[0]
    kinds = [
        place_of(schema) for schema in sorted(templates().values(), key=lambda s: s.memory_type)
    ]

    assert _listing(kinds, ASKED[group]) == _listed_the_slow_way(kinds, ASKED[group])


# When a part of the files of a group is not shown, the list ends with a line that says so
# (TZ-mini 5.4.20). The words were chosen and are not measured: they wait for a large memory.
NOT_SHOWN = (
    "Список неполный: не показано файлов — {count} (они есть в памяти, но сюда не поместились). "
    "Если нужного файла в списке нет — это new."
)


@pytest.mark.parametrize("sample", COMMON)
def test_nothing_left_out_and_the_request_is_as_it_was(sample):
    group, memory, mode, sides = sample.split("__")
    held = ASKED[group] if memory == "full" else Held()
    named = {"user": "Вит", "assistant": "Эва"} if sides == "names" else {}

    asked = request(
        group, templates().values(), held, ranges=mode == "ranges", not_shown=0, **named
    )

    assert asked == _measured(sample)


@pytest.mark.parametrize("group", sorted(HELD))
@pytest.mark.parametrize("count", [1, 1240])
def test_files_left_out_are_told_of_in_the_last_line_of_the_list(group, count):
    plain = request(group, templates().values(), ASKED[group])

    asked = request(group, templates().values(), ASKED[group], not_shown=count)

    said = NOT_SHOWN.format(count=count)
    assert _listed_in(asked) == _listed_in(plain) + "\n" + said
    # Nothing else of the request is other than it was.
    assert asked == plain.replace("\n\nКак ответить.", f"\n{said}\n\nКак ответить.", 1)
    assert plain.count("\n\nКак ответить.") == 1


def test_a_list_with_nothing_shown_and_files_left_out_does_not_say_that_nothing_is_there():
    asked = request("notes", templates().values(), Held(), not_shown=7)

    assert _listed_in(asked) == NOT_SHOWN.format(count=7)
    assert "(пока ничего нет)" not in asked


@pytest.mark.parametrize("count", [0, 3])
@pytest.mark.parametrize("group", sorted(HELD))
def test_the_lines_that_show_memory_have_the_line_of_what_is_left_out(group, count):
    shown = shown_of_memory(group, templates().values(), ASKED[group], not_shown=count)

    asked = request(group, templates().values(), ASKED[group], not_shown=count)
    assert "\n".join(shown) == _listed_in(asked)
    assert (shown[-1] == NOT_SHOWN.format(count=3)) is (count == 3)


@pytest.mark.parametrize("kind", ["profile", "identity", "soul"])
def test_a_request_of_a_kinds_own_has_no_line_of_what_is_left_out(kind):
    # There is one file there and it is shown whole: nothing can be left out.
    held = Held(whole={kind: _file("full", kind)})

    assert request(kind, templates().values(), held, not_shown=5) == request(
        kind, templates().values(), held
    )
    assert shown_of_memory(kind, templates().values(), held, not_shown=5) == [held.whole[kind]]


# A group whose list does not fit a request is asked in parts of its kinds (TZ-mini 5.4.20, the
# second rung): the request of a group for some of its kinds alone. It is made of what the request
# of the group is made of; the kinds of the group that are not asked about stand among «the other
# kinds» at its end -- before, the model chose between them in one request.
def _headings(asked: str) -> list:
    return [line[4:] for line in asked.splitlines() if line.startswith("### ")]


def _other_kinds(asked: str) -> list:
    if "Другие виды памяти" not in asked:
        return []
    tail = asked.split("Другие виды памяти")[1]
    return [line[2:].split(" — ")[0] for line in tail.splitlines() if line.startswith("- ")]


def _sampled_kinds(asked: str) -> set:
    form = asked.split('{"records": [\n')[1].split("\n]}")[0]
    return {line.split('"kind": "')[1].split('"')[0] for line in form.splitlines()}


@pytest.mark.parametrize("group", ["person", "life", "notes", "events", "motto"])
def test_asked_about_all_its_kinds_a_group_is_asked_as_ever(group):
    kinds = [name for name, schema in templates().items() if group_of(place_of(schema)) == group]

    for only in (kinds, list(reversed(kinds))):
        assert request(group, templates().values(), ASKED[group], only=only) == request(
            group, templates().values(), ASKED[group]
        )
        assert shown_of_memory(group, templates().values(), ASKED[group], only=only) == (
            shown_of_memory(group, templates().values(), ASKED[group])
        )


def test_a_part_of_the_kinds_of_a_group_is_asked_about_alone():
    whole = request("person", templates().values(), ASKED["person"], user="Вит", ranges=True)

    asked = request(
        "person", templates().values(), ASKED["person"], user="Вит", ranges=True, only=["values"]
    )

    assert _headings(whole) == ["goals", "health", "values"] and _headings(asked) == ["values"]
    assert _sampled_kinds(asked) == {"values"}
    # Only the folders and the files of the kind asked about.
    assert _listed_in(asked).splitlines() == [
        line for line in _listed_in(whole).splitlines() if line.startswith("person/character/")
    ]
    # The kinds of the group that are not asked about are other kinds now, by their names.
    assert _other_kinds(asked) == sorted(set(templates()) - {"values"})
    assert {"goals", "health"} <= set(_other_kinds(asked))
    assert not {"goals", "health"} & set(_other_kinds(whole))
    # The words around are those of the request of the group.
    assert (
        asked.split("\n\nЧто относится к твоей группе:")[0]
        == (whole.split("\n\nЧто относится к твоей группе:")[0])
    )


@pytest.mark.parametrize(
    "group, first, second",
    [
        ("person", ["goals", "health"], ["values"]),
        ("person", ["goals"], ["health", "values"]),
        ("life", ["activities"], ["diary", "project_notes"]),
    ],
)
def test_the_parts_of_a_group_together_are_the_group(group, first, second):
    kinds = templates().values()
    whole = request(group, kinds, ASKED[group])
    parts = [request(group, kinds, ASKED[group], only=only) for only in (first, second)]
    lists = [shown_of_memory(group, kinds, ASKED[group], only=only) for only in (first, second)]

    assert _headings(parts[0]) + _headings(parts[1]) == _headings(whole)
    assert lists[0] + lists[1] == _listed_in(whole).splitlines()
    for asked, listed, only in zip(parts, lists, (first, second), strict=True):
        assert sorted(_other_kinds(asked) + only) == sorted(templates())
        # A part that holds nothing yet says so, as a group does.
        assert _listed_in(asked).splitlines() == (listed or ["(пока ничего нет)"])


def _person_with(neighbours):
    kinds = templates()
    for name in ("goals", "health", "values"):
        kinds[name] = kinds[name].model_copy(update={"piqnyx_neighbours": neighbours})
    return kinds


def test_the_kinds_left_out_of_a_part_stand_after_the_others_the_templates_name():
    # The templates name diary and events, in that order; the kinds of the group come after, by
    # their names, once each.
    kinds = _person_with(["diary", "events", "health"])

    assert _other_kinds(request("person", kinds.values(), Held(), only=["values"])) == [
        "diary",
        "events",
        "goals",
        "health",
    ]
    assert _other_kinds(request("person", kinds.values(), Held())) == ["diary", "events"]


def test_a_group_whose_templates_name_no_other_kinds_names_the_kinds_left_out_of_a_part():
    kinds = _person_with("none")
    whole = request("person", kinds.values(), Held())
    with_a_mark = request("person", kinds.values(), Held(), only=["values"])
    without = request("person", kinds.values(), Held(), only=["health"])

    assert _other_kinds(whole) == [] and "Подходит ТОЛЬКО" not in whole
    assert _other_kinds(with_a_mark) == ["goals", "health"]
    assert _other_kinds(without) == ["goals", "values"]
    # The rule of the mark of doubt is there when there are other kinds and a kind that marks.
    assert "Подходит ТОЛЬКО под виды твоей группы" in with_a_mark
    assert "Подходит ТОЛЬКО" not in without and '"doubt"' not in without


def test_a_part_of_one_kind_is_asked_by_the_common_request_though_the_kind_has_one_of_its_own():
    # A request of its own is for a kind alone in its GROUP, not alone in a part of it.
    kinds = templates()
    kinds["goals"] = kinds["goals"].model_copy(update={"piqnyx_extract_prompt": "Свой: {file}"})

    held = Held(
        folders={"person/drive/goals/now": "на сейчас"},
        files={"person/drive/goals/now/dom.md": "Дом"},
        whole={"goals": "не файл этого вида"},
    )

    asked = request("person", kinds.values(), held, only=["goals"])

    assert _headings(asked) == ["goals"] and "Свой:" not in asked
    assert shown_of_memory("person", kinds.values(), held, only=["goals"]) == [
        "person/drive/goals/now/ — на сейчас",
        "person/drive/goals/now/dom.md — Дом",
    ]


@pytest.mark.parametrize("only", [[], ["diary"], ["values", "no_such_kind"], ["profile"]])
def test_a_part_that_is_not_of_the_kinds_of_the_group_is_refused(only):
    with pytest.raises(ValueError, match="of the group 'person'"):
        request("person", templates().values(), Held(), only=only)
    with pytest.raises(ValueError, match="of the group 'person'"):
        shown_of_memory("person", templates().values(), Held(), only=only)


def test_the_line_of_what_is_left_out_stands_in_the_request_of_a_part_too():
    asked = request("person", templates().values(), ASKED["person"], only=["values"], not_shown=3)

    assert _listed_in(asked).splitlines()[-1] == NOT_SHOWN.format(count=3)
    assert shown_of_memory(
        "person", templates().values(), ASKED["person"], not_shown=3, only=["values"]
    ) == (_listed_in(asked).splitlines())
