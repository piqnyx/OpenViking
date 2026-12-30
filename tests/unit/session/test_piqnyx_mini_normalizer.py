# piqnyx: the answer of a mini extraction, checked and mended by code before the merge (TZ 6.1).
# SPDX-License-Identifier: AGPL-3.0
"""A mini extraction answers with `{"records": [...]}`: what to do with which file of its group.
The model errs in the form of it -- a folder's name for the kind, a folder the list does not have,
a Cyrillic letter in a file's name, a date of its own in the path. `normalize` passes every record
through the rules the plan has decided (TZ-mini 6.1): what a rule mends goes on, what no rule can
mend is thrown away with a note, and a case nobody has decided yet is told apart by its note
(`no_rule`).

The cases are the ones the probes met (proba-all41, proba-kf, proba-kd; the survey is
`razbor/obzor.py`): the paths and the names below are as the model sent them. The view of memory
(`Shown`) is a small copy of what the request of a group shows: the kinds with the shape of their
paths, the folders and the files.
"""

from __future__ import annotations

import json

import pytest

from openviking.session.memory import piqnyx_mini_normalizer as mini
from openviking.session.memory.piqnyx_mini_normalizer import (
    DAY,
    FREE,
    LISTED,
    MONTH,
    NAME,
    YEAR,
    Kind,
    Shown,
    normalize,
)
from openviking.utils.piqnyx_persistence import UnusableAnswer

VALUES = "person/character/values"
WORRIES = "person/psychology/worries"
DIARY = "life/chronology/diary"
NOTES = "life/projects/project_notes"
GOALS = "person/development/goals"

ALL_KINDS = frozenset(
    {
        "values",
        "worries",
        "goals",
        "diary",
        "project_notes",
        "events",
        "identity",
        "tech_setup",
        "media",
    }
)


def _shown(kinds, folders=(), files=(), days=(), first_day="2026-09-02", live=None):
    return Shown(
        kinds={kind.name: kind for kind in kinds},
        folders=frozenset(folders),
        files=frozenset(files),
        all_kinds=ALL_KINDS,
        days=tuple(days),
        first_day=first_day,
        **({} if live is None else {"live": frozenset(live)}),
    )


def _person(files=(), live=None):
    return _shown(
        [
            Kind("values", base=VALUES, parts=(LISTED, NAME)),
            Kind("worries", base=WORRIES, parts=(LISTED, NAME)),
            Kind("goals", base=GOALS, parts=(LISTED, NAME)),
        ],
        folders=[
            f"{VALUES}/freedom",
            f"{VALUES}/work",
            f"{VALUES}/other",
            f"{WORRIES}/home",
            f"{WORRIES}/other",
            f"{GOALS}/now",
            f"{GOALS}/months",
        ],
        files=files,
        live=live,
    )


def _life(files=(), days=(), live=None):
    return _shown(
        [
            Kind("diary", base=DIARY, parts=(YEAR, MONTH, DAY)),
            Kind("project_notes", base=NOTES, parts=(FREE, NAME)),
        ],
        folders=[f"{NOTES}/openclaw"],
        files=files,
        days=days,
        live=live,
    )


def _events(days=(), files=(), live=None):
    return _shown(
        [Kind("events", base="events", parts=(YEAR, MONTH, DAY, NAME))],
        files=files,
        days=days,
        live=live,
    )


def _identity(files=()):
    return _shown([Kind("identity", file="identity.md")], files=files)


def _answer(*records, **extra):
    return json.dumps({"records": list(records), **extra}, ensure_ascii=False)


def _new(kind, path, content="Вит считает свободу самым ценным.", **more):
    return {
        "kind": kind,
        "intent": "new",
        "target": "new",
        "path": path,
        "content": content,
        **more,
    }


def _rules(notes):
    return [note.rule for note in notes]


# --- a record with nothing to mend ----------------------------------------------------------------


def test_a_record_in_good_form_goes_on_as_it_is():
    records, notes = normalize(_answer(_new("values", f"{VALUES}/freedom/svoboda.md")), _person())

    assert notes == []
    assert len(records) == 1
    record = records[0]
    assert (record.kind, record.intent, record.address) == (
        "values",
        "new",
        f"{VALUES}/freedom/svoboda.md",
    )
    assert record.content == "Вит считает свободу самым ценным."
    assert record.exists is False
    assert record.doubt == ""


def test_an_empty_answer_is_a_good_answer():
    # TZ-mini 6.3: the group found nothing to remember -- no records, no notes, nobody asked again.
    assert normalize('{"records": []}', _person()) == ([], [])


def test_an_add_to_a_file_of_the_list_goes_to_that_file():
    live = f"{VALUES}/freedom/svoboda.md"
    answer = _answer(
        {
            "kind": "values",
            "intent": "add",
            "target": live,
            "content": "Свобода — отсутствие цензоров.",
        }
    )

    records, notes = normalize(answer, _person(files=[live]))

    assert notes == []
    assert (records[0].intent, records[0].address, records[0].exists) == ("add", live, True)


def test_a_doubt_that_names_a_kind_of_another_group_stays():
    answer = _answer(_new("values", f"{VALUES}/work/bezuprechnost.md", doubt="tech_setup"))

    records, notes = normalize(answer, _person())

    assert notes == []
    assert records[0].doubt == "tech_setup"


# --- the answer as a whole ------------------------------------------------------------------------


def test_an_answer_only_the_repair_reads_is_read():
    # proba-kd, K3 events: «{"kind": "kind": "events", …» in the middle of the list. The repair
    # reads the kind as «kind": "events», and the path tells the kind.
    path = f"{VALUES}/freedom/svoboda.md"
    answer = _answer(_new("values", path)).replace('"kind": ', '"kind": "kind": ', 1)

    records, notes = normalize(answer, _person())

    assert [(record.kind, record.address) for record in records] == [("values", path)]
    assert [(note.rule, note.index, note.dropped, note.no_rule) for note in notes] == [
        (mini.ANSWER_REPAIRED, -1, False, False),
        (mini.KIND_BY_PATH, 0, False, False),
    ]


@pytest.mark.parametrize(
    "before", ['"Ответ:" ', "123\n", "[] ", "null ", "Вот ответ: ", '{} {"note": 1}\n']
)
def test_what_stands_before_the_answer_is_passed_over_and_kept_in_the_note(before):
    # Words and whole values that are not the answer: the answer is the first whole object that
    # holds the records.
    path = f"{VALUES}/freedom/svoboda.md"

    records, notes = normalize(before + _answer(_new("values", path)), _person())

    assert [record.address for record in records] == [path]
    # A record is an object: words hold none, and what has a brace may (no rule then, as after
    # the answer).
    assert [(note.rule, note.index, note.no_rule, note.was) for note in notes] == [
        (mini.ANSWER_REPAIRED, -1, "{" in before, before.strip())
    ]


def test_an_object_far_before_the_answer_is_seen_though_the_note_keeps_less():
    # The brace is looked for in all that stands before the answer, not in what the note keeps.
    before = "Думаю. " * 100 + '{"note": 1} '

    _records, notes = normalize(before + _answer(_new("values", f"{VALUES}/a/b.md")), _person())

    assert [(note.rule, note.no_rule, note.was) for note in notes if note.index == -1] == [
        (mini.ANSWER_REPAIRED, True, before[:500])
    ]


def test_a_record_that_stands_before_the_answer_is_not_taken_and_has_no_rule_yet():
    # A bare record, then an answer with no records: what stood before may have been meant, and
    # nothing is decided of it.
    bare = json.dumps(_new("values", f"{VALUES}/freedom/svoboda.md"), ensure_ascii=False)

    records, notes = normalize(bare + "\n" + _answer(), _person())

    assert records == []
    assert [(note.rule, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.ANSWER_REPAIRED, False, True, bare[:500])
    ]


def test_what_stands_before_the_answer_is_cut_short_in_the_note():
    before = "Думаю. " * 200

    _records, notes = normalize(before + _answer(_new("values", f"{VALUES}/a/b.md")), _person())

    assert [(note.rule, note.was) for note in notes if note.index == -1] == [
        (mini.ANSWER_REPAIRED, before[:500])
    ]


def test_the_first_answer_stands_when_words_come_before_two_answers():
    # The repair of JSON kept the last object and said nothing of the first.
    first = _answer(_new("values", f"{VALUES}/freedom/svoboda.md"))
    second = _answer(_new("values", f"{VALUES}/work/delo.md"))

    records, notes = normalize("Ответ: " + first + "\n" + second, _person())

    assert [record.address for record in records] == [f"{VALUES}/freedom/svoboda.md"]
    assert [(note.rule, note.no_rule, note.was) for note in notes] == [
        (mini.ANSWER_REPAIRED, False, "Ответ:"),
        (mini.AFTER_THE_ANSWER, True, second),
    ]


def test_an_answer_put_into_a_list_is_read_and_both_ends_are_noted():
    first = _answer(_new("values", f"{VALUES}/freedom/svoboda.md"))
    second = _answer(_new("values", f"{VALUES}/work/delo.md"))

    records, notes = normalize("[" + first + ", " + second + "]", _person())

    assert [record.address for record in records] == [f"{VALUES}/freedom/svoboda.md"]
    assert [(note.rule, note.no_rule, note.was) for note in notes] == [
        (mini.ANSWER_REPAIRED, False, "["),
        (mini.AFTER_THE_ANSWER, True, ", " + second + "]"),
    ]


def test_a_key_given_twice_is_seen_in_an_answer_that_stands_after_words():
    path = f"{VALUES}/freedom/svoboda.md"
    answer = _answer(_new("values", path)).replace('"kind": ', '"kind": "worries", "kind": ', 1)

    records, notes = normalize("Ответ:\n" + answer, _person())

    assert [(record.kind, record.address) for record in records] == [("values", path)]
    assert [(note.rule, note.index, note.was) for note in notes] == [
        (mini.ANSWER_REPAIRED, -1, "Ответ:"),
        (mini.DUPLICATE_KEY, 0, "kind"),
    ]


def test_a_brace_in_the_words_before_the_answer_leaves_the_text_to_the_repair():
    # A brace that opens no whole object: nothing is searched further, the repair reads the text.
    path = f"{VALUES}/freedom/svoboda.md"

    records, notes = normalize("Думаю {так}. " + _answer(_new("values", path)), _person())

    assert [record.address for record in records] == [path]
    assert [(note.rule, note.was) for note in notes] == [(mini.ANSWER_REPAIRED, "")]


def test_records_inside_another_object_are_not_the_answer():
    inner = _answer(_new("values", f"{VALUES}/freedom/svoboda.md"))

    with pytest.raises(UnusableAnswer):
        normalize('{"result": ' + inner + "}", _person())


def test_a_stray_sign_after_the_answer_is_noted_as_what_stands_after_it():
    # proba-kd, F5 life: a whole object and one more quote after it.
    path = f"{VALUES}/freedom/svoboda.md"

    records, notes = normalize(_answer(_new("values", path)) + '\n"', _person())

    assert [record.address for record in records] == [path]
    assert [(note.rule, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.AFTER_THE_ANSWER, False, False, '"')
    ]


def test_a_fence_of_markdown_around_the_answer_is_no_trouble():
    answer = "```json\n" + _answer(_new("values", f"{VALUES}/freedom/svoboda.md")) + "\n```"

    records, notes = normalize(answer, _person())

    assert len(records) == 1 and notes == []


@pytest.mark.parametrize(
    "answer", ["", "   ", "Извини, не могу.", "[]", '{"record": []}', '{"records": {}}']
)
def test_an_answer_that_is_not_the_form_cannot_be_used(answer):
    # The chain asks the group again (TZ-mini 6.4); the normalizer only tells it so.
    with pytest.raises(UnusableAnswer):
        normalize(answer, _person())


def test_what_stands_after_the_answer_has_no_rule_yet_and_is_kept_in_the_note():
    # A second object after the first: the repair of JSON kept the last one and said nothing of
    # the first. Which of the two stands is not decided (TZ-mini 6.4); nothing goes without a word:
    # the first whole value is read, what follows it is in the note, cut short.
    first = _answer(_new("values", f"{VALUES}/freedom/svoboda.md"))
    second = _answer(_new("values", f"{VALUES}/work/delo.md", content="Дело. " * 200))

    records, notes = normalize(first + "\n" + second + "\n", _person())

    assert [record.address for record in records] == [f"{VALUES}/freedom/svoboda.md"]
    assert [(note.rule, note.index, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.AFTER_THE_ANSWER, -1, False, True, second[:500])
    ]


def test_words_after_the_answer_are_noted_too():
    path = f"{VALUES}/freedom/svoboda.md"

    records, notes = normalize(_answer(_new("values", path)) + "\n\nГотово.\n", _person())

    assert [record.address for record in records] == [path]
    assert [(note.rule, note.no_rule, note.was) for note in notes] == [
        (mini.AFTER_THE_ANSWER, False, "Готово.")
    ]


@pytest.mark.parametrize("answer", ['{"records": ' + "[" * 100000, "[" * 100000])
def test_an_answer_no_parse_can_stand_cannot_be_used(answer):
    # Whatever the parse and the repair raise, the chain gets the one error it asks again on.
    with pytest.raises(UnusableAnswer):
        normalize(answer, _person())


@pytest.mark.parametrize(
    "tail",
    [
        '\n{"records": [{"kind": "values", "intent": "new", "tar',  # a second answer, cut short
        " " + "Думаю. " * 100 + '{"records": []}',  # an object past what the note keeps
        "\n{}",
    ],
)
def test_a_tail_with_a_brace_may_hold_records_and_has_no_rule_yet(tail):
    # A record is an object: a tail without a brace holds no record, and a tail with one may. What
    # to do with a second answer is for the chain to decide.
    path = f"{VALUES}/freedom/svoboda.md"

    records, notes = normalize(_answer(_new("values", path)) + tail, _person())

    assert [record.address for record in records] == [path]
    assert [(note.rule, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.AFTER_THE_ANSWER, False, True, tail.strip()[:500])
    ]


def test_the_end_of_a_list_after_the_answer_holds_no_records():
    path = f"{VALUES}/freedom/svoboda.md"

    records, notes = normalize("[" + _answer(_new("values", path)) + "]", _person())

    assert [record.address for record in records] == [path]
    assert [(note.rule, note.no_rule, note.was) for note in notes] == [
        (mini.ANSWER_REPAIRED, False, "["),
        (mini.AFTER_THE_ANSWER, False, "]"),
    ]


def test_a_key_of_a_record_given_twice_has_no_rule_yet_and_is_noted():
    # TZ-mini 6.4 names the case; not decided. The last value stands, as JSON reads it; the key is
    # noted, so nothing is lost without a word.
    path = f"{VALUES}/freedom/svoboda.md"
    answer = (
        '{"records": [{"kind": "values", "intent": "new", "target": "new", "path": "'
        + path
        + '", "content": "первый", "content": "второй"}]}'
    )

    records, notes = normalize(answer, _person())

    assert [(record.address, record.content) for record in records] == [(path, "второй")]
    assert [(note.rule, note.index, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.DUPLICATE_KEY, 0, False, True, "content")
    ]


def test_the_list_of_records_given_twice_has_no_rule_yet_and_is_noted():
    one = json.dumps([_new("values", f"{VALUES}/freedom/svoboda.md")], ensure_ascii=False)
    two = json.dumps([_new("values", f"{VALUES}/work/delo.md")], ensure_ascii=False)

    records, notes = normalize('{"records": ' + one + ', "records": ' + two + "}", _person())

    assert [record.address for record in records] == [f"{VALUES}/work/delo.md"]
    assert [(note.rule, note.index, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.DUPLICATE_KEY, -1, False, True, "records")
    ]


def test_a_key_beside_the_records_has_no_rule_yet_and_the_records_go_on():
    # «reasoning» and the like beside `records`: a loss for the old parse (TZ-mini 6.4), not decided
    # for this one. The records are read; the key is noted.
    answer = _answer(_new("values", f"{VALUES}/freedom/svoboda.md"), reasoning="Подумала.")

    records, notes = normalize(answer, _person())

    assert len(records) == 1
    assert [(note.rule, note.index, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.FOREIGN_KEY, -1, False, True, "reasoning")
    ]


def test_a_record_that_is_not_an_object_is_thrown_away():
    answer = json.dumps({"records": ["values", _new("values", f"{VALUES}/freedom/svoboda.md")]})

    records, notes = normalize(answer, _person())

    assert len(records) == 1
    assert [(note.rule, note.index, note.dropped) for note in notes] == [
        (mini.NOT_A_RECORD, 0, True)
    ]


# --- what cannot be mended ------------------------------------------------------------------------


@pytest.mark.parametrize("intent", [None, "", "forget", "NEW", 7])
def test_an_action_that_is_not_one_of_the_five_is_thrown_away(intent):
    record = _new("values", f"{VALUES}/freedom/svoboda.md")
    if intent is None:
        del record["intent"]
    else:
        record["intent"] = intent

    records, notes = normalize(_answer(record), _person())

    assert records == []
    assert [(note.rule, note.dropped, note.no_rule) for note in notes] == [
        (mini.NO_ACTION, True, False)
    ]


@pytest.mark.parametrize("key", ["values", "tech_setup"])
def test_an_action_under_the_name_of_a_kind_is_the_action(key):
    # proba-all41, K1 mind, three records: «"kind": "beliefs", "opinions": "new", "target": "new"…»
    # -- the model shifted the keys: the name of a kind stands where `intent` should (Вит 24.12).
    # The name of any kind of memory will do, of this group or not: the path tells the kind.
    path = f"{VALUES}/freedom/svoboda.md"
    record = _new("character", path)
    record[key] = record.pop("intent")

    records, notes = normalize(_answer(record), _person())

    assert [(r.kind, r.intent, r.address) for r in records] == [("values", "new", path)]
    assert [(note.rule, note.dropped, note.no_rule, note.was, note.now) for note in notes] == [
        (mini.KEYS_SHIFTED, False, False, key, "new"),
        (mini.KIND_BY_PATH, False, False, "character", "values"),
    ]


@pytest.mark.parametrize("action", ["add", "correct", "remove_part", "remove_file"])
def test_any_action_may_stand_under_the_name_of_a_kind(action):
    live = f"{VALUES}/freedom/svoboda.md"
    record = {"kind": "values", "values": action, "target": live, "content": "Ещё."}

    records, notes = normalize(_answer(record), _person(files=[live]))

    assert [(r.intent, r.address, r.exists) for r in records] == [(action, live, True)]
    assert [(note.rule, note.was, note.now) for note in notes] == [
        (mini.KEYS_SHIFTED, "values", action)
    ]


def test_a_record_with_shifted_keys_goes_through_the_other_rules_like_any_record():
    record = _new("values", f"{VALUES}/freedom/svoboda.md", content="  ")
    record["values"] = record.pop("intent")

    records, notes = normalize(_answer(record), _person())

    assert records == []
    assert [(note.rule, note.dropped) for note in notes] == [
        (mini.KEYS_SHIFTED, False),
        (mini.NOTHING_TO_WRITE, True),
    ]


def test_two_actions_under_the_names_of_kinds_are_not_guessed_between():
    # Which of the two is the action is not decided: the record is thrown away, as it was.
    record = _new("character", f"{VALUES}/freedom/svoboda.md")
    del record["intent"]
    record.update(values="new", worries="add")

    records, notes = normalize(_answer(record), _person())

    assert records == []
    assert [(note.rule, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.FOREIGN_KEY, False, False, "values"),
        (mini.FOREIGN_KEY, False, False, "worries"),
        (mini.NO_ACTION, True, True, ""),
    ]


def test_a_key_of_the_form_is_never_the_shifted_action_whatever_the_kinds_are_called():
    # «"target": "new"» is the form itself; were a kind of memory ever called «target», it would
    # not make every record without an action a new one.
    record = _new("values", f"{VALUES}/freedom/svoboda.md")
    del record["intent"]
    kinds = [Kind("values", base=VALUES, parts=(LISTED, NAME))]
    shown = mini.Shown(
        kinds={kind.name: kind for kind in kinds},
        folders=frozenset({f"{VALUES}/freedom"}),
        files=frozenset(),
        all_kinds=frozenset({"values", "target"}),
        days=(),
        first_day="2026-09-02",
    )

    records, notes = normalize(_answer(record), shown)

    assert records == []
    assert [(note.rule, note.dropped, note.no_rule) for note in notes] == [
        (mini.NO_ACTION, True, False)
    ]


@pytest.mark.parametrize(
    "more",
    [
        {"action": "new"},  # not the name of a kind
        {"values": "forget"},  # not an action
        {"values": ["new"]},  # not an action
        {"values": "new", "intent": "forget"},  # the record has its `intent`
        {"values": "new", "intent": None},  # and here it has: an `intent` of nothing
    ],
)
def test_no_other_key_makes_a_record_without_an_action_a_case_without_a_rule(more):
    record = _new("character", f"{VALUES}/freedom/svoboda.md")
    del record["intent"]
    record.update(more)

    key = next(key for key in more if key != "intent")

    records, notes = normalize(_answer(record), _person())

    assert records == []
    assert [(note.rule, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.FOREIGN_KEY, False, False, key),
        (mini.NO_ACTION, True, False, more.get("intent") or ""),
    ]


@pytest.mark.parametrize("content", [None, "", "  \n", ["Свобода."]])
def test_a_record_with_nothing_to_write_is_thrown_away(content):
    record = _new("values", f"{VALUES}/freedom/svoboda.md")
    if content is None:
        del record["content"]
    else:
        record["content"] = content

    records, notes = normalize(_answer(record), _person())

    assert records == []
    assert _rules(notes) == [mini.NOTHING_TO_WRITE]


def test_a_delete_of_a_file_without_its_reason_is_thrown_away_like_any_record_without_text():
    # The request asks for the reason in `content`; no action is an exception.
    live = f"{VALUES}/freedom/svoboda.md"
    answer = _answer({"kind": "values", "intent": "remove_file", "target": live})

    records, notes = normalize(answer, _person(files=[live]))

    assert records == []
    assert [(note.rule, note.dropped, note.no_rule) for note in notes] == [
        (mini.NOTHING_TO_WRITE, True, False)
    ]


def test_a_delete_of_a_file_goes_on_with_its_reason():
    live = f"{VALUES}/freedom/svoboda.md"
    answer = _answer(
        {"kind": "values", "intent": "remove_file", "target": live, "content": "Просит забыть."}
    )

    records, notes = normalize(answer, _person(files=[live]))

    assert [(r.intent, r.address, r.exists, r.content) for r in records] == [
        ("remove_file", live, True, "Просит забыть.")
    ]
    assert notes == []


def test_a_key_of_a_record_that_the_form_does_not_have_is_not_taken():
    # proba-kd, F5 life: «why_here» -- the model's own reason why the record lies where it lies.
    # The record goes on without it: such a key is not memory, and nothing of it is written into
    # the text of the record (Вит 24.12).
    answer = _answer(
        _new("values", f"{VALUES}/freedom/svoboda.md", why_here="Количественный факт.")
    )

    records, notes = normalize(answer, _person())

    assert [(r.address, r.content) for r in records] == [
        (f"{VALUES}/freedom/svoboda.md", "Вит считает свободу самым ценным.")
    ]
    assert [(note.rule, note.index, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.FOREIGN_KEY, 0, False, False, "why_here")
    ]


# --- the kind -------------------------------------------------------------------------------------


@pytest.mark.parametrize("sent", ["character", "beliefs", 'kind": "values', "quotes/values"])
def test_a_kind_that_is_not_a_kind_is_taken_by_the_path(sent):
    # A folder for a kind («beliefs», TZ-mini 6.1); proba-kf, K3 voice: «quotes/user_lines»;
    # proba-kd, K3 events after the repair: «kind": "events». The path tells the kind.
    records, notes = normalize(_answer(_new(sent, f"{VALUES}/freedom/svoboda.md")), _person())

    assert records[0].kind == "values"
    assert [(note.rule, note.dropped, note.was, note.now) for note in notes] == [
        (mini.KIND_BY_PATH, False, sent, "values")
    ]


def test_a_kind_of_the_group_that_the_path_denies_is_taken_by_the_path():
    records, notes = normalize(_answer(_new("worries", f"{VALUES}/freedom/svoboda.md")), _person())

    assert records[0].kind == "values"
    assert _rules(notes) == [mini.KIND_BY_PATH]


def test_of_two_kinds_one_inside_the_other_the_deeper_one_owns_the_path():
    # No template nests the folders of two kinds today (51 kinds, 0 pairs); if one ever does, the
    # record goes to the kind whose folder is the nearer one.
    shown = _shown(
        [
            Kind("values", base=VALUES, parts=(LISTED, NAME)),
            Kind("worries", base=f"{VALUES}/fears", parts=(LISTED, NAME)),
        ],
        folders=[f"{VALUES}/fears", f"{VALUES}/fears/home"],
    )

    records, notes = normalize(_answer(_new("values", f"{VALUES}/fears/home/shtorm.md")), shown)

    assert records[0].kind == "worries"
    assert _rules(notes) == [mini.KIND_BY_PATH]


def test_a_path_under_no_kind_of_the_group_is_thrown_away():
    # proba-kd, F2 person: «path/person/character/user_persona/other/…». Nothing is guessed.
    answer = _answer(_new("values", "path/person/character/values/other/vovlechennost.md"))

    records, notes = normalize(answer, _person())

    assert records == []
    assert [(note.rule, note.dropped, note.no_rule) for note in notes] == [
        (mini.NO_PLACE, True, False)
    ]


def test_a_new_record_without_a_path_is_thrown_away():
    answer = _answer({"kind": "values", "intent": "new", "target": "new", "content": "Свобода."})

    records, notes = normalize(answer, _person())

    assert records == []
    assert _rules(notes) == [mini.NO_PLACE]


# --- the mark of doubt ----------------------------------------------------------------------------


@pytest.mark.parametrize("mark", ["hygiene", "project", "psychology"])
def test_a_doubt_that_is_not_a_kind_is_dropped_and_the_record_stays(mark):
    # proba-kd: «hygiene» (F3 life), «project» (K1 mind) -- names of folders.
    answer = _answer(_new("values", f"{VALUES}/freedom/svoboda.md", doubt=mark))

    records, notes = normalize(answer, _person())

    assert records[0].doubt == ""
    assert [(note.rule, note.dropped, note.was) for note in notes] == [
        (mini.DOUBT_DROPPED, False, mark)
    ]


def test_a_doubt_that_names_a_kind_of_its_own_group_stays_for_the_common_pass():
    # 30 of the 1122 marks of three probes. The request tells the model to choose between the
    # kinds of its group, yet where it marks one of them it often wrote the same thing twice
    # (proba-all41, K5 world: a subscription under finances and under tech_setup, each with a mark
    # for the other). The mark stays, and the common pass reads it as any other (Вит 24.12).
    answer = _answer(_new("values", f"{VALUES}/freedom/svoboda.md", doubt="worries"))

    records, notes = normalize(answer, _person())

    assert [(record.kind, record.doubt) for record in records] == [("values", "worries")]
    assert [(note.rule, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.DOUBT_OF_OWN_GROUP, False, False, "worries")
    ]


def test_a_doubt_that_names_the_kind_of_the_record_itself_stays_too():
    # Nothing is decided of such a mark apart: it is a mark for a kind of the group like any.
    answer = _answer(_new("values", f"{VALUES}/freedom/svoboda.md", doubt="values"))

    records, notes = normalize(answer, _person())

    assert [record.doubt for record in records] == ["values"]
    assert _rules(notes) == [mini.DOUBT_OF_OWN_GROUP]


# --- the name of the file -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sent, mended",
    [
        ("otnoshenie_к_samorazvitiyu.md", "otnoshenie_k_samorazvitiyu.md"),  # proba-kd, K8 person
        ("pryamolineynost_и_mat.md", "pryamolineynost_i_mat.md"),  # proba-kd, F9 person
        ("plan_uborki_furgона.md", "plan_uborki_furgona.md"),  # TZ-mini 6.1
        ("Щёлочь_объём.md", "shcheloch_obem.md"),  # every letter of the table, the signs dropped
    ],
)
def test_cyrillic_letters_of_a_name_are_transliterated(sent, mended):
    records, notes = normalize(_answer(_new("values", f"{VALUES}/other/{sent}")), _person())

    assert records[0].address == f"{VALUES}/other/{mended}"
    assert [(note.rule, note.dropped, note.was, note.now) for note in notes] == [
        (mini.NAME_TRANSLITERATED, False, sent, mended)
    ]


NO_NAMES = ["", ".", "..", ".md", "...md", " .md"]
# Not one sign to see: a tab, a line feed, a no-break blank, a blank of no width.
UNSEEN = ["\t", "\t.md", "\n.md", "\xa0.md", "..\t", "\u200b.md", " \t .md"]
# Letters the table of transliteration turns into nothing.
NOTHING_IN_LATIN = ["ъ.md", "Ьъ.md", "ь"]


@pytest.mark.parametrize("name", NO_NAMES + UNSEEN + NOTHING_IN_LATIN)
def test_a_path_that_names_no_file_is_thrown_away(name):
    # No name, dots for a name, a name nobody can see, a name of which nothing is left in Latin
    # letters: there is no file to write, and «..» would leave the folder.
    records, notes = normalize(_answer(_new("values", f"{VALUES}/freedom/{name}")), _person())

    assert records == []
    assert [(note.rule, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.NO_PLACE, True, False, f"{VALUES}/freedom/{name}")
    ]


def test_the_table_of_transliteration_is_the_one_of_the_request():
    # TZ-mini 5.4.5: the same table the request gives the model.
    table = (
        "а→a, б→b, в→v, г→g, д→d, е→e, ё→e, ж→zh, з→z, и→i, й→y, к→k, л→l, м→m, н→n, о→o, "
        "п→p, р→r, с→s, т→t, у→u, ф→f, х→kh, ц→ts, ч→ch, ш→sh, щ→shch, ы→y, э→e, ю→yu, я→ya"
    )
    for pair in table.split(", "):
        letter, latin = pair.split("→")
        assert mini.transliterate(letter) == latin
    assert mini.transliterate("ь") == mini.transliterate("ъ") == ""


@pytest.mark.parametrize(
    "sent, mended",
    [
        ("tsifrovoy_al truizm.md", "tsifrovoy_al_truizm.md"),  # proba-kf, K3 person
        ("a  b c.md", "a__b_c.md"),  # every blank, one for one
        (" svoboda .md", "svoboda.md"),  # at the edges of the name and before «.md»: cut off
        ("delo.md ", "delo.md"),
        ("delo  .md", "delo.md"),
        ("  al truizm .md  ", "al_truizm.md"),
    ],
)
def test_a_blank_in_the_name_of_a_file_becomes_an_underscore(sent, mended):
    # The model broke a word in two (Вит 24.12).
    records, notes = normalize(_answer(_new("values", f"{VALUES}/work/{sent}")), _person())

    assert [record.address for record in records] == [f"{VALUES}/work/{mended}"]
    assert [(note.rule, note.dropped, note.no_rule, note.was, note.now) for note in notes] == [
        (mini.NAME_BLANKS, False, False, sent, mended)
    ]


def test_a_name_is_transliterated_first_and_its_blanks_mended_then():
    records, notes = normalize(
        _answer(_new("events", "events/2026/09/02/цифровой альтруизм.md", ranges="6")),
        _events(DAYS),
    )

    assert [record.address for record in records] == ["events/2026/09/17/tsifrovoy_altruizm.md"]
    assert [(note.rule, note.was, note.now) for note in notes] == [
        (mini.NAME_TRANSLITERATED, "цифровой альтруизм.md", "tsifrovoy altruizm.md"),
        (mini.NAME_BLANKS, "tsifrovoy altruizm.md", "tsifrovoy_altruizm.md"),
    ]


def test_a_blank_does_not_hide_a_name_that_is_not_in_form_otherwise():
    records, notes = normalize(_answer(_new("values", f"{VALUES}/work/al-tru izm.md")), _person())

    assert [record.address for record in records] == [f"{VALUES}/work/al-tru_izm.md"]
    assert [(note.rule, note.no_rule, note.was) for note in notes] == [
        (mini.NAME_BLANKS, False, "al-tru izm.md"),
        (mini.NAME_NOT_IN_FORM, True, "al-tru_izm.md"),
    ]


@pytest.mark.parametrize(
    "sent, mended",
    [
        ("Andrey_Soldatov.md", "andrey_soldatov.md"),  # proba-2512l, K9 mind
        ("rasstávanie.md", "rasstavanie.md"),  # proba-all45
        ("zakupka_klyucheý_gemini.md", "zakupka_klyuchey_gemini.md"),  # proba-2512
        ("testirovanie_paýplayna_gemini.md", "testirovanie_payplayna_gemini.md"),
        ("Café_Ñandú.md", "cafe_nandu.md"),
        # the mark as a sign of its own after the letter
        ("rassta" + chr(0x301) + "vanie.md", "rasstavanie.md"),
    ],
)
def test_capital_letters_are_made_small_and_a_mark_over_a_letter_is_taken_off(sent, mended):
    # Вит 25.12. Left as it came, the next talk names the same thing rightly and memory holds two
    # files of one thing. Four names of 22 232 on the probes; nothing is guessed in either mending.
    records, notes = normalize(_answer(_new("values", f"{VALUES}/work/{sent}")), _person())

    assert [record.address for record in records] == [f"{VALUES}/work/{mended}"]
    assert [(note.rule, note.dropped, note.no_rule, note.was, note.now) for note in notes] == [
        (mini.NAME_PLAIN_LETTERS, False, False, sent, mended)
    ]


def test_the_letters_are_made_plain_after_the_name_is_transliterated_and_its_blanks_mended():
    # A Cyrillic letter is a letter with a mark for the table of letters («й»): it is Latin by
    # then. A capital Cyrillic letter is made small by the transliteration itself.
    sent = "Чай у Андрея Й.md"

    records, notes = normalize(_answer(_new("values", f"{VALUES}/work/{sent}")), _person())

    assert [record.address for record in records] == [f"{VALUES}/work/chay_u_andreya_y.md"]
    assert [(note.rule, note.was, note.now) for note in notes] == [
        (mini.NAME_TRANSLITERATED, sent, "chay u andreya y.md"),
        (mini.NAME_BLANKS, "chay u andreya y.md", "chay_u_andreya_y.md"),
    ]


def test_the_name_of_an_event_is_made_plain_as_any_name():
    answer = _answer(_new("events", "events/2026/09/02/Vstrecha_v_Café.md", ranges="6"))

    records, notes = normalize(answer, _events(DAYS))

    assert [record.address for record in records] == ["events/2026/09/17/vstrecha_v_cafe.md"]
    assert [(note.rule, note.was, note.now) for note in notes] == [
        (mini.NAME_PLAIN_LETTERS, "Vstrecha_v_Café.md", "vstrecha_v_cafe.md")
    ]


def test_a_name_made_plain_that_is_still_not_in_form_goes_on_with_both_notes():
    records, notes = normalize(_answer(_new("values", f"{VALUES}/work/Svo-Boda.md")), _person())

    assert records[0].address == f"{VALUES}/work/svo-boda.md"
    assert [(note.rule, note.no_rule, note.was) for note in notes] == [
        (mini.NAME_PLAIN_LETTERS, False, "Svo-Boda.md"),
        (mini.NAME_NOT_IN_FORM, True, "svo-boda.md"),
    ]


def test_a_new_folder_is_not_made_plain():
    # The rule is of the names of files: of a new folder nothing was met and nothing decided.
    sent = f"{NOTES}/OpenViking/razliv.md"

    records, notes = normalize(_answer(_new("project_notes", sent)), _life())

    assert records[0].address == sent
    assert [(note.rule, note.no_rule, note.was) for note in notes] == [
        (mini.FOLDER_NOT_IN_FORM, True, "OpenViking")
    ]


@pytest.mark.parametrize(
    "name",
    [
        "svoboda",
        "svo-boda.md",
        "ї.md",  # a mark is taken off a Latin letter only
        "한글.md",
        "a≠b.md",  # «=» with a stroke through it: not a letter
        "svo\x00boda.md",
        "a\tb.md",
        "a\xa0b.md",
        "svoboda.md\t",  # only the plain blank is mended
    ],
)
def test_a_name_no_rule_mends_goes_on_with_a_note(name):
    # Not decided: a name without «.md», a hyphen, a sign nobody can see inside a name (a tab, a
    # no-break blank).
    sent = f"{VALUES}/work/{name}"

    records, notes = normalize(_answer(_new("values", sent)), _person())

    assert records[0].address == sent
    assert [(note.rule, note.dropped, note.no_rule) for note in notes] == [
        (mini.NAME_NOT_IN_FORM, False, True)
    ]


# --- the folder -----------------------------------------------------------------------------------


def test_a_folder_the_list_does_not_have_becomes_other():
    # proba-kd, F3 social: «neighbor» where the list has «neighbour». Nothing is guessed: other.
    records, notes = normalize(_answer(_new("values", f"{VALUES}/fredom/svoboda.md")), _person())

    assert records[0].address == f"{VALUES}/other/svoboda.md"
    assert [(note.rule, note.dropped, note.was, note.now) for note in notes] == [
        (mini.FOLDER_TO_OTHER, False, "fredom", "other")
    ]


def test_a_folder_of_another_kind_is_not_a_folder_of_this_one():
    # «home» is a folder of worries; under values the list has no such folder.
    records, notes = normalize(_answer(_new("values", f"{VALUES}/home/dom.md")), _person())

    assert records[0].address == f"{VALUES}/other/dom.md"
    assert _rules(notes) == [mini.FOLDER_TO_OTHER]


def test_a_folder_the_list_does_not_have_of_a_kind_without_other_is_thrown_away():
    # Vit, 14.12: «не у goals, а у тех, у кого нет other» -- the rule is of every kind without it.
    records, notes = normalize(_answer(_new("goals", f"{GOALS}/weeks/pokhudet.md")), _person())

    assert records == []
    assert [(note.rule, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.NO_OTHER, True, False, "weeks")
    ]


def test_a_new_folder_where_the_kind_allows_one_stays():
    records, notes = normalize(
        _answer(_new("project_notes", f"{NOTES}/gemini_proxy/ochered.md")), _life()
    )

    assert records[0].address == f"{NOTES}/gemini_proxy/ochered.md"
    assert notes == []


@pytest.mark.parametrize("folder", ["", ".", "..", " ", "\t", "..\t", "\xa0", "\u200b"])
def test_a_new_folder_that_is_no_name_is_thrown_away(folder):
    path = f"{NOTES}/{folder}/ochered.md"

    records, notes = normalize(_answer(_new("project_notes", path)), _life())

    assert records == []
    assert [(note.rule, note.dropped, note.was) for note in notes] == [(mini.NO_PLACE, True, path)]


@pytest.mark.parametrize("folder", ["Мой проект", "My_Project", "gemini-proxy", "ъ"])
def test_a_new_folder_not_in_the_form_of_names_has_no_rule_yet(folder):
    # Not met in the probes (0 of 5700 records). Not decided: the record goes on, with a note.
    path = f"{NOTES}/{folder}/ochered.md"

    records, notes = normalize(_answer(_new("project_notes", path)), _life())

    assert records[0].address == path
    assert [(note.rule, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.FOLDER_NOT_IN_FORM, False, True, folder)
    ]


@pytest.mark.parametrize("folder", ["Мой проект", "gemini-proxy"])
def test_a_folder_of_the_list_is_no_new_folder_whatever_its_name(folder):
    # The folder is there already: its name is not the model's, and there is nothing to note.
    kinds = [Kind("project_notes", base=NOTES, parts=(FREE, NAME))]
    path = f"{NOTES}/{folder}/ochered.md"

    records, notes = normalize(
        _answer(_new("project_notes", path)), _shown(kinds, folders=[f"{NOTES}/{folder}"])
    )

    assert [record.address for record in records] == [path]
    assert notes == []


def test_the_folder_of_a_kind_ends_where_its_name_ends():
    # «…/valuesX/…» is not under «…/values».
    records, notes = normalize(_answer(_new("values", f"{VALUES}X/freedom/svoboda.md")), _person())

    assert records == []
    assert _rules(notes) == [mini.NO_PLACE]


def test_a_file_put_into_the_folder_of_the_kind_itself_goes_to_other():
    # proba-all41, K8 person, three records: «person/character/values/stoitsizm.md» -- the model
    # took no folder of the list. The same as a folder the list does not have (Вит 24.12).
    records, notes = normalize(_answer(_new("values", f"{VALUES}/stoitsizm.md")), _person())

    assert [(r.kind, r.address, r.exists) for r in records] == [
        ("values", f"{VALUES}/other/stoitsizm.md", False)
    ]
    assert [(note.rule, note.dropped, note.no_rule, note.was, note.now) for note in notes] == [
        (mini.FOLDER_TO_OTHER, False, False, "", "other")
    ]


def test_a_file_without_a_folder_goes_through_the_rules_of_names_too():
    records, notes = normalize(_answer(_new("values", f"{VALUES}/стоицизм.md")), _person())

    assert [record.address for record in records] == [f"{VALUES}/other/stoitsizm.md"]
    assert _rules(notes) == [mini.FOLDER_TO_OTHER, mini.NAME_TRANSLITERATED]


def test_a_file_without_a_folder_of_a_kind_without_other_is_thrown_away():
    records, notes = normalize(_answer(_new("goals", f"{GOALS}/pokhudet.md")), _person())

    assert records == []
    assert [(note.rule, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.NO_OTHER, True, False, "")
    ]


@pytest.mark.parametrize("other", [False, True])
def test_a_file_without_a_folder_of_a_kind_with_new_folders_follows_the_same_rule(other):
    # No folder is not a new folder: there is no name to make one of.
    kinds = [Kind("project_notes", base=NOTES, parts=(FREE, NAME))]
    folders = [f"{NOTES}/openclaw"] + ([f"{NOTES}/other"] if other else [])

    records, notes = normalize(
        _answer(_new("project_notes", f"{NOTES}/ochered.md")), _shown(kinds, folders=folders)
    )

    assert [record.address for record in records] == (
        [f"{NOTES}/other/ochered.md"] if other else []
    )
    assert [(note.rule, note.dropped) for note in notes] == [
        (mini.FOLDER_TO_OTHER, False) if other else (mini.NO_OTHER, True)
    ]


@pytest.mark.parametrize("tail", ["", ".", "..", ".md", "ъ.md", "freedom", "other"])
def test_a_path_that_ends_in_the_folder_of_the_kind_or_in_a_folder_of_the_list_names_no_file(tail):
    # Nothing after the folder of the kind, or a folder of the list and no file in it.
    path = f"{VALUES}/{tail}"

    records, notes = normalize(_answer(_new("values", path)), _person())

    assert records == []
    assert [(note.rule, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.NO_PLACE, True, False, path)
    ]


def test_a_path_with_a_folder_too_many_has_no_rule_yet():
    # Not met in the probes. Not decided.
    path = f"{VALUES}/freedom/deep/stoitsizm.md"

    records, notes = normalize(_answer(_new("values", path)), _person())

    assert records == []
    assert [(note.rule, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.PARTS_NOT_IN_FORM, True, True, path)
    ]


# --- the target -----------------------------------------------------------------------------------


def test_a_live_target_wins_over_a_path():
    # TZ-mini 6.1, «куда главнее».
    live = f"{VALUES}/freedom/svoboda.md"
    answer = _answer(
        {
            "kind": "values",
            "intent": "add",
            "target": live,
            "path": f"{VALUES}/other/volya.md",
            "content": "Ещё.",
        }
    )

    records, notes = normalize(answer, _person(files=[live]))

    assert (records[0].address, records[0].exists) == (live, True)
    assert [(note.rule, note.dropped, note.was, note.now) for note in notes] == [
        (mini.TARGET_WINS, False, f"{VALUES}/other/volya.md", live)
    ]


def test_a_new_record_with_a_live_file_for_its_target_goes_to_that_file():
    # The same rule whatever the action: the model named a file of the list, the record is for it.
    live = f"{VALUES}/freedom/svoboda.md"
    record = _new("values", f"{VALUES}/other/volya.md")
    record["target"] = live

    records, notes = normalize(_answer(record), _person(files=[live]))

    assert (records[0].intent, records[0].address, records[0].exists) == ("new", live, True)
    assert [(note.rule, note.dropped, note.was) for note in notes] == [
        (mini.TARGET_WINS, False, f"{VALUES}/other/volya.md"),
        (mini.NEW_ON_LIVE, False, live),
    ]


def test_a_new_record_is_noted_as_new_on_a_live_file_whatever_way_it_came_to_the_file():
    # By the target alone, without a path: the merge gets the old file too, and the note says so.
    live = f"{VALUES}/freedom/svoboda.md"
    record = {"kind": "values", "intent": "new", "target": live, "content": "Свобода."}

    records, notes = normalize(_answer(record), _person(files=[live]))

    assert (records[0].intent, records[0].address, records[0].exists) == ("new", live, True)
    assert [(note.rule, note.was) for note in notes] == [(mini.NEW_ON_LIVE, live)]


@pytest.mark.parametrize("intent", ["add", "correct", "remove_part", "remove_file"])
def test_a_target_the_list_does_not_have_does_not_count_and_the_record_goes_by_its_path(intent):
    # A cut target («person/ded_anton.md») or one out of the list: the path of the record decides,
    # whatever the action (a kind without a date in its path: the path names the file whole).
    answer = _answer(
        {
            "kind": "values",
            "intent": intent,
            "target": "values/svoboda.md",
            "path": f"{VALUES}/freedom/svoboda.md",
            "content": "Свобода — отсутствие цензоров.",
        }
    )

    records, notes = normalize(answer, _person())

    assert (records[0].intent, records[0].address, records[0].exists) == (
        intent,
        f"{VALUES}/freedom/svoboda.md",
        False,
    )
    assert [(note.rule, note.dropped, note.was, note.now) for note in notes] == [
        (mini.TARGET_NOT_SHOWN, False, "values/svoboda.md", f"{VALUES}/freedom/svoboda.md")
    ]


def test_a_cut_target_with_the_path_of_a_live_file_reaches_that_file():
    # The target is cut short, the path is whole and its file is there: an add to that file.
    live = f"{VALUES}/freedom/svoboda.md"
    answer = _answer(
        {"kind": "values", "intent": "add", "target": "svoboda.md", "path": live, "content": "Ещё."}
    )

    records, notes = normalize(answer, _person(files=[live]))

    assert (records[0].intent, records[0].address, records[0].exists) == ("add", live, True)
    assert _rules(notes) == [mini.TARGET_NOT_SHOWN]


@pytest.mark.parametrize("intent", ["add", "correct", "remove_part", "remove_file", "new"])
def test_a_target_the_list_does_not_have_is_read_as_the_path_when_there_is_no_path(intent):
    # proba-kf, K2 assistant: add to «…/bot_lines/self_irony/eva_u_servera.md», a file not shown
    # and no path -- the model made a new file and put its path where the target stands (Вит
    # 24.12). The record goes on as with any path: to a file that is not there yet.
    target = f"{VALUES}/freedom/volya.md"
    record = {"kind": "values", "intent": intent, "target": target, "content": "Воля."}

    records, notes = normalize(_answer(record), _person())

    assert [(r.kind, r.intent, r.address, r.exists) for r in records] == [
        ("values", intent, target, False)
    ]
    assert [(note.rule, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.TARGET_AS_PATH, False, False, target)
    ]


@pytest.mark.parametrize("intent", ["add", "new"])
def test_a_target_is_not_read_as_the_path_when_the_record_has_a_path(intent):
    # The record has its path, and the path lies under no kind of the group: thrown away as ever.
    record = {"kind": "values", "intent": intent, "target": f"{VALUES}/freedom/volya.md"}
    record.update(path="elsewhere/volya.md", content="Воля.")

    records, notes = normalize(_answer(record), _person())

    assert records == []
    assert [note.rule for note in notes if note.dropped] == [mini.NO_PLACE]
    assert mini.TARGET_AS_PATH not in _rules(notes)


def test_a_target_read_as_the_path_goes_through_the_rules_of_paths():
    target = f"{VALUES}/fredom/воля.md"
    record = {"kind": "character", "intent": "add", "target": target, "content": "Воля."}

    records, notes = normalize(_answer(record), _person())

    assert [(r.kind, r.address) for r in records] == [("values", f"{VALUES}/other/volya.md")]
    assert _rules(notes) == [
        mini.TARGET_AS_PATH,
        mini.FOLDER_TO_OTHER,
        mini.NAME_TRANSLITERATED,
        mini.KIND_BY_PATH,
    ]


@pytest.mark.parametrize("target", [None, "", "values/volya.md", "volya", ["a.md"]])
@pytest.mark.parametrize("intent", ["add", "correct", "remove_part", "remove_file"])
def test_no_path_and_no_target_under_a_kind_of_the_group_leave_nowhere_to_go(intent, target):
    # Nothing names the file: no path, and a target that is no file of the list and lies under no
    # kind of the group.
    record = {"kind": "values", "intent": intent, "content": "Воля."}
    if target is not None:
        record["target"] = target

    records, notes = normalize(_answer(record), _person())

    assert records == []
    assert [(note.rule, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.TARGET_UNKNOWN, True, False, target if isinstance(target, str) else "")
    ]


def test_a_new_record_whose_address_is_a_live_file_is_paired_with_it():
    # proba-kf, K1 world: new «…/places/city/poti.md», the file is there. The merge gets the old
    # file too.
    live = f"{VALUES}/freedom/svoboda.md"

    records, notes = normalize(_answer(_new("values", live)), _person(files=[live]))

    assert (records[0].intent, records[0].address, records[0].exists) == ("new", live, True)
    assert [(note.rule, note.dropped, note.was) for note in notes] == [
        (mini.NEW_ON_LIVE, False, live)
    ]


@pytest.mark.parametrize("intent", ["add", "correct", "remove_part", "remove_file", "new"])
def test_a_record_of_one_kind_aimed_at_a_file_of_another_is_thrown_away(intent):
    # proba-kd, K9 assistant: an interaction_feedback record (Vit's praise) with a directives file
    # for the target. Which of the two the model got wrong the code cannot tell, and a good file is
    # not to be spoiled with a text of another kind (Вит 24.12).
    live = f"{VALUES}/freedom/svoboda.md"
    answer = _answer(
        {"kind": "worries", "intent": intent, "target": live, "content": "Тревога о свободе."}
    )

    records, notes = normalize(answer, _person(files=[live]))

    assert records == []
    assert [(note.rule, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.KIND_AGAINST_TARGET, True, False, "worries")
    ]


@pytest.mark.parametrize("sent", [None, 7, ["values"], {"name": "values"}])
def test_a_kind_that_is_no_string_at_all_breaks_nothing(sent):
    # Whatever stands for the kind, the place of the record tells it -- a path or a live target.
    live = f"{VALUES}/freedom/svoboda.md"
    by_path = _new("values", f"{VALUES}/work/delo.md")
    by_target = {"kind": "values", "intent": "add", "target": live, "content": "Ещё."}
    for record in (by_path, by_target):
        if sent is None:
            del record["kind"]
        else:
            record["kind"] = sent

    records, notes = normalize(_answer(by_path, by_target), _person(files=[live]))

    assert [record.kind for record in records] == ["values", "values"]
    assert [(note.rule, note.index, note.was) for note in notes] == [
        (mini.KIND_BY_PATH, 0, ""),
        (mini.KIND_BY_PATH, 1, ""),
    ]


@pytest.mark.parametrize("intent", ["add", "correct", "remove_part", "remove_file"])
def test_a_record_of_one_kind_aimed_by_its_path_at_a_file_of_another_is_thrown_away(intent):
    # The same record, the same file -- named in the path, the target cut: the field the model
    # put the file into changes nothing (Вит 24.12).
    live = f"{VALUES}/freedom/svoboda.md"
    record = {"kind": "worries", "intent": intent, "target": "svoboda.md", "path": live}
    record["content"] = "Тревога о свободе."

    records, notes = normalize(_answer(record), _person(files=[live]))

    assert records == []
    assert [(note.rule, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.TARGET_NOT_SHOWN, False, False, "svoboda.md"),
        (mini.KIND_AGAINST_TARGET, True, False, "worries"),
    ]


def test_a_new_record_of_one_kind_on_a_live_file_of_another_is_thrown_away():
    live = f"{VALUES}/freedom/svoboda.md"

    records, notes = normalize(_answer(_new("worries", live)), _person(files=[live]))

    assert records == []
    assert [(note.rule, note.dropped, note.was) for note in notes] == [
        (mini.KIND_AGAINST_TARGET, True, "worries")
    ]


def test_a_record_of_one_kind_aimed_by_its_path_at_a_dated_file_of_another_is_thrown_away():
    live = f"{DIARY}/2026/09/02.md"
    record = {"kind": "project_notes", "intent": "correct", "target": "02.md", "path": live}
    record.update(ranges="6-8", content="Не так.")

    records, notes = normalize(_answer(record), _life([live], DAYS))

    assert records == []
    assert _rules(notes) == [mini.TARGET_NOT_SHOWN, mini.KIND_AGAINST_TARGET]


@pytest.mark.parametrize("kind", ["character", "media", None])
@pytest.mark.parametrize("by", ["target", "path"])
def test_a_name_that_is_no_kind_of_the_group_is_taken_by_the_file_however_the_file_is_named(
    kind, by
):
    # A folder for a kind, a kind of another group, no kind at all: nothing says the record is of
    # another kind of this group, and the kind is the kind of the file.
    live = f"{VALUES}/freedom/svoboda.md"
    record = {"intent": "add", "content": "Ещё."}
    record.update(target=live) if by == "target" else record.update(target="svoboda.md", path=live)
    if kind is not None:
        record["kind"] = kind

    records, notes = normalize(_answer(record), _person(files=[live]))

    assert [(r.kind, r.address, r.exists) for r in records] == [("values", live, True)]
    assert notes[-1].rule == mini.KIND_BY_PATH
    assert not any(note.dropped for note in notes)


def test_a_folder_name_for_the_kind_of_an_add_is_taken_by_the_target():
    live = f"{VALUES}/freedom/svoboda.md"
    answer = _answer({"kind": "character", "intent": "add", "target": live, "content": "Ещё."})

    records, notes = normalize(answer, _person(files=[live]))

    assert (records[0].kind, records[0].address) == ("values", live)
    assert _rules(notes) == [mini.KIND_BY_PATH]


# --- the kinds with a date in the path ------------------------------------------------------------

DAYS = ["2026-09-02"] * 3 + ["2026-09-03"] * 2 + ["2026-09-17"] * 4


def test_the_date_of_an_event_is_the_day_of_its_ranges_not_the_one_in_its_path():
    # The date the model wrote in the path is never read (TZ-mini 6.1); the name is.
    answer = _answer(_new("events", "events/2026/09/02/pogoda_v_grigoleti.md", ranges="3-4"))

    records, notes = normalize(answer, _events(days=DAYS))

    assert records[0].address == "events/2026/09/03/pogoda_v_grigoleti.md"
    assert records[0].ranges == "3-4"
    assert notes == []


@pytest.mark.parametrize(
    "ranges, day",
    [
        ("2-4", "03"),  # one message of the 2nd, two of the 3rd
        ("1-4", "02"),  # two and two: the earlier day
        ("5-6,3", "17"),  # the order of the ranges is nothing
        ("4, 0-1", "02"),
        ("2-8", "17"),  # one, two and four
        ("8, 3-400", "17"),  # numbers past the end of the talk are not there
        ("3-4,4,4,4-8", "17"),  # a message named twice is one message
        ("8-3, 4", "03"),  # a range written backwards names nothing
        ("0-1, abc, 5-8", "17"),  # a part that is no range names nothing, the rest stand
        ("3?, 3", "03"),
    ],
)
def test_the_day_of_a_record_is_the_day_most_messages_of_its_ranges_fall_on(ranges, day):
    # Vit, 24.12. The model sometimes takes the edge of the next day into a record (proba-kd, K5:
    # the page of the 19th with ranges 56-193, the day turning at 121): by the first message the
    # page went to the 18th.
    answer = _answer(_new("events", "events/2026/09/02/pogoda_v_grigoleti.md", ranges=ranges))

    records, notes = normalize(answer, _events(days=DAYS))

    assert records[0].address == f"events/2026/09/{day}/pogoda_v_grigoleti.md"
    assert notes == []


def test_the_date_of_a_diary_page_is_the_day_of_its_ranges():
    answer = _answer(_new("diary", f"{DIARY}/2026/09/02.md", ranges="6 - 8"))

    records, notes = normalize(answer, _life(days=DAYS))

    assert records[0].address == f"{DIARY}/2026/09/17.md"
    assert notes == []


def test_a_diary_page_of_a_day_that_has_a_file_is_paired_with_it():
    # TZ-mini 5.3.2: the second spill of the same day adds to the file of the day.
    live = f"{DIARY}/2026/09/17.md"

    records, notes = normalize(
        _answer(_new("diary", f"{DIARY}/2026/09/02.md", ranges="6-8")), _life([live], DAYS)
    )

    assert (records[0].address, records[0].exists) == (live, True)
    assert _rules(notes) == [mini.NEW_ON_LIVE]


@pytest.mark.parametrize(
    "ranges", [None, "", "вчера", "400-450", "-3", [5, 6], "9", "3?", "9" * 5000, "8-9000000000"]
)
def test_ranges_that_point_at_no_message_give_the_day_the_talk_began(ranges):
    # Vit, 14.12. proba-all41: 7 diary records came without ranges at all.
    record = _new("events", "events/2026/09/17/pogoda_v_grigoleti.md")
    if ranges is not None:
        record["ranges"] = ranges

    records, notes = normalize(_answer(record), _events(days=DAYS))

    assert records[0].address == "events/2026/09/02/pogoda_v_grigoleti.md"
    assert records[0].ranges == (ranges if isinstance(ranges, str) else "")
    assert [(note.rule, note.dropped, note.was, note.now) for note in notes] == [
        (mini.DATE_OF_THE_START, False, ranges if isinstance(ranges, str) else "", "2026-09-02")
    ]


def test_a_message_without_a_day_is_not_counted():
    # A message may come without its time; its number names no day.
    answer = _answer(_new("events", "events/2026/09/02/pogoda.md", ranges="0-3"))

    records, notes = normalize(answer, _events(days=["", "", "2026-09-03", ""]))

    assert records[0].address == "events/2026/09/03/pogoda.md"
    assert notes == []


def test_a_day_of_a_message_that_is_not_a_date_and_nothing_else_gives_no_place():
    # A day is «YYYY-MM-DD» whole; a day and a time, cut by the place of the signs, would give a
    # folder nobody meant.
    answer = _answer(_new("events", "events/2026/09/02/pogoda.md", ranges="0"))

    records, notes = normalize(answer, _events(days=["2026-09-02T10:00"]))

    assert records == []
    assert [(note.rule, note.dropped) for note in notes] == [(mini.NO_PLACE, True)]


@pytest.mark.parametrize("first_day", ["", "вчера", "2026-9-2", "2026-09-02T10:00"])
def test_a_file_with_a_date_in_its_path_has_no_place_when_no_day_is_known(first_day):
    shown = _shown(
        [Kind("events", base="events", parts=(YEAR, MONTH, DAY, NAME))],
        days=["", ""],
        first_day=first_day,
    )
    answer = _answer(_new("events", "events/2026/09/02/pogoda.md", ranges="0-1"))

    records, notes = normalize(answer, shown)

    assert records == []
    assert [(note.rule, note.dropped) for note in notes] == [
        (mini.DATE_OF_THE_START, False),
        (mini.NO_PLACE, True),
    ]


def test_a_diary_add_to_a_page_nobody_showed_goes_to_the_page_of_its_ranges():
    # proba-all41, K6 life: add, target «…/diary/2026/12/08.md», no path. The path of a diary page
    # is its date.
    answer = _answer(
        {
            "kind": "diary",
            "intent": "add",
            "target": f"{DIARY}/2026/12/08.md",
            "ranges": "3-4",
            "content": "День.",
        }
    )

    records, notes = normalize(answer, _life(days=DAYS))

    assert (records[0].intent, records[0].address, records[0].exists) == (
        "add",
        f"{DIARY}/2026/09/03.md",
        False,
    )
    assert _rules(notes) == [mini.TARGET_NOT_SHOWN]


def test_a_diary_page_needs_no_path_at_all():
    # The path of a diary page is its date and nothing else, and the date is the code's alone.
    answer = _answer(
        {"kind": "diary", "intent": "new", "target": "new", "ranges": "0-2", "content": "Утро."}
    )

    records, notes = normalize(answer, _life(days=DAYS))

    assert (records[0].kind, records[0].address) == ("diary", f"{DIARY}/2026/09/02.md")
    assert notes == []


@pytest.mark.parametrize(
    "path",
    [
        "events/2026/09/03/",
        "events/",
        "events/2026/09/03/..",
        "events/.md",
        "events/2026/09/03/\t.md",
        "events/2026/09/03/\xa0",
        "events/2026/09/03/ъ.md",
        "events/2026/09/03",  # the date and no name: its last piece is a piece of the date
        "events/2026/09",
        "events/2026",
        "events/2026/09/03.md",  # the same with «.md»: the path stops where the date stops
        "events/2026/09.md",
        "events/2026.md",
    ],
)
def test_an_event_whose_path_names_no_file_is_thrown_away(path):
    records, notes = normalize(_answer(_new("events", path, ranges="3")), _events(days=DAYS))

    assert records == []
    assert [(note.rule, note.dropped) for note in notes] == [(mini.NO_PLACE, True)]


@pytest.mark.parametrize(
    "path", ["events/priezd.md", "events/2026/09/03/2026.md", "events/2026/09/03/7_noyabrya.md"]
)
def test_an_event_takes_its_name_from_the_last_piece_of_the_path_whatever_stands_before(path):
    # The folders of the date are the code's; a name may begin with a number or be a number.
    name = path.rpartition("/")[2]

    records, notes = normalize(_answer(_new("events", path, ranges="6")), _events(DAYS))

    assert [record.address for record in records] == [f"events/2026/09/17/{name}"]
    assert notes == []


def test_the_name_of_an_event_passes_the_rule_of_names():
    answer = _answer(_new("events", "events/2026/09/02/погода_v_grigoleti.md", ranges="3"))

    records, notes = normalize(answer, _events(days=DAYS))

    assert records[0].address == "events/2026/09/03/pogoda_v_grigoleti.md"
    assert _rules(notes) == [mini.NAME_TRANSLITERATED]


@pytest.mark.parametrize("intent", ["add", "new"])
def test_an_event_without_a_path_takes_its_name_from_a_target_read_as_the_path(intent):
    # The date is the code's as ever: of the target only the name of the file is read.
    target = "events/2026/08/29/pogoda.md"
    record = {"kind": "events", "intent": intent, "target": target, "ranges": "3"}
    record["content"] = "Ещё."

    records, notes = normalize(_answer(record), _events(days=DAYS))

    assert [(r.intent, r.address, r.exists) for r in records] == [
        (intent, "events/2026/09/03/pogoda.md", False)
    ]
    assert [(note.rule, note.was) for note in notes] == [(mini.TARGET_AS_PATH, target)]


@pytest.mark.parametrize("intent", ["correct", "remove_part", "remove_file"])
def test_a_change_of_an_event_the_list_has_not_is_thrown_away_without_a_path_too(intent):
    target = "events/2026/08/29/pogoda.md"
    record = {"kind": "events", "intent": intent, "target": target, "ranges": "3"}
    record["content"] = "Не так."

    records, notes = normalize(_answer(record), _events(days=DAYS))

    assert records == []
    assert [(note.rule, note.dropped, note.was) for note in notes] == [
        (mini.TARGET_NOT_THERE, True, target)
    ]


@pytest.mark.parametrize("intent", ["add", "new"])
def test_a_record_called_diary_goes_to_the_page_of_its_day_though_its_target_lies_elsewhere(
    intent,
):
    # The kind says diary, the target lies under another kind of the group, and there is no path.
    # Which of the two the model meant is not decided (TZ-mini 14.3); as it is, the kind stands:
    # a page of the diary needs no path. Held here so that a change of it is a decision.
    target = f"{NOTES}/openclaw/ochered.md"
    record = {"kind": "diary", "intent": intent, "target": target, "ranges": "3-4"}
    record["content"] = "День."

    records, notes = normalize(_answer(record), _life(days=DAYS))

    assert [(r.kind, r.intent, r.address) for r in records] == [
        ("diary", intent, f"{DIARY}/2026/09/03.md")
    ]
    assert _rules(notes) == ([mini.TARGET_NOT_SHOWN] if intent == "add" else [])


def test_a_diary_add_with_a_cut_target_goes_to_the_page_of_its_ranges_as_before():
    # A page of the diary needs no path, and its target is not read as one.
    record = {"kind": "diary", "intent": "add", "target": "diary/2026/08/29.md", "ranges": "3-4"}
    record["content"] = "День."

    records, notes = normalize(_answer(record), _life(days=DAYS))

    assert [(r.intent, r.address) for r in records] == [("add", f"{DIARY}/2026/09/03.md")]
    assert [(note.rule, note.was, note.now) for note in notes] == [
        (mini.TARGET_NOT_SHOWN, "diary/2026/08/29.md", "")
    ]


@pytest.mark.parametrize("kind", [None, ["diary"], "dnevnik"])
def test_a_record_with_no_path_and_no_kind_of_the_group_is_thrown_away(kind):
    record = {"intent": "new", "target": "new", "ranges": "0-2", "content": "Утро."}
    if kind is not None:
        record["kind"] = kind

    records, notes = normalize(_answer(record), _life(days=DAYS))

    assert records == []
    assert [(note.rule, note.dropped) for note in notes] == [(mini.NO_PLACE, True)]


def test_a_diary_page_with_a_path_outside_the_diary_is_thrown_away():
    # A page needs no path; a path that leads elsewhere is a path under no kind of the group.
    answer = _answer(_new("diary", "elsewhere/2026/09/02.md", ranges="0-2"))

    records, notes = normalize(answer, _life(days=DAYS))

    assert records == []
    assert _rules(notes) == [mini.NO_PLACE]


def test_an_add_to_a_diary_page_of_the_list_keeps_the_page():
    live = f"{DIARY}/2026/09/02.md"
    answer = _answer(
        {"kind": "diary", "intent": "add", "target": live, "ranges": "6-8", "content": "Вечер."}
    )

    records, notes = normalize(answer, _life([live], DAYS))

    assert (records[0].address, records[0].exists) == (live, True)
    assert notes == []


@pytest.mark.parametrize("intent", ["correct", "remove_part", "remove_file"])
@pytest.mark.parametrize("target", [f"{DIARY}/2026/08/29.md", "diary/2026/09/17.md", "", None])
def test_a_change_of_a_diary_page_the_list_has_not_is_thrown_away(intent, target):
    # «Forget the page of the 29th of August», said today: the ranges are today's, and the page of
    # today is not the page the model named. Only an add goes to the page of its day (Вит 24.12).
    today = f"{DIARY}/2026/09/17.md"
    record = {"kind": "diary", "intent": intent, "ranges": "6-8", "content": "Забыть."}
    if target is not None:
        record["target"] = target

    records, notes = normalize(_answer(record), _life([today], DAYS))

    assert records == []
    assert [(note.rule, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.TARGET_NOT_THERE, True, False, target or "")
    ]


@pytest.mark.parametrize("intent", ["correct", "remove_part", "remove_file"])
def test_a_change_of_an_event_the_list_has_not_is_thrown_away(intent):
    # The path names the event, but its date is the code's: the file of another day is another file.
    path = "events/2026/08/29/priezd.md"
    record = {"kind": "events", "intent": intent, "target": path, "path": path, "ranges": "6"}
    record["content"] = "Не так."

    records, notes = normalize(_answer(record), _events(DAYS, ["events/2026/09/17/priezd.md"]))

    assert records == []
    assert [(note.rule, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.TARGET_NOT_THERE, True, False, path)
    ]


def test_an_add_to_an_event_the_list_has_not_goes_to_the_day_of_its_ranges():
    path = "events/2026/08/29/priezd.md"
    record = {"kind": "events", "intent": "add", "target": path, "path": path, "ranges": "6"}
    record["content"] = "Ещё."

    records, notes = normalize(_answer(record), _events(DAYS))

    assert [(r.intent, r.address, r.exists) for r in records] == [
        ("add", "events/2026/09/17/priezd.md", False)
    ]
    assert [(note.rule, note.was, note.now) for note in notes] == [
        (mini.TARGET_NOT_SHOWN, path, path)
    ]


@pytest.mark.parametrize("intent", ["add", "correct", "remove_part", "remove_file"])
def test_a_path_that_is_a_dated_file_of_the_list_is_that_file(intent):
    # The target is cut, the path names the file whole: the record is for it, as with any kind.
    # The date is not read out of the path -- the path is a file of the list or it is not.
    live = "events/2026/09/02/priezd.md"
    record = {"kind": "events", "intent": intent, "target": "2026/09/02/priezd.md", "path": live}
    record.update(ranges="6", content="Не так.")

    records, notes = normalize(_answer(record), _events(DAYS, [live]))

    assert [(r.intent, r.address, r.exists) for r in records] == [(intent, live, True)]
    assert [(note.rule, note.dropped, note.was, note.now) for note in notes] == [
        (mini.TARGET_NOT_SHOWN, False, "2026/09/02/priezd.md", live)
    ]


def test_a_path_that_is_a_diary_page_of_the_list_is_that_page():
    live = f"{DIARY}/2026/09/02.md"
    record = {"kind": "diary", "intent": "remove_part", "target": "diary/2026/09/02.md"}
    record.update(path=live, ranges="6-8", content="Убрать.")

    records, notes = normalize(_answer(record), _life([live], DAYS))

    assert [(r.intent, r.address, r.exists) for r in records] == [("remove_part", live, True)]
    assert _rules(notes) == [mini.TARGET_NOT_SHOWN]


def test_a_new_event_with_the_path_of_a_file_of_the_list_still_gets_the_day_of_its_ranges():
    # The date of a new file is the code's alone, whatever file the model's path names.
    live = "events/2026/09/02/priezd.md"

    records, notes = normalize(_answer(_new("events", live, ranges="6")), _events(DAYS, [live]))

    assert [(r.intent, r.address, r.exists) for r in records] == [
        ("new", "events/2026/09/17/priezd.md", False)
    ]
    assert notes == []


# --- a kind of one file ---------------------------------------------------------------------------


def test_an_add_to_the_file_of_a_kind_of_one_file_that_is_not_there_yet_creates_it():
    # identity and soul on the first spill (TZ-mini 6.1): 76 such records in proba-kd.
    answer = _answer(
        {"kind": "identity", "intent": "add", "target": "identity.md", "content": "Имя — Эва."}
    )

    records, notes = normalize(answer, _identity())

    assert (records[0].intent, records[0].address, records[0].exists) == (
        "add",
        "identity.md",
        False,
    )
    assert notes == []


def test_an_add_to_the_file_of_a_kind_of_one_file_that_is_there():
    answer = _answer(
        {
            "kind": "identity",
            "intent": "correct",
            "target": "identity.md",
            "content": "Не Ева, а Эва.",
        }
    )

    records, notes = normalize(answer, _identity(files=["identity.md"]))

    assert (records[0].intent, records[0].address, records[0].exists) == (
        "correct",
        "identity.md",
        True,
    )
    assert notes == []


def test_a_part_of_the_file_of_a_kind_of_one_file_can_be_removed():
    answer = _answer(
        {
            "kind": "identity",
            "intent": "remove_part",
            "target": "identity.md",
            "content": "Про фургон.",
        }
    )

    records, notes = normalize(answer, _identity(files=["identity.md"]))

    assert (records[0].intent, records[0].address, records[0].exists) == (
        "remove_part",
        "identity.md",
        True,
    )
    assert notes == []


@pytest.mark.parametrize("files", [[], ["identity.md"]])
def test_a_kind_of_one_file_is_known_by_its_file_whatever_the_model_called_it(files):
    # The file may be there already or not yet (the first spill).
    answer = _answer(
        {"kind": "persona", "intent": "add", "target": "identity.md", "content": "Имя — Эва."}
    )

    records, notes = normalize(answer, _identity(files=files))

    assert [(r.kind, r.address, r.exists) for r in records] == [
        ("identity", "identity.md", bool(files))
    ]
    assert _rules(notes) == [mini.KIND_BY_PATH]


@pytest.mark.parametrize(
    "record",
    [
        {
            "kind": "identity",
            "intent": "new",
            "target": "new",
            "path": "identity.md",
            "content": "Имя — Эва.",
        },
        {
            "kind": "identity",
            "intent": "remove_file",
            "target": "identity.md",
            "content": "Просит забыть.",
        },
    ],
)
def test_an_action_a_kind_of_one_file_does_not_have_has_no_rule_yet(record):
    # A kind of one file has add, correct and remove_part. Nothing else was met or decided.
    records, notes = normalize(_answer(record), _identity(files=["identity.md"]))

    assert records == []
    assert [(note.rule, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.ONE_FILE_NOT_IN_FORM, True, True, record["intent"])
    ]


@pytest.mark.parametrize("target", [None, "", "identity", "new", "memories/identity.md", "soul.md"])
@pytest.mark.parametrize("intent", ["add", "correct", "remove_part"])
def test_a_record_of_a_kind_of_one_file_goes_to_its_file_whatever_its_target(intent, target):
    # The kind has one file, so where to put the record is no question (TZ-mini 6.1). A target
    # that is not the file does not count, and is noted.
    record = {"kind": "identity", "intent": intent, "content": "Имя — Эва."}
    if target is not None:
        record["target"] = target

    records, notes = normalize(_answer(record), _identity(files=["identity.md"]))

    assert (records[0].intent, records[0].address, records[0].exists) == (
        intent,
        "identity.md",
        True,
    )
    assert [(note.rule, note.dropped, note.was, note.now) for note in notes] == [
        (mini.TARGET_NOT_SHOWN, False, target or "", "identity.md")
    ]


@pytest.mark.parametrize("intent", ["add", "correct", "remove_part"])
@pytest.mark.parametrize("target", [None, "", "memories/identity.md"])
def test_a_kind_of_one_file_is_known_by_a_path_that_is_its_file(intent, target):
    # The model missed both the name of the kind and the target, and the path names the file whole.
    record = {"kind": "persona", "intent": intent, "path": "identity.md", "content": "Имя — Эва."}
    if target is not None:
        record["target"] = target

    records, notes = normalize(_answer(record), _identity(files=["identity.md"]))

    assert [(r.kind, r.intent, r.address, r.exists) for r in records] == [
        ("identity", intent, "identity.md", True)
    ]
    assert [(note.rule, note.dropped, note.was, note.now) for note in notes] == [
        (mini.TARGET_NOT_SHOWN, False, target or "", "identity.md"),
        (mini.KIND_BY_PATH, False, "persona", "identity"),
    ]


def test_a_live_target_wins_over_a_path_that_is_the_file_of_a_kind_of_one_file():
    # «Target wins»: the path is looked at only when the target is no file of the list.
    live = f"{VALUES}/freedom/svoboda.md"
    kinds = [
        Kind("values", base=VALUES, parts=(LISTED, NAME)),
        Kind("identity", file="identity.md"),
    ]
    shown = _shown(kinds, folders=[f"{VALUES}/freedom"], files=[live, "identity.md"])
    record = {"kind": "values", "intent": "add", "target": live, "path": "identity.md"}
    record["content"] = "Ещё."

    records, notes = normalize(_answer(record), shown)

    assert [(r.kind, r.address) for r in records] == [("values", live)]
    assert [(note.rule, note.was, note.now) for note in notes] == [
        (mini.TARGET_WINS, "identity.md", live)
    ]


def test_a_path_beside_the_exact_target_of_a_kind_of_one_file_is_not_read():
    # The record names its file by the target; whatever stands in its path, the file is one.
    record = {"kind": "identity", "intent": "add", "target": "identity.md", "content": "Имя — Эва."}
    record["path"] = "elsewhere/imya.md"

    records, notes = normalize(_answer(record), _identity(files=["identity.md"]))

    assert [(r.kind, r.address, r.exists) for r in records] == [("identity", "identity.md", True)]
    assert notes == []


# --- several records, several rules ---------------------------------------------------------------


def test_every_rule_a_record_needs_is_applied_and_noted():
    answer = _answer(_new("beliefs", f"{VALUES}/fredom/отношение_k_vlasti.md", doubt="sensory"))

    records, notes = normalize(answer, _person())

    assert (records[0].kind, records[0].address, records[0].doubt) == (
        "values",
        f"{VALUES}/other/otnoshenie_k_vlasti.md",
        "",
    )
    assert sorted(_rules(notes)) == sorted(
        [mini.KIND_BY_PATH, mini.DOUBT_DROPPED, mini.FOLDER_TO_OTHER, mini.NAME_TRANSLITERATED]
    )


def test_the_notes_tell_the_number_of_the_record_in_the_answer():
    answer = _answer(
        _new("values", f"{VALUES}/freedom/svoboda.md"),
        _new("values", "path/elsewhere/a.md"),
        _new("values", f"{VALUES}/work/b.md", doubt="hygiene"),
    )

    records, notes = normalize(answer, _person())

    assert [record.address for record in records] == [
        f"{VALUES}/freedom/svoboda.md",
        f"{VALUES}/work/b.md",
    ]
    assert [(note.index, note.rule) for note in notes] == [
        (1, mini.NO_PLACE),
        (2, mini.DOUBT_DROPPED),
    ]


# --- the form of a kind ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "parts",
    [(LISTED, NAME), (FREE, NAME), (YEAR, MONTH, DAY), (YEAR, MONTH, DAY, NAME)],
)
def test_a_kind_in_a_folder_has_one_of_the_four_forms_of_the_templates(parts):
    assert Kind("some", base="some/where", parts=parts).parts == parts


def test_a_kind_of_one_file_has_its_file_and_nothing_else():
    assert Kind("identity", file="identity.md").file == "identity.md"


@pytest.mark.parametrize(
    "form",
    [
        {},
        {"base": "some/where"},
        {"parts": (LISTED, NAME)},
        {"base": "some/where", "parts": (NAME,)},
        {"base": "some/where", "parts": (LISTED,)},
        {"base": "some/where", "parts": (NAME, LISTED)},
        {"base": "some/where", "parts": (LISTED, LISTED, NAME)},
        {"base": "some/where", "parts": (LISTED, FREE, NAME)},
        {"base": "some/where", "parts": (YEAR, NAME)},
        {"base": "some/where", "parts": (YEAR, MONTH, NAME)},
        {"base": "some/where", "parts": (DAY, MONTH, YEAR)},
        {"base": "some/where", "parts": (YEAR, MONTH, DAY, NAME, NAME)},
        {"base": "some/where", "parts": ("folder", "name.md")},
        {"base": "some/where", "parts": [LISTED, NAME]},
        {"file": "identity.md", "base": "some/where"},
        {"file": "identity.md", "parts": (LISTED, NAME)},
        {"file": "identity.md", "base": "some/where", "parts": (LISTED, NAME)},
    ],
)
def test_a_kind_of_any_other_form_cannot_be_made(form):
    # A form the rules do not know would give a wrong address without a word.
    with pytest.raises(ValueError, match="'some'"):
        Kind("some", **form)


# --- a new record with the fields of its kind -----------------------------------------------------
# TZ-mini 5.3.2: a new record holds the fields of its kind in place of a text, and the code makes
# the file of them. What comes was counted on eight probes (6060 new records): the fields are
# always an object; a key of the template is missing only where the field is rightly empty; a
# number comes for a counter; beside the fields of the template the model now and then puts a key
# of the record (`doubt`, `ranges`) or a key the template has not.

WITH_FIELDS = "person/character/values"


def _fielded(files=(), days=()):
    return _shown(
        [
            Kind("values", base=VALUES, parts=(LISTED, NAME), fields=("title", "detail")),
            Kind(
                "worries",
                base=WORRIES,
                parts=(LISTED, NAME),
                fields=("title", "status", "resolution"),
            ),
            Kind("goals", base=GOALS, parts=(LISTED, NAME)),
            Kind("diary", base=DIARY, parts=(YEAR, MONTH, DAY), fields=("content",)),
        ],
        folders=[
            f"{VALUES}/freedom",
            f"{VALUES}/other",
            f"{WORRIES}/home",
            f"{WORRIES}/other",
            f"{GOALS}/now",
        ],
        files=files,
        days=days,
    )


def _filled(kind, path, fields, **more):
    return {"kind": kind, "intent": "new", "target": "new", "path": path, "fields": fields, **more}


def _told(notes):
    return [(note.rule, note.dropped, note.no_rule, note.was) for note in notes]


FREEDOM = {"title": "Свобода", "detail": "Вит считает свободу самым ценным."}


def test_a_new_record_with_the_fields_of_its_kind_goes_on_with_them():
    path = f"{VALUES}/freedom/svoboda.md"

    records, notes = normalize(_answer(_filled("values", path, FREEDOM)), _fielded())

    assert notes == []
    (record,) = records
    assert (record.kind, record.intent, record.address) == ("values", "new", path)
    assert record.fields == FREEDOM
    assert record.content == ""


def test_a_record_with_a_text_has_no_fields():
    records, _notes = normalize(_answer(_new("goals", f"{GOALS}/now/dom.md")), _fielded())

    assert records[0].fields == {}
    assert records[0].content == "Вит считает свободу самым ценным."


@pytest.mark.parametrize("sent", [{"title": "Свет"}, {"title": "Свет", "resolution": None}])
def test_a_field_of_the_template_the_model_left_out_is_an_empty_one(sent):
    # proba-2512g: 9 worries without the key `resolution` -- the field that is empty while the
    # worry is open. Every field of the template stands in the record, in the template's order.
    answer = _answer(_filled("worries", f"{WORRIES}/home/svet.md", {**sent, "status": "open"}))

    records, notes = normalize(answer, _fielded())

    assert notes == []
    assert records[0].fields == {"title": "Свет", "status": "open", "resolution": ""}
    assert list(records[0].fields) == ["title", "status", "resolution"]


def test_a_number_stays_a_number():
    # proba-2512l: `occurrences` of mistakes and fabrications comes as a number -- it is a counter.
    answer = _answer(_filled("values", f"{VALUES}/freedom/svoboda.md", {**FREEDOM, "detail": 3}))

    records, notes = normalize(answer, _fielded())

    assert notes == []
    assert records[0].fields == {"title": "Свобода", "detail": 3}


@pytest.mark.parametrize("value", [["один", "два"], {"a": "b"}, True])
def test_a_value_that_is_neither_a_text_nor_a_number_is_not_taken(value):
    # Nobody met it in a field of the template and nobody decided it: the field is empty, the
    # note is counted.
    answer = _answer(
        _filled("values", f"{VALUES}/freedom/svoboda.md", {**FREEDOM, "detail": value})
    )

    records, notes = normalize(answer, _fielded())

    assert _told(notes) == [(mini.FIELD_NOT_IN_FORM, False, True, "detail")]
    assert records[0].fields == {"title": "Свобода", "detail": ""}


@pytest.mark.parametrize("empty", ["", "  ", None, [], {}])
def test_an_empty_key_the_template_has_not_is_left_out(empty):
    # proba-2512l: «status»: "" at kinds that have no such field, «role»: "" at entities.
    answer = _answer(
        _filled("values", f"{VALUES}/freedom/svoboda.md", {**FREEDOM, "status": empty})
    )

    records, notes = normalize(answer, _fielded())

    assert [(note.rule, note.dropped, note.no_rule) for note in notes] == [
        (mini.FOREIGN_FIELD, False, False)
    ]
    assert notes[0].was.startswith("status")
    assert records[0].fields == FREEDOM


def test_a_record_with_a_text_under_a_key_the_template_has_not_goes_on_by_its_text():
    # Вит 27.12. proba-2512e, K9 entities: the parts of a card as keys of their own -- three
    # quarters of the text outside the fields of the template. The code makes no file of such a
    # record: all the model sent goes on as a text, and the merge makes the file (TZ-mini 5.3.2).
    sent = {
        "title": "Свобода",
        "Связи": ["Игорь", "Стас"],
        "detail": "Самое ценное.",
        "status": "да",
    }
    answer = _answer(_filled("values", f"{VALUES}/freedom/svoboda.md", sent))

    records, notes = normalize(answer, _fielded())

    assert _told(notes) == [
        (mini.FOREIGN_FIELD, False, False, 'Связи: ["Игорь", "Стас"]'),
        (mini.FOREIGN_FIELD, False, False, "status: да"),
        (mini.FIELDS_AS_TEXT, False, False, ""),
    ]
    (record,) = records
    assert (record.intent, record.fields) == ("new", {})
    assert record.content == (
        'title: Свобода\nСвязи: ["Игорь", "Стас"]\ndetail: Самое ценное.\nstatus: да'
    )


def test_the_text_made_of_the_fields_has_no_empty_key_and_no_key_taken_to_the_record():
    sent = {"title": "Свобода", "detail": " ", "doubt": "tech_setup", "ranges": "3", "Роль": 7}
    answer = _answer(_filled("values", f"{VALUES}/freedom/svoboda.md", {**sent, "Пусто": []}))

    records, notes = normalize(answer, _fielded())

    assert [note.rule for note in notes] == [
        mini.FROM_FIELDS,
        mini.FROM_FIELDS,
        mini.FOREIGN_FIELD,
        mini.FOREIGN_FIELD,
        mini.FIELDS_AS_TEXT,
    ]
    assert records[0].content == "title: Свобода\nРоль: 7"
    assert (records[0].doubt, records[0].ranges) == ("tech_setup", "3")


def test_a_text_under_a_key_the_template_has_not_is_enough_for_a_record():
    # Every field of the template empty: what the model said stands under the other key.
    answer = _answer(_filled("values", f"{VALUES}/freedom/svoboda.md", {"Описание": "Свобода."}))

    records, notes = normalize(answer, _fielded())

    assert [note.rule for note in notes] == [mini.FOREIGN_FIELD, mini.FIELDS_AS_TEXT]
    assert (records[0].content, records[0].fields) == ("Описание: Свобода.", {})


def test_a_text_beside_fields_that_go_on_as_a_text_is_not_taken_either():
    sent = {**FREEDOM, "Роль": "друг"}
    record = _filled("values", f"{VALUES}/freedom/svoboda.md", sent, content="И ещё текст.")

    records, notes = normalize(_answer(record), _fielded())

    assert [(note.rule, note.no_rule) for note in notes] == [
        (mini.FOREIGN_FIELD, False),
        (mini.CONTENT_NOT_TAKEN, True),
        (mini.FIELDS_AS_TEXT, False),
    ]
    assert records[0].content == (
        "title: Свобода\ndetail: Вит считает свободу самым ценным.\nРоль: друг"
    )


def test_the_mark_of_doubt_put_among_the_fields_is_the_mark_of_the_record():
    # proba-2512l, K4 voice: «doubt» inside `fields`, none beside them.
    sent = {**FREEDOM, "doubt": "tech_setup"}
    answer = _answer(_filled("values", f"{VALUES}/freedom/svoboda.md", sent))

    records, notes = normalize(answer, _fielded())

    assert _told(notes) == [(mini.FROM_FIELDS, False, False, "doubt")]
    assert records[0].doubt == "tech_setup"
    assert records[0].fields == FREEDOM


def test_a_mark_taken_from_the_fields_stands_the_rules_of_a_mark():
    sent = {**FREEDOM, "doubt": "sensory"}
    answer = _answer(_filled("values", f"{VALUES}/freedom/svoboda.md", sent))

    records, notes = normalize(answer, _fielded())

    assert [note.rule for note in notes] == [mini.FROM_FIELDS, mini.DOUBT_DROPPED]
    assert records[0].doubt == ""


def test_the_numbers_of_the_messages_put_among_the_fields_date_the_record():
    # proba-2512d: 7 pages of the diary with the ranges inside `fields` only -- the code knows the
    # day of a page by them alone.
    days = ["2026-09-02"] * 3 + ["2026-09-03"] * 3
    sent = {"content": "Вит чинил насос.", "ranges": "3-5"}
    answer = _answer(_filled("diary", f"{DIARY}/2026/09/02.md", sent))

    records, notes = normalize(answer, _fielded(days=days))

    assert _told(notes) == [(mini.FROM_FIELDS, False, False, "ranges")]
    (record,) = records
    assert record.address == f"{DIARY}/2026/09/03.md"
    assert record.ranges == "3-5"
    assert record.fields == {"content": "Вит чинил насос."}


def test_a_key_of_the_record_given_twice_stands_where_the_form_has_it():
    # Beside the fields and among them: the one beside them is the record's.
    sent = {**FREEDOM, "doubt": "media", "ranges": "7"}
    record = _filled("values", f"{VALUES}/freedom/svoboda.md", sent, doubt="tech_setup", ranges="3")

    records, notes = normalize(_answer(record), _fielded())

    assert _told(notes) == [
        (mini.FOREIGN_FIELD, False, False, "doubt: media"),
        (mini.FOREIGN_FIELD, False, False, "ranges: 7"),
        (mini.FIELDS_AS_TEXT, False, False, ""),
    ]
    assert (records[0].doubt, records[0].ranges) == ("tech_setup", "3")
    assert records[0].fields == {}


@pytest.mark.parametrize(
    "sent", [{}, {"title": "", "detail": "  "}, {"title": None}, {"status": ""}]
)
def test_a_new_record_with_every_field_empty_and_no_text_is_thrown_away(sent):
    answer = _answer(_filled("values", f"{VALUES}/freedom/svoboda.md", sent))

    records, notes = normalize(answer, _fielded())

    assert records == []
    assert _told(notes)[-1] == (mini.NOTHING_TO_WRITE, True, False, "")


def test_a_new_record_with_a_text_where_the_kind_has_fields_goes_on_by_the_text():
    # The model fell back to the form without the fields: the file is then made by the merge.
    # Nobody met it on the probes -- counted.
    path = f"{VALUES}/freedom/svoboda.md"

    records, notes = normalize(_answer(_new("values", path)), _fielded())

    assert _told(notes) == [(mini.NEW_WITHOUT_FIELDS, False, True, "")]
    assert (records[0].content, records[0].fields) == ("Вит считает свободу самым ценным.", {})


def test_the_fields_stand_and_a_text_beside_them_is_not_taken():
    record = _filled("values", f"{VALUES}/freedom/svoboda.md", FREEDOM, content="И ещё текст.")

    records, notes = normalize(_answer(record), _fielded())

    assert _told(notes) == [(mini.CONTENT_NOT_TAKEN, False, True, "И ещё текст.")]
    assert (records[0].content, records[0].fields) == ("", FREEDOM)


def test_empty_fields_beside_a_text_leave_the_record_to_the_text():
    record = _filled("values", f"{VALUES}/freedom/svoboda.md", {"title": ""}, content="Текст.")

    records, notes = normalize(_answer(record), _fielded())

    assert _told(notes) == [(mini.NEW_WITHOUT_FIELDS, False, True, "")]
    assert (records[0].content, records[0].fields) == ("Текст.", {})


@pytest.mark.parametrize("sent", ["Свобода", ["Свобода"], 7])
def test_fields_that_are_not_an_object_are_not_taken(sent):
    path = f"{VALUES}/freedom/svoboda.md"
    with_text = _filled("values", path, sent, content="Текст.")
    without = _filled("values", path, sent)

    records, notes = normalize(_answer(with_text), _fielded())
    nothing, why = normalize(_answer(without), _fielded())

    assert [(note.rule, note.no_rule) for note in notes] == [
        (mini.FIELDS_NOT_TAKEN, True),
        (mini.NEW_WITHOUT_FIELDS, True),
    ]
    assert (records[0].content, records[0].fields) == ("Текст.", {})
    assert nothing == [] and _rules(why) == [mini.NOTHING_TO_WRITE]


def test_a_kind_without_fields_takes_none():
    path = f"{GOALS}/now/dom.md"
    with_text = _filled("goals", path, {"title": "Дом"}, content="Вит строит дом.")
    without = _filled("goals", path, {"title": "Дом"})

    records, notes = normalize(_answer(with_text), _fielded())
    nothing, why = normalize(_answer(without), _fielded())

    assert [(note.rule, note.no_rule) for note in notes] == [(mini.FIELDS_NOT_TAKEN, True)]
    assert (records[0].content, records[0].fields) == ("Вит строит дом.", {})
    assert nothing == []
    assert _rules(why) == [mini.FIELDS_NOT_TAKEN, mini.NOTHING_TO_WRITE]


def test_only_a_new_record_takes_fields():
    live = f"{VALUES}/freedom/svoboda.md"
    add = {"kind": "values", "intent": "add", "target": live, "fields": FREEDOM}

    records, notes = normalize(_answer({**add, "content": "Ещё о свободе."}), _fielded([live]))
    nothing, why = normalize(_answer(add), _fielded([live]))

    assert [(note.rule, note.no_rule) for note in notes] == [(mini.FIELDS_NOT_TAKEN, True)]
    assert (records[0].intent, records[0].content, records[0].fields) == (
        "add",
        "Ещё о свободе.",
        {},
    )
    assert nothing == [] and _rules(why) == [mini.NOTHING_TO_WRITE]


def test_the_fields_are_those_of_the_kind_the_path_tells():
    # proba-2512l, F8 mind: a folder's name for the kind. The path tells the kind, and the fields
    # are that kind's.
    sent = {"title": "Свет", "status": "open", "detail": ""}
    answer = _answer(_filled("psychology", f"{WORRIES}/home/svet.md", sent))

    records, notes = normalize(answer, _fielded())

    assert [note.rule for note in notes] == [mini.KIND_BY_PATH, mini.FOREIGN_FIELD]
    assert records[0].kind == "worries"
    assert records[0].fields == {"title": "Свет", "status": "open", "resolution": ""}


def test_a_record_with_shifted_keys_keeps_its_fields():
    # proba-2512l, F7 mind: «"kind": "attention", "interests": "new"» and the fields beside.
    record = _filled("values", f"{VALUES}/freedom/svoboda.md", FREEDOM)
    del record["intent"]
    record["worries"] = "new"

    records, notes = normalize(_answer(record), _fielded())

    assert [note.rule for note in notes] == [mini.KEYS_SHIFTED]
    assert (records[0].intent, records[0].fields) == ("new", FREEDOM)


def test_a_new_record_with_fields_on_a_file_that_is_there_is_told_as_any_new_one():
    live = f"{VALUES}/freedom/svoboda.md"

    records, notes = normalize(_answer(_filled("values", live, FREEDOM)), _fielded([live]))

    assert [note.rule for note in notes] == [mini.NEW_ON_LIVE]
    assert (records[0].exists, records[0].fields) == (True, FREEDOM)


def test_a_record_with_nothing_to_write_is_thrown_away_before_its_path_is_read():
    # As before the fields: neither a text nor fields -- nothing else of the record is judged.
    record = _new("values", "media/films/dune.md", content="  ")

    assert _told(normalize(_answer(record), _fielded())[1]) == [
        (mini.NOTHING_TO_WRITE, True, False, "")
    ]


def test_what_a_key_the_template_has_not_held_is_kept_no_longer_than_a_note_is():
    sent = {**FREEDOM, "Описание": "о" * 600}
    answer = _answer(_filled("values", f"{VALUES}/freedom/svoboda.md", sent))

    records, notes = normalize(answer, _fielded())

    assert notes[0].was == ("Описание: " + "о" * 600)[:500]
    assert records[0].content.endswith("\nОписание: " + "о" * 600)


# --- the name of the file's owner, given as a field of its own ------------------------------------
# TZ-mini 3.3: while the profile or the card of the assistant holds no name, the request asks for
# the name as a record of its own -- an add with `fields` of the one key `name` in place of a text
# -- and the code lays it into the file with no merge. Counted on two probes (proba-2512m, -n; 144
# answers): 97 such records, every one of this very form; 4 more with the same laid inside
# `content`. Nothing else came, and nothing else is taken.


def _named_kinds(files=()):
    return _shown(
        [
            Kind("profile", file="profile.md", fields=("name", "content")),
            Kind("identity", file="identity.md", fields=("name", "content")),
            Kind("soul", file="soul.md", fields=("content",)),
            Kind("values", base=VALUES, parts=(LISTED, NAME), fields=("name", "detail")),
        ],
        folders=[f"{VALUES}/freedom", f"{VALUES}/other"],
        files=files,
    )


def _name_of(kind, name="Вит", **more):
    record = {"kind": kind, "intent": "add", "target": f"{kind}.md", "ranges": "79,134"}
    return {**record, "fields": {"name": name}, **more}


@pytest.mark.parametrize("kind, name", [("profile", "Вит"), ("identity", "Эва")])
@pytest.mark.parametrize("there", [True, False])
def test_the_name_given_as_a_field_of_its_own_goes_on(kind, name, there):
    # proba-2512n, F2 profile and K5 identity: the record of the name beside a record of a text.
    told = {"kind": kind, "intent": "add", "target": f"{kind}.md", "ranges": "0-5", "content": "Т."}
    answer = _answer(_name_of(kind, name), told)

    records, notes = normalize(answer, _named_kinds([f"{kind}.md"] if there else []))

    assert notes == []
    named, text = records
    assert (named.kind, named.intent, named.address, named.exists) == (
        kind,
        "add",
        f"{kind}.md",
        there,
    )
    assert (named.content, named.fields, named.ranges) == ("", {"name": name}, "79,134")
    assert (text.content, text.fields) == ("Т.", {})


def test_the_name_goes_on_as_it_was_sent():
    # proba-2512m, K4 profile: two words. What the name is worth the normalizer does not judge.
    records, notes = normalize(_answer(_name_of("profile", "Виктор Орехов")), _named_kinds())

    assert notes == []
    assert records[0].fields == {"name": "Виктор Орехов"}


@pytest.mark.parametrize("kind, name", [("profile", "Вит"), ("identity", "Эва")])
def test_the_name_laid_inside_the_text_is_read_the_same(kind, name):
    # proba-2512m, K3 profile; proba-2512n, K7 identity: «вместо content» taken to the letter.
    record = {"kind": kind, "intent": "add", "target": f"{kind}.md", "ranges": "365"}
    record["content"] = {"fields": {"name": name}}

    records, notes = normalize(_answer(record), _named_kinds())

    assert _told(notes) == [(mini.FIELDS_IN_CONTENT, False, False, "")]
    (named,) = records
    assert (named.kind, named.intent, named.address) == (kind, "add", f"{kind}.md")
    assert (named.content, named.fields, named.ranges) == ("", {"name": name}, "365")


# Nothing below was ever met: none of it is taken, and what was done to it is told.


@pytest.mark.parametrize(
    "fields",
    [
        {"name": "Вит", "content": "Живёт у моря."},
        {"name": "Вит", "age": 40},
        {"content": "Живёт у моря."},
        {},
    ],
)
def test_fields_that_are_not_the_name_alone_are_not_taken(fields):
    record = {**_name_of("profile"), "fields": fields}

    records, notes = normalize(_answer(record), _named_kinds())

    assert records == []
    assert _told(notes) == [(mini.NOTHING_TO_WRITE, True, False, "")]


@pytest.mark.parametrize("name", ["", "  ", None, 7, ["Вит"], {"first": "Вит"}])
def test_a_name_that_is_not_a_text_with_a_sign_in_it_is_not_taken(name):
    records, notes = normalize(_answer(_name_of("profile", name)), _named_kinds())

    assert records == []
    assert _told(notes) == [(mini.NOTHING_TO_WRITE, True, False, "")]


def test_a_name_beside_a_text_is_not_taken_and_the_record_goes_on_by_its_text():
    record = _name_of("profile", content="Живёт у моря.")

    records, notes = normalize(_answer(record), _named_kinds())

    assert _told(notes) == [(mini.FIELDS_NOT_TAKEN, False, True, "")]
    assert (records[0].content, records[0].fields) == ("Живёт у моря.", {})


@pytest.mark.parametrize("intent", ["correct", "remove_part"])
def test_only_an_add_gives_the_name(intent):
    record = {**_name_of("profile"), "intent": intent}

    records, notes = normalize(_answer(record), _named_kinds(["profile.md"]))

    assert records == []
    assert _told(notes) == [(mini.NOTHING_TO_WRITE, True, False, "")]


def test_a_kind_of_one_file_whose_template_has_no_name_takes_none():
    records, notes = normalize(_answer(_name_of("soul", "Эва")), _named_kinds())

    assert records == []
    assert _told(notes) == [
        (mini.FIELDS_NOT_TAKEN, False, True, ""),
        (mini.NOTHING_TO_WRITE, True, False, ""),
    ]


def test_a_kind_that_is_not_of_one_file_takes_no_name_so():
    # A kind in a folder whose template has a field called `name`: its add is a text.
    live = f"{VALUES}/freedom/svoboda.md"
    record = {"kind": "values", "intent": "add", "target": live, "fields": {"name": "Свобода"}}

    records, notes = normalize(_answer(record), _named_kinds([live]))

    assert records == []
    assert _told(notes) == [
        (mini.FIELDS_NOT_TAKEN, False, True, ""),
        (mini.NOTHING_TO_WRITE, True, False, ""),
    ]


@pytest.mark.parametrize(
    "content",
    [
        {"fields": {"name": "Вит"}, "content": "Живёт у моря."},
        {"fields": {"name": "Вит", "age": 40}},
        {"fields": "Вит"},
        {"name": "Вит"},
        ["Вит"],
    ],
)
def test_a_text_that_is_an_object_of_another_shape_is_no_text(content):
    record = {"kind": "profile", "intent": "add", "target": "profile.md", "content": content}

    records, notes = normalize(_answer(record), _named_kinds())

    assert records == []
    assert _told(notes) == [(mini.NOTHING_TO_WRITE, True, False, "")]


@pytest.mark.parametrize("content", [{"fields": {"name": "Виктор"}}, ["Вит"], 7])
def test_fields_beside_a_text_that_is_no_text_are_not_guessed_about(content):
    # The form has no `content` at all; with anything there but blanks it is another form.
    records, notes = normalize(_answer(_name_of("profile", content=content)), _named_kinds())

    assert records == []
    assert _told(notes) == [(mini.NOTHING_TO_WRITE, True, False, "")]


@pytest.mark.parametrize("content", [None, "", "  "])
def test_a_blank_text_beside_the_name_is_no_text(content):
    records, notes = normalize(_answer(_name_of("profile", content=content)), _named_kinds())

    assert notes == []
    assert (records[0].content, records[0].fields) == ("", {"name": "Вит"})


def test_a_new_record_of_a_kind_in_a_folder_fills_its_field_called_name_as_any_field():
    path = f"{VALUES}/freedom/svoboda.md"
    sent = {"name": "Свобода", "detail": "Ценит свободу."}

    records, notes = normalize(_answer(_filled("values", path, sent)), _named_kinds())

    assert notes == []
    assert (records[0].intent, records[0].fields) == ("new", sent)


# --- a file that is there and that the list did not show (TZ-mini 5.4.20) -------------------------
#
# When the list of a group does not fit the request, a part of its files is not shown. Such a file
# is there all the same: «the model saw it» and «it is in memory» are two things then.

SEEN = f"{VALUES}/freedom/svoboda.md"
HIDDEN = f"{VALUES}/work/chestnost.md"


def _narrowed():
    return _person(files=[SEEN], live=[SEEN, HIDDEN])


def test_what_is_shown_is_there_unless_told_of_more():
    assert _person(files=[SEEN]).live == frozenset({SEEN})
    assert _person().live == frozenset()
    assert _narrowed().live == frozenset({SEEN, HIDDEN}) and _narrowed().files == frozenset({SEEN})


def test_a_file_shown_that_is_not_there_is_refused():
    # Whoever narrows the list hands in the whole of memory beside it: a shown file outside of it
    # means the two were mixed up.
    with pytest.raises(ValueError, match="shown to the model and not there"):
        _person(files=[SEEN, HIDDEN], live=[SEEN])


def test_a_new_record_on_a_file_that_was_not_shown_goes_to_the_merge_with_the_old_file():
    records, notes = normalize(_answer(_new("values", HIDDEN)), _narrowed())

    assert [(r.intent, r.address, r.exists) for r in records] == [("new", HIDDEN, True)]
    assert [(note.rule, note.dropped, note.was) for note in notes] == [
        (mini.NEW_ON_LIVE, False, HIDDEN)
    ]


@pytest.mark.parametrize("intent", ["add", "correct", "remove_part"])
@pytest.mark.parametrize("with_a_path", [True, False])
def test_a_change_of_a_file_that_was_not_shown_goes_to_the_merge_with_the_old_file(
    intent, with_a_path
):
    # The model made the address by the sample and it fell on a live file: the merge sees the
    # file and judges.
    record = {"kind": "values", "intent": intent, "target": HIDDEN, "content": "Ещё о честности."}
    if with_a_path:
        record["path"] = HIDDEN

    records, notes = normalize(_answer(record), _narrowed())

    assert [(r.intent, r.address, r.exists) for r in records] == [(intent, HIDDEN, True)]
    assert _rules(notes) == [mini.TARGET_NOT_SHOWN if with_a_path else mini.TARGET_AS_PATH]


@pytest.mark.parametrize("with_a_path", [True, False])
def test_a_removal_of_a_file_that_was_not_shown_is_thrown_away(with_a_path):
    # Nobody saw what would be removed: only a file of the list is removed (TZ-mini 8.2, Вит 30.12).
    record = {"kind": "values", "intent": "remove_file", "target": HIDDEN}
    record["content"] = "Просит забыть."
    if with_a_path:
        record["path"] = HIDDEN

    records, notes = normalize(_answer(record), _narrowed())

    assert records == []
    assert [(note.rule, note.dropped, note.no_rule, note.was) for note in notes] == [
        (mini.TARGET_NOT_SHOWN if with_a_path else mini.TARGET_AS_PATH, False, False, HIDDEN),
        (mini.REMOVE_NOT_SHOWN, True, False, HIDDEN),
    ]


def test_a_removal_of_a_file_of_the_list_and_of_one_that_is_nowhere_go_on_as_ever():
    nowhere = f"{VALUES}/work/len.md"
    of_the_list = {"kind": "values", "intent": "remove_file", "target": SEEN, "content": "Забыть."}
    of_nowhere = {**of_the_list, "target": nowhere, "path": nowhere}

    records, notes = normalize(_answer(of_the_list, of_nowhere), _narrowed())

    assert [(r.intent, r.address, r.exists) for r in records] == [
        ("remove_file", SEEN, True),
        ("remove_file", nowhere, False),
    ]
    assert _rules(notes) == [mini.TARGET_NOT_SHOWN]


@pytest.mark.parametrize("intent", ["add", "correct", "remove_part", "remove_file", "new"])
def test_a_record_of_one_kind_on_a_file_of_another_that_was_not_shown_is_thrown_away(intent):
    # The file is there, shown or not, and is not to be spoiled with a text of another kind.
    record = {"kind": "worries", "intent": intent, "target": "new" if intent == "new" else HIDDEN}
    record.update(path=HIDDEN, content="Тревога о честности.")

    records, notes = normalize(_answer(record), _narrowed())

    assert records == []
    assert [(note.rule, note.dropped, note.was) for note in notes if note.dropped] == [
        (mini.KIND_AGAINST_TARGET, True, "worries")
    ]


def test_a_target_that_was_not_shown_does_not_win_over_the_path():
    # A target wins when the model could copy it from the list; one it made up is not that, though
    # a file of that name is there.
    path = f"{VALUES}/freedom/volya.md"
    record = {"kind": "values", "intent": "add", "target": HIDDEN, "path": path, "content": "Воля."}

    records, notes = normalize(_answer(record), _narrowed())

    assert [(r.address, r.exists) for r in records] == [(path, False)]
    assert [(note.rule, note.was, note.now) for note in notes] == [
        (mini.TARGET_NOT_SHOWN, HIDDEN, path)
    ]


def test_a_target_that_was_not_shown_does_not_hide_the_one_file_the_path_names():
    kinds = [
        Kind("values", base=VALUES, parts=(LISTED, NAME)),
        Kind("identity", file="identity.md"),
    ]
    shown = _shown(
        kinds, folders=[f"{VALUES}/work"], files=["identity.md"], live=["identity.md", HIDDEN]
    )
    record = {"intent": "add", "target": HIDDEN, "path": "identity.md", "content": "Рыжая."}

    records, notes = normalize(_answer(record), shown)

    assert [(r.kind, r.address, r.exists) for r in records] == [("identity", "identity.md", True)]


@pytest.mark.parametrize("intent", ["correct", "remove_part", "remove_file"])
def test_a_change_of_a_day_that_was_not_shown_is_thrown_away_as_one_the_list_has_not(intent):
    # The date in a path is never the model's to give (Вит 24.12): a page it was not shown is a
    # page it dated itself, and nearly every day has a page.
    today, old = f"{DIARY}/2026/09/17.md", f"{DIARY}/2026/08/29.md"
    record = {"kind": "diary", "intent": intent, "target": old, "path": old, "ranges": "6-8"}
    record["content"] = "Забыть."

    records, notes = normalize(_answer(record), _life([today], DAYS, live=[today, old]))

    assert records == []
    assert [(note.rule, note.dropped, note.was) for note in notes] == [
        (mini.TARGET_NOT_THERE, True, old)
    ]


def test_an_add_to_a_day_that_was_not_shown_goes_to_the_day_of_the_talk():
    today, old = f"{DIARY}/2026/09/17.md", f"{DIARY}/2026/08/29.md"
    record = {"kind": "diary", "intent": "add", "target": old, "path": old, "ranges": "6-8"}
    record["content"] = "Вечер."

    records, notes = normalize(_answer(record), _life([today], DAYS, live=[today, old]))

    assert [(r.address, r.exists) for r in records] == [(today, True)]


def test_an_event_of_a_day_that_was_not_shown_is_there_when_the_code_dates_it_so():
    # The day of the ranges and the name make the address of a live event the list did not show.
    old = "events/2026/09/17/priezd.md"
    record = _new("events", "events/2026/09/17/priezd.md", ranges="6")

    records, notes = normalize(_answer(record), _events(DAYS, live=[old]))

    assert [(r.address, r.exists) for r in records] == [(old, True)]
    assert [(note.rule, note.was) for note in notes] == [(mini.NEW_ON_LIVE, old)]
