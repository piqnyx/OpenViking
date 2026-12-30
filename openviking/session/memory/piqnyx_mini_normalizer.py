# piqnyx: the answer of a mini extraction, checked and mended by code before the merge (TZ 6.1).
# SPDX-License-Identifier: AGPL-3.0
"""The answer of a mini extraction, checked and mended by code.

A mini extraction is one request for one group of kinds of memory; it answers with
`{"records": [{kind, intent, target, path, ranges, content or fields, doubt}]}`: what the talk
brought for which file of the group -- a text for a file that is there, the fields of its kind for
a new one. The model errs in the form of it, and the same few ways every time.
`normalize` reads the answer and passes every record through the rules: what a rule mends goes on
to the merge, what no rule can mend is thrown away, and every such step leaves a note for the
caller's log. Nothing is guessed: a record is never moved by a likeness of names.

The normalizer knows nothing of the storage and asks no model. What the request showed the model
-- the kinds of the group with the shape of their paths, the folders and the files that are there,
the day of every message -- comes to it as plain data (`Shown`), made by whoever built the request.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple

import json_repair

from openviking.utils.piqnyx_persistence import UnusableAnswer

# The parts of a kind's path after its folder, in the words of the template of the file's name.
LISTED = "listed"  # a folder the model picks from the list
FREE = "free"  # a folder from the list or a new one
NAME = "name"  # the name of the file
YEAR, MONTH, DAY = "year", "month", "day"  # the date; the code alone writes it

NEW = "new"
ADD = "add"
OTHER = "other"  # the folder of a kind for what fits none of its other folders
REMOVE_FILE = "remove_file"
ACTIONS = (NEW, ADD, "correct", "remove_part", REMOVE_FILE)
_ONE_FILE_ACTIONS = (ADD, "correct", "remove_part")  # what a kind of one file has

# What a note tells of.
ANSWER_REPAIRED = "answer_repaired"  # read by the repair, or found after other text (see _read)
NOT_A_RECORD = "not_a_record"  # an item of `records` that is not an object
AFTER_THE_ANSWER = "after_the_answer"  # text after the answer; no rule when it may hold records
DUPLICATE_KEY = "duplicate_key"  # a key given twice: the last value stands (no rule yet)
NO_ACTION = "no_action"  # `intent` is not one of the five actions
NOTHING_TO_WRITE = "nothing_to_write"  # no text where the action needs one
FOREIGN_KEY = "foreign_key"  # a key the form has not: of a record -- not taken; beside -- no rule
KEYS_SHIFTED = "keys_shifted"  # the action stood under the name of a kind, not under `intent`
KIND_BY_PATH = "kind_by_path"  # the kind the model named is not the kind of the path
NO_PLACE = "no_place"  # the path lies under no kind of the group
DOUBT_DROPPED = "doubt_dropped"  # the mark of doubt names no kind of memory
DOUBT_OF_OWN_GROUP = "doubt_of_own_group"  # the mark names a kind of the same group; it stays
NAME_BLANKS = "name_blanks"  # blanks in the name of the file: underscores inside, none at the edges
NAME_TRANSLITERATED = "name_transliterated"  # Cyrillic letters in the name of the file
NAME_PLAIN_LETTERS = "name_plain_letters"  # capitals made small, marks over letters taken off
NAME_NOT_IN_FORM = "name_not_in_form"  # a name that is not [a-z0-9_].md (no rule yet)
FOLDER_TO_OTHER = "folder_to_other"  # a folder the list has not, or none; the kind has «other»
NO_OTHER = "no_other"  # a folder the list has not, or none, and the kind has no «other»
TARGET_WINS = "target_wins"  # the target is a file of the list and the path is another one
TARGET_NOT_SHOWN = "target_not_shown"  # the target is no file of the list: the path decides
TARGET_NOT_THERE = "target_not_there"  # a change of a dated file that the list has not
TARGET_AS_PATH = "target_as_path"  # no path: a target that lies under a kind is read as the path
TARGET_UNKNOWN = "target_unknown"  # no path, and the target names no file and lies under no kind
NEW_ON_LIVE = "new_on_live"  # a new record whose address is a file that is there
KIND_AGAINST_TARGET = "kind_against_target"  # a kind of the group, and a live file of another
REMOVE_NOT_SHOWN = "remove_not_shown"  # a removal of a file that is there and the list did not show
DATE_OF_THE_START = "date_of_the_start"  # the ranges name no message: the day the talk began
ONE_FILE_NOT_IN_FORM = "one_file_not_in_form"  # a kind of one file: an action it has not (no rule)
FOLDER_NOT_IN_FORM = "folder_not_in_form"  # a new folder whose name is not [a-z0-9_] (no rule yet)
PARTS_NOT_IN_FORM = "parts_not_in_form"  # more parts than the kind's path has (no rule yet)
FROM_FIELDS = "from_fields"  # a key of the record (`doubt`, `ranges`) stood among its fields
FOREIGN_FIELD = "foreign_field"  # a key the kind's template has not: what it held is in the note
FIELDS_AS_TEXT = "fields_as_text"  # such a key held a text: the record goes on by a text
FIELD_NOT_IN_FORM = "field_not_in_form"  # a field that is neither a text nor a number (no rule yet)
FIELDS_NOT_TAKEN = "fields_not_taken"  # fields where none are due, or not an object (no rule yet)
NEW_WITHOUT_FIELDS = "new_without_fields"  # a new record by its text, its kind has fields (no rule)
CONTENT_NOT_TAKEN = "content_not_taken"  # a text beside the fields of a new record (no rule yet)
FIELDS_IN_CONTENT = "fields_in_content"  # the name of a file's owner stood inside `content`

_WHOLE_ANSWER = -1  # the number a note has when it is of the answer, not of a record
_NOTED = 500  # how much of what stands around the answer a note keeps
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")
_KEYS = frozenset({"kind", "intent", "target", "path", "ranges", "content", "fields", "doubt"})
_DATE = (YEAR, MONTH, DAY)
_FORMS = ((LISTED, NAME), (FREE, NAME), _DATE, (*_DATE, NAME))  # what follows the folder of a kind
_RANGE = re.compile(r"\s*(\d{1,9})\s*(?:-\s*(\d{1,9})\s*)?")  # «12-15» or «7», blanks allowed
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
_NAME_IN_FORM = re.compile(r"[a-z0-9_]+")
# The table the request gives the model for the names of files (TZ-mini 5.4.5).
_TRANSLIT = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh", "з": "z",
    "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
    "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh",
    "щ": "shch", "ы": "y", "э": "e", "ю": "yu", "я": "ya", "ь": "", "ъ": "",
}  # fmt: skip


@dataclass(frozen=True)
class Kind:
    """A kind of memory, as the request of its group shows it.

    `base` is the kind's folder under the root of memory and `parts` what follows it, the file last
    («person/character/values» + (LISTED, NAME)). A kind of one file (profile, identity, soul) has
    neither: `file` is its one file in the root. The templates have four forms of `parts`: a folder
    of the list and a name, a folder of the list or a new one and a name, a date, a date and a name.
    `fields` are the fields a new record of the kind fills, in the order of its template; a kind
    that has none is written by a text.
    """

    name: str
    base: str = ""
    parts: Tuple[str, ...] = ()
    file: str = ""
    fields: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """A form the rules do not know would give a wrong address without a word."""
        of_one_file = bool(self.file) and not self.base and not self.parts
        in_a_folder = bool(self.base) and not self.file and self.parts in _FORMS
        if not (of_one_file or in_a_folder):
            raise ValueError(
                f"the kind {self.name!r} has none of the forms of a path the templates have"
            )


@dataclass(frozen=True)
class Shown:
    """What the request of a group showed the model, and the days of the talk it read.

    `folders` and `files` are paths under the root of memory, as the list in the request gives them;
    `all_kinds` the names of every kind of memory; `days[n]` the day («YYYY-MM-DD») of the message
    numbered n in the talk («» when the message has no time), `first_day` the day the talk began.

    `live` are the files of the group that are there in memory, shown or not: a list that does not
    fit the request shows a part of them (TZ-mini 5.4.20), and then «the model saw the file» and
    «the file is there» are two things. Not given, it is `files`: all that is there was shown.
    """

    kinds: Mapping[str, Kind]
    folders: FrozenSet[str]
    files: FrozenSet[str]
    all_kinds: FrozenSet[str]
    days: Tuple[str, ...]
    first_day: str
    live: Optional[FrozenSet[str]] = None

    def __post_init__(self) -> None:
        """A file shown and not there: the two sets were mixed up by whoever narrowed the list."""
        if self.live is None:
            object.__setattr__(self, "live", self.files)
        stray = self.files - self.live
        if stray:
            raise ValueError(
                f"{len(stray)} file(s) were shown to the model and not there in memory: "
                f"{sorted(stray)[:3]}"
            )


@dataclass(frozen=True)
class Record:
    """A record that passed the rules: what to do (`intent`) with which file (`address`).

    `exists` tells whether the file is there already, shown to the model or not -- the merge then
    reads it. `ranges` goes on as the model sent it when it is a string, read or not («»
    otherwise); `doubt` -- when it stood the rules. A new record of a kind with fields holds them
    in `fields`, every field of the template, and no `content`: the code makes the file of them.
    An add that gives the name of the owner of a kind's one file holds `fields` of the one key
    `name` and no `content`: the code lays the name into the file. Any other record holds a text
    -- a new one too, when the model sent a text under a key the template has not: the merge makes
    the file then, of all the model sent.
    """

    kind: str
    intent: str
    address: str
    exists: bool
    content: str
    ranges: str = ""
    doubt: str = ""
    fields: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Note:
    """What a rule did to the record numbered `index` in the answer (-1: to the answer as a whole).

    `dropped`: the record was thrown away. `no_rule`: nobody has decided this case yet -- the note
    is there to be counted. `was` and `now`: what the rule changed, where it changed something.
    """

    rule: str
    index: int
    dropped: bool = False
    no_rule: bool = False
    was: str = ""
    now: str = ""


def normalize(answer: str, shown: Shown) -> Tuple[List[Record], List[Note]]:
    """Read the answer of a mini extraction and pass its records through the rules.

    Returns the records that go on to the merge and the notes of what was mended or thrown away.
    Raises `UnusableAnswer` when the answer is not the form at all: the chain asks the group again.
    An answer with no records is a good answer: the group found nothing to remember.
    """
    notes: List[Note] = []
    records: List[Record] = []
    for index, sent in enumerate(_read(answer, notes)):
        record = _one(sent, index, shown, notes)
        if record is not None:
            records.append(record)
    return records, notes


def _read(answer: str, notes: List[Note]) -> List[Any]:
    """The list under `records`, read as JSON or, failing that, by the repair of JSON.

    The answer is the first whole object of the text that holds the records (`_the_answer`). What
    stands before it and after it is not taken and is kept in notes, so nothing leaves without a
    word. A record is an object: words around the answer hold none and are no loss, and what has a
    brace may hold records -- of that nothing is decided (no rule). A text with no such object goes
    to the repair and is read as the repair reads it: of a second object and of a key given twice
    it tells nothing there.
    """
    text = _FENCE.sub("", answer.strip()) if isinstance(answer, str) else ""
    if not text:
        raise UnusableAnswer("the answer of the mini extraction is empty")
    found = _the_answer(text)
    if found is not None:
        data, start, end = found
        before, after = text[:start].strip(), text[end:].strip()
        repaired = bool(before)
    else:
        before, after, repaired = "", "", True
        try:
            data = json_repair.loads(text)
        except Exception as error:  # whatever it is, the chain asks again on one error only
            raise UnusableAnswer("the answer of the mini extraction cannot be read") from error
        if not _holds_records(data):
            raise UnusableAnswer(
                "the answer of the mini extraction is not an object with a list of records"
            )
    if repaired:
        first = "{" in before
        notes.append(Note(ANSWER_REPAIRED, _WHOLE_ANSWER, no_rule=first, was=before[:_NOTED]))
    if after:
        second = "{" in after
        notes.append(Note(AFTER_THE_ANSWER, _WHOLE_ANSWER, no_rule=second, was=after[:_NOTED]))
    for key in getattr(data, "twice", ()):
        notes.append(Note(DUPLICATE_KEY, _WHOLE_ANSWER, no_rule=True, was=key))
    for key in sorted(str(key) for key in data if key != "records"):
        notes.append(Note(FOREIGN_KEY, _WHOLE_ANSWER, no_rule=True, was=key))
    return data["records"]


def _the_answer(text: str) -> Optional[Tuple[Dict[str, Any], int, int]]:
    """The first whole object of the text that holds the records, and where it stands.

    Words and whole objects that are not the answer are passed over. None: there is no such object,
    or a brace on the way opens no whole object -- then nothing is searched further (the braces
    inside a broken object are not tried one by one), and the repair reads all of the text.
    """
    decoder = json.JSONDecoder(object_pairs_hook=_object)
    start = text.find("{")
    while start >= 0:
        try:
            data, end = decoder.raw_decode(text, start)
        except (ValueError, RecursionError):
            return None
        if _holds_records(data):
            return data, start, end
        start = text.find("{", end)
    return None


def _holds_records(data: Any) -> bool:
    """Whether what was read is the answer: an object with a list under `records`."""
    return isinstance(data, dict) and isinstance(data.get("records"), list)


class _Object(dict):
    """An object of the answer that remembers the keys it was given more than once."""

    twice: Tuple[str, ...] = ()


def _object(pairs: List[Tuple[str, Any]]) -> _Object:
    """The object of the pairs, as JSON reads it (the last value of a key stands)."""
    made = _Object(pairs)
    if len(made) != len(pairs):
        given = Counter(key for key, _ in pairs)
        made.twice = tuple(sorted(key for key, times in given.items() if times > 1))
    return made


def _one(sent: Any, index: int, shown: Shown, notes: List[Note]) -> Optional[Record]:
    """One record through the rules: the record that goes on, or None when it was thrown away."""
    if not isinstance(sent, dict):
        notes.append(Note(NOT_A_RECORD, index, dropped=True))
        return None
    intent = sent.get("intent")
    # No `intent`, and a key named as a kind of memory holds an action: the model shifted the keys,
    # and that key is the action. Two such keys are not guessed between (no rule).
    shifted = [
        key
        for key, value in sent.items()
        if "intent" not in sent and key not in _KEYS and key in shown.all_kinds and value in ACTIONS
    ]
    taken = shifted[0] if len(shifted) == 1 else None
    if taken is not None:
        intent = sent[taken]
        notes.append(Note(KEYS_SHIFTED, index, was=taken, now=intent))
    for key in getattr(sent, "twice", ()):
        notes.append(Note(DUPLICATE_KEY, index, no_rule=True, was=key))
    for key in sorted(str(key) for key in set(sent) - _KEYS - {taken}):
        # A key of a record that the form has not is not taken, and the record goes on.
        notes.append(Note(FOREIGN_KEY, index, was=key))
    if not isinstance(intent, str) or intent not in ACTIONS:
        was = "" if intent is None else str(intent)
        notes.append(Note(NO_ACTION, index, dropped=True, no_rule=len(shifted) > 1, was=was))
        return None
    content = sent.get("content")
    text = content if isinstance(content, str) and content.strip() else ""
    # Only a new record may hold fields, and only as an object; whether its kind has any is known
    # when the path has told the kind.
    among = sent.get("fields") if intent == NEW and isinstance(sent.get("fields"), dict) else None
    # An add may give the name of the owner of a kind's one file as a field of its own; whether
    # its kind takes one is known when the kind is.
    name = _name_alone(sent, intent)
    if not text and among is None and name is None:
        notes.append(Note(NOTHING_TO_WRITE, index, dropped=True))
        return None
    # A key of the record the model put among the fields is the record's, when the record has none
    # of its own: the numbers of the messages date the file, so they are needed before the address.
    ranges, doubt = sent.get("ranges"), sent.get("doubt")
    moved = set()
    if among is not None:
        if _blank(ranges) and not _blank(among.get("ranges")):
            ranges = among["ranges"]
            moved.add("ranges")
        if _blank(doubt) and not _blank(among.get("doubt")):
            doubt = among["doubt"]
            moved.add("doubt")
        for key in sorted(moved):
            notes.append(Note(FROM_FIELDS, index, was=key))
    kind, target, path = sent.get("kind"), sent.get("target"), sent.get("path")
    path = path if isinstance(path, str) else ""
    owner = _kind_of(target, shown) if isinstance(target, str) and target in shown.files else None
    one = _of_one_file(kind, target, path, shown)
    if one is not None:
        # A kind of one file has three actions; nothing is decided of the others (no rule).
        if intent not in _ONE_FILE_ACTIONS:
            notes.append(Note(ONE_FILE_NOT_IN_FORM, index, dropped=True, no_rule=True, was=intent))
            return None
        if target != one.file:  # the kind has one file: there is nowhere else for the record to go
            was = target if isinstance(target, str) else ""
            notes.append(Note(TARGET_NOT_SHOWN, index, was=was, now=one.file))
        owner, address = one, one.file
    elif owner is not None:
        # A file of the list for the target is where the record goes, whatever its path says.
        address = target
        if path and path != target:
            notes.append(Note(TARGET_WINS, index, was=path, now=target))
    else:
        owner = _kind_of(path, shown)
        was = target if isinstance(target, str) else ""
        by_target = False
        if owner is None and not path:
            if isinstance(kind, str) and _is_a_date(shown.kinds.get(kind)):
                owner = shown.kinds[kind]  # the path of such a page is its date: the code's alone
            else:
                # No path, and the target lies under a kind of the group: the model put the path
                # where the target stands, and the target is read as the path.
                owner = _kind_of(was, shown)
                if owner is not None:
                    path, by_target = was, True
        dated = owner is not None and DAY in owner.parts
        # The date is never read out of a path, but a path that is a file of the list, whole, is
        # that file.
        listed = dated and intent != NEW and path in shown.files
        if intent != NEW:
            # A target that is no file of the list does not count: the record goes by its path.
            if owner is None and not path:
                notes.append(Note(TARGET_UNKNOWN, index, dropped=True, was=was))
                return None
            if dated and not listed and intent != ADD:
                # The date the code writes is the day of the talk, and the file of that day is not
                # the file the model named: only an add goes there.
                notes.append(Note(TARGET_NOT_THERE, index, dropped=True, was=was))
                return None
            if not by_target:
                notes.append(Note(TARGET_NOT_SHOWN, index, was=was, now=path))
        if by_target:
            notes.append(Note(TARGET_AS_PATH, index, was=was))
        if owner is None:
            notes.append(Note(NO_PLACE, index, dropped=True, was=path))
            return None
        if listed:
            address = path
        elif dated:
            address = _dated(path, owner, ranges, index, shown, notes)
        else:
            address = _placed(path, owner, index, shown, notes)
        if address is None:
            return None
    if (
        address in shown.live
        and isinstance(kind, str)
        and kind in shown.kinds
        and kind != owner.name
    ):
        # A record of one kind of the group and a file, which is there, of another -- named by the
        # target or by the path. Which of the two the model got wrong is not known, and the file is
        # not to be spoiled.
        notes.append(Note(KIND_AGAINST_TARGET, index, dropped=True, was=kind))
        return None
    if intent == REMOVE_FILE and address in shown.live and address not in shown.files:
        # The model made the address by the sample and it fell on a file it was not shown. Any
        # other change of such a file the merge judges with the file before it; of a removal there
        # is no judge: only a file of the list is removed (TZ-mini 8.2).
        notes.append(Note(REMOVE_NOT_SHOWN, index, dropped=True, was=address))
        return None
    if intent == NEW and address in shown.live:  # the merge gets the old file too
        notes.append(Note(NEW_ON_LIVE, index, was=address))
    if kind != owner.name:  # the path tells the kind, whatever the model called it
        was = kind if isinstance(kind, str) else ""
        notes.append(Note(KIND_BY_PATH, index, was=was, now=owner.name))
        kind = owner.name
    fields: Dict[str, Any] = {}
    as_text = ""
    if name is not None and owner.file and "name" in owner.fields:
        fields = {"name": name[0]}
        if name[1]:
            notes.append(Note(FIELDS_IN_CONTENT, index))
    elif "fields" in sent:
        if among is not None and owner.fields:
            fields, as_text = _filled(among, owner, moved, index, notes)
        else:  # not a new record, not an object, or a kind that is written by a text
            notes.append(Note(FIELDS_NOT_TAKEN, index, no_rule=True))
    if fields or as_text:
        if text:
            notes.append(Note(CONTENT_NOT_TAKEN, index, no_rule=True, was=text[:_NOTED]))
        text = as_text
        if as_text:
            notes.append(Note(FIELDS_AS_TEXT, index))
    elif not text:
        notes.append(Note(NOTHING_TO_WRITE, index, dropped=True))
        return None
    elif intent == NEW and owner.fields:
        # The form without the fields: the file is then made by the merge, as before the fields.
        notes.append(Note(NEW_WITHOUT_FIELDS, index, no_rule=True))
    return Record(
        kind=kind,
        intent=intent,
        address=address,
        exists=address in shown.live,
        content=text,
        ranges=ranges if isinstance(ranges, str) else "",
        doubt=_doubt(doubt, index, shown, notes),
        fields=fields,
    )


def _blank(value: Any) -> bool:
    """Whether a value says nothing: none, or a text of blanks."""
    return value is None or (isinstance(value, str) and not value.strip())


def _name_alone(sent: Mapping[Any, Any], intent: str) -> Optional[Tuple[str, bool]]:
    """The name a record gives as a field of its own, and whether it stood inside `content`.

    While the one file of a kind holds no name, the request asks for the name as an add with
    `fields` of the one key `name` in place of a text; now and then the model lays that very
    object inside `content`. None: the record is not of that form -- another action, a text or
    anything else under `content` beside the fields, another key among them, a name that is not
    a text with a sign in it. The name goes on as it was sent.
    """
    if intent != ADD:
        return None
    content = sent.get("content")
    if "fields" in sent:
        among, inside = sent["fields"], False
        if not _blank(content):
            return None
    elif isinstance(content, dict) and set(content) == {"fields"}:
        among, inside = content["fields"], True
    else:
        return None
    if not isinstance(among, dict) or set(among) != {"name"}:
        return None
    said = among["name"]
    return (said, inside) if isinstance(said, str) and said.strip() else None


def _filled(
    sent: Mapping[Any, Any], kind: Kind, moved: Any, index: int, notes: List[Note]
) -> Tuple[Dict[str, Any], str]:
    """The fields of the kind's template as a new record filled them, or the text to go on by.

    Every field of the template stands in the fields returned, in the template's order: a field
    the model left out is an empty one (it does so where the field is rightly empty). A text and a
    number go on as they are; of any other value nothing is decided. No fields: all are empty.

    A key the template has not is left out when it is empty. When it holds a text, the code makes
    no file of the record: the fields are not returned, and the text is -- all the model sent
    among the fields, a line «key: value» each, in its order, without what is empty; the merge
    makes the file of that. The keys in `moved` were taken as keys of the record already.
    """
    taken: Dict[str, Any] = {}
    for name in kind.fields:
        value = sent.get(name)
        if value is None:
            value = ""
        elif isinstance(value, bool) or not isinstance(value, (str, int, float)):
            notes.append(Note(FIELD_NOT_IN_FORM, index, no_rule=True, was=name))
            value = ""
        taken[name] = value
    with_a_text = False
    for key, value in sent.items():
        if key in kind.fields or key in moved:
            continue
        if _empty(value):
            notes.append(Note(FOREIGN_FIELD, index, was=str(key)))
            continue
        notes.append(Note(FOREIGN_FIELD, index, was=f"{key}: {_said(value)}"[:_NOTED]))
        with_a_text = True
    if with_a_text:
        said = [
            f"{key}: {_said(value)}"
            for key, value in sent.items()
            if key not in moved and not _empty(value)
        ]
        return {}, "\n".join(said)
    if all(isinstance(value, str) and not value.strip() for value in taken.values()):
        return {}, ""
    return taken, ""


def _empty(value: Any) -> bool:
    """Whether a value among the fields holds nothing: none, a text of blanks, an empty list."""
    return _blank(value) or value in ([], {})


def _said(value: Any) -> str:
    """A value among the fields as a text: a text as it is, anything else as JSON writes it."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def transliterate(text: str) -> str:
    """The Cyrillic letters of the text by the table of the request; the rest as it is."""
    return "".join(_TRANSLIT.get(letter.lower(), letter) for letter in text)


def _placed(path: str, kind: Kind, index: int, shown: Shown, notes: List[Note]) -> Optional[str]:
    """The address of a new file of the kind, every part of its path checked; None: thrown away."""
    sent = path[len(kind.base) + 1 :].split("/")
    if len(sent) == len(kind.parts) - 1:
        # One piece and no folder: the file stands in the folder of the kind itself. The same as a
        # folder the list does not have -- «other» of the kind, when it has one.
        name = sent[0]
        if _names_nothing(transliterate(name)) or f"{kind.base}/{name}" in shown.folders:
            # Nothing after the folder of the kind, or a folder of the list and no file in it.
            notes.append(Note(NO_PLACE, index, dropped=True, was=path))
            return None
        if f"{kind.base}/{OTHER}" not in shown.folders:
            notes.append(Note(NO_OTHER, index, dropped=True))
            return None
        notes.append(Note(FOLDER_TO_OTHER, index, now=OTHER))
        sent = [OTHER, name]
    if len(sent) != len(kind.parts):
        notes.append(Note(PARTS_NOT_IN_FORM, index, dropped=True, no_rule=True, was=path))
        return None
    address = kind.base
    for part, piece in zip(kind.parts, sent, strict=True):
        if part == LISTED and f"{address}/{piece}" not in shown.folders:
            # Nothing is guessed by a likeness of names: what fits no folder of the list is «other».
            if f"{address}/{OTHER}" not in shown.folders:
                notes.append(Note(NO_OTHER, index, dropped=True, was=piece))
                return None
            notes.append(Note(FOLDER_TO_OTHER, index, was=piece, now=OTHER))
            piece = OTHER
        elif _names_nothing(transliterate(piece) if part == NAME else piece):
            # No folder or no file to write, and «..» leaves the folder. A name is judged as it
            # would be written: of «ъ.md» nothing is left in Latin letters.
            notes.append(Note(NO_PLACE, index, dropped=True, was=path))
            return None
        elif (
            part == FREE
            and f"{address}/{piece}" not in shown.folders  # a folder of the list is not new
            and not _NAME_IN_FORM.fullmatch(piece)
        ):
            notes.append(Note(FOLDER_NOT_IN_FORM, index, no_rule=True, was=piece))
        elif part == NAME:
            piece = _named(piece, index, notes)
        address = f"{address}/{piece}"
    return address


def _names_nothing(piece: str) -> bool:
    """Whether a piece of a path is no name at all: not one sign to see but dots, «.md» or not."""
    stem = piece[:-3] if piece.endswith(".md") else piece
    return not any(sign.isprintable() and not sign.isspace() and sign != "." for sign in stem)


def _of_one_file(kind: Any, target: Any, path: str, shown: Shown) -> Optional[Kind]:
    """The kind of one file the record is for: named by the record, or aimed at by its target or,
    when the target is no file of the list («target wins»), by its path."""
    named = shown.kinds.get(kind) if isinstance(kind, str) else None
    if named is not None and named.file:
        return named
    aims = [target] if isinstance(target, str) and target in shown.files else [target, path]
    return next((one for one in shown.kinds.values() if one.file and one.file in aims), None)


def _is_a_date(kind: Optional[Kind]) -> bool:
    """Whether the path of the kind's file is a date and nothing else (a page of the diary)."""
    return kind is not None and bool(kind.parts) and all(part in _DATE for part in kind.parts)


def _dated(
    path: str, kind: Kind, ranges: Any, index: int, shown: Shown, notes: List[Note]
) -> Optional[str]:
    """The address of a file of a kind with a date in its path; None: thrown away.

    The date is the code's alone: the day the messages of the ranges fall on, whatever date the
    model wrote. Of the model's path only the name of the file is read, where the kind has one.
    """
    name = ""
    if kind.parts[-1] == NAME:
        pieces = path[len(kind.base) + 1 :].split("/")
        name = pieces[-1]
        # A last piece of digits alone is a piece of the date the model wrote, not a name; with
        # «.md» too, when the path stops where the date stops («events/2026/09/03.md»).
        stem = name[:-3] if name.endswith(".md") else name
        of_the_date = name.isdigit() or (stem.isdigit() and len(pieces) < len(kind.parts))
        if _names_nothing(transliterate(name)) or of_the_date:
            notes.append(Note(NO_PLACE, index, dropped=True, was=path))
            return None
        name = "/" + _named(name, index, notes)
    day = _day_of(ranges, index, shown, notes)
    if not _DAY.fullmatch(day):  # no message of the talk has a time: there is no date to write
        notes.append(Note(NO_PLACE, index, dropped=True, was=path))
        return None
    date = {YEAR: day[:4], MONTH: day[5:7], DAY: day[8:10]}
    folder = "/".join(date[part] for part in kind.parts if part in date)
    return f"{kind.base}/{folder}{name or '.md'}"


def _day_of(ranges: Any, index: int, shown: Shown, notes: List[Note]) -> str:
    """The day most of the messages the ranges name fall on, the earlier one of two alike.

    The model now and then takes the edge of the next day into a record: its first message would
    put the record a day off. Ranges that name no message of the talk give the day the talk began.
    """
    named = set()
    if isinstance(ranges, str):
        for part in ranges.split(","):
            found = _RANGE.fullmatch(part)
            if found:
                first = int(found.group(1))
                last = min(int(found.group(2) or first), len(shown.days) - 1)
                named.update(range(first, last + 1))  # written backwards, a range names nothing
    days = Counter(shown.days[number] for number in named if shown.days[number])
    if days:
        most = max(days.values())
        return min(day for day, messages in days.items() if messages == most)
    was = ranges if isinstance(ranges, str) else ""
    notes.append(Note(DATE_OF_THE_START, index, was=was, now=shown.first_day))
    return shown.first_day


def _named(sent: str, index: int, notes: List[Note]) -> str:
    """The name of a file put in form: Cyrillic letters transliterated, blanks mended, the letters
    made plain.

    A blank inside the name becomes an underscore (the model broke a word in two); blanks at the
    edges of the name and before «.md» are cut off. Capital letters are made small and a mark over
    a Latin letter is taken off («Andrey_Soldatov», «rasstávanie»): the name left as it came, the
    next talk names the same thing rightly and memory holds two files of it. That comes last, when
    the Cyrillic letters are Latin already; a mark is taken off a Latin letter only.
    """
    latin = transliterate(sent)
    if latin != sent:
        notes.append(Note(NAME_TRANSLITERATED, index, was=sent, now=latin))
    name = latin.strip(" ")
    if name.endswith(".md"):
        name = name[:-3].rstrip(" ") + ".md"
    name = name.replace(" ", "_")
    if name != latin:
        notes.append(Note(NAME_BLANKS, index, was=latin, now=name))
    plain = "".join(_plain(sign) for sign in unicodedata.normalize("NFC", name)).lower()
    if plain != name:
        notes.append(Note(NAME_PLAIN_LETTERS, index, was=name, now=plain))
        name = plain
    if not name.endswith(".md") or not _NAME_IN_FORM.fullmatch(name[:-3]):
        notes.append(Note(NAME_NOT_IN_FORM, index, no_rule=True, was=name))
    return name


def _plain(sign: str) -> str:
    """A Latin letter without the mark over it; any other sign as it is."""
    base, *marks = unicodedata.normalize("NFD", sign)
    return base if marks and base.isascii() and base.isalpha() else sign


def _doubt(sent: Any, index: int, shown: Shown, notes: List[Note]) -> str:
    """The mark of doubt that stands: the name of a kind of memory, or nothing."""
    if sent is None or sent == "":
        return ""
    if not isinstance(sent, str) or sent not in shown.all_kinds:
        notes.append(Note(DOUBT_DROPPED, index, was=str(sent)))
        return ""
    if sent in shown.kinds:
        notes.append(Note(DOUBT_OF_OWN_GROUP, index, was=sent))  # stays: for the common pass
    return sent


def _kind_of(path: Any, shown: Shown) -> Optional[Kind]:
    """The kind of the group under whose folder the path lies: the deepest one, or None."""
    if not isinstance(path, str):
        return None
    owners = [
        kind for kind in shown.kinds.values() if kind.base and path.startswith(kind.base + "/")
    ]
    return max(owners, key=lambda kind: len(kind.base)) if owners else None
