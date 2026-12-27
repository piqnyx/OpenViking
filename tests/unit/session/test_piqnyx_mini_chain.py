# piqnyx: one question of the chain of a group of a mini extraction (TZ-mini 7.1, 7.2).
# SPDX-License-Identifier: AGPL-3.0
"""A chain of a mini extraction asks the model about one group of kinds of memory, and every
question of it stands on what the extraction before it stood on (TZ-mini 7.2): the request goes
by Viking's own call of the model -- the price handle before it, the quick repeats around it,
the reason the answer ended on the answer; a storm at the door is waited out by the question
itself, until the door answers; an answer the door cut at the output limit is not read at all;
anything else is read by the normalizer, and what it cannot use goes up as it is.

`ask` is that one question. `asking_again` asks it again while the answer cannot be used -- the
main time and three more, the numbers of the step; the last attempt decides (TZ-mini 6.4). An
answer with no records is a good answer, a cut one is not asked again, and what the door refuses
goes up at once.

`asked_about` is the question of a group made of the messages of a session: the talk as Viking
cuts and numbers it, the request of the group as it was accepted -- the numbers of the messages
with every record, the days of the talk, the names of the sides -- and, for the normalizer, what
that request showed (`shown_of`). Cutting the talk and running the groups together are other
steps and are not here.

The seam: the real OpenAI backend over a stand client of the door, the real normalizer, the real
wait until cured with a clock that passes no time. The body is held to the body the probes were
measured with: the model, the level of thinking the settings give, and the two messages.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from types import SimpleNamespace

import pytest
from piqnyx_mini_samples import HELD, templates

from openviking.message import Message, TextPart
from openviking.models.vlm.backends.openai_vlm import OpenAIVLM
from openviking.models.vlm.base import VLMResponse
from openviking.session import session as session_module
from openviking.session.memory import piqnyx_mini_chain as chain
from openviking.session.memory.memory_updater import ExtractContext
from openviking.session.memory.piqnyx_mini_groups import groups_of
from openviking.session.memory.piqnyx_mini_normalizer import (
    LISTED,
    NAME,
    Kind,
    Shown,
    normalize,
)
from openviking.session.memory.piqnyx_mini_request import Held, request
from openviking.session.memory.piqnyx_mini_talk import talk_of
from openviking.telemetry.context import get_current_telemetry_stage
from openviking.utils import piqnyx_persistence
from openviking.utils.piqnyx_persistence import (
    DEFAULT_BASE_SECONDS,
    AnswerNoLongerWanted,
    UnusableAnswer,
    answer_wanted_while,
    curable,
    refused_for_its_content,
)
from openviking.utils.piqnyx_price import TooHeavyForTheDoor

GROUP = "person"
REQUEST = "Ты ведёшь память о человеке: ценности."
TALK = "Переписка, время: неизвестно\n\n[0][user][user]: я ценю свободу"
VALUES = "person/character/values"
SHOWN = Shown(
    kinds={"values": Kind("values", base=VALUES, parts=(LISTED, NAME))},
    folders=frozenset({f"{VALUES}/freedom", f"{VALUES}/other"}),
    files=frozenset(),
    all_kinds=frozenset({"values", "diary"}),
    days=("",),
    first_day="",
)
OWN_WAY = {
    "kind": "values",
    "intent": "new",
    "path": f"{VALUES}/freedom/own_way.md",
    "ranges": "0",
    "content": "Ценит свободу.",
}
# A record the rules throw away: its path lies under no kind of the group.
NOWHERE = {**OWN_WAY, "path": "life/chronology/diary/2026/09/02.md"}
GOOD = json.dumps({"records": [OWN_WAY, NOWHERE]}, ensure_ascii=False)
# The same answer as the door cuts it: the parse would mend it into its first record.
CUT_AFTER_THE_FIRST = GOOD[: GOOD.index("}, {") + 1]
# More storms in a row than the quick repeats of the call outlast (openai_vlm: three).
LONG_STORM = 6
CUT_KIND = "AnswerCutAtTheLimit"
CUT_WORDS = "mini extraction: the model's answer could not be used (length)"
NO_RECORDS = '{"records": []}'
# Answers that cannot be used, and what the normalizer says of each.
WORDS = "I cannot help with that."
NOT_THE_FORM = "the answer of the mini extraction is not an object with a list of records"
EMPTY = "the answer of the mini extraction is empty"
# The pauses of the step's quick repeats (`session.py`): the base doubling, a second of scatter.
PAUSES_OF_THE_STEP = [(1.0, 2.0), (2.0, 3.0), (4.0, 5.0)]
_REAL_SLEEP = asyncio.sleep


class DoorAnswer(Exception):
    """What the client of the door raises for an answer that is not a 200."""

    def __init__(self, status_code: int, message: str):
        super().__init__(f"Error code: {status_code} - {{'error': {{'message': '{message}'}}}}")
        self.status_code = status_code


def storm() -> DoorAnswer:
    return DoorAnswer(503, "The model is overloaded. Please try again later.")


class Cut(str):
    """An answer the door cut at the output limit: these words, ended with "length"."""


class Door:
    """The client of the door: writes down every body and answers by the script, one answer a
    request; a script that ran out is a fault of the test."""

    def __init__(self, *script):
        self.script = list(script)
        self.bodies = []
        self.stages = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **body):
        self.bodies.append(body)
        self.stages.append(get_current_telemetry_stage())
        answer = self.script.pop(0)
        if isinstance(answer, Exception):
            raise answer
        message = SimpleNamespace(content=str(answer), tool_calls=None)
        finish = "length" if isinstance(answer, Cut) else "stop"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason=finish)], usage=None
        )


class Other:
    """A backend that is not the OpenAI one: answers what it was given, remembers how it was
    asked."""

    def __init__(self, answer):
        self.answer = answer
        self.asked = []

    async def get_completion_async(self, **how):
        self.asked.append(how)
        return self.answer


@pytest.fixture
def waits(monkeypatch):
    """The waits until cured and the pauses of the quick repeats; they pass no time here."""
    told = []

    async def until_cured(seconds):
        told.append(seconds)
        await _REAL_SLEEP(0)

    async def no_time(_seconds, *_args, **_kwargs):
        await _REAL_SLEEP(0)

    monkeypatch.setattr(piqnyx_persistence, "_sleep", until_cured)
    monkeypatch.setattr(asyncio, "sleep", no_time)
    return told


@pytest.fixture
def pauses(monkeypatch, waits):
    """The pauses of the quick repeats, written down; they pass no time either."""
    told = []

    async def quick(seconds, *_args, **_kwargs):
        told.append(seconds)
        await _REAL_SLEEP(0)

    monkeypatch.setattr(asyncio, "sleep", quick)
    return told


@pytest.fixture
def journal():
    """What the chain writes into its journal."""
    lines = []

    class Keeper(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    keeper = Keeper(level=logging.DEBUG)
    logger = logging.getLogger(chain.__name__)
    level = logger.level
    logger.addHandler(keeper)
    logger.setLevel(logging.DEBUG)
    yield lines
    logger.removeHandler(keeper)
    logger.setLevel(level)


def _backend(monkeypatch, door: Door) -> OpenAIVLM:
    """The backend as the server has it: the level of thinking comes from its settings."""
    # The price handle of the proxy is not asked: nothing of a test leaves the process.
    monkeypatch.setenv("OPENVIKING_PHASE2_PRICE_URL", "")
    vlm = OpenAIVLM(
        {
            "provider": "openai",
            "api_key": "none",
            "api_base": "http://127.0.0.1:9/v1",
            "model": "the-model",
            "extra_request_body": {"reasoning_effort": "high"},
        }
    )
    monkeypatch.setattr(vlm, "get_async_client", lambda: door)
    return vlm


async def _ask(vlm):
    return await chain.ask(vlm, GROUP, REQUEST, TALK, SHOWN)


async def _asking_again(vlm):
    return await chain.asking_again(vlm, GROUP, REQUEST, TALK, SHOWN)


# --- the request ---


@pytest.mark.asyncio
async def test_the_body_is_the_one_the_probes_were_measured_with(monkeypatch, waits):
    door = Door(GOOD)
    await _ask(_backend(monkeypatch, door))

    # The model, the level of thinking, the two messages -- and nothing else: no tools, no
    # temperature, no limit of the answer.
    assert door.bodies == [
        {
            "model": "the-model",
            "messages": [
                {"role": "system", "content": REQUEST},
                {"role": "user", "content": TALK},
            ],
            "extra_body": {"reasoning_effort": "high"},
        }
    ]


@pytest.mark.asyncio
async def test_the_tokens_of_the_question_are_counted_as_the_extractions(monkeypatch, waits):
    door = Door(GOOD)
    await _ask(_backend(monkeypatch, door))

    assert door.stages == ["memory_extract"]


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [GOOD, VLMResponse(content=GOOD)])
async def test_a_backend_of_another_kind_is_asked_the_same_way(answer):
    other = Other(answer)
    answered = await _ask(other)

    # No tools; the switch of thinking as the extraction's loop gives it.
    assert other.asked == [
        {
            "messages": [
                {"role": "system", "content": REQUEST},
                {"role": "user", "content": TALK},
            ],
            "thinking": False,
        }
    ]
    assert answered.text == GOOD
    assert [record.address for record in answered.records] == [OWN_WAY["path"]]


# --- the answer ---


@pytest.mark.asyncio
async def test_the_answer_is_read_by_the_normalizer(monkeypatch, waits):
    door = Door(f"  {GOOD}\n")
    answered = await _ask(_backend(monkeypatch, door))

    records, notes = normalize(GOOD, SHOWN)
    # The stand answer is one the rules both pass and throw away from.
    assert [record.address for record in records] == [OWN_WAY["path"]]
    assert [(note.index, note.dropped) for note in notes] == [(1, True)]
    assert answered.text == GOOD
    assert answered.records == records
    assert answered.notes == notes
    assert len(door.bodies) == 1 and waits == []


@pytest.mark.asyncio
async def test_an_answer_with_no_records_is_a_good_answer(monkeypatch, waits):
    door = Door('{"records": []}')
    answered = await _ask(_backend(monkeypatch, door))

    assert answered.text == '{"records": []}'
    assert answered.records == [] and answered.notes == []
    assert len(door.bodies) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("words", ["I cannot help with that.", "[]", ""])
async def test_an_answer_that_cannot_be_used_goes_up_and_is_not_asked_again_here(
    monkeypatch, waits, words
):
    door = Door(words)
    with pytest.raises(UnusableAnswer) as raised:
        await _ask(_backend(monkeypatch, door))

    assert type(raised.value) is UnusableAnswer
    assert len(door.bodies) == 1 and waits == []


@pytest.mark.asyncio
async def test_no_answer_at_all_cannot_be_used():
    with pytest.raises(UnusableAnswer) as raised:
        await _ask(Other(None))

    assert type(raised.value) is UnusableAnswer


# --- an answer cut at the output limit ---


def test_the_parse_would_mend_the_cut_answer():
    records, _notes = normalize(CUT_AFTER_THE_FIRST, SHOWN)

    assert [record.address for record in records] == [OWN_WAY["path"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("words", [CUT_AFTER_THE_FIRST, ""])
async def test_a_cut_answer_is_not_read_and_not_asked_again(monkeypatch, waits, journal, words):
    door = Door(Cut(words))
    with pytest.raises(UnusableAnswer) as raised:
        await _ask(_backend(monkeypatch, door))

    error = raised.value
    assert type(error).__name__ == CUT_KIND
    # The words are ours alone: the step tells a storm from a refusal by the words of an error.
    assert str(error) == CUT_WORDS
    assert curable(error) is None
    assert refused_for_its_content(error)
    assert len(door.bodies) == 1 and waits == []
    # The group is named in the journal, not in the words of the error.
    assert [line for line in journal if f"mini extraction of {GROUP}" in line and "cut" in line]


@pytest.mark.asyncio
@pytest.mark.parametrize("words", [GOOD, None])
async def test_a_cut_answer_of_a_backend_of_another_kind_is_not_read_either(words):
    with pytest.raises(UnusableAnswer) as raised:
        await _ask(Other(VLMResponse(content=words, finish_reason="length")))

    assert type(raised.value).__name__ == CUT_KIND


# --- the troubles of the door ---


@pytest.mark.asyncio
async def test_a_storm_is_waited_out_by_the_question_itself(monkeypatch, waits, journal):
    door = Door(*[storm() for _ in range(LONG_STORM)], GOOD)
    answered = await _ask(_backend(monkeypatch, door))

    assert [record.address for record in answered.records] == [OWN_WAY["path"]]
    # The quick repeats of the call ran out once (the call and three more), then the wait.
    assert len(door.bodies) == LONG_STORM + 1
    assert all(body == door.bodies[0] for body in door.bodies)
    # One wait until cured, the first: slept a second at a time, asked whether the answer is
    # still wanted after each.
    assert sum(waits) == DEFAULT_BASE_SECONDS
    # Fourteen groups wait at once: the journal says which one.
    assert [line for line in journal if f"mini extraction of {GROUP}" in line and "503" in line]


@pytest.mark.asyncio
async def test_a_storm_is_not_waited_out_when_no_one_wants_the_answer(monkeypatch, waits):
    door = Door(*[storm() for _ in range(LONG_STORM)], GOOD)
    with answer_wanted_while(lambda: False):
        with pytest.raises(AnswerNoLongerWanted):
            await _ask(_backend(monkeypatch, door))

    assert waits == []


@pytest.mark.asyncio
async def test_a_refusal_waiting_cannot_cure_goes_up_as_it_came(monkeypatch, waits):
    refusal = DoorAnswer(400, "Request contains an invalid argument.")
    door = Door(refusal)
    with pytest.raises(DoorAnswer) as raised:
        await _ask(_backend(monkeypatch, door))

    assert raised.value is refusal
    assert len(door.bodies) == 1 and waits == []


@pytest.mark.asyncio
async def test_a_request_too_heavy_for_the_door_goes_up_to_be_cut(monkeypatch, waits):
    door = Door(
        DoorAnswer(
            400,
            "The input token count (300000) exceeds the maximum number of tokens allowed (250000).",
        )
    )
    with pytest.raises(TooHeavyForTheDoor) as raised:
        await _ask(_backend(monkeypatch, door))

    assert (raised.value.charge, raised.value.ceiling) == (300000, 250000)
    assert len(door.bodies) == 1 and waits == []


# --- asking again: an answer that cannot be used ---


@pytest.mark.asyncio
async def test_a_good_answer_is_asked_for_once(monkeypatch, pauses):
    door = Door(GOOD, GOOD)
    answered = await _asking_again(_backend(monkeypatch, door))

    assert answered.text == GOOD
    assert [record.address for record in answered.records] == [OWN_WAY["path"]]
    assert len(door.bodies) == 1 and pauses == []


@pytest.mark.asyncio
@pytest.mark.parametrize("unusable", [1, 3])
async def test_an_answer_that_cannot_be_used_is_asked_for_again(monkeypatch, pauses, unusable):
    door = Door(*[WORDS] * unusable, GOOD)
    answered = await _asking_again(_backend(monkeypatch, door))

    assert answered.text == GOOD
    assert [record.address for record in answered.records] == [OWN_WAY["path"]]
    # The same request every time: the same two messages.
    assert len(door.bodies) == unusable + 1
    assert all(body == door.bodies[0] for body in door.bodies)
    assert door.bodies[0]["messages"] == [
        {"role": "system", "content": REQUEST},
        {"role": "user", "content": TALK},
    ]


@pytest.mark.asyncio
async def test_the_last_of_four_attempts_decides(monkeypatch, pauses, journal):
    door = Door(WORDS, "[]", WORDS, "", GOOD)
    with pytest.raises(UnusableAnswer) as raised:
        await _asking_again(_backend(monkeypatch, door))

    # The trouble of the fourth answer, as the normalizer told it; a fifth is not asked for.
    assert type(raised.value) is UnusableAnswer
    assert str(raised.value) == EMPTY
    assert len(door.bodies) == 4 and door.script == [GOOD]
    # The pauses are the step's own.
    assert len(pauses) == len(PAUSES_OF_THE_STEP)
    assert all(
        low <= pause <= high for pause, (low, high) in zip(pauses, PAUSES_OF_THE_STEP, strict=True)
    )
    # Every asking again is told in the journal, with the group.
    told = [line for line in journal if f"mini extraction of {GROUP} failed" in line]
    assert len(told) == 3
    assert NOT_THE_FORM in told[0] and "retry 1/3" in told[0]


@pytest.mark.asyncio
async def test_the_attempts_are_as_many_as_the_step_has(monkeypatch, pauses):
    monkeypatch.setattr(session_module, "_MEMORY_EXTRACTION_MAX_RETRIES", 1)
    door = Door(WORDS, WORDS, GOOD)
    with pytest.raises(UnusableAnswer):
        await _asking_again(_backend(monkeypatch, door))

    assert len(door.bodies) == 2


@pytest.mark.asyncio
async def test_an_answer_with_no_records_is_not_asked_for_again(monkeypatch, pauses):
    door = Door(NO_RECORDS, GOOD)
    answered = await _asking_again(_backend(monkeypatch, door))

    assert answered.text == NO_RECORDS and answered.records == []
    assert len(door.bodies) == 1 and pauses == []


@pytest.mark.asyncio
async def test_a_cut_answer_is_not_asked_for_again(monkeypatch, pauses):
    door = Door(Cut(CUT_AFTER_THE_FIRST), GOOD)
    with pytest.raises(UnusableAnswer) as raised:
        await _asking_again(_backend(monkeypatch, door))

    assert type(raised.value).__name__ == CUT_KIND
    assert len(door.bodies) == 1 and pauses == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refusal, kind",
    [
        (DoorAnswer(400, "Request contains an invalid argument."), DoorAnswer),
        (
            DoorAnswer(
                400,
                "The input token count (300000) exceeds the maximum number of tokens allowed "
                "(250000).",
            ),
            TooHeavyForTheDoor,
        ),
    ],
)
async def test_what_the_door_refuses_is_not_asked_for_again(monkeypatch, pauses, refusal, kind):
    door = Door(refusal, GOOD)
    with pytest.raises(kind):
        await _asking_again(_backend(monkeypatch, door))

    assert len(door.bodies) == 1 and pauses == []


@pytest.mark.asyncio
async def test_a_storm_takes_none_of_the_attempts(monkeypatch, waits):
    door = Door(WORDS, *[storm() for _ in range(LONG_STORM)], WORDS, WORDS, GOOD)
    answered = await _asking_again(_backend(monkeypatch, door))

    # The second attempt waited the storm out by itself; the fourth one answered.
    assert answered.text == GOOD
    assert len(door.bodies) == LONG_STORM + 4
    assert sum(waits) == DEFAULT_BASE_SECONDS


# --- the question of a group, made of the messages of a session ---

KINDS = templates()
GROUPS = groups_of(KINDS.values())
DIARY = "life/days/diary"
NOTES = "life/work/project_notes"


def said(number: int, role: str, text: str, at: str) -> Message:
    return Message(id=f"m{number}", role=role, parts=[TextPart(text)], created_at=at)


# Two days of a talk: the memory of the samples has a page of the first day and none of the second.
TALKED = [
    said(0, "user", "Сегодня был у моря, встретил Олега.", "2026-09-20T10:00:00Z"),
    said(1, "assistant", "Записала.", "2026-09-20T10:01:00Z"),
    said(2, "user", "А сегодня весь день писал про Викинг.", "2026-09-21T09:00:00Z"),
]
THE_TALK = talk_of(ExtractContext(list(TALKED)).messages)
# What the group «life» answers: the pages of both days -- the date in the path of the second is
# not the day of its messages -- with a mark of doubt on a kind of another group, and a note for
# a file that is there.
OF_LIFE = json.dumps(
    {
        "records": [
            {
                "kind": "diary",
                "intent": "add",
                "path": f"{DIARY}/2026/09/20.md",
                "ranges": "0-1",
                "content": "Был у моря.",
            },
            {
                "kind": "diary",
                "intent": "new",
                "path": f"{DIARY}/2026/01/01.md",
                "ranges": "2",
                "fields": {"content": "Писал про Викинг."},
                "doubt": "values",
            },
            {
                "kind": "project_notes",
                "intent": "add",
                "target": f"{NOTES}/viking/razliv.md",
                "ranges": "2",
                "content": "Весь день на Викинг.",
            },
        ]
    },
    ensure_ascii=False,
)
SHOWN_OF_LIFE = Shown(
    kinds=GROUPS["life"],
    folders=frozenset({f"{DIARY}/2026", f"{DIARY}/2026/09", f"{NOTES}/viking"}),
    files=frozenset({f"{DIARY}/2026/09/20.md", f"{NOTES}/viking/razliv.md"}),
    all_kinds=frozenset(KINDS),
    days=("2026-09-20", "2026-09-20", "2026-09-21"),
    first_day="2026-09-20",
)


async def _asked_about(vlm, group="life", held=None, messages=TALKED, **how):
    held = HELD[group] if held is None else held
    return await chain.asked_about(vlm, group, KINDS.values(), held, messages, **how)


def _listed(asked: str):
    """The folders and the files a request lists, read from its text."""
    folders = set(re.findall(r"(?m)^(\S+)/(?: — .*)?$", asked))
    files = set(re.findall(r"(?m)^(\S+\.md) — ", asked))
    return folders, files


def test_the_talk_of_the_samples_has_two_days():
    assert THE_TALK.days == SHOWN_OF_LIFE.days
    assert THE_TALK.table.startswith("Дни переписки: 2026-09-20")


@pytest.mark.asyncio
async def test_the_request_of_a_group_is_asked_as_it_was_accepted(monkeypatch, pauses):
    door = Door(OF_LIFE)
    await _asked_about(_backend(monkeypatch, door), user="Вит", assistant="Эва")

    # The numbers of the messages with every record, the days of the talk, the names of the sides.
    asked = request(
        "life",
        KINDS.values(),
        HELD["life"],
        user="Вит",
        assistant="Эва",
        ranges=True,
        days=THE_TALK.table,
    )
    assert '"ranges": "12-15"' in asked and THE_TALK.table in asked and "«Вит»" in asked
    assert [body["messages"] for body in door.bodies] == [
        [{"role": "system", "content": asked}, {"role": "user", "content": THE_TALK.text}]
    ]


@pytest.mark.asyncio
async def test_a_side_without_a_name_is_called_by_its_role(monkeypatch, pauses):
    door = Door(OF_LIFE)
    await _asked_about(_backend(monkeypatch, door))

    asked = request("life", KINDS.values(), HELD["life"], ranges=True, days=THE_TALK.table)
    assert door.bodies[0]["messages"][0]["content"] == asked


@pytest.mark.asyncio
@pytest.mark.parametrize("unnamed", [True, False])
async def test_a_file_without_a_name_is_asked_about_with_the_hint(monkeypatch, pauses, unnamed):
    held = Held(whole={"profile": "- живёт у моря"})
    door = Door(NO_RECORDS)
    await _asked_about(_backend(monkeypatch, door), "profile", held, unnamed=unnamed)

    asked = door.bodies[0]["messages"][0]["content"]
    assert asked == request("profile", KINDS.values(), held, ranges=True, unnamed=unnamed)
    assert (KINDS["profile"].piqnyx_name_hint in asked) is unnamed


@pytest.mark.asyncio
async def test_the_answer_is_checked_against_what_the_request_showed(monkeypatch, pauses):
    door = Door(OF_LIFE)
    answered = await _asked_about(_backend(monkeypatch, door))

    assert answered.text == OF_LIFE
    assert (answered.records, answered.notes) == normalize(OF_LIFE, SHOWN_OF_LIFE)
    # A file of the list is there; the page lies on the day of its messages, whatever date the
    # model put into the path; a mark that names a kind of another group stays.
    assert [(record.address, record.exists) for record in answered.records] == [
        (f"{DIARY}/2026/09/20.md", True),
        (f"{DIARY}/2026/09/21.md", False),
        (f"{NOTES}/viking/razliv.md", True),
    ]
    assert [record.doubt for record in answered.records] == ["", "values", ""]


def test_what_a_request_showed_of_the_folders_and_the_files():
    shown = chain.shown_of(GROUPS["life"], HELD["life"], list(KINDS), THE_TALK)

    assert shown == SHOWN_OF_LIFE


@pytest.mark.parametrize("group", sorted(HELD))
def test_what_was_shown_is_what_the_request_lists(group):
    asked = request(group, KINDS.values(), HELD[group], ranges=True, days=THE_TALK.table)
    shown = chain.shown_of(GROUPS[group], HELD[group], list(KINDS), THE_TALK)

    assert (set(shown.folders), set(shown.files)) == _listed(asked)
    assert shown.files, group


def test_a_folder_nobody_listed_is_shown_by_its_file():
    held = Held(
        folders={f"{NOTES}/viking": "Заметки по Викингу"},
        files={"person/character/values/work/svoboda.md": "", f"{NOTES}/viking/x.md": ""},
    )
    asked = request("person", KINDS.values(), held)
    shown = chain.shown_of(GROUPS["person"], held, list(KINDS), THE_TALK)

    # The folder of the file is listed; what lies under a kind of another group is not.
    assert shown.folders == {"person/character/values/work"}
    assert shown.files == {"person/character/values/work/svoboda.md"}
    assert (set(shown.folders), set(shown.files)) == _listed(asked)


def test_a_file_right_in_the_folder_of_its_kind_shows_no_folder():
    held = Held(files={"person/character/values/zametka.md": ""})
    shown = chain.shown_of(GROUPS["person"], held, list(KINDS), THE_TALK)

    assert shown.folders == frozenset() and shown.files == set(held.files)


@pytest.mark.parametrize(
    "held, files",
    [
        (Held(whole={"profile": "- живёт у моря"}), {"profile.md"}),
        (Held(whole={"profile": ""}), {"profile.md"}),
        (Held(), set()),
    ],
)
def test_the_one_file_of_a_kind_is_shown_when_it_is_there(held, files):
    shown = chain.shown_of(GROUPS["profile"], held, list(KINDS), THE_TALK)

    assert shown.files == files and shown.folders == frozenset()
    assert shown.kinds == GROUPS["profile"] and shown.all_kinds == frozenset(KINDS)


@pytest.mark.asyncio
async def test_a_long_message_is_cut_and_numbered_as_viking_does_it(monkeypatch, pauses):
    long = " ".join(f"Это предложение номер {number} о долгом дне у моря." for number in range(8))
    messages = [said(0, "user", long, "2026-09-20T10:00:00Z")]
    cut = ExtractContext(list(messages)).messages
    door = Door(NO_RECORDS)
    await _asked_about(_backend(monkeypatch, door), messages=messages)

    talk = door.bodies[0]["messages"][1]["content"]
    assert len(cut) > 1
    assert talk == talk_of(cut).text
    assert f"[{len(cut) - 1}][user][user]: " in talk


@pytest.mark.asyncio
async def test_the_question_of_a_group_is_asked_again_too(monkeypatch, pauses):
    door = Door(WORDS, OF_LIFE)
    answered = await _asked_about(_backend(monkeypatch, door))

    assert answered.text == OF_LIFE and len(door.bodies) == 2


@pytest.mark.asyncio
async def test_no_messages_no_question(monkeypatch, pauses):
    door = Door(OF_LIFE)
    answered = await _asked_about(_backend(monkeypatch, door), messages=[])

    assert door.bodies == []
    assert (answered.text, answered.records, answered.notes) == ("", [], [])


@pytest.mark.asyncio
async def test_a_group_no_kind_stands_in_is_refused_before_the_door(monkeypatch, pauses):
    door = Door(OF_LIFE)
    with pytest.raises(ValueError, match="no kind of memory stands in the group 'weather'"):
        await _asked_about(_backend(monkeypatch, door), "weather", Held())

    assert door.bodies == []
