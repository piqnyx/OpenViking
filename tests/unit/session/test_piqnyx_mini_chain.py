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
that request showed (`shown_of`).

`asked_in_parts` stands that question in the cutting the step before it had (`run_in_parts`,
TZ-mini 7.1): a talk too heavy for the door is cut in halves by turns and further; a part the
door refuses for its content, or answers unusably four times, or answers with a cut answer, is
cut down to the message that earns it, and that message alone is left out, with a word to the
caller. Every part has numbers and days of its own. Running the groups together is another step
and is not here.

The seam: the real OpenAI backend over a stand client of the door, the real normalizer, the real
wait until cured with a clock that passes no time. The body is held to the body the probes were
measured with: the model, the level of thinking the settings give, and the two messages.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from datetime import datetime, timedelta, timezone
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
from openviking.session.memory.piqnyx_mini_narrowing import in_two
from openviking.session.memory.piqnyx_mini_normalizer import (
    LISTED,
    NAME,
    Kind,
    Shown,
    normalize,
)
from openviking.session.memory.piqnyx_mini_request import Held, request
from openviking.session.memory.piqnyx_mini_talk import talk_of
from openviking.session.piqnyx_parts import RefusedBeyondMeasure, TurnTooHeavy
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
from openviking.utils.piqnyx_price import TooHeavyForTheDoor, door_refused_as_too_heavy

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
STOPPED_WORDS = "mini extraction: the model's answer could not be used (stopped before its end)"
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


class Stopped(str):
    """An answer the door stopped for its content after these words: ended with "content_filter"."""


def _finish_of(answer) -> str:
    """How the door ended an answer of a test's script."""
    return (
        "length"
        if isinstance(answer, Cut)
        else "content_filter"
        if isinstance(answer, Stopped)
        else "stop"
    )


class Door:
    """The client of the door: writes down every body and answers by the script, one answer a
    request; a script that ran out is a fault of the test."""

    def __init__(self, *script, models=()):
        self.script = list(script)
        # The model each answer says it came from, in the order of the answers; none -- the
        # answers name no model.
        self.models = list(models)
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
        finish = _finish_of(answer)
        said = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason=finish)], usage=None
        )
        if self.models:
            said.model = self.models.pop(0)
        return said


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
    """What the chain writes into its journal; `journal.loud` -- the lines of a warning and up."""

    class Lines(list):
        loud: list

    lines = Lines()
    lines.loud = []

    class Keeper(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())
            if record.levelno >= logging.WARNING:
                lines.loud.append(record.getMessage())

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
async def test_a_record_thrown_away_is_told_in_the_journal(monkeypatch, waits, journal):
    # Of four records one passes as it is, one is mended (a folder the list has not goes to
    # «other»), two are thrown away: a path under no kind of the group, and no text to write.
    mended = {**OWN_WAY, "path": f"{VALUES}/courage/brave.md"}
    wordless = {**OWN_WAY, "path": f"{VALUES}/freedom/silent.md", "content": " "}
    answer = json.dumps({"records": [OWN_WAY, NOWHERE, mended, wordless]}, ensure_ascii=False)

    answered = await _ask(_backend(monkeypatch, Door(answer)))

    assert [record.address for record in answered.records] == [
        f"{VALUES}/freedom/own_way.md",
        f"{VALUES}/other/brave.md",
    ]
    # A line for each record thrown away: the group, the number the record has in the answer
    # (the one the notes carry), the rule, and what the model sent where the rule kept it. The
    # text of the record is not there. Of the record that was mended there is no line. The lines
    # are warnings: a journal that keeps no talk of the work keeps them.
    assert [line for line in journal.loud if "thrown away" in line] == [
        f"mini extraction of {GROUP}: record 1 of the answer was thrown away (no_place): "
        "life/chronology/diary/2026/09/02.md",
        f"mini extraction of {GROUP}: record 3 of the answer was thrown away (nothing_to_write)",
    ]


@pytest.mark.asyncio
async def test_an_answer_with_nothing_thrown_away_writes_no_such_line(monkeypatch, waits, journal):
    answer = json.dumps({"records": [OWN_WAY]}, ensure_ascii=False)

    await _ask(_backend(monkeypatch, Door(answer)))
    await _ask(_backend(monkeypatch, Door(NO_RECORDS)))

    assert [line for line in journal if "thrown away" in line] == []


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


# --- which model answered ---


@pytest.mark.asyncio
async def test_the_answer_tells_which_model_gave_it(monkeypatch, waits):
    # The backend asks for «the-model»; the proxy let the request fall to another one, and the
    # answer of the door says which.
    door = Door(GOOD, models=["a-lesser-model"])
    answered = await _ask(_backend(monkeypatch, door))

    assert door.bodies[0]["model"] == "the-model"
    assert answered.model == "a-lesser-model"


@pytest.mark.asyncio
async def test_the_model_is_that_of_the_answer_taken_and_of_each_one_that_was_not(
    monkeypatch, pauses
):
    kept = []
    door = Door(WORDS, Cut(CUT_AFTER_THE_FIRST), models=["the-first", "the-second"])
    with pytest.raises(UnusableAnswer):
        await chain.asking_again(
            _backend(monkeypatch, door), GROUP, REQUEST, TALK, SHOWN, unread=kept
        )
    assert [(item.text, item.model) for item in kept] == [
        (WORDS, "the-first"),
        (CUT_AFTER_THE_FIRST, "the-second"),
    ]

    kept = []
    door = Door(Stopped(WORDS), GOOD, models=["the-first", "the-second"])
    vlm = _backend(monkeypatch, door)
    answered = await chain.asking_again(vlm, GROUP, REQUEST, TALK, SHOWN, unread=kept)
    assert [item.model for item in kept] == ["the-first"] and answered.model == "the-second"


@pytest.mark.asyncio
async def test_an_answer_that_names_no_model_leaves_the_model_unknown(monkeypatch, waits):
    # A model named by the answer before is not taken for the model of this one.
    named = await _ask(_backend(monkeypatch, Door(GOOD, models=["the-other"])))
    assert named.model == "the-other"
    # A backend of another kind says nothing of who answered: the question forgets the model
    # of the answer before it by itself.
    assert (await _ask(Other(VLMResponse(content=GOOD)))).model == ""

    named = await _ask(_backend(monkeypatch, Door(GOOD, models=["the-other"])))
    assert named.model == "the-other"
    # The door's own answer with no model in it: the backend says so.
    assert (await _ask(_backend(monkeypatch, Door(GOOD)))).model == ""


# --- an answer the door stopped before its end ---


@pytest.mark.asyncio
@pytest.mark.parametrize("words", [CUT_AFTER_THE_FIRST, GOOD, ""])
async def test_an_answer_stopped_before_its_end_is_not_read(monkeypatch, waits, journal, words):
    # The parse would mend the first of these into its first record, and read the second whole.
    kept = []
    with pytest.raises(UnusableAnswer) as raised:
        vlm = _backend(monkeypatch, Door(Stopped(words)))
        await chain.ask(vlm, GROUP, REQUEST, TALK, SHOWN, unread=kept)

    error = raised.value
    # An answer that cannot be used, in our words alone -- the door's reason is in the journal.
    assert type(error) is UnusableAnswer and str(error) == STOPPED_WORDS
    assert error.__cause__ is None and error.__context__ is None
    assert curable(error) is None and refused_for_its_content(error)
    assert kept == [chain.Unread(text=words, why=STOPPED_WORDS)]
    # The journal keeps the beginning of the answer, as of any answer that is not taken.
    seen = words if len(words) <= 240 else words[:237] + "..."
    assert [line for line in journal.loud if "stopped before its end" in line] == [
        f"mini extraction of {GROUP}: the answer was stopped before its end (content_filter), "
        f"not read: {seen}"
    ]


@pytest.mark.asyncio
async def test_a_stopped_answer_of_a_backend_of_another_kind_is_not_read_either():
    with pytest.raises(UnusableAnswer) as raised:
        await _ask(Other(VLMResponse(content=GOOD, finish_reason="content_filter")))

    assert str(raised.value) == STOPPED_WORDS


@pytest.mark.asyncio
async def test_a_stopped_answer_is_asked_for_again(monkeypatch, pauses):
    door = Door(Stopped(CUT_AFTER_THE_FIRST), GOOD)
    answered = await _asking_again(_backend(monkeypatch, door))

    assert answered.text == GOOD and len(door.bodies) == 2


@pytest.mark.asyncio
async def test_a_message_the_door_stops_at_every_time_is_left_out(monkeypatch, pauses):
    door = Judging(lambda talk: Stopped('{"records": [') if "яд" in talk else A_PAGE)
    told = Told()
    parts = await _in_parts(_backend(monkeypatch, door), **told.all)

    # Asked again, then cut down to the message that earns it; all the others were asked about.
    assert [_ids(part.messages) for part in parts] == [["m0", "m1"], ["m3"], _ids(RIGHT)]
    ((name, error),) = told.refused
    assert name == "m2" and str(error) == STOPPED_WORDS


# --- the waits are told to whoever watches the work ---


@pytest.mark.asyncio
async def test_a_wait_and_its_end_are_told_to_whoever_watches(monkeypatch, waits):
    said = []

    async def tell(words):
        said.append(words)

    door = Door(*[storm() for _ in range(LONG_STORM)], GOOD)
    answered = await chain.ask(_backend(monkeypatch, door), GROUP, REQUEST, TALK, SHOWN, tell=tell)

    assert answered.text == GOOD
    # One wait until cured -- told before it, with the attempt, the kind of the trouble and the
    # pause; and told again when the answer came after it. The words name no group: whoever
    # carries them on knows whose they are.
    assert len(said) == 2 and said[1] == "passed after repeats"
    assert re.fullmatch(
        rf"repeating: attempt 1 failed \(\w+\), next in {DEFAULT_BASE_SECONDS:.0f} s", said[0]
    )


@pytest.mark.asyncio
async def test_an_answer_that_came_at_once_is_not_told_of(monkeypatch, waits):
    said = []

    async def tell(words):
        said.append(words)

    await chain.ask(_backend(monkeypatch, Door(GOOD)), GROUP, REQUEST, TALK, SHOWN, tell=tell)

    assert said == []


@pytest.mark.asyncio
async def test_a_telling_that_fails_loses_no_answer(monkeypatch, waits, journal):
    async def tell(words):
        raise RuntimeError("the store of the tasks is away")

    door = Door(*[storm() for _ in range(LONG_STORM)], GOOD)
    answered = await chain.ask(_backend(monkeypatch, door), GROUP, REQUEST, TALK, SHOWN, tell=tell)

    assert answered.text == GOOD
    assert [line for line in journal.loud if "could not tell" in line and "passed" in line]


@pytest.mark.asyncio
async def test_a_wait_inside_a_part_is_told_too(monkeypatch, pauses):
    said = []

    async def tell(words):
        said.append(words)

    storms = [storm() for _ in range(LONG_STORM)]
    door = Judging(lambda talk: storms.pop() if storms else NO_RECORDS)
    await _in_parts(_backend(monkeypatch, door), tell=tell)

    assert [words.split(":")[0] for words in said] == ["repeating", "passed after repeats"]


# --- an answer that is not taken stays to be seen ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("came", "seen"),
    [
        (WORDS, WORDS),
        # The journal keeps the beginning alone, the blanks made one: 240 signs with the dots.
        (
            "не  JSON,\n" + "а слова " * 60 + "и точка",
            ("не JSON, " + "а слова " * 60)[:237] + "...",
        ),
    ],
)
async def test_an_answer_that_cannot_be_used_is_kept_as_it_came(
    monkeypatch, waits, journal, came, seen
):
    kept = []
    with pytest.raises(UnusableAnswer) as raised:
        await chain.ask(_backend(monkeypatch, Door(came)), GROUP, REQUEST, TALK, SHOWN, unread=kept)

    # The error is the normalizer's own, as it was: its words, and nothing it came of -- the
    # step tells a storm from a refusal by the words of an error and of what it came of.
    error = raised.value
    assert type(error) is UnusableAnswer and str(error) == NOT_THE_FORM
    assert error.__cause__ is None and error.__context__ is None
    # The answer whole, with the words of why it is not taken.
    assert kept == [chain.Unread(text=came, why=NOT_THE_FORM)]
    assert [line for line in journal.loud if "could not be read" in line] == [
        f"mini extraction of {GROUP}: the answer could not be read ({NOT_THE_FORM}): {seen}"
    ]


@pytest.mark.asyncio
async def test_an_answer_cut_at_the_limit_is_kept_as_it_came(monkeypatch, waits, journal):
    kept = []
    with pytest.raises(UnusableAnswer) as raised:
        vlm = _backend(monkeypatch, Door(Cut(CUT_AFTER_THE_FIRST)))
        await chain.ask(vlm, GROUP, REQUEST, TALK, SHOWN, unread=kept)

    assert str(raised.value) == CUT_WORDS
    assert raised.value.__cause__ is None and raised.value.__context__ is None
    assert kept == [chain.Unread(text=CUT_AFTER_THE_FIRST, why=CUT_WORDS)]
    (line,) = [line for line in journal.loud if "cut at the output limit" in line]
    assert line.startswith(f"mini extraction of {GROUP}: ")
    # The answer is shorter than what the journal keeps of one: all of it is there.
    assert len(CUT_AFTER_THE_FIRST) < 240 and line.endswith(": " + CUT_AFTER_THE_FIRST)


@pytest.mark.asyncio
async def test_a_cut_answer_with_no_text_is_kept_too():
    kept = []
    with pytest.raises(UnusableAnswer):
        cut = Other(VLMResponse(content=None, finish_reason="length"))
        await chain.ask(cut, GROUP, REQUEST, TALK, SHOWN, unread=kept)

    assert kept == [chain.Unread(text="", why=CUT_WORDS)]


@pytest.mark.asyncio
async def test_an_answer_that_is_taken_is_not_among_those_kept(monkeypatch, waits, journal):
    kept = []
    for good in (GOOD, NO_RECORDS):
        await chain.ask(_backend(monkeypatch, Door(good)), GROUP, REQUEST, TALK, SHOWN, unread=kept)

    assert kept == []
    assert [line for line in journal if "could not be read" in line] == []


@pytest.mark.asyncio
async def test_every_attempt_that_was_not_taken_is_kept(monkeypatch, pauses):
    kept = []
    vlm = _backend(monkeypatch, Door(WORDS, "[]", GOOD))
    answered = await chain.asking_again(vlm, GROUP, REQUEST, TALK, SHOWN, unread=kept)

    assert answered.text == GOOD
    assert [item.text for item in kept] == [WORDS, "[]"]
    assert all(item.why and item.messages == () for item in kept)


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


def test_a_part_of_memory_was_shown_and_all_of_it_is_there():
    # TZ-mini 5.4.20: the list did not fit, and the request showed a part of the files. The
    # normalizer is told both: what the model saw, and what is there.
    memory = HELD["person"]
    seen = ["person/body/health/other/spina.md", "person/character/values/work/svoboda.md"]
    part = Held(
        note=memory.note,
        folders=memory.folders,
        files={path: memory.files[path] for path in seen},
    )
    asked = request("person", KINDS.values(), part, not_shown=3)

    shown = chain.shown_of(GROUPS["person"], part, list(KINDS), THE_TALK, memory=memory)

    assert shown.files == set(seen) and shown.live == set(memory.files)
    assert len(shown.live) == 5
    assert "Список неполный: не показано файлов — 3" in asked
    assert (set(shown.folders), set(shown.files)) == _listed(asked)
    assert shown.folders == set(memory.folders)


def test_all_of_memory_shown_is_all_that_is_there():
    shown = chain.shown_of(GROUPS["person"], HELD["person"], list(KINDS), THE_TALK)
    same = chain.shown_of(
        GROUPS["person"], HELD["person"], list(KINDS), THE_TALK, memory=HELD["person"]
    )

    assert shown.live == shown.files == set(HELD["person"].files)
    assert same == shown


def test_what_is_there_is_of_the_kinds_of_the_group_alone_and_has_the_one_file_of_a_kind():
    alien = {"notes/misc/other/klyuchi.md": "Ключи", **HELD["person"].files}
    memory = Held(files=alien, whole={"profile": "- живёт у моря"})

    of_person = chain.shown_of(GROUPS["person"], Held(), list(KINDS), THE_TALK, memory=memory)
    of_profile = chain.shown_of(GROUPS["profile"], memory, list(KINDS), THE_TALK, memory=memory)

    assert of_person.files == frozenset() and of_person.live == set(HELD["person"].files)
    assert of_profile.live == {"profile.md"} == of_profile.files


def test_a_file_shown_that_memory_has_not_is_refused():
    part = Held(files={"person/character/values/work/vydumka.md": ""})

    with pytest.raises(ValueError, match="shown to the model and not there"):
        chain.shown_of(GROUPS["person"], part, list(KINDS), THE_TALK, memory=HELD["person"])


def test_an_answer_says_that_nothing_was_left_out_unless_told():
    assert chain.Answer(text="", records=[], notes=[]).not_shown == 0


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


# --- the question of a group in the parts the door takes ---

# Four turns over two days; the third message is the one a door may not like.
LONG_TALKED = [
    said(0, "user", "Сегодня был у моря, встретил Олега.", "2026-09-20T10:00:00Z"),
    said(1, "assistant", "Записала.", "2026-09-20T10:01:00Z"),
    said(2, "user", "Купил яд от ос на дачу.", "2026-09-20T12:00:00Z"),
    said(3, "assistant", "Отметила покупку.", "2026-09-20T12:01:00Z"),
    said(4, "user", "А сегодня весь день писал про Викинг.", "2026-09-21T09:00:00Z"),
    said(5, "assistant", "Хороший день.", "2026-09-21T09:01:00Z"),
    said(6, "user", "Вечером гулял с собакой.", "2026-09-21T19:00:00Z"),
    said(7, "assistant", "Записала прогулку.", "2026-09-21T19:01:00Z"),
]
LEFT, RIGHT = LONG_TALKED[:4], LONG_TALKED[4:]
# What a group answers to any part: a page of the diary by the first message of the part, with a
# date in the path that is not its day.
A_PAGE = json.dumps(
    {
        "records": [
            {
                "kind": "diary",
                "intent": "new",
                "path": f"{DIARY}/2026/01/01.md",
                "ranges": "0",
                "fields": {"content": "Страница дня."},
            }
        ]
    },
    ensure_ascii=False,
)
OVERFLOW = "The input token count (300000) exceeds the maximum number of tokens allowed (250000)."
POLICY = "The request was blocked by the content policy."


# The most requests a test may send to a door of the stand. A chain whose way out of a storm is
# broken would ask without end -- the pauses pass no time here -- and the door would keep every
# body: the test fails instead. The words name no number and nothing a door says.
ASKED_AT_MOST = 1000


def _not_without_end(bodies) -> None:
    """Fail the test when a door of the stand was asked more often than any test may ask."""
    if len(bodies) > ASKED_AT_MOST:
        raise AssertionError("the stand door was asked more often than any test may ask")


class Judging:
    """The client of the door that answers by what it is asked: `judge` takes the talk of the
    request and gives the answer -- words, a `Cut`, or an error to raise."""

    def __init__(self, judge):
        self.judge = judge
        self.bodies = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    @property
    def talks(self):
        return [body["messages"][1]["content"] for body in self.bodies]

    async def _create(self, **body):
        self.bodies.append(body)
        _not_without_end(self.bodies)
        answer = self.judge(body["messages"][1]["content"])
        if isinstance(answer, Exception):
            raise answer
        message = SimpleNamespace(content=str(answer), tool_calls=None)
        finish = _finish_of(answer)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason=finish)], usage=None
        )


def _said_in(talk: str) -> int:
    """How many messages a talk shows."""
    return len(re.findall(r"(?m)^\[\d+\]\[", talk))


def _text_of(messages) -> str:
    return talk_of(ExtractContext(list(messages)).messages).text


def _ids(messages):
    return [message.id for message in messages]


def _pages(parts):
    return [[record.address for record in part.answer.records] for part in parts]


class Told:
    """What the cutting told the caller of."""

    def __init__(self):
        self.done, self.split, self.inside, self.refused = [], [], [], []

    async def on_part_done(self, part, result):
        self.done.append((_ids(part), result))

    async def on_split(self, part, heavy):
        self.split.append((_ids(part), heavy))

    async def on_cut_inside(self, part, how, heavy):
        self.inside.append((_ids(part), how))

    async def on_refused(self, message, error):
        self.refused.append((message.id, error))

    @property
    def all(self):
        return {
            "on_part_done": self.on_part_done,
            "on_split": self.on_split,
            "on_cut_inside": self.on_cut_inside,
            "on_refused": self.on_refused,
        }


@pytest.fixture
def cutting_journal():
    """What the cutting writes into its journal."""
    lines = []

    class Keeper(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    keeper = Keeper(level=logging.DEBUG)
    logger = logging.getLogger("openviking.session.piqnyx_parts")
    level = logger.level
    logger.addHandler(keeper)
    logger.setLevel(logging.DEBUG)
    yield lines
    logger.removeHandler(keeper)
    logger.setLevel(level)


async def _in_parts(vlm, group="life", held=None, messages=LONG_TALKED, **how):
    held = HELD[group] if held is None else held
    return await chain.asked_in_parts(vlm, group, KINDS.values(), held, messages, **how)


@pytest.mark.asyncio
async def test_a_talk_the_door_takes_is_asked_about_whole(monkeypatch, pauses):
    door = Judging(lambda talk: A_PAGE)
    told = Told()
    parts = await _in_parts(_backend(monkeypatch, door), **told.all)

    assert [_ids(part.messages) for part in parts] == [_ids(LONG_TALKED)]
    assert parts[0].answer.text == A_PAGE and _pages(parts) == [[f"{DIARY}/2026/09/20.md"]]
    assert door.talks == [_text_of(LONG_TALKED)]
    assert told.done == [(_ids(LONG_TALKED), parts[0])]
    assert told.split == told.inside == told.refused == []


@pytest.mark.asyncio
async def test_a_talk_too_heavy_is_cut_in_halves_by_turns(monkeypatch, pauses):
    door = Judging(lambda talk: DoorAnswer(400, OVERFLOW) if _said_in(talk) > 4 else A_PAGE)
    told = Told()
    parts = await _in_parts(
        _backend(monkeypatch, door), user="Вит", assistant="Эва", unnamed=True, **told.all
    )

    # The halves, left to right, each with the messages it was asked about.
    assert [_ids(part.messages) for part in parts] == [_ids(LEFT), _ids(RIGHT)]
    # Every part is a talk of its own: its numbers begin anew, its days are its own -- the page
    # of the second half lies on the day of its first message.
    assert door.talks == [_text_of(LONG_TALKED), _text_of(LEFT), _text_of(RIGHT)]
    assert "[0][user][user]: А сегодня весь день писал про Викинг." in door.talks[2]
    assert _pages(parts) == [[f"{DIARY}/2026/09/20.md"], [f"{DIARY}/2026/09/21.md"]]
    # And a request of its own: the same memory and names, the days of the part.
    assert [body["messages"][0]["content"] for body in door.bodies] == [
        request(
            "life",
            KINDS.values(),
            HELD["life"],
            user="Вит",
            assistant="Эва",
            ranges=True,
            days=talk_of(ExtractContext(list(part)).messages).table,
        )
        for part in (LONG_TALKED, LEFT, RIGHT)
    ]
    assert [(ids, type(heavy)) for ids, heavy in told.split] == [
        (_ids(LONG_TALKED), TooHeavyForTheDoor)
    ]
    assert told.done == [(_ids(LEFT), parts[0]), (_ids(RIGHT), parts[1])]
    assert told.inside == told.refused == []


@pytest.mark.asyncio
async def test_every_part_is_asked_with_the_hint_about_the_name(monkeypatch, pauses):
    held = Held(whole={"profile": "- живёт у моря"})
    door = Judging(lambda talk: DoorAnswer(400, OVERFLOW) if _said_in(talk) > 4 else NO_RECORDS)
    parts = await _in_parts(_backend(monkeypatch, door), "profile", held, unnamed=True)

    asked = request("profile", KINDS.values(), held, ranges=True, unnamed=True)
    assert KINDS["profile"].piqnyx_name_hint in asked
    assert [body["messages"][0]["content"] for body in door.bodies] == [asked] * 3
    assert [_ids(part.messages) for part in parts] == [_ids(LEFT), _ids(RIGHT)]


@pytest.mark.asyncio
async def test_the_answers_not_taken_are_kept_with_the_messages_of_their_part(monkeypatch, pauses):
    # The group answers in words whenever the poison is in the talk: asked again, cut down to
    # the message, which is left out.
    door = Judging(lambda talk: WORDS if "яд" in talk else A_PAGE)
    kept = []
    parts = await _in_parts(_backend(monkeypatch, door), unread=kept)

    assert [_ids(part.messages) for part in parts] == [["m0", "m1"], ["m3"], _ids(RIGHT)]
    # Every answer in words, with the messages of the part that was asked: the whole talk first,
    # the one message last; four of each -- the main time and three more.
    assert all(item.text == WORDS and item.why == NOT_THE_FORM for item in kept)
    asked = list(dict.fromkeys(item.messages for item in kept))
    assert asked[0] == tuple(_ids(LONG_TALKED)) and asked[-1] == ("m2",)
    assert all("m2" in messages for messages in asked)
    assert [sum(item.messages == messages for item in kept) for messages in asked] == [4] * len(
        asked
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("told", [Told(), None])
async def test_the_one_message_the_door_refuses_is_left_out(
    monkeypatch, pauses, cutting_journal, told
):
    refusal = DoorAnswer(400, POLICY)
    door = Judging(lambda talk: refusal if "яд" in talk else A_PAGE)
    how = told.all if told else {}
    parts = await _in_parts(_backend(monkeypatch, door), **how)

    # Cut down to the message that earned it; all the others were asked about.
    assert [_ids(part.messages) for part in parts] == [["m0", "m1"], ["m3"], _ids(RIGHT)]
    assert door.talks == [
        _text_of(LONG_TALKED),
        _text_of(LEFT),
        _text_of(LEFT[:2]),
        _text_of(LEFT[2:]),
        _text_of(LEFT[2:3]),
        _text_of(LEFT[3:]),
        _text_of(RIGHT),
    ]
    assert pauses == []
    # Fourteen groups cut at once: the journal says which one left the message out.
    assert [
        line for line in cutting_journal if "mini extraction of life: message m2 refused" in line
    ]
    if told:
        assert told.refused == [("m2", refusal)]
        assert [ids for ids, _result in told.done] == [["m0", "m1"], ["m2"], ["m3"], _ids(RIGHT)]
        assert told.split == told.inside == []


@pytest.mark.asyncio
async def test_a_part_answered_unusably_four_times_is_cut_too(monkeypatch, pauses):
    door = Judging(lambda talk: WORDS if "яд" in talk else A_PAGE)
    told = Told()
    parts = await _in_parts(_backend(monkeypatch, door), **told.all)

    assert [_ids(part.messages) for part in parts] == [["m0", "m1"], ["m3"], _ids(RIGHT)]
    # Every part with the message in it was asked about four times before it was cut.
    with_it = [_text_of(LONG_TALKED), _text_of(LEFT), _text_of(LEFT[2:]), _text_of(LEFT[2:3])]
    assert [door.talks.count(talk) for talk in with_it] == [4, 4, 4, 4]
    assert len(door.talks) == 4 * 4 + 3
    assert [(name, type(error)) for name, error in told.refused] == [("m2", UnusableAnswer)]


@pytest.mark.asyncio
async def test_a_cut_answer_cuts_the_part_at_once(monkeypatch, pauses):
    door = Judging(lambda talk: Cut("") if _said_in(talk) > 4 else A_PAGE)
    told = Told()
    parts = await _in_parts(_backend(monkeypatch, door), **told.all)

    assert [_ids(part.messages) for part in parts] == [_ids(LEFT), _ids(RIGHT)]
    assert door.talks == [_text_of(LONG_TALKED), _text_of(LEFT), _text_of(RIGHT)]
    assert pauses == [] and told.refused == []


@pytest.mark.asyncio
async def test_more_messages_refused_than_the_content_can_explain_goes_up(monkeypatch, pauses):
    door = Judging(lambda talk: DoorAnswer(400, POLICY))
    told = Told()
    with pytest.raises(RefusedBeyondMeasure) as raised:
        await _in_parts(_backend(monkeypatch, door), **told.all)

    assert raised.value.message_ids == ["m0", "m1", "m2", "m3"]
    assert [name for name, _error in told.refused] == ["m0", "m1", "m2"]


@pytest.mark.asyncio
async def test_a_piece_nothing_is_left_to_cut_of_goes_up(monkeypatch, pauses):
    door = Judging(lambda talk: DoorAnswer(400, OVERFLOW))
    told = Told()
    with pytest.raises(TurnTooHeavy) as raised:
        await _in_parts(_backend(monkeypatch, door), **told.all)

    assert raised.value.message_ids == ["m0"]
    assert [ids for ids, _heavy in told.split] == [_ids(LONG_TALKED), _ids(LEFT)]
    assert told.inside == [(["m0", "m1"], "messages")]
    assert told.done == [] and told.refused == []


@pytest.mark.asyncio
async def test_an_error_that_is_neither_a_weight_nor_a_refusal_goes_up_as_it_came(
    monkeypatch, pauses
):
    # A fault of ours is nobody's content: no message is left out for it.
    door = Judging(lambda talk: A_PAGE)
    told = Told()
    with pytest.raises(ValueError, match="no kind of memory stands in the group 'weather'"):
        await _in_parts(_backend(monkeypatch, door), "weather", Held(), **told.all)

    assert door.bodies == []
    assert told.refused == told.done == told.split == told.inside == []


@pytest.mark.asyncio
async def test_a_storm_cuts_nothing(monkeypatch, waits):
    storms = [storm() for _ in range(LONG_STORM)]
    door = Judging(lambda talk: storms.pop() if storms else A_PAGE)
    parts = await _in_parts(_backend(monkeypatch, door))

    assert [_ids(part.messages) for part in parts] == [_ids(LONG_TALKED)]
    assert len(door.bodies) == LONG_STORM + 1 and sum(waits) == DEFAULT_BASE_SECONDS


@pytest.mark.asyncio
async def test_no_messages_no_parts(monkeypatch, pauses):
    door = Judging(lambda talk: A_PAGE)
    told = Told()
    parts = await _in_parts(_backend(monkeypatch, door), messages=[], **told.all)

    assert parts == [] and door.bodies == [] and told.done == []


# --- the name of the file's owner comes back as a field ---


@pytest.mark.asyncio
@pytest.mark.parametrize("kind, name", [("profile", "Вит"), ("identity", "Эва")])
async def test_the_name_asked_for_by_the_hint_comes_back_as_a_field(
    monkeypatch, pauses, kind, name
):
    # The templates of the kinds have the field the name goes into; the request asks for the name
    # as a record of its own (TZ-mini 3.3), and the record reaches the caller.
    assert "name" in GROUPS[kind][kind].fields
    answer = json.dumps(
        {
            "records": [
                {
                    "kind": kind,
                    "intent": "add",
                    "target": f"{kind}.md",
                    "ranges": "0",
                    "fields": {"name": name},
                },
                {
                    "kind": kind,
                    "intent": "add",
                    "target": f"{kind}.md",
                    "ranges": "0-1",
                    "content": "Был у моря.",
                },
            ]
        },
        ensure_ascii=False,
    )
    door = Door(answer)
    answered = await _asked_about(_backend(monkeypatch, door), kind, Held(), unnamed=True)

    assert KINDS[kind].piqnyx_name_hint in door.bodies[0]["messages"][0]["content"]
    assert answered.notes == []
    assert [
        (r.intent, r.address, r.exists, r.content, dict(r.fields)) for r in answered.records
    ] == [
        ("add", f"{kind}.md", False, "", {"name": name}),
        ("add", f"{kind}.md", False, "Был у моря.", {}),
    ]


# --- what was asked rides with the answer ---


@pytest.mark.asyncio
async def test_the_answer_carries_the_request_and_the_talk_as_they_went(monkeypatch, pauses):
    door = Door(GOOD)
    answered = await _ask(_backend(monkeypatch, door))

    # For whoever tells of the spill afterwards: the two messages the door got, not rebuilt ones.
    assert (answered.asked, answered.talk) == (REQUEST, TALK)
    assert [message["content"] for message in door.bodies[0]["messages"]] == [
        answered.asked,
        answered.talk,
    ]


@pytest.mark.asyncio
async def test_the_question_made_of_messages_carries_what_it_made(monkeypatch, pauses):
    door = Door(OF_LIFE)
    answered = await _asked_about(_backend(monkeypatch, door), user="Вит", assistant="Эва")

    assert answered.talk == THE_TALK.text
    assert answered.asked == door.bodies[0]["messages"][0]["content"]
    assert "«Вит»" in answered.asked


@pytest.mark.asyncio
async def test_an_answer_to_no_messages_carries_no_question(monkeypatch, pauses):
    answered = await _asked_about(_backend(monkeypatch, Door(OF_LIFE)), messages=[])

    assert (answered.asked, answered.talk) == ("", "")


# --- a list of memory that does not fit the door (TZ-mini 5.4.20) ---
#
# The list of what memory holds grows with memory. When the door says a request is too heavy, the
# one that gives way is the longer of the two, by its characters: the talk is cut as ever, the
# list is narrowed and the question is asked again. The door of these tests weighs: a request
# above its ceiling is refused in the words of the door, with the weight.


class Weighing:
    """The client of a door that weighs every request and refuses one above `ceiling` in the
    words of the door. `weigh(request, talk)` is the weight; `numbers` false -- the refusal is
    the proxy's own note, which names no weight; `answer` is what a request that passes gets, the
    words or a function of the request."""

    def __init__(self, ceiling, weigh=None, numbers=True, answer=NO_RECORDS):
        self.ceiling, self.numbers, self.answer = ceiling, numbers, answer
        self.weigh = weigh or by_the_characters
        self.bodies, self.weights = [], []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    @property
    def asked(self):
        return [body["messages"][0]["content"] for body in self.bodies]

    async def _create(self, **body):
        self.bodies.append(body)
        _not_without_end(self.bodies)
        asked, talk = (message["content"] for message in body["messages"])
        weight = self.weigh(asked, talk)
        self.weights.append(weight)
        if weight > self.ceiling:
            if self.numbers:
                raise DoorAnswer(
                    400,
                    f"The input token count ({weight}) exceeds the maximum number of tokens "
                    f"allowed ({self.ceiling}).",
                )
            raise DoorAnswer(400, "[gemini-proxy] this single request weighs more than a key takes")
        answer = self.answer(asked) if callable(self.answer) else self.answer
        message = SimpleNamespace(content=str(answer), tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None
        )


def by_the_characters(asked: str, talk: str) -> int:
    """A token for every two characters."""
    return (len(asked) + len(talk) + 1) // 2


def _list_of(asked: str) -> str:
    return asked.split("уже есть:\n")[1].split("\n\nКак ответить.")[0]


def paths_cost_less(asked: str, talk: str) -> int:
    """The list is lighter than the rest, a token for every four of its characters -- its paths
    are Latin letters; the rest as `by_the_characters`."""
    listed = len(_list_of(asked))
    return (len(asked) - listed + len(talk) + 1) // 2 + (listed + 3) // 4


WORK = "person/character/values/work"
# Sixty files of one folder, each written a day after the one before: the last is the freshest.
MANY = Held(
    note="всё о самом человеке.",
    folders=HELD["person"].folders,
    files={
        f"{WORK}/delo_{number:02d}.md": f"Дело {number}: " + "о нём сказано много, " * 6
        for number in range(60)
    },
    changed={
        f"{WORK}/delo_{number:02d}.md": datetime(2026, 1, 1, tzinfo=timezone.utc)
        + timedelta(days=number)
        for number in range(60)
    },
)


def _files_in(asked: str):
    return re.findall(r"(?m)^(\S+\.md) — ", asked)


def _left_out_in(asked: str) -> int:
    found = re.search(r"Список неполный: не показано файлов — (\d+) ", asked)
    return int(found.group(1)) if found else 0


def _the_whole_request(group="person", held=MANY, talked=TALKED) -> str:
    talk = talk_of(ExtractContext(list(talked)).messages)
    return request(group, KINDS.values(), held, ranges=True, days=talk.table)


def _ceiling_under(by: int, weigh=by_the_characters, **of) -> int:
    """A ceiling that many tokens under the weight of the whole request."""
    return weigh(_the_whole_request(**of), THE_TALK.text) - by


@pytest.mark.asyncio
async def test_a_list_longer_than_the_talk_gives_way_and_the_question_is_asked_again(
    monkeypatch, pauses
):
    door = Weighing(_ceiling_under(1500))

    answered = await _asked_about(_backend(monkeypatch, door), "person", MANY)

    whole, narrowed = door.asked
    assert whole == _the_whole_request() and len(_files_in(whole)) == 60
    # The talk went whole both times; the second request passed and is the one answered.
    assert [body["messages"][1]["content"] for body in door.bodies] == [THE_TALK.text] * 2
    assert door.weights[0] > door.ceiling >= door.weights[1]
    assert answered.asked == narrowed and answered.text == NO_RECORDS
    # The files written last are shown, the others are told of in the last line of the list.
    shown = _files_in(narrowed)
    assert 0 < len(shown) < 60
    assert shown == sorted(MANY.files)[60 - len(shown) :]
    assert _left_out_in(narrowed) == 60 - len(shown) == answered.not_shown
    # Not narrowed further than the door asked for: one file more would not pass.
    one_more = Held(
        note=MANY.note,
        folders=MANY.folders,
        files={path: MANY.files[path] for path in sorted(MANY.files)[60 - len(shown) - 1 :]},
    )
    more = request(
        "person",
        KINDS.values(),
        one_more,
        ranges=True,
        days=THE_TALK.table,
        not_shown=60 - len(shown) - 1,
    )
    assert by_the_characters(more, THE_TALK.text) > door.ceiling


@pytest.mark.asyncio
async def test_a_request_that_passes_is_asked_once_with_the_whole_list(monkeypatch, pauses):
    door = Weighing(_ceiling_under(0))

    answered = await _asked_about(_backend(monkeypatch, door), "person", MANY)

    assert door.asked == [_the_whole_request()]
    assert answered.not_shown == 0 and "Список неполный" not in answered.asked


@pytest.mark.asyncio
async def test_a_file_that_was_not_shown_is_there_for_the_rules_of_the_answer(monkeypatch, pauses):
    # The model lays a new record where a file it did not see is: the merge is to get the old one.
    hidden = f"{WORK}/delo_00.md"
    record = {"kind": "values", "intent": "new", "target": "new", "path": hidden, "ranges": "0"}
    record["fields"] = {"detail": "Ещё о деле."}
    door = Weighing(_ceiling_under(1500), answer=json.dumps({"records": [record]}))

    answered = await _asked_about(_backend(monkeypatch, door), "person", MANY)

    assert hidden not in _files_in(answered.asked) and answered.not_shown > 0
    assert [(r.address, r.exists) for r in answered.records] == [(hidden, True)]
    assert [note.rule for note in answered.notes] == ["new_on_live"]


@pytest.mark.asyncio
async def test_a_talk_longer_than_the_list_is_the_one_to_give_way(monkeypatch, pauses):
    # As ever: the verdict goes up, and whoever stands over the question cuts the talk.
    held = HELD["life"]
    assert len(THE_TALK.text) > len(_list_of(_the_whole_request("life", held)))
    door = Weighing(_ceiling_under(10, group="life", held=held))

    with pytest.raises(TooHeavyForTheDoor) as raised:
        await _asked_about(_backend(monkeypatch, door), "life", held)

    assert door.asked == [_the_whole_request("life", held)]
    assert (raised.value.charge, raised.value.ceiling) == (door.weights[0], door.ceiling)


def _as_long_as_the_talk(more: int = 0) -> Held:
    """A memory of one file whose list is as long as the talk of the samples, and `more`."""
    path = "notes/misc/other/a.md"
    empty = len(
        _list_of(
            _the_whole_request("notes", Held(folders={"notes/misc/other": ""}, files={path: ""}))
        )
    )
    title = "я" * (len(THE_TALK.text) - empty + more)
    return Held(folders={"notes/misc/other": ""}, files={path: title})


@pytest.mark.asyncio
async def test_of_a_list_and_a_talk_of_one_length_the_talk_gives_way(monkeypatch, pauses):
    even = _as_long_as_the_talk()
    assert len(_list_of(_the_whole_request("notes", even))) == len(THE_TALK.text)
    door = Weighing(_ceiling_under(10, group="notes", held=even))

    with pytest.raises(TooHeavyForTheDoor):
        await _asked_about(_backend(monkeypatch, door), "notes", even)

    assert len(door.bodies) == 1
    # A character more in the list, and it is the list.
    longer = _as_long_as_the_talk(1)
    door = Weighing(_ceiling_under(10, group="notes", held=longer))
    answered = await _asked_about(_backend(monkeypatch, door), "notes", longer)
    assert len(door.bodies) == 2 and answered.not_shown == 1


@pytest.mark.asyncio
async def test_the_second_narrowing_goes_by_what_the_first_one_bought(monkeypatch, pauses):
    # The paths of a list weigh less than the words around it: by the weight of the whole request
    # too little is taken off the first time. The second time the door has told what a character
    # of the list weighs, and the third request passes.
    door = Weighing(_ceiling_under(700, weigh=paths_cost_less), weigh=paths_cost_less)

    answered = await _asked_about(_backend(monkeypatch, door), "person", MANY)

    assert len(door.bodies) == 3
    assert door.weights[0] > door.weights[1] > door.ceiling >= door.weights[2]
    lengths = [len(_files_in(asked)) for asked in door.asked]
    assert lengths[0] == 60 > lengths[1] > lengths[2] > 0
    assert answered.not_shown == 60 - lengths[2]
    # Not far under the ceiling either: two files more would not pass.
    spare = door.ceiling - door.weights[2]
    assert spare < 2 * (len(f"{WORK}/delo_00.md — {MANY.files[f'{WORK}/delo_00.md']}") // 4 + 1)


@pytest.mark.asyncio
async def test_a_verdict_without_numbers_halves_the_list(monkeypatch, pauses):
    door = Weighing(_ceiling_under(1500), numbers=False)

    answered = await _asked_about(_backend(monkeypatch, door), "person", MANY)

    lists = [len(_list_of(asked)) for asked in door.asked]
    assert len(lists) >= 2 and door.weights[-1] <= door.ceiling
    assert all(after <= before // 2 for before, after in zip(lists, lists[1:], strict=False))
    assert answered.not_shown == 60 - len(_files_in(door.asked[-1]))


@pytest.mark.asyncio
async def test_the_least_of_a_list_is_tried_once_and_then_the_talk_gives_way(monkeypatch, pauses):
    # A ceiling the request does not pass with no file shown at all.
    door = Weighing(by_the_characters(_the_whole_request(held=Held()), THE_TALK.text) - 50)

    with pytest.raises(TooHeavyForTheDoor):
        await _asked_about(_backend(monkeypatch, door), "person", MANY)

    assert [len(_files_in(asked)) for asked in door.asked] == [60, 0]
    assert _left_out_in(door.asked[1]) == 60


@pytest.mark.asyncio
async def test_a_door_that_is_never_pleased_is_asked_a_few_times_and_no_more(monkeypatch, pauses):
    # Its numbers never change, whatever it is sent: the list is narrowed six times and the
    # verdict goes up -- the cutting of the talk is the way out that always ends.
    def judge(asked):
        raise AssertionError("no request passes this door")

    door = Weighing(250000, weigh=lambda asked, talk: 250200, answer=judge)

    with pytest.raises(TooHeavyForTheDoor):
        await _asked_about(_backend(monkeypatch, door), "person", MANY)

    lengths = [len(_files_in(asked)) for asked in door.asked]
    assert len(lengths) == 7 and lengths == sorted(lengths, reverse=True)
    assert len(set(lengths)) == 7 and lengths[-1] > 0


@pytest.mark.asyncio
async def test_a_kind_with_a_request_of_its_own_has_nothing_to_narrow(monkeypatch, pauses):
    held = Held(whole={"profile": "- живёт у моря\n" * 400})
    asked = _the_whole_request("profile", held)
    door = Weighing(by_the_characters(asked, THE_TALK.text) - 10)

    with pytest.raises(TooHeavyForTheDoor):
        await _asked_about(_backend(monkeypatch, door), "profile", held)

    assert door.asked == [asked]


@pytest.mark.asyncio
async def test_a_narrowing_is_told_of_in_the_journal_and_to_whoever_watches(
    monkeypatch, pauses, journal
):
    said = []

    async def tell(words):
        said.append(words)

    door = Weighing(_ceiling_under(1500))
    answered = await _asked_about(_backend(monkeypatch, door), "person", MANY, tell=tell)

    shown = 60 - answered.not_shown
    listed, talk = len(_list_of(door.asked[0])), len(THE_TALK.text)
    assert journal.loud == [
        f"mini extraction of person: the request is too heavy for the door (request of "
        f"{door.weights[0]} tokens by the counter is above the door's ceiling of {door.ceiling} "
        f"(said by the door); cut it by turns) and its list of memory is longer than the talk "
        f"({listed} characters against {talk}); the list is narrowed: {shown} of 60 files shown"
    ]
    assert said == [
        f"narrowing the list of memory: {shown} of 60 files shown; too heavy for the door "
        f"(request of {door.weights[0]} tokens by the counter is above the door's ceiling of "
        f"{door.ceiling} (said by the door); cut it by turns)"
    ]


@pytest.mark.asyncio
async def test_a_telling_of_a_narrowing_that_fails_loses_no_answer(monkeypatch, pauses, journal):
    async def tell(words):
        raise RuntimeError("the store of the tasks is away")

    door = Weighing(_ceiling_under(1500))
    answered = await _asked_about(_backend(monkeypatch, door), "person", MANY, tell=tell)

    assert answered.not_shown > 0 and len(door.bodies) == 2
    assert [line for line in journal.loud if "could not tell" in line and "narrow" in line]


@pytest.mark.asyncio
async def test_the_pages_of_the_days_of_the_talk_stay_in_a_narrowed_list(monkeypatch, pauses):
    # The talk of the samples is of the 20th and the 21st of September; the diary has a page of
    # every day from the middle of June to the end of the year. The pages of the talk's days are
    # shown whatever else is, and after them the newest -- not the days next to the talk's.
    last = datetime(2026, 12, 31, tzinfo=timezone.utc)
    days = [last - timedelta(days=back) for back in range(200)]
    pages = {f"{DIARY}/{d:%Y/%m/%d}.md": f"{d:%d}.md, " + "длинная подпись дня, " * 5 for d in days}
    held = Held(folders=HELD["life"].folders, files=pages)
    door = Weighing(_ceiling_under(12000, group="life", held=held))

    answered = await _asked_about(_backend(monkeypatch, door), "life", held)

    shown = _files_in(answered.asked)
    of_the_talk = [f"{DIARY}/2026/09/20.md", f"{DIARY}/2026/09/21.md"]
    # A few tens of pages of two hundred: the newest do not reach back to September.
    assert 10 < len(shown) < 60 and answered.not_shown == 200 - len(shown)
    assert shown == of_the_talk + sorted(pages)[200 - (len(shown) - 2) :]
    assert shown[2] > f"{DIARY}/2026/11"
    assert f"{DIARY}/2026/09/19.md" not in shown and f"{DIARY}/2026/09/22.md" not in shown
    # A ceiling that lets nothing but what must be shown pass: the pages of the talk stay.
    least = Held(folders=HELD["life"].folders, files={path: pages[path] for path in of_the_talk})
    tight = request("life", KINDS.values(), least, ranges=True, days=THE_TALK.table, not_shown=198)
    door = Weighing(by_the_characters(tight, THE_TALK.text) + 60)
    answered = await _asked_about(_backend(monkeypatch, door), "life", held)
    assert _files_in(answered.asked) == of_the_talk


@pytest.mark.asyncio
async def test_a_target_the_narrowed_list_did_not_show_does_not_win_over_the_path(
    monkeypatch, pauses
):
    # The model named for its target a file it was not shown; the file is there, but the model
    # could not have copied its path from the list: the record goes by its path.
    hidden, path = f"{WORK}/delo_00.md", f"{WORK}/novoe_delo.md"
    record = {"kind": "values", "intent": "add", "target": hidden, "path": path, "ranges": "0"}
    record["content"] = "Новое дело."
    door = Weighing(_ceiling_under(1500), answer=json.dumps({"records": [record]}))

    answered = await _asked_about(_backend(monkeypatch, door), "person", MANY)

    assert hidden not in _files_in(answered.asked)
    assert [(r.address, r.exists) for r in answered.records] == [(path, False)]
    assert [(note.rule, note.was) for note in answered.notes] == [("target_not_shown", hidden)]


class WeighingOther:
    """A backend that is not the OpenAI one, behind a door that weighs: the refusal of the door
    comes up as the error of the client, not as the verdict made of it."""

    def __init__(self, ceiling):
        self.ceiling, self.asked = ceiling, []

    async def get_completion_async(self, messages, thinking=False):
        asked, talk = (message["content"] for message in messages)
        self.asked.append(asked)
        weight = by_the_characters(asked, talk)
        if weight > self.ceiling:
            raise DoorAnswer(
                400,
                f"The input token count ({weight}) exceeds the maximum number of tokens "
                f"allowed ({self.ceiling}).",
            )
        return NO_RECORDS


@pytest.mark.asyncio
async def test_the_refusal_of_the_door_is_known_in_the_words_of_the_door_too(pauses):
    backend = WeighingOther(_ceiling_under(1500))

    answered = await _asked_about(backend, "person", MANY)

    assert len(backend.asked) == 2 and answered.not_shown > 0
    # And when the talk is the longer one, the verdict goes up as the verdict it is.
    backend = WeighingOther(_ceiling_under(10, group="life", held=HELD["life"]))
    with pytest.raises(TooHeavyForTheDoor) as raised:
        await _asked_about(backend, "life", HELD["life"])
    assert raised.value.ceiling == backend.ceiling and len(backend.asked) == 1


@pytest.mark.asyncio
async def test_what_a_character_weighs_is_taken_of_the_request_with_its_talk(monkeypatch, pauses):
    # A talk nearly as long as the list: by the request alone a character would seem heavier
    # than it is, too little would be taken off, and the door would be asked a third time.
    long = [
        said(0, "user", "Очень длинный рассказ о долгом дне у моря. " * 180, "2026-09-20T10:00:00Z")
    ]
    talk = talk_of(ExtractContext(list(long)).messages)
    whole = request("person", KINDS.values(), MANY, ranges=True, days=talk.table)
    assert len(_list_of(whole)) > len(talk.text) > len(_list_of(whole)) // 2
    door = Weighing(by_the_characters(whole, talk.text) - 1500)

    answered = await _asked_about(_backend(monkeypatch, door), "person", MANY, messages=long)

    assert len(door.bodies) == 2 and answered.not_shown > 0


@pytest.mark.asyncio
async def test_in_the_cutting_a_part_is_asked_with_a_narrowed_list_and_says_so(monkeypatch, pauses):
    told = Told()
    door = Weighing(_ceiling_under(1500))

    parts = await _in_parts(
        _backend(monkeypatch, door), "person", MANY, messages=TALKED, **told.all
    )

    # The talk was not cut: the list gave way.
    assert told.split == [] and [_ids(part.messages) for part in parts] == [_ids(TALKED)]
    assert parts[0].answer.not_shown > 0 and len(door.bodies) == 2


@pytest.mark.parametrize(
    "charge, ceiling, listed, body, before, room",
    [
        # Twice the ceiling by the weight of the whole request: half of the body's characters.
        (200, 100, 900, 1000, None, 400),
        # The numbers of the verdict before: 100 characters of the list bought 20 tokens.
        (180, 100, 800, 900, (900, 200), 400),
        # What the last narrowing bought was nothing, or the list did not shrink: by the whole.
        (200, 100, 800, 1000, (900, 200), 300),
        (180, 100, 900, 1000, (900, 200), 455),
        # No numbers, or numbers that say it fits: the half.
        (None, None, 900, 1000, None, 450),
        (None, 100, 901, 1000, None, 450),
        (100, 100, 900, 1000, None, 450),
        # Never as much as it is now; under nought when the list is not what is too heavy.
        (101, 100, 900, 1000, None, 890),
        (1000001, 1000000, 900, 1000, None, 899),
        (900, 100, 500, 1000, None, -389),
    ],
)
def test_the_room_of_the_list_at_the_next_try(charge, ceiling, listed, body, before, room):
    heavy = TooHeavyForTheDoor(charge, ceiling, "door")

    assert chain._room_for_the_list(heavy, listed, body, before) == room


# --- a group asked about a part of its kinds (TZ-mini 5.4.20, the second rung) ---
#
# A group whose list does not fit is asked in parts of its kinds. The question of a part goes by
# what lies under its kinds alone: the request, the list, the narrowing, the rules of the answer.

GOALS, HEALTH = "person/drive/goals", "person/body/health"
OF_VALUES = {"values": GROUPS["person"]["values"]}
# One record a kind: of the part, of a kind of the group that is not of the part, and of the part
# with a mark of doubt on that other kind.
THREE = json.dumps(
    {
        "records": [
            {
                "kind": "values",
                "intent": "add",
                "target": "person/character/values/work/svoboda.md",
                "ranges": "0",
                "content": "Свобода важнее.",
            },
            {
                "kind": "health",
                "intent": "add",
                "target": f"{HEALTH}/other/spina.md",
                "path": f"{HEALTH}/other/spina.md",
                "ranges": "0",
                "content": "Спина болит.",
            },
            {
                "kind": "values",
                "intent": "new",
                "target": "new",
                "path": "person/character/values/work/pokoy.md",
                "ranges": "0",
                "fields": {"detail": "Ценит покой."},
                "doubt": "health",
            },
        ]
    },
    ensure_ascii=False,
)


@pytest.mark.asyncio
async def test_a_part_of_a_group_is_asked_with_the_request_of_the_part(monkeypatch, pauses):
    door = Door(NO_RECORDS)

    answered = await _asked_about(
        _backend(monkeypatch, door), "person", user="Вит", assistant="Эва", only=["values"]
    )

    assert answered.asked == request(
        "person",
        KINDS.values(),
        HELD["person"],
        user="Вит",
        assistant="Эва",
        ranges=True,
        days=THE_TALK.table,
        only=["values"],
    )
    assert "### values" in answered.asked and "### health" not in answered.asked


@pytest.mark.asyncio
async def test_the_answer_of_a_part_is_judged_by_the_kinds_of_the_part(monkeypatch, pauses):
    answered = await _asked_about(_backend(monkeypatch, Door(THREE)), "person", only=["values"])

    # The record of the other kind of the group is not this part's to bring: its path lies under
    # no kind that was asked about. Its own part brings it.
    assert [(r.kind, r.address, r.exists, r.doubt) for r in answered.records] == [
        ("values", "person/character/values/work/svoboda.md", True, ""),
        ("values", "person/character/values/work/pokoy.md", False, "health"),
    ]
    assert [(note.rule, note.dropped) for note in answered.notes] == [
        ("target_not_shown", False),
        ("no_place", True),
    ]
    # Asked whole, the group takes all three, and the mark on a kind of its own is told of.
    whole = await _asked_about(_backend(monkeypatch, Door(THREE)), "person")
    assert [r.kind for r in whole.records] == ["values", "health", "values"]
    assert [note.rule for note in whole.notes] == ["doubt_of_own_group"]


@pytest.mark.asyncio
async def test_asked_about_all_its_kinds_a_group_is_asked_as_ever(monkeypatch, pauses):
    whole = await _asked_about(_backend(monkeypatch, Door(THREE)), "person")
    same = await _asked_about(
        _backend(monkeypatch, Door(THREE)), "person", only=["values", "goals", "health"]
    )

    assert same == whole


@pytest.mark.parametrize("only", [[], ["diary"], ["values", "no_such_kind"]])
@pytest.mark.asyncio
async def test_a_part_that_is_not_of_the_group_is_refused_before_the_door(
    monkeypatch, pauses, only
):
    door = Door(NO_RECORDS)

    with pytest.raises(ValueError, match="of the group 'person'"):
        await _asked_about(_backend(monkeypatch, door), "person", only=only)

    assert door.bodies == []


# The memory of sixty files of the values, and beside them three hundred of the health -- a kind
# of the same group that the part is not asked about.
BESIDE = Held(
    note=MANY.note,
    folders=MANY.folders,
    files={
        **MANY.files,
        **{
            f"{HEALTH}/other/bolezn_{n:03d}.md": "Болезнь, о ней много слов, " * 6
            for n in range(300)
        },
    },
    changed=MANY.changed,
)


def _the_request_of_the_values(held=BESIDE, **how) -> str:
    return request(
        "person", KINDS.values(), held, ranges=True, days=THE_TALK.table, only=["values"], **how
    )


@pytest.mark.asyncio
async def test_the_list_of_a_part_is_narrowed_by_the_files_of_the_part(
    monkeypatch, pauses, journal
):
    whole = _the_request_of_the_values()
    assert _files_in(whole) == sorted(MANY.files)
    door = Weighing(by_the_characters(whole, THE_TALK.text) - 1500)

    answered = await _asked_about(_backend(monkeypatch, door), "person", BESIDE, only=["values"])

    assert door.asked[0] == whole and len(door.bodies) == 2
    shown = _files_in(answered.asked)
    assert 0 < len(shown) < 60 and shown == sorted(MANY.files)[60 - len(shown) :]
    assert answered.not_shown == 60 - len(shown) == _left_out_in(answered.asked)
    # The files of the other kind are nowhere in it, and are not counted.
    assert "bolezn" not in answered.asked
    assert [line.split("; the list is narrowed: ")[1] for line in journal.loud] == [
        f"{len(shown)} of 60 files shown"
    ]


@pytest.mark.asyncio
async def test_a_long_list_of_another_kind_of_the_group_does_not_make_a_part_give_way(
    monkeypatch, pauses
):
    # The part has one short file; the kind beside it has three hundred. Too heavy for the door,
    # the question of the part is the talk's to give way for -- its own list is the shorter.
    held = Held(
        folders=BESIDE.folders,
        files={
            f"{WORK}/delo_00.md": "Дело",
            **{path: title for path, title in BESIDE.files.items() if "bolezn" in path},
        },
    )
    whole = _the_request_of_the_values(held)
    assert len(_list_of(whole)) < len(THE_TALK.text)
    door = Weighing(by_the_characters(whole, THE_TALK.text) - 10)

    with pytest.raises(TooHeavyForTheDoor):
        await _asked_about(_backend(monkeypatch, door), "person", held, only=["values"])

    assert door.asked == [whole]


@pytest.mark.asyncio
async def test_a_file_of_another_kind_of_the_group_is_not_there_for_a_part(monkeypatch, pauses):
    # The model lays a new record of the part's kind on the path of a file of the other kind:
    # under no kind of the part, it is thrown away -- not taken for a file that is there.
    record = {"kind": "values", "intent": "new", "target": "new", "ranges": "0"}
    record.update(path=f"{HEALTH}/other/bolezn_000.md", fields={"detail": "Не туда."})
    door = Door(json.dumps({"records": [record]}))

    answered = await _asked_about(_backend(monkeypatch, door), "person", BESIDE, only=["values"])

    assert answered.records == []
    assert [(note.rule, note.dropped) for note in answered.notes] == [("no_place", True)]


@pytest.mark.asyncio
async def test_in_the_cutting_every_part_of_the_talk_is_asked_about_the_part_of_the_group(
    monkeypatch, pauses
):
    door = Judging(lambda talk: DoorAnswer(400, OVERFLOW) if _said_in(talk) > 4 else NO_RECORDS)

    parts = await _in_parts(_backend(monkeypatch, door), "person", only=["values"])

    assert [_ids(part.messages) for part in parts] == [_ids(LEFT), _ids(RIGHT)]
    asked = [body["messages"][0]["content"] for body in door.bodies]
    assert len(asked) == 3
    assert all("### values" in one and "### health" not in one for one in asked)


# --- the sign that a group is to be asked in parts of its kinds (TZ-mini 5.4.20) ---
#
# Too heavy for the door, with a list longer than the talk: the old days are left out first. When
# that is not enough and files of a kind without a date would be hidden, a group of several kinds
# is not narrowed -- it is asked in parts of its kinds, while nothing of it has reached the model.

IN_PARTS = "mini extraction: the group is to be asked about in parts of its kinds"


def _the_request_of_the_person(held=BESIDE, **how) -> str:
    return request("person", KINDS.values(), held, ranges=True, days=THE_TALK.table, **how)


@pytest.mark.asyncio
async def test_a_group_of_several_kinds_whose_list_does_not_fit_is_to_be_asked_in_parts(
    monkeypatch, pauses, journal
):
    whole = _the_request_of_the_person()
    door = Weighing(by_the_characters(whole, THE_TALK.text) - 1500)

    with pytest.raises(chain.GroupInParts) as raised:
        await _asked_about(_backend(monkeypatch, door), "person", BESIDE, may_part=True)

    # The kinds by the paths of their folders, cut where the two lists are nearest in length.
    assert raised.value.parts == (["health"], ["values", "goals"])
    assert raised.value.parts == in_two("person", KINDS.values(), BESIDE)
    # Nothing passed the door, and no file was hidden from anyone.
    assert door.asked == [whole] and journal.loud == []
    # The words are ours alone and the error carries no other: the judges of the cutting read
    # the words of an error and of what it came of.
    assert str(raised.value) == IN_PARTS
    assert raised.value.__cause__ is None and raised.value.__context__ is None


def test_the_sign_is_no_weight_no_refusal_and_nothing_waiting_cures():
    sign = chain.GroupInParts((["goals"], ["health", "values"]))

    assert str(sign) == IN_PARTS
    assert piqnyx_persistence.refused_for_its_content(sign) is False
    assert piqnyx_persistence.curable(sign) is None
    assert door_refused_as_too_heavy(sign) is False


@pytest.mark.asyncio
async def test_unless_told_that_it_may_a_group_is_narrowed_and_not_parted(monkeypatch, pauses):
    door = Weighing(by_the_characters(_the_request_of_the_person(), THE_TALK.text) - 1500)

    answered = await _asked_about(_backend(monkeypatch, door), "person", BESIDE)

    assert answered.not_shown > 0 and len(door.bodies) == 2


@pytest.mark.asyncio
async def test_one_kind_is_narrowed_whatever_it_may(monkeypatch, pauses):
    door = Weighing(by_the_characters(_the_request_of_the_values(), THE_TALK.text) - 1500)

    answered = await _asked_about(
        _backend(monkeypatch, door), "person", BESIDE, only=["values"], may_part=True
    )

    assert answered.not_shown > 0 and len(door.bodies) == 2


@pytest.mark.asyncio
async def test_a_group_is_not_parted_while_leaving_out_the_old_days_is_enough(monkeypatch, pauses):
    # Two hundred pages of the diary and a file of another kind of the group: the pages go.
    last = datetime(2026, 12, 31, tzinfo=timezone.utc)
    pages = {
        f"{DIARY}/{last - timedelta(days=back):%Y/%m/%d}.md": "длинная подпись дня, " * 5
        for back in range(200)
    }
    held = Held(
        folders=HELD["life"].folders, files={**pages, f"{NOTES}/viking/razliv.md": "Разлив"}
    )
    door = Weighing(_ceiling_under(1500, group="life", held=held))

    answered = await _asked_about(_backend(monkeypatch, door), "life", held, may_part=True)

    assert answered.not_shown > 0
    assert f"{NOTES}/viking/razliv.md" in _files_in(answered.asked)


@pytest.mark.asyncio
async def test_the_sign_goes_up_through_the_cutting_as_it_is(monkeypatch, pauses):
    told = Told()
    door = Weighing(by_the_characters(_the_request_of_the_person(), THE_TALK.text) - 1500)

    with pytest.raises(chain.GroupInParts) as raised:
        await _in_parts(
            _backend(monkeypatch, door),
            "person",
            BESIDE,
            messages=TALKED,
            may_part=True,
            **told.all,
        )

    # Neither cut by weight nor taken for a message the door refused.
    assert raised.value.parts == (["health"], ["values", "goals"])
    assert (told.done, told.split, told.inside, told.refused) == ([], [], [], [])
    assert len(door.bodies) == 1


@pytest.mark.asyncio
async def test_in_the_cutting_a_group_is_narrowed_unless_told_that_it_may_be_parted(
    monkeypatch, pauses
):
    door = Weighing(by_the_characters(_the_request_of_the_person(), THE_TALK.text) - 1500)

    parts = await _in_parts(_backend(monkeypatch, door), "person", BESIDE, messages=TALKED)

    assert [part.answer.not_shown > 0 for part in parts] == [True]


@pytest.mark.asyncio
async def test_a_group_that_has_reached_the_model_is_narrowed_and_not_parted(monkeypatch, pauses):
    # The talk is longer than the list and is cut in two. Its first half passes with the whole
    # list and is answered; the second is the longer half and does not pass -- and now the list
    # is longer than that half. What was answered is not thrown away for a parting: the list is
    # narrowed for the half that is left.
    short, long = "Короткий рассказ о дне. " * 40, "Длинный рассказ о долгом дне у моря. " * 110
    talked = [
        said(0, "user", short, "2026-09-20T10:00:00Z"),
        said(1, "assistant", "Записала.", "2026-09-20T10:01:00Z"),
        said(2, "user", short, "2026-09-20T12:00:00Z"),
        said(3, "assistant", "Отметила.", "2026-09-20T12:01:00Z"),
        said(4, "user", long, "2026-09-20T14:00:00Z"),
        said(5, "assistant", "Хороший день.", "2026-09-20T14:01:00Z"),
        said(6, "user", long, "2026-09-20T19:00:00Z"),
        said(7, "assistant", "Записала прогулку.", "2026-09-20T19:01:00Z"),
    ]
    whole, left, right = (len(_text_of(messages)) for messages in (talked, talked[:4], talked[4:]))
    asked = request("person", KINDS.values(), MANY, ranges=True, days="")
    listed = len(_list_of(asked))
    assert left < right < listed < whole
    door = Weighing((len(asked) + (left + right) // 2) // 2)

    parts = await _in_parts(
        _backend(monkeypatch, door), "person", MANY, messages=talked, may_part=True
    )

    assert [_ids(part.messages) for part in parts] == [_ids(talked[:4]), _ids(talked[4:])]
    assert parts[0].answer.not_shown == 0 and parts[1].answer.not_shown > 0
    assert [weight > door.ceiling for weight in door.weights] == [True, False, True, False]


# --- the journal of a chain that asks about a part of a group (TZ-mini 5.4.20) ---
#
# A part of a group is called by the group and its kinds wherever a group is called -- in the
# journal of its chain too: what was narrowed, what was thrown away, where the door was waited
# for is read there afterwards, part by part.


@pytest.mark.asyncio
async def test_the_journal_of_a_part_calls_it_by_the_group_and_its_kinds(
    monkeypatch, pauses, journal
):
    door = Weighing(by_the_characters(_the_request_of_the_values(), THE_TALK.text) - 1500)

    await _asked_about(_backend(monkeypatch, door), "person", BESIDE, only=["values"])

    (narrowed_line,) = journal.loud
    assert narrowed_line.startswith(
        "mini extraction of person[values]: the request is too heavy for the door"
    )
    # A record thrown away and an answer that was not taken are told of by the same name.
    journal.clear(), journal.loud.clear()
    await _asked_about(_backend(monkeypatch, Door(THREE)), "person", only=["values"])
    assert journal.loud == [
        "mini extraction of person[values]: record 1 of the answer was thrown away (no_place): "
        f"{HEALTH}/other/spina.md"
    ]
    journal.clear(), journal.loud.clear()
    with pytest.raises(UnusableAnswer):
        await _asked_about(
            _backend(monkeypatch, Door(*[WORDS] * 4)), "person", only=["values", "goals"]
        )
    assert journal.loud and all(
        line.startswith("mini extraction of person[goals,values]: the answer could not be read")
        for line in journal.loud
        if "could not be read" in line
    )
    assert [line for line in journal.loud if "could not be read" in line]


@pytest.mark.asyncio
async def test_a_telling_that_fails_in_a_part_is_written_down_by_the_name_of_the_part(
    monkeypatch, pauses, journal
):
    async def tell(words):
        raise RuntimeError("the store of the tasks is away")

    door = Weighing(by_the_characters(_the_request_of_the_values(), THE_TALK.text) - 1500)

    await _asked_about(_backend(monkeypatch, door), "person", BESIDE, only=["values"], tell=tell)

    assert [
        line
        for line in journal.loud
        if line.startswith("mini extraction of person[values]: could not tell of the narrowing")
    ]


@pytest.mark.asyncio
async def test_the_journal_of_a_group_asked_whole_calls_it_by_its_own_name(
    monkeypatch, pauses, journal
):
    await _asked_about(_backend(monkeypatch, Door(THREE)), "person")
    await _asked_about(
        _backend(monkeypatch, Door(THREE)), "person", only=["values", "goals", "health"]
    )

    assert journal == [] or all(line.startswith("mini extraction of person: ") for line in journal)
    door = Weighing(by_the_characters(_the_request_of_the_person(), THE_TALK.text) - 1500)
    await _asked_about(_backend(monkeypatch, door), "person", BESIDE)
    assert journal.loud[-1].startswith("mini extraction of person: the request is too heavy")


@pytest.mark.asyncio
async def test_the_cutting_of_a_part_is_told_of_by_its_name(monkeypatch, pauses, cutting_journal):
    door = Judging(lambda talk: DoorAnswer(400, OVERFLOW) if _said_in(talk) > 4 else NO_RECORDS)

    await _in_parts(_backend(monkeypatch, door), "person", only=["values"])

    assert [line for line in cutting_journal if "too heavy for the door" in line]
    assert all(
        line.startswith("mini extraction of person[values]: ")
        for line in cutting_journal
        if "too heavy for the door" in line
    )


@pytest.mark.asyncio
async def test_a_talk_cut_by_its_weight_alone_leaves_the_group_free_to_be_parted(
    monkeypatch, pauses
):
    # The talk is longer than the list: too heavy, it is the talk that is cut. Its half is shorter
    # than the list, and still too heavy with it: now the list gives way. Nothing of the chain
    # has reached the model yet -- the door only weighed -- so the group is parted, not narrowed.
    story = "Длинный рассказ о долгом дне у моря. " * 85
    talked = [
        said(0, "user", story, "2026-09-20T10:00:00Z"),
        said(1, "assistant", "Записала.", "2026-09-20T10:01:00Z"),
        said(2, "user", story, "2026-09-20T12:00:00Z"),
        said(3, "assistant", "Отметила.", "2026-09-20T12:01:00Z"),
        said(4, "user", story, "2026-09-20T14:00:00Z"),
        said(5, "assistant", "Хороший день.", "2026-09-20T14:01:00Z"),
        said(6, "user", story, "2026-09-20T19:00:00Z"),
        said(7, "assistant", "Записала прогулку.", "2026-09-20T19:01:00Z"),
    ]
    whole, left, right = (len(_text_of(messages)) for messages in (talked, talked[:4], talked[4:]))
    asked = request("person", KINDS.values(), MANY, ranges=True, days="")
    listed = len(_list_of(asked))
    assert max(left, right) < listed < whole
    # A ceiling the first half does not pass under with the whole list.
    door = Weighing((len(asked) + left) // 2 - 500)
    told = Told()

    with pytest.raises(chain.GroupInParts) as raised:
        await _in_parts(
            _backend(monkeypatch, door),
            "person",
            MANY,
            messages=talked,
            may_part=True,
            **told.all,
        )

    assert raised.value.parts == in_two("person", KINDS.values(), MANY)
    # Weighed twice -- the whole talk, then its first half -- and nothing passed the door.
    assert len(door.bodies) == 2 and all(weight > door.ceiling for weight in door.weights)
    assert [ids for ids, _heavy in told.split] == [_ids(talked)] and told.done == []


class Shrinking:
    """The client of a door whose ceiling falls after its first answer: the first request passes
    and is answered with words that are no answer; asked again, the very same request is too
    heavy. (A ceiling changed in the middle of the repeats -- nothing else gives such a door.)"""

    def __init__(self, low: int):
        self.low, self.bodies = low, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **body):
        self.bodies.append(body)
        _not_without_end(self.bodies)
        asked, talk = (message["content"] for message in body["messages"])
        weight = by_the_characters(asked, talk)
        if len(self.bodies) > 1 and weight > self.low:
            raise DoorAnswer(
                400,
                f"The input token count ({weight}) exceeds the maximum number of tokens "
                f"allowed ({self.low}).",
            )
        answer = WORDS if len(self.bodies) == 1 else NO_RECORDS
        message = SimpleNamespace(content=answer, tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None
        )


@pytest.mark.asyncio
async def test_a_group_that_was_answered_in_this_very_question_is_narrowed_and_not_parted(
    monkeypatch, pauses
):
    # The model answered -- with words that could not be used -- and the repeat of the same
    # request came back too heavy. The group has reached the model: it is not parted any more,
    # its list is narrowed, and the answer that was not taken stays with whoever keeps them.
    whole = _the_request_of_the_person()
    door = Shrinking(by_the_characters(whole, THE_TALK.text) - 1500)
    kept = []

    answered = await _asked_about(
        _backend(monkeypatch, door), "person", BESIDE, may_part=True, unread=kept
    )

    assert answered.not_shown > 0 and answered.text == NO_RECORDS
    assert [(item.text, item.why) for item in kept] == [(WORDS, NOT_THE_FORM)]
    asked = [body["messages"][0]["content"] for body in door.bodies]
    assert asked[0] == asked[1] == whole and "Список неполный" in asked[2] and len(asked) == 3


@pytest.mark.asyncio
async def test_without_a_keeper_of_the_answers_the_question_cannot_tell_and_parts_the_group(
    monkeypatch, pauses
):
    # Whoever asks without keeping the answers that were not taken leaves the question no way to
    # know of them. The spill always keeps them (`asked_in_parts`).
    door = Shrinking(by_the_characters(_the_request_of_the_person(), THE_TALK.text) - 1500)

    with pytest.raises(chain.GroupInParts):
        await _asked_about(_backend(monkeypatch, door), "person", BESIDE, may_part=True)


@pytest.mark.asyncio
async def test_answers_not_taken_before_this_question_do_not_keep_the_group_from_parting(
    monkeypatch, pauses
):
    # The keeper may hold what earlier questions left: only an answer of this question says
    # that this question has reached the model.
    earlier = chain.Unread(text="Не буду.", why=NOT_THE_FORM)
    kept = [earlier]
    door = Weighing(by_the_characters(_the_request_of_the_person(), THE_TALK.text) - 1500)

    with pytest.raises(chain.GroupInParts):
        await _asked_about(
            _backend(monkeypatch, door), "person", BESIDE, may_part=True, unread=kept
        )

    assert kept == [earlier] and len(door.bodies) == 1
