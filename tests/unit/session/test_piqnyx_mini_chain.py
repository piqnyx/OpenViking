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
goes up at once. Cutting the talk and running the groups together are other steps and are not
here.

The seam: the real OpenAI backend over a stand client of the door, the real normalizer, the real
wait until cured with a clock that passes no time. The body is held to the body the probes were
measured with: the model, the level of thinking the settings give, and the two messages.
"""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace

import pytest

from openviking.models.vlm.backends.openai_vlm import OpenAIVLM
from openviking.models.vlm.base import VLMResponse
from openviking.session import session as session_module
from openviking.session.memory import piqnyx_mini_chain as chain
from openviking.session.memory.piqnyx_mini_normalizer import (
    LISTED,
    NAME,
    Kind,
    Shown,
    normalize,
)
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
