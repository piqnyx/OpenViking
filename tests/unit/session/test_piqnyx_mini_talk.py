# piqnyx: the talk as a mini extraction reads it, made of the messages of the session (TZ-mini 4.1).
# SPDX-License-Identifier: AGPL-3.0
"""Every request of a spill carries the same talk: a head with the time of the talk, the messages
with their numbers, and a line wherever a new day begins. The records of the model point back at
the messages by those numbers, so the numbers are Viking's own -- the place of a message in the
list of the extraction, where a long message is cut into several.

The head is not Viking's: the days of the week and the hint about words of time were taken from it,
its closing instruction was not; the text was measured on probes (TZ-mini 4.1 has it word for word).

The messages here are real ones and go through Viking's own cutting (`ExtractContext`) before the
talk is made of them, as they will in a spill.
"""

from __future__ import annotations

from typing import List, Optional

import pytest

# `openviking.session` as the first import of the package fails on a circular import (PIQNYX.md).
from openviking import AsyncOpenViking  # noqa: F401
from openviking.message import Message, TextPart, ToolPart
from openviking.session.memory.memory_updater import ExtractContext
from openviking.session.memory.piqnyx_mini_talk import HINT, Talk, talk_of

HINT_AS_DECIDED = (
    "Слова о времени («вчера», «на следующей неделе», «в четверг») отсчитывай от дня сообщения, в "
    "котором они сказаны, а не от сегодняшнего дня. В записи пиши не эти слова, а дату, месяц или "
    "год — настолько точно, насколько это следует из переписки."
)


def said(
    number: int, role: str, text: Optional[str], at: Optional[str], peer: Optional[str] = None
) -> Message:
    """A message of a session; without a text -- a call of a tool, which the talk does not show."""
    parts = [TextPart(text)] if text is not None else [ToolPart(tool_name="weather")]
    return Message(id=f"m{number}", role=role, parts=parts, peer_id=peer, created_at=at)


def talk(*messages: Message) -> Talk:
    return talk_of(ExtractContext(list(messages)).messages)


def lines(made: Talk) -> List[str]:
    return made.text.split("\n")


def test_the_hint_about_words_of_time_is_the_one_that_was_measured():
    assert HINT == HINT_AS_DECIDED


def test_a_talk_of_one_day():
    made = talk(
        said(0, "user", "Привет", "2026-11-18T17:08:00Z"),
        said(1, "assistant", "Здравствуй", "2026-11-18T17:20:41Z"),
    )

    assert lines(made) == [
        "Переписка, время: 2026-11-18 17:08 (среда) - 2026-11-18 17:20 (среда)",
        HINT_AS_DECIDED,
        "",
        "[0][user][user]: Привет",
        "[1][assistant][assistant]: Здравствуй",
    ]
    assert made.days == ("2026-11-18", "2026-11-18")
    assert made.first_day == "2026-11-18"
    assert made.table == "Дни переписки: 2026-11-18, среда — сообщения 0–1."


def test_a_new_day_is_told_by_a_line_before_its_first_message():
    made = talk(
        said(0, "user", "Спокойной ночи", "2026-11-18T23:50:00Z"),
        said(1, "assistant", "И тебе", "2026-11-18T23:51:00Z"),
        said(2, "user", "Доброе утро", "2026-11-19T05:00:00Z"),
        said(3, "assistant", "Доброе", "2026-11-19T05:01:00Z"),
        said(4, "user", "Уже суббота", "2026-11-21T09:00:00Z"),
    )

    assert lines(made) == [
        "Переписка, время: 2026-11-18 23:50 (среда) - 2026-11-21 09:00 (суббота)",
        HINT_AS_DECIDED,
        "",
        "[0][user][user]: Спокойной ночи",
        "[1][assistant][assistant]: И тебе",
        "--- 2026-11-19, четверг ---",
        "[2][user][user]: Доброе утро",
        "[3][assistant][assistant]: Доброе",
        "--- 2026-11-21, суббота ---",
        "[4][user][user]: Уже суббота",
    ]
    assert made.days == ("2026-11-18", "2026-11-18", "2026-11-19", "2026-11-19", "2026-11-21")
    assert made.table == (
        "Дни переписки: 2026-11-18, среда — сообщения 0–1; 2026-11-19, четверг — сообщения 2–3; "
        "2026-11-21, суббота — сообщения 4–4."
    )


def test_a_message_without_a_text_takes_a_number_and_no_line():
    # A call of a tool: the model does not see it, but the next message keeps its own number. The
    # line of a new day waits for the first message the model does see.
    made = talk(
        said(0, "user", "Какая завтра погода?", "2026-11-18T23:50:00Z"),
        said(1, "assistant", None, "2026-11-19T00:01:00Z"),
        said(2, "assistant", "Завтра дождь", "2026-11-19T00:02:00Z"),
    )

    assert lines(made)[3:] == [
        "[0][user][user]: Какая завтра погода?",
        "--- 2026-11-19, четверг ---",
        "[2][assistant][assistant]: Завтра дождь",
    ]
    assert made.days == ("2026-11-18", "2026-11-19", "2026-11-19")
    assert made.table == (
        "Дни переписки: 2026-11-18, среда — сообщения 0–0; 2026-11-19, четверг — сообщения 2–2."
    )
    assert (
        lines(made)[0] == "Переписка, время: 2026-11-18 23:50 (среда) - 2026-11-19 00:02 (четверг)"
    )


def test_the_numbers_are_those_of_the_list_viking_cuts_long_messages_into():
    # Viking cuts a long message at the ends of its sentences, into pieces of a hundred letters and
    # more; a piece begins with the blank that followed the full stop before it.
    first = (
        "Первое предложение, в котором заведомо больше ста знаков, "
        "чтобы резка Викинга закрыла его как отдельный кусок."
    )
    second = (
        "Второе предложение тоже заведомо длиннее ста знаков, "
        "и потому оно становится отдельным сообщением со своим номером."
    )
    assert len(first) > 100 and len(second) > 100

    made = talk(
        said(0, "user", f"{first} {first} {second}", "2026-11-18T10:00:00Z"),
        said(1, "assistant", "Понял", "2026-11-18T10:01:00Z"),
    )

    assert lines(made)[3:] == [
        f"[0][user][user]: {first}",
        f"[1][user][user]:  {first}",
        f"[2][user][user]:  {second}",
        "[3][assistant][assistant]: Понял",
    ]
    assert made.days == ("2026-11-18",) * 4
    assert made.table == "Дни переписки: 2026-11-18, среда — сообщения 0–3."


def test_who_speaks_is_the_peer_where_the_message_has_one():
    made = talk(said(0, "user", "Это Саша", "2026-11-18T10:00:00Z", peer="sasha"))

    assert lines(made)[3] == "[0][user][sasha]: Это Саша"


def test_the_parts_of_a_message_stand_on_lines_of_their_own():
    message = Message(
        id="m0",
        role="user",
        parts=[TextPart("Раз"), ToolPart(tool_name="weather"), TextPart(""), TextPart("Два")],
        created_at="2026-11-18T10:00:00Z",
    )

    assert lines(talk(message))[3:] == ["[0][user][user]: Раз", "Два"]


def test_the_day_of_a_message_is_the_date_its_time_is_written_with():
    # As Viking reads it: no moving between time zones.
    made = talk(
        said(0, "user", "Поздний вечер по Гринвичу", "2026-11-18T21:30:00+00:00"),
        said(1, "user", "Половина второго ночи в Тбилиси", "2026-11-19T01:30:00+04:00"),
    )

    assert made.days == ("2026-11-18", "2026-11-19")
    assert (
        lines(made)[0] == "Переписка, время: 2026-11-18 21:30 (среда) - 2026-11-19 01:30 (четверг)"
    )


@pytest.mark.parametrize(
    "day, name",
    [
        ("2026-11-16", "понедельник"),
        ("2026-11-17", "вторник"),
        ("2026-11-18", "среда"),
        ("2026-11-19", "четверг"),
        ("2026-11-20", "пятница"),
        ("2026-11-21", "суббота"),
        ("2026-11-22", "воскресенье"),
    ],
)
def test_the_days_of_the_week(day, name):
    made = talk(said(0, "user", "Привет", f"{day}T12:00:00Z"))

    assert lines(made)[0] == f"Переписка, время: {day} 12:00 ({name}) - {day} 12:00 ({name})"
    assert made.table == f"Дни переписки: {day}, {name} — сообщения 0–0."


def test_a_message_without_a_time_has_no_day_and_changes_none():
    made = talk(
        said(0, "user", "Первое", "2026-11-18T10:00:00Z"),
        said(1, "assistant", "Без времени", None),
        said(2, "user", "Того же дня", "2026-11-18T10:05:00Z"),
        said(3, "assistant", "Без времени, а день уже другой", None),
        said(4, "user", "Другого дня", "2026-11-19T10:00:00Z"),
    )

    assert lines(made)[3:] == [
        "[0][user][user]: Первое",
        "[1][assistant][assistant]: Без времени",
        "[2][user][user]: Того же дня",
        "[3][assistant][assistant]: Без времени, а день уже другой",
        "--- 2026-11-19, четверг ---",
        "[4][user][user]: Другого дня",
    ]
    assert made.days == ("2026-11-18", "", "2026-11-18", "", "2026-11-19")
    assert made.first_day == "2026-11-18"
    assert made.table == (
        "Дни переписки: 2026-11-18, среда — сообщения 0–2; 2026-11-19, четверг — сообщения 4–4."
    )


def test_the_first_day_is_that_of_the_first_message_that_has_a_time():
    made = talk(
        said(0, "assistant", "Без времени", None),
        said(1, "assistant", None, "2026-11-18T10:00:00Z"),
        said(2, "user", "Привет", "2026-11-19T10:00:00Z"),
    )

    assert made.first_day == "2026-11-18"
    assert (
        lines(made)[0] == "Переписка, время: 2026-11-18 10:00 (среда) - 2026-11-19 10:00 (четверг)"
    )
    # The head tells of the 18th: the first message with a time that the model sees is of another
    # day, and a line says so.
    assert lines(made)[3:] == [
        "[0][assistant][assistant]: Без времени",
        "--- 2026-11-19, четверг ---",
        "[2][user][user]: Привет",
    ]
    assert made.table == "Дни переписки: 2026-11-19, четверг — сообщения 2–2."


@pytest.mark.parametrize("messages", [[], [said(0, "user", "Привет", None)]])
def test_a_talk_nobody_knows_the_time_of(messages):
    made = talk(*messages)

    assert lines(made)[:3] == ["Переписка, время: неизвестно", HINT_AS_DECIDED, ""]
    assert lines(made)[3:] == (["[0][user][user]: Привет"] if messages else [""])
    assert made.days == ("",) * len(messages)
    assert made.first_day == ""
    assert made.table == ""
