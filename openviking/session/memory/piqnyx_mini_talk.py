# piqnyx: the talk as a mini extraction reads it, made of the messages of the session (TZ-mini 4.1).
# SPDX-License-Identifier: AGPL-3.0
"""The talk as a mini extraction reads it.

Every request of a spill carries the same talk as its second message: a head with the time of the
talk, the messages with their numbers, and a line wherever a new day begins. `talk_of` makes it of
the messages of the extraction -- the list Viking itself numbers the messages by, with a long
message cut into several (`ExtractContext.messages`) -- so a record's `ranges` mean the same to the
model, to the normalizer and to Viking.

A message is shown as Viking shows it: its texts, no call of a tool; a message with no text gives
no line and keeps its number. The head is ours and was measured on probes: the days of the week
and the hint about words of time come from Viking's head, its closing instruction does not.

A pure function: no storage, no model. Beside the text it gives what the code needs of the same
messages -- the day of every number for the normalizer, and the table of the days for the request
of a group that keeps one file a day.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Sequence, Tuple

from openviking.message import Message
from openviking.utils.time_utils import parse_iso_datetime

WEEKDAYS = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")
HINT = (
    "Слова о времени («вчера», «на следующей неделе», «в четверг») отсчитывай от дня сообщения, в "
    "котором они сказаны, а не от сегодняшнего дня. В записи пиши не эти слова, а дату, месяц или "
    "год — настолько точно, насколько это следует из переписки."
)
_DAY = "%Y-%m-%d"


@dataclass(frozen=True)
class Talk:
    """The talk of a spill and what the code needs of the same messages.

    `text` is the message every request of the spill carries. `days[n]` is the day («YYYY-MM-DD»)
    of the message numbered n, «» when it has no time; `first_day` the day of the first message
    that has one. `table` names the days of the talk with the numbers of their messages («Дни
    переписки: …»), «» when no shown message has a time.
    """

    text: str
    days: Tuple[str, ...]
    first_day: str
    table: str


def talk_of(messages: Sequence[Message]) -> Talk:
    """The talk made of the messages of an extraction, numbered by their place in the list."""
    moments = [_moment(message) for message in messages]
    days = tuple(moment.strftime(_DAY) if moment else "" for moment in moments)
    timed = [moment for moment in moments if moment]

    lines: List[str] = []
    spans: List[List] = []  # [day, the first shown number, the last one], a run of one day each
    told_day = timed[0].strftime(_DAY) if timed else ""  # the head tells the day the talk began
    for number, message in enumerate(messages):
        text = _text(message)
        if not text.strip():
            continue
        day = days[number]
        if day:
            if day != told_day:
                lines.append(f"--- {day}, {_weekday(moments[number])} ---")
                told_day = day
            if not spans or spans[-1][0] != day:
                spans.append([day, number, number])
            spans[-1][2] = number
        lines.append(f"[{number}][{message.role}][{message.peer_id or message.role}]: {text}")

    if timed:
        head = f"Переписка, время: {_told(timed[0])} - {_told(timed[-1])}"
    else:
        head = "Переписка, время: неизвестно"
    table = ""
    if spans:
        rows = (
            f"{day}, {WEEKDAYS[datetime.strptime(day, _DAY).weekday()]} — сообщения {first}–{last}"
            for day, first, last in spans
        )
        table = "Дни переписки: " + "; ".join(rows) + "."
    return Talk(
        text="\n".join([head, HINT, "", "\n".join(lines)]),
        days=days,
        first_day=timed[0].strftime(_DAY) if timed else "",
        table=table,
    )


def _text(message: Message) -> str:
    """What a message says, as Viking's extraction shows it: its texts, each on lines of its own."""
    return "\n".join(part.text for part in message.parts if getattr(part, "text", None))


def _moment(message: Message) -> Optional[datetime]:
    """The time of a message as it is written, in no other time zone -- Viking reads the day so."""
    return parse_iso_datetime(message.created_at) if message.created_at else None


def _weekday(moment: datetime) -> str:
    return WEEKDAYS[moment.weekday()]


def _told(moment: datetime) -> str:
    return f"{moment.strftime('%Y-%m-%d %H:%M')} ({_weekday(moment)})"
