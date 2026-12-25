# piqnyx: the text of the request of a mini extraction, made from the templates (TZ-mini 5.5).
# SPDX-License-Identifier: AGPL-3.0
"""The text of the request of a mini extraction.

A mini extraction asks the model about one group of kinds of memory. What the request says is made
of the templates of the kinds and of what memory holds -- nothing of it is written for one talk or
one person. Every line here was measured on probes with a builder outside Viking; the tests hold
this code to that builder's text to the letter, so a word is changed here only with a measurement.

Pure functions: the kinds are what Viking's loader gives, and what memory holds is handed in by the
caller. No storage and no model.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Sequence

from openviking.session.memory.dataclass import MemoryTypeSchema
from openviking.session.memory.piqnyx_mini_groups import group_of, place_of

# What a record holds: one rule for every kind.
CONTENT_RULE = (
    "content — только то, что принесла переписка, по-русски; не пересказывай того, что уже есть в "
    "файле. Не добавляй от себя: ни пояснений, ни догадок, ни своих знаний — только то, что есть в "
    "переписке. Слова человека не смягчай."
)
NO_FILE_YET = "(файла пока нет)"
_RANGES_RULE = (
    "ranges — номера сообщений, откуда взято, например 12-15 или 3,7; ставь их у каждой записи."
)
_RANGES_IN_THE_SAMPLE = ', "ranges": "12-15"'

# What of a kind's description the request does not show: the block of rules common to all kinds
# (the request has lines of its own instead), the line about the language, and the names of kinds
# in brackets -- the descriptions draw their borders through kinds this request may not show.
_COMMON_RULES = "# Общие правила"
_LANGUAGE_LINE = "Содержимое записи пиши по-русски"
_KINDS_IN_BRACKETS = re.compile(r"\s*\((?:[a-z_]+(?:,\s*)?)+\)")
_FIRST_SENTENCE = re.compile(r"(.+?[.!?])(\s|$)")


def own_request(
    schema: MemoryTypeSchema,
    every: Iterable[MemoryTypeSchema],
    whole: Optional[str],
    ranges: bool = False,
) -> str:
    """The request of a kind of one file whose template has a text of its own (`extract_prompt`).

    The template's text stands in place of the common request, with the kind's file put in where
    the text says `{file}`: `whole` is what is seen of that file, None when there is no file yet.
    `every` are all the kinds of the extraction, this one among them. `ranges` asks for the numbers
    of the messages with every record.

    Raises `ValueError` for a kind that has no such text or is not of one file: nothing else was
    measured with a request of its own.
    """
    kind = place_of(schema)
    if not kind.file or not schema.piqnyx_extract_prompt:
        raise ValueError(
            f"the kind {kind.name!r} is not a kind of one file with a request of its own"
        )
    file = NO_FILE_YET if whole is None else whole
    lines = [schema.piqnyx_extract_prompt.replace("{file}", file), ""]
    if ranges:
        lines.append(_RANGES_RULE)
    lines += [
        CONTENT_RULE,
        "",
        "Ответ — только JSON, без текста до и после:",
        '{"records": [',
        f' {{"kind": "{kind.name}", "intent": "add", "target": "{kind.file}"'
        f'{_RANGES_IN_THE_SAMPLE if ranges else ""}, "content": "…"}}',
        "]}",
    ]
    others = _others([schema], every)
    if others:
        lines += ["", "Другие виды памяти:"]
        lines += [
            f"- {other.memory_type} — {_first_sentence(other.description)}" for other in others
        ]
    return "\n".join(lines)


def _others(
    own: Sequence[MemoryTypeSchema], every: Iterable[MemoryTypeSchema]
) -> List[MemoryTypeSchema]:
    """The kinds of other groups a request names at its end, as the templates of its group say.

    `neighbours` of a template: «all» -- every kind of the other groups, by name; a list -- those
    of it that are kinds of other groups, once each, in its order; «none» -- nobody. One «all» in
    the group is enough for all.
    """
    by_name = {schema.memory_type: schema for schema in every}
    groups = {name: group_of(place_of(schema)) for name, schema in by_name.items()}
    group = groups[own[0].memory_type]
    modes = [schema.piqnyx_neighbours for schema in own]
    if any(mode == "all" for mode in modes):
        names = sorted(by_name)
    else:
        names = list(
            dict.fromkeys(name for mode in modes if isinstance(mode, list) for name in mode)
        )
    return [by_name[name] for name in names if name in by_name and groups[name] != group]


def _description(text: str) -> str:
    """What the request shows of a kind's description."""
    lines = text.split(_COMMON_RULES)[0].strip().splitlines()
    shown = "\n".join(line for line in lines if not line.startswith(_LANGUAGE_LINE)).strip()
    return _KINDS_IN_BRACKETS.sub("", shown)


def _first_sentence(text: str) -> str:
    """The first sentence of what the request shows of a description, in one line."""
    shown = " ".join(_description(text).split())
    found = _FIRST_SENTENCE.match(shown)
    return found.group(1) if found else shown
