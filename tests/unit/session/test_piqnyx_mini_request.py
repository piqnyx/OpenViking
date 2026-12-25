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
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pytest

# `openviking.session` as the first import of the package fails on a circular import (PIQNYX.md).
from openviking import AsyncOpenViking  # noqa: F401
from openviking.session.memory.dataclass import MemoryTypeSchema
from openviking.session.memory.memory_type_registry import MemoryTypeRegistry
from openviking.session.memory.piqnyx_mini_request import own_request

SAMPLES = Path(__file__).parent / "fixtures" / "piqnyx_mini_request"
OWN = sorted(
    path.stem
    for path in (SAMPLES / "expected").glob("*.txt")
    if path.stem.split("__")[0] in ("profile", "identity", "soul")
)


def _kinds() -> Dict[str, MemoryTypeSchema]:
    """The small templates, as Viking's loader gives them."""
    registry = MemoryTypeRegistry(load_schemas=False)
    assert registry.load_from_directory(str(SAMPLES / "templates")) == 7
    return {schema.memory_type: schema for schema in registry.list_all(include_disabled=True)}


def _file(memory: str, kind: str) -> Optional[str]:
    """What is seen of the one file of a kind: its text without the hidden block, or None."""
    path = SAMPLES / "memory" / memory / f"{kind}.md"
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8").split("<!-- MEMORY_FIELDS")[0].strip()


def _asked(kind: str, memory: str = "full", **how) -> str:
    kinds = _kinds()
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
    every_other = ["- diary", "- events", "- goals", "- identity", "- soul", "- values"]
    assert _others(_asked("profile")) == every_other
    assert _others(_asked("identity")) == ["- values", "- diary", "- soul"]
    assert _others(_asked("soul")) is None
    assert _asked("soul").endswith('"content": "…"}\n]}')


def test_a_line_of_another_kind_is_the_first_sentence_of_what_its_template_says():
    # Without the block of common rules, the line about the language and the names of kinds in
    # brackets.
    lines = _asked("profile").split("\nДругие виды памяти:\n")[1].splitlines()

    assert lines == [
        "- diary — Дневник дня без точки в конце",
        "- events — Событие с датой.",
        "- goals — Цели человека (не мечты): к чему он идёт?",
        "- identity — Образ ассистента: кто он и как выглядит.",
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
    kinds = _kinds()
    by_name = sorted(kinds.values(), key=lambda schema: schema.memory_type)
    measured = (SAMPLES / "expected" / "profile__full__plain.txt").read_text(encoding="utf-8")

    for every in (by_name, reversed(by_name), iter(by_name)):
        assert own_request(kinds["profile"], every, _file("full", "profile")) == measured


@pytest.mark.parametrize("kind", ["values", "diary", "events"])
def test_a_kind_that_is_not_of_one_file_with_a_request_of_its_own_is_refused(kind):
    # Only a kind of one file with its own text was measured so: anything else is told aloud.
    kinds = _kinds()

    with pytest.raises(ValueError, match=f"the kind '{kind}'"):
        own_request(kinds[kind], kinds.values(), None)


def test_each_half_of_that_is_needed():
    kinds = _kinds()
    many_files = kinds["values"].model_copy(update={"piqnyx_extract_prompt": "Вот файл: {file}"})
    no_text = kinds["soul"].model_copy(update={"piqnyx_extract_prompt": ""})

    with pytest.raises(ValueError, match="the kind 'values'"):
        own_request(many_files, [*kinds.values()], None)
    with pytest.raises(ValueError, match="the kind 'soul'"):
        own_request(no_text, [*kinds.values()], None)
