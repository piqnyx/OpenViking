# piqnyx: what a spill of mini extractions brought, laid as a file to read (TZ-mini 3.2).
# SPDX-License-Identifier: AGPL-3.0
"""Until the records of a spill are written into memory, what the spill brought is laid as one
file in the folder of the archive: for every group what was asked as it went, what the model
answered as it came, the records that passed the normalizer and its notes, the messages left out
and the words a chain fell with; the kinds left out of the spill and the names of the sides. The
talk is the same for the groups, so it lies in the file once and the parts name it by its number.

`text_of` is a plain function of what the spill brought -- one spill, one text. `lay` writes it
with Viking's storage; a file that could not be written is an error, for as long as that file is
all an extraction leaves.

Here the spills are put together by hand and the file is written by Viking's own storage over a
folder of the test; what a real spill gives is told in `test_piqnyx_mini_spill.py`.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

# `openviking.session` as the first import of the package fails on a circular import (PIQNYX.md).
from openviking import AsyncOpenViking  # noqa: F401
from openviking.message import Message, TextPart
from openviking.server.identity import RequestContext, Role
from openviking.session.memory import piqnyx_mini_dump as dump
from openviking.session.memory.piqnyx_mini_chain import Answer, Part, Unread
from openviking.session.memory.piqnyx_mini_normalizer import Note, Record
from openviking.session.memory.piqnyx_mini_spill import Chain, Spill
from openviking.storage.viking_fs import VikingFS
from openviking.utils.agfs_utils import RagfsBindingConfig, create_agfs_client
from openviking_cli.session.user_id import UserIdentifier
from openviking_cli.utils.config.agfs_config import AGFSConfig

ACCOUNT, USER = "home", "vit"
CTX = RequestContext(user=UserIdentifier(ACCOUNT, USER), role=Role.USER)
FOLDER = f"viking://user/{USER}/sessions/s1/history/archive_001"


def said(number: int) -> Message:
    return Message(id=f"m{number}", role="user", parts=[TextPart("слова")], created_at=None)


PAGE = Record(
    kind="diary",
    intent="new",
    address="life/days/diary/2026/09/20.md",
    exists=True,
    content="",
    ranges="0-1",
    doubt="values",
    fields={"content": "Был у моря.", "mood": 3},
)
THE_NAME = Record(
    kind="profile",
    intent="add",
    address="profile.md",
    exists=False,
    content="",
    fields={"name": "Вит"},
)
MENDED = Note(rule="new_on_live", index=0, was="life/days/diary/2026/09/20.md")
DROPPED = Note(rule="no_place", index=1, dropped=True, was="nowhere/x.md")
WHOLE = "Переписка, время: неизвестно\n\n[0][user][user]: слова"
LEFT = "Переписка: левая половина"
RIGHT = "Переписка: правая половина"


def answer(asked, talk, text, records=(), notes=(), model=""):
    return Answer(
        text=text, records=list(records), notes=list(notes), asked=asked, talk=talk, model=model
    )


SPILT = Spill(
    chains={
        "life": Chain(
            group="life",
            parts=[
                Part(
                    [said(0), said(1)],
                    answer("Запрос life", LEFT, "ответ 1", [PAGE], [MENDED], model="the-model"),
                ),
                Part([said(3)], answer("Запрос life", RIGHT, "ответ 2", [], [DROPPED])),
            ],
            refused=[("m2", "The request was blocked by the content policy.")],
            unread=[
                Unread(text="Не буду.", why="not the form", messages=("m0", "m1", "m2", "m3")),
                Unread(
                    text='{"records": [{"kind"',
                    why="cut at the limit",
                    messages=("m2",),
                    model="a-lesser-model",
                ),
            ],
        ),
        "person": Chain(
            group="person",
            refused=[("m0", "отказ"), ("m1", "отказ"), ("m2", "отказ")],
            fell="4 messages refused in one run (cap 3), the last m3: отказ",
        ),
        "profile": Chain(
            group="profile",
            parts=[
                Part(
                    [said(0), said(1), said(2), said(3)],
                    answer("Запрос профиля", WHOLE, "о", [THE_NAME]),
                )
            ],
        ),
        "soul": Chain(
            group="soul",
            parts=[
                Part(
                    [said(0), said(1), said(2), said(3)],
                    answer("Запрос души", WHOLE, '{"records": []}'),
                )
            ],
        ),
    },
    left_out={"tools": "the kind 'tools' has none of the forms of a path the templates have"},
    user="Вит",
    assistant="",
    first=("identity", "profile"),
)


def laid(spilt=SPILT):
    return json.loads(dump.text_of(spilt))


def test_the_file_tells_the_names_the_first_wave_and_the_kinds_left_out():
    told = laid()

    assert list(told) == ["names", "first", "left_out", "talks", "groups"]
    assert told["names"] == {"user": "Вит", "assistant": ""}
    assert told["first"] == ["identity", "profile"]
    assert told["left_out"] == dict(SPILT.left_out)
    assert list(told["groups"]) == ["life", "person", "profile", "soul"]


def test_a_part_tells_what_was_asked_what_came_and_what_passed():
    first, second = laid()["groups"]["life"]["parts"]

    assert list(first) == [
        "messages",
        "talk",
        "model",
        "not_shown",
        "asked",
        "answer",
        "records",
        "notes",
    ]
    assert (first["messages"], first["asked"], first["answer"]) == (
        ["m0", "m1"],
        "Запрос life",
        "ответ 1",
    )
    assert first["records"] == [
        {
            "kind": "diary",
            "intent": "new",
            "address": "life/days/diary/2026/09/20.md",
            "exists": True,
            "content": "",
            "ranges": "0-1",
            "doubt": "values",
            "fields": {"content": "Был у моря.", "mood": 3},
        }
    ]
    assert first["notes"] == [
        {
            "rule": "new_on_live",
            "index": 0,
            "dropped": False,
            "no_rule": False,
            "was": "life/days/diary/2026/09/20.md",
            "now": "",
        }
    ]
    assert (second["messages"], second["answer"], second["records"]) == (["m3"], "ответ 2", [])
    assert [(note["rule"], note["dropped"]) for note in second["notes"]] == [("no_place", True)]


def test_the_name_of_a_side_is_among_the_records_as_it_passed():
    (part,) = laid()["groups"]["profile"]["parts"]

    assert [
        (record["intent"], record["address"], record["fields"]) for record in part["records"]
    ] == [("add", "profile.md", {"name": "Вит"})]


def test_a_talk_lies_in_the_file_once_and_the_parts_name_it_by_its_number():
    told = laid()

    # In the order the parts come: the halves of the chain that was cut, then the whole talk.
    assert told["talks"] == [LEFT, RIGHT, WHOLE]
    assert [part["talk"] for part in told["groups"]["life"]["parts"]] == [0, 1]
    assert [part["talk"] for part in told["groups"]["profile"]["parts"]] == [2]
    assert [part["talk"] for part in told["groups"]["soul"]["parts"]] == [2]
    assert dump.text_of(SPILT).count(WHOLE.split("\n")[0]) == 1


def test_the_messages_left_out_and_the_fall_of_a_chain_are_told():
    groups = laid()["groups"]

    assert groups["life"]["refused"] == [
        {"message": "m2", "reason": "The request was blocked by the content policy."}
    ]
    assert groups["life"]["fell"] == "" and groups["soul"]["refused"] == []
    assert groups["person"] == {
        "kinds": [],
        "fell": "4 messages refused in one run (cap 3), the last m3: отказ",
        "refused": [
            {"message": "m0", "reason": "отказ"},
            {"message": "m1", "reason": "отказ"},
            {"message": "m2", "reason": "отказ"},
        ],
        "unread": [],
        "parts": [],
    }


def test_the_answers_that_were_not_taken_are_told_whole():
    groups = laid()["groups"]

    # What the model said, why it was not taken, and of which messages it was asked.
    assert groups["life"]["unread"] == [
        {
            "messages": ["m0", "m1", "m2", "m3"],
            "why": "not the form",
            "model": "",
            "answer": "Не буду.",
        },
        {
            "messages": ["m2"],
            "why": "cut at the limit",
            "model": "a-lesser-model",
            "answer": '{"records": [{"kind"',
        },
    ]
    assert groups["soul"]["unread"] == []


def test_a_part_tells_which_model_answered_it():
    parts = laid()["groups"]["life"]["parts"]

    # The model the answer named -- not the one that was asked for; «» when it named none.
    assert [part["model"] for part in parts] == ["the-model", ""]


def test_a_group_tells_the_kinds_it_was_asked_about():
    # A group asked in parts of its kinds is told of part by part (TZ-mini 5.4.20).
    part = Chain(group="life[activities,diary]", kinds=("activities", "diary"))
    told = json.loads(dump.text_of(Spill(chains={part.group: part})))

    assert told["groups"]["life[activities,diary]"]["kinds"] == ["activities", "diary"]
    assert list(told["groups"]["life[activities,diary]"])[0] == "kinds"


def test_a_part_tells_how_many_files_its_request_did_not_show():
    # TZ-mini 5.4.20: a list that does not fit the request shows a part of the files.
    narrowed = Part([said(0)], replace(answer("Запрос", WHOLE, "о"), not_shown=1240))
    spilt = Spill(chains={"life": Chain(group="life", parts=[narrowed])})

    assert [part["not_shown"] for part in laid()["groups"]["life"]["parts"]] == [0, 0]
    assert json.loads(dump.text_of(spilt))["groups"]["life"]["parts"][0]["not_shown"] == 1240


def test_the_text_is_json_a_human_can_read_and_the_same_every_time():
    text = dump.text_of(SPILT)

    assert json.loads(text) == laid()
    assert "Был у моря." in text and "\\u" not in text
    assert text.startswith('{\n "names": {')
    assert dump.text_of(SPILT) == text


def test_a_spill_that_brought_nothing_is_told_so():
    assert laid(Spill()) == {
        "names": {"user": "", "assistant": ""},
        "first": [],
        "left_out": {},
        "talks": [],
        "groups": {},
    }


@pytest.fixture
def files(tmp_path):
    """Viking's storage over a folder of the test."""
    agfs = create_agfs_client(
        RagfsBindingConfig(agfs=AGFSConfig(path=str(tmp_path / "data"), backend="local"))
    )
    return VikingFS(agfs=agfs)


@pytest.mark.parametrize("folder", [FOLDER, FOLDER + "/"])
async def test_the_file_is_laid_in_the_folder_it_is_told(files, folder):
    uri = await dump.lay(SPILT, folder, files, CTX)

    assert uri == f"{FOLDER}/mini_extraction.json"
    assert await files.read_file(uri, ctx=CTX) == dump.text_of(SPILT)


class _Refusing:
    """A storage that cannot write, and writes down what it was asked to."""

    def __init__(self):
        self.asked = []

    async def write_file(self, **how):
        self.asked.append(how)
        raise OSError("the disk is full")


async def test_a_file_that_could_not_be_laid_is_an_error():
    storage = _Refusing()
    with pytest.raises(OSError, match="the disk is full"):
        await dump.lay(SPILT, FOLDER, storage, CTX)

    assert storage.asked == [
        {"uri": f"{FOLDER}/mini_extraction.json", "content": dump.text_of(SPILT), "ctx": CTX}
    ]
