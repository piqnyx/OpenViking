# piqnyx: what a spill of mini extractions is made of (TZ-mini 3.1.1, 3.3).
# SPDX-License-Identifier: AGPL-3.0
"""A spill asks every group of kinds about the talk, and before it asks it must know two things.

Which kinds it can ask about: a group is made by the shape of a kind's path, and a kind whose
path has a shape the groups do not know -- Viking's own `tools` and `skills` have one -- is left
out of the spill, with the reason, instead of bringing the whole spill down.

How to call the two sides of the talk: the name of the human stands in the field `name` of the
profile, the name of the assistant in that of its card (`identity`). A file that is not there, a
file without the field (the profile as it was kept before the field) and an empty field are «no
name»; a storage that failed is not -- taken for «no name» it would send the spill the way of the
first time without a word.

The chain of a group in a spill (`chain_of`) reads what memory holds for the group, asks the
group about the talk in the parts the door takes, and never lets its trouble out: a message the
door will not read is left out and told of, a chain that fell altogether -- more messages refused
than the content can explain, a piece nothing is left to cut of, a storage that failed, a fault
of ours -- comes back as a chain that fell, with the words of its error, and the other groups go
on (TZ-mini 7.1, 14.3). Only a cancel and «no one waits for the answer» go up.

The seam: Viking's own loader over the small templates of the samples and over the templates
Viking ships; Viking's storage over a folder of the test, the files as the storage keeps them;
the real OpenAI backend over a stand client of the door that answers by what it is asked.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from piqnyx_mini_samples import HELD, SAMPLES, templates

# `openviking.session` as the first import of the package fails on a circular import (PIQNYX.md).
from openviking import AsyncOpenViking  # noqa: F401
from openviking.message import Message, TextPart
from openviking.models.vlm.backends.openai_vlm import OpenAIVLM
from openviking.prompts.manager import PromptManager
from openviking.server.identity import RequestContext, Role
from openviking.session.memory import piqnyx_mini_spill as spill
from openviking.session.memory.memory_type_registry import MemoryTypeRegistry
from openviking.session.memory.memory_updater import ExtractContext
from openviking.session.memory.piqnyx_mini_groups import groups_of
from openviking.session.memory.piqnyx_mini_request import Held, request
from openviking.session.memory.piqnyx_mini_talk import talk_of
from openviking.session.memory.utils.memory_file_utils import MemoryFileUtils
from openviking.session.piqnyx_parts import RefusedBeyondMeasure
from openviking.storage.viking_fs import VikingFS
from openviking.utils.agfs_utils import RagfsBindingConfig, create_agfs_client
from openviking.utils.piqnyx_persistence import AnswerNoLongerWanted, answer_wanted_while
from openviking_cli.session.user_id import UserIdentifier
from openviking_cli.utils.config.agfs_config import AGFSConfig

ACCOUNT, USER = "home", "vit"
ROOT = f"viking://user/{USER}/memories"
CTX = RequestContext(user=UserIdentifier(ACCOUNT, USER), role=Role.USER)
OURS = templates()
KINDS = {name: kind for kinds in groups_of(OURS.values()).values() for name, kind in kinds.items()}
NOT_OURS = ("tools", "skills", "cases")
# What the request of the profile shows of the memory of the samples: the file whole.
HELD_PROFILE = Held(whole={"profile": "# Вит\n\n- живёт у моря\n- пьёт кофе по утрам"})


def _shipped():
    """The kinds Viking ships whose path the groups do not know, as its loader gives them."""
    registry = MemoryTypeRegistry(load_schemas=False)
    folder = Path(PromptManager._get_bundled_templates_dir()) / "memory"
    for name in NOT_OURS:
        registry.load_from_yaml(str(folder / f"{name}.yaml"))
    return {schema.memory_type: schema for schema in registry.list_all(include_disabled=True)}


def _file(text: str, kind: str, **fields) -> str:
    """A file of memory as the storage keeps it: the text, then the hidden block of its fields."""
    block = ",\n".join(
        f'  "{key}": {value}'
        for key, value in {**fields, "version": 1, "memory_type": f'"{kind}"'}.items()
    )
    return f"{text}\n\n<!-- MEMORY_FIELDS\n{{\n{block}\n}}\n-->"


@pytest.fixture
def storage(tmp_path):
    """Viking's storage over a folder of the test; `laid` puts the files of a user's memory in."""

    def over(**laid: str) -> VikingFS:
        data = tmp_path / "data"
        place = data / "viking" / ACCOUNT / "user" / USER / "memories"
        place.mkdir(parents=True, exist_ok=True)
        for name, raw in laid.items():
            (place / f"{name}.md").write_text(raw, encoding="utf-8")
        agfs = create_agfs_client(
            RagfsBindingConfig(agfs=AGFSConfig(path=str(data), backend="local"))
        )
        return VikingFS(agfs=agfs)

    return over


# --- the kinds a spill can ask about ---


def test_a_kind_whose_path_the_groups_do_not_know_is_left_out_with_the_reason():
    shipped = _shipped()
    given = [shipped["tools"], *OURS.values(), shipped["skills"], shipped["cases"]]

    taken, left_out = spill.known_to_the_groups(given)

    # The order is the one they were given in.
    assert [schema.memory_type for schema in taken] == list(OURS)
    assert list(left_out) == ["tools", "skills", "cases"]
    for name in NOT_OURS:
        assert (
            left_out[name]
            == f"the kind {name!r} has none of the forms of a path the templates have"
        )


def test_the_kinds_that_are_taken_make_groups_and_the_others_would_not():
    shipped = _shipped()
    given = [*OURS.values(), *shipped.values()]

    taken, _left_out = spill.known_to_the_groups(given)

    assert groups_of(taken) == groups_of(OURS.values())
    with pytest.raises(ValueError, match="has none of the forms of a path"):
        groups_of(given)


def test_a_kind_that_lies_outside_a_users_memory_is_left_out_too():
    elsewhere = OURS["values"].model_copy(
        update={"memory_type": "agent_notes", "directory": "viking://agent/{{ agent_space }}/notes"}
    )

    taken, left_out = spill.known_to_the_groups([OURS["values"], elsewhere])

    assert [schema.memory_type for schema in taken] == ["values"]
    assert list(left_out) == ["agent_notes"]
    assert "lies outside a user's memory" in left_out["agent_notes"]


def test_nothing_is_left_out_of_kinds_the_groups_know():
    assert spill.known_to_the_groups(OURS.values()) == (list(OURS.values()), {})
    assert spill.known_to_the_groups([]) == ([], {})


# --- the names of the two sides ---


def test_the_files_of_the_test_are_as_the_storage_keeps_them():
    read = MemoryFileUtils.read(_file("- живёт у моря", "profile", name='"Вит"'))

    assert (read.content, read.memory_type, read.extra_fields) == (
        "- живёт у моря",
        "profile",
        {"name": "Вит", "version": 1},
    )


async def test_the_names_of_the_sides_are_read_from_their_files(storage):
    files = storage(
        profile=_file("# Вит\n\n- живёт у моря", "profile", name='"Вит"'),
        identity=_file("# Эва\n\n- рыжая", "identity", name='"Эва"'),
    )

    assert await spill.names_of(KINDS, ROOT, files, CTX) == ("Вит", "Эва")
    assert await spill.names_of(KINDS, ROOT + "/", files, CTX) == ("Вит", "Эва")


@pytest.mark.parametrize(
    "fields",
    [
        {"name": '""'},
        {"name": '"  "'},
        {"name": "7"},
        {"name": "null"},
        {"name": '["Вит"]'},
        {},  # the profile as it was kept before the field: the name is a heading in the text
    ],
)
async def test_a_file_that_holds_no_name_gives_none(storage, fields):
    files = storage(
        profile=_file("# Вит\n\n- живёт у моря", "profile", **fields),
        identity=_file("- рыжая", "identity", name='"Эва"'),
    )

    assert await spill.names_of(KINDS, ROOT, files, CTX) == ("", "Эва")


async def test_a_file_that_is_not_there_gives_no_name(storage):
    only_the_card = storage(identity=_file("- рыжая", "identity", name='"Эва"'))

    assert await spill.names_of(KINDS, ROOT, only_the_card, CTX) == ("", "Эва")


async def test_an_empty_memory_gives_no_names(storage):
    assert await spill.names_of(KINDS, ROOT, storage(), CTX) == ("", "")


async def test_the_name_goes_without_the_blanks_at_its_edges(storage):
    files = storage(profile=_file("- живёт у моря", "profile", name='"  Вит \\n"'))

    assert await spill.names_of(KINDS, ROOT, files, CTX) == ("Вит", "")


class _Asked:
    """A storage that writes down what it is asked to read and answers by `read`."""

    def __init__(self, read):
        self.read = read
        self.asked = []

    async def read_file(self, uri, ctx=None):
        self.asked.append((uri, ctx))
        return self.read(uri)


async def test_a_side_whose_kind_is_not_among_the_kinds_has_no_name_and_no_file_is_read():
    files = _Asked(lambda uri: _file("- рыжая", "identity", name='"Эва"'))
    without_the_profile = {name: kind for name, kind in KINDS.items() if name != "profile"}

    assert await spill.names_of(without_the_profile, ROOT, files, CTX) == ("", "Эва")
    assert files.asked == [(f"{ROOT}/identity.md", CTX)]
    assert await spill.names_of({}, ROOT, files, CTX) == ("", "")
    assert len(files.asked) == 1


async def test_the_files_are_read_under_the_root_of_the_users_memory():
    files = _Asked(lambda uri: _file("x", "profile", name='"' + uri.rsplit("/", 1)[1] + '"'))

    assert await spill.names_of(KINDS, ROOT, files, CTX) == ("profile.md", "identity.md")
    assert files.asked == [(f"{ROOT}/profile.md", CTX), (f"{ROOT}/identity.md", CTX)]
    # A root given with a slash at its end is the same root.
    assert await spill.names_of(KINDS, ROOT + "/", files, CTX) == ("profile.md", "identity.md")
    assert files.asked[2:] == files.asked[:2]


async def test_a_kind_called_so_that_is_not_of_one_file_holds_no_name():
    # A name is read from the one file of a kind; a kind in a folder has no such file.
    files = _Asked(lambda uri: _file("- рыжая", "identity", name='"Эва"'))
    in_a_folder = {**KINDS, "profile": KINDS["values"]}

    assert await spill.names_of(in_a_folder, ROOT, files, CTX) == ("", "Эва")
    assert files.asked == [(f"{ROOT}/identity.md", CTX)]


async def test_a_storage_that_failed_is_not_a_memory_without_names():
    def broken(_uri):
        raise RuntimeError("the disk is gone")

    with pytest.raises(RuntimeError, match="the disk is gone"):
        await spill.names_of(KINDS, ROOT, _Asked(broken), CTX)


# --- the chain of a group in a spill ---

DIARY = "life/days/diary"


def said(number: int, role: str, text: str, at: str) -> Message:
    return Message(id=f"m{number}", role=role, parts=[TextPart(text)], created_at=at)


# Four turns over two days; the third message is the one a door may not like.
TALKED = [
    said(0, "user", "Сегодня был у моря, встретил Олега.", "2026-09-20T10:00:00Z"),
    said(1, "assistant", "Записала.", "2026-09-20T10:01:00Z"),
    said(2, "user", "Купил яд от ос на дачу.", "2026-09-20T12:00:00Z"),
    said(3, "assistant", "Отметила покупку.", "2026-09-20T12:01:00Z"),
    said(4, "user", "А сегодня весь день писал про Викинг.", "2026-09-21T09:00:00Z"),
    said(5, "assistant", "Хороший день.", "2026-09-21T09:01:00Z"),
    said(6, "user", "Вечером гулял с собакой.", "2026-09-21T19:00:00Z"),
    said(7, "assistant", "Записала прогулку.", "2026-09-21T19:01:00Z"),
]
THE_TALK = talk_of(ExtractContext(list(TALKED)).messages)
# What a group answers to any part: a page of the diary by the first message of the part.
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
POLICY = "The request was blocked by the content policy."


class DoorAnswer(Exception):
    """What the client of the door raises for an answer that is not a 200."""

    def __init__(self, status_code: int, message: str):
        super().__init__(f"Error code: {status_code} - {{'error': {{'message': '{message}'}}}}")
        self.status_code = status_code


class Judging:
    """The client of the door that answers by what it is asked: `judge` takes the request (its
    two texts) and gives the answer -- words, or an error to raise."""

    def __init__(self, judge):
        self.judge = judge
        self.bodies = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    @property
    def asked(self):
        return [body["messages"][0]["content"] for body in self.bodies]

    @property
    def talks(self):
        return [body["messages"][1]["content"] for body in self.bodies]

    async def _create(self, **body):
        self.bodies.append(body)
        answer = self.judge(body["messages"][0]["content"], body["messages"][1]["content"])
        if isinstance(answer, BaseException):
            raise answer
        message = SimpleNamespace(content=str(answer), tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None
        )


class Told:
    """What a chain told the caller of."""

    def __init__(self):
        self.refused, self.fell = [], []

    async def on_refused(self, group, message, error):
        self.refused.append((group, message.id, error))

    async def on_fell(self, group, error):
        self.fell.append((group, error))

    @property
    def both(self):
        return {"on_refused": self.on_refused, "on_fell": self.on_fell}


@pytest.fixture
def memory(tmp_path):
    """Viking's storage over a folder of the test, the memory of the samples laid in it."""
    data = tmp_path / "data"
    shutil.copytree(
        SAMPLES / "memory" / "full", data / "viking" / ACCOUNT / "user" / USER / "memories"
    )
    agfs = create_agfs_client(RagfsBindingConfig(agfs=AGFSConfig(path=str(data), backend="local")))
    return VikingFS(agfs=agfs)


@pytest.fixture
def no_time(monkeypatch):
    """The pauses of the repeats pass no time here."""
    real_sleep = asyncio.sleep

    async def at_once(_seconds, *_args, **_kwargs):
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", at_once)


@pytest.fixture
def journal():
    """What the spill writes into its journal."""
    lines = []

    class Keeper(logging.Handler):
        def emit(self, record):
            lines.append((record.levelname, record.getMessage(), bool(record.exc_info)))

    keeper = Keeper(level=logging.DEBUG)
    logger = logging.getLogger(spill.__name__)
    level = logger.level
    logger.addHandler(keeper)
    logger.setLevel(logging.DEBUG)
    yield lines
    logger.removeHandler(keeper)
    logger.setLevel(level)


def _backend(monkeypatch, door) -> OpenAIVLM:
    # The price handle of the proxy is not asked: nothing of a test leaves the process.
    monkeypatch.setenv("OPENVIKING_PHASE2_PRICE_URL", "")
    vlm = OpenAIVLM(
        {"provider": "openai", "api_key": "none", "api_base": "http://127.0.0.1:9/v1", "model": "m"}
    )
    monkeypatch.setattr(vlm, "get_async_client", lambda: door)
    return vlm


async def _chain(vlm, files, group="life", messages=TALKED, **how):
    return await spill.chain_of(vlm, group, OURS.values(), messages, ROOT, files, CTX, **how)


def _ids(messages):
    return [message.id for message in messages]


def _said_in(talk: str) -> int:
    return len(re.findall(r"(?m)^\[\d+\]\[", talk))


async def test_the_chain_of_a_group_asks_about_what_memory_holds(monkeypatch, memory, no_time):
    door = Judging(lambda asked, talk: A_PAGE)
    told = Told()
    chain = await _chain(
        _backend(monkeypatch, door), memory, user="Вит", assistant="Эва", **told.both
    )

    # The request shows the folders and the files of the group as the storage holds them.
    assert door.asked == [
        request(
            "life",
            OURS.values(),
            HELD["life"],
            user="Вит",
            assistant="Эва",
            ranges=True,
            days=THE_TALK.table,
        )
    ]
    assert door.talks == [THE_TALK.text]
    assert (chain.group, chain.refused, chain.fell) == ("life", [], "")
    (part,) = chain.parts
    assert _ids(part.messages) == _ids(TALKED)
    # The page of the first day is there in the memory of the samples.
    assert [(r.address, r.exists) for r in part.answer.records] == [
        (f"{DIARY}/2026/09/20.md", True)
    ]
    assert told.refused == told.fell == []


@pytest.mark.parametrize("unnamed", [True, False])
async def test_the_hint_about_the_name_reaches_the_request(monkeypatch, memory, no_time, unnamed):
    door = Judging(lambda asked, talk: '{"records": []}')
    chain = await _chain(_backend(monkeypatch, door), memory, "profile", unnamed=unnamed)

    assert door.asked == [
        request("profile", OURS.values(), HELD_PROFILE, ranges=True, unnamed=unnamed)
    ]
    assert (OURS["profile"].piqnyx_name_hint in door.asked[0]) is unnamed
    assert chain.fell == "" and len(chain.parts) == 1


async def test_a_message_the_door_will_not_read_is_left_out_and_told_of(
    monkeypatch, memory, no_time
):
    refusal = DoorAnswer(400, POLICY)
    door = Judging(lambda asked, talk: refusal if "яд" in talk else A_PAGE)
    told = Told()
    chain = await _chain(_backend(monkeypatch, door), memory, **told.both)

    assert chain.fell == ""
    assert [_ids(part.messages) for part in chain.parts] == [["m0", "m1"], ["m3"], _ids(TALKED[4:])]
    assert chain.refused == [("m2", str(refusal))]
    assert told.refused == [("life", "m2", refusal)]
    assert told.fell == []


async def test_a_chain_that_fell_comes_back_as_one_that_fell(monkeypatch, memory, no_time, journal):
    door = Judging(lambda asked, talk: DoorAnswer(400, POLICY))
    told = Told()
    chain = await _chain(_backend(monkeypatch, door), memory, **told.both)

    # More messages refused than the content can explain: nothing of the chain is taken.
    assert chain.group == "life" and chain.parts == []
    assert "messages refused in one run" in chain.fell
    assert [name for name, _words in chain.refused] == ["m0", "m1", "m2"]
    ((group, error),) = told.fell
    assert group == "life" and isinstance(error, RefusedBeyondMeasure) and chain.fell == str(error)
    assert [(group, name) for group, name, _error in told.refused] == [
        ("life", "m0"),
        ("life", "m1"),
        ("life", "m2"),
    ]
    # The journal names the group and keeps the trace of the error.
    assert [
        (level, traced) for level, line, traced in journal if "mini extraction of life fell" in line
    ] == [("ERROR", True)]


async def test_a_group_no_kind_stands_in_falls_and_raises_nothing(monkeypatch, memory, no_time):
    door = Judging(lambda asked, talk: A_PAGE)
    told = Told()
    chain = await _chain(_backend(monkeypatch, door), memory, "weather", **told.both)

    assert (chain.group, chain.parts, chain.refused) == ("weather", [], [])
    assert chain.fell == "no kind of memory stands in the group 'weather'"
    assert door.bodies == [] and [group for group, _error in told.fell] == ["weather"]


class _Broken:
    """A storage every reading of which fails, and not with «not found»."""

    def __init__(self, error):
        self.error = error

    async def read_file(self, *_args, **_kwargs):
        raise self.error

    async def tree(self, *_args, **_kwargs):
        raise self.error

    async def abstract(self, *_args, **_kwargs):
        raise self.error


@pytest.mark.parametrize("error", [RuntimeError("the disk is gone"), RuntimeError()])
async def test_a_storage_that_failed_fells_the_chain_before_the_door(monkeypatch, no_time, error):
    door = Judging(lambda asked, talk: A_PAGE)
    told = Told()
    chain = await _chain(_backend(monkeypatch, door), _Broken(error), **told.both)

    # An error that says nothing is told by its kind: a chain that fell never looks like one
    # that did not.
    assert chain.fell == (str(error) or "RuntimeError")
    assert chain.parts == [] and door.bodies == []
    assert told.fell == [("life", error)]


async def test_a_fall_that_could_not_be_told_of_is_a_fall_all_the_same(
    monkeypatch, memory, no_time, journal
):
    door = Judging(lambda asked, talk: DoorAnswer(400, POLICY))

    async def cannot(_group, _error):
        raise OSError("the archive is locked")

    chain = await _chain(_backend(monkeypatch, door), memory, on_fell=cannot)

    assert "messages refused in one run" in chain.fell and chain.parts == []
    assert [
        line for level, line, _ in journal if level == "WARNING" and "the archive is locked" in line
    ]


async def test_a_chain_tells_no_one_when_no_one_asked_to_be_told(monkeypatch, memory, no_time):
    refusing = Judging(lambda asked, talk: DoorAnswer(400, POLICY) if "яд" in talk else A_PAGE)
    falling = Judging(lambda asked, talk: DoorAnswer(400, POLICY))

    assert (await _chain(_backend(monkeypatch, refusing), memory)).refused[0][0] == "m2"
    assert (
        "messages refused in one run" in (await _chain(_backend(monkeypatch, falling), memory)).fell
    )


async def test_a_cancel_goes_through_the_chain(monkeypatch, memory, no_time):
    door = Judging(lambda asked, talk: asyncio.CancelledError())
    told = Told()
    with pytest.raises(asyncio.CancelledError):
        await _chain(_backend(monkeypatch, door), memory, **told.both)

    assert told.fell == []


async def test_an_answer_no_one_waits_for_goes_up_and_is_no_fall(monkeypatch, memory, no_time):
    door = Judging(lambda asked, talk: DoorAnswer(503, "The model is overloaded."))
    told = Told()
    with answer_wanted_while(lambda: False):
        with pytest.raises(AnswerNoLongerWanted):
            await _chain(_backend(monkeypatch, door), memory, **told.both)

    assert told.fell == []
