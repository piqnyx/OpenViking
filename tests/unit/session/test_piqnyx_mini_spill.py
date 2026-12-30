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

The spill itself (`spill`) puts these together in the order TZ-mini 3.3 gives: with both names in
memory every group is asked at once, the names in its request; with a name missing the profile and
the card of the assistant are asked first -- the one without a name with the hint about it -- then
the names are read again and the other groups are asked at once. When every chain fell the spill
raises, in words of its own and with no cause inside: the step over it judges an error by the
words of it and of its causes.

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
from openviking.session.memory import piqnyx_mini_dump as dump
from openviking.session.memory import piqnyx_mini_spill as spill
from openviking.session.memory.memory_type_registry import MemoryTypeRegistry
from openviking.session.memory.memory_updater import ExtractContext
from openviking.session.memory.piqnyx_mini_chain import GroupInParts
from openviking.session.memory.piqnyx_mini_groups import groups_of
from openviking.session.memory.piqnyx_mini_request import Held, request
from openviking.session.memory.piqnyx_mini_talk import talk_of
from openviking.session.memory.utils.memory_file_utils import MemoryFileUtils
from openviking.session.piqnyx_parts import RefusedBeyondMeasure
from openviking.storage.viking_fs import VikingFS
from openviking.utils import piqnyx_persistence
from openviking.utils.agfs_utils import RagfsBindingConfig, create_agfs_client
from openviking.utils.model_retry import classify_api_error
from openviking.utils.piqnyx_persistence import (
    AnswerNoLongerWanted,
    answer_wanted_while,
    curable,
    refused_for_its_content,
)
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


# The most requests a test may send to a door of the stand. A chain whose way out of a storm is
# broken would ask without end -- the pauses pass no time here -- and the door would keep every
# body: the test fails instead. The words name no number and nothing a door says.
ASKED_AT_MOST = 1000


def _not_without_end(bodies) -> None:
    """Fail the test when a door of the stand was asked more often than any test may ask."""
    if len(bodies) > ASKED_AT_MOST:
        raise AssertionError("the stand door was asked more often than any test may ask")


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
        _not_without_end(self.bodies)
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
    monkeypatch.setattr(piqnyx_persistence, "_sleep", at_once)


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
    # The kinds it was asked about: all of the group.
    assert chain.kinds == ("activities", "diary", "project_notes")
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
    assert chain.kinds == ("activities", "diary", "project_notes")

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


def _heavy_or_a_storm_first(storms=0):
    """The door of a group in trouble: a storm for the first requests, then too heavy a request
    for any talk of more than one message."""
    left = [DoorAnswer(503, "The model is overloaded.") for _ in range(storms)]
    too_heavy = (
        "The input token count (300000) exceeds the maximum number of tokens allowed (250000)."
    )

    def judge(asked, talk):
        if left:
            return left.pop()
        said = len(re.findall(r"(?m)^\[\d+\]\[", talk))
        return DoorAnswer(400, too_heavy) if said > 1 else NO_RECORDS

    return Judging(judge)


class Watching:
    """Whoever watches the work of the chains: what each said, with its group."""

    def __init__(self):
        self.said = []

    async def on_stage(self, group, words):
        self.said.append((group, words))


async def test_a_chain_tells_of_its_waits_and_its_cuts_with_its_group(monkeypatch, memory, no_time):
    watching = Watching()
    # Six storms: the quick repeats of the call run out once, and the chain waits.
    door = _heavy_or_a_storm_first(storms=6)
    chain = await _chain(_backend(monkeypatch, door), memory, on_stage=watching.on_stage)

    assert chain.fell == "" and [_ids(part.messages) for part in chain.parts] == [
        [name] for name in _ids(TALKED)
    ]
    assert {group for group, _words in watching.said} == {"life"}
    said = [words for _group, words in watching.said]
    # The wait, in the words the step has for its own waits. What came after it was no answer
    # but a request too heavy for the door, so no «passed» is told: a cut by weight is.
    assert said[0].startswith("repeating: attempt 1 failed (") and said[0].endswith(" s")
    assert "passed after repeats" not in said
    # A cut by weight between the turns, then inside the one turn left -- in the step's words too.
    assert said[1].startswith("cutting: 8 messages are too heavy for the door (")
    assert said[1].endswith("); halves by turns")
    inside = [words for words in said if words.startswith("cutting inside one turn (")]
    assert inside[0].startswith(
        "cutting inside one turn (2 messages, first m0): halves by messages;"
    )
    assert inside[0].endswith(")") and "too heavy for the door (" in inside[0]
    assert len(inside) == 4


async def test_a_chain_that_no_one_watches_tells_no_one(monkeypatch, memory, no_time):
    chain = await _chain(_backend(monkeypatch, _heavy_or_a_storm_first(storms=6)), memory)

    assert chain.fell == "" and len(chain.parts) == len(TALKED)


async def test_a_watcher_that_fails_fells_no_chain(monkeypatch, memory, no_time, journal):
    async def on_stage(group, words):
        raise RuntimeError("the store of the tasks is away")

    door = _heavy_or_a_storm_first(storms=6)
    chain = await _chain(_backend(monkeypatch, door), memory, on_stage=on_stage)

    assert chain.fell == "" and len(chain.parts) == len(TALKED)
    assert [
        line
        for level, line, _traced in journal
        if level == "WARNING" and "mini extraction of life: could not tell of its work" in line
    ]


async def test_the_spill_carries_the_watcher_to_its_chains(monkeypatch, laid, no_time):
    watching = Watching()
    storms = [DoorAnswer(503, "The model is overloaded.") for _ in range(6)]

    def judge(group, talk):
        return storms.pop() if group == "life" and storms else NO_RECORDS

    await _spill(_backend(monkeypatch, Gathering(judge)), laid.files, on_stage=watching.on_stage)

    assert [(group, words.split(":")[0]) for group, words in watching.said] == [
        ("life", "repeating"),
        ("life", "passed after repeats"),
    ]


async def test_a_chain_keeps_the_answers_it_did_not_take(monkeypatch, memory, no_time):
    in_words = "Не буду отвечать."
    door = Judging(lambda asked, talk: in_words if "яд" in talk else A_PAGE)
    chain = await _chain(_backend(monkeypatch, door), memory)

    # The chain stands: the message is left out, and the answers that led to it are there.
    assert chain.fell == "" and [name for name, _words in chain.refused] == ["m2"]
    assert chain.unread and all(item.text == in_words for item in chain.unread)
    assert chain.unread[0].messages == tuple(_ids(TALKED)) and chain.unread[-1].messages == ("m2",)


async def test_a_chain_that_fell_keeps_the_answers_it_did_not_take(monkeypatch, memory, no_time):
    in_words = "Не буду отвечать."
    chain = await _chain(_backend(monkeypatch, Judging(lambda asked, talk: in_words)), memory)

    # It brings no parts, but what the model said is not lost with them.
    assert chain.fell and chain.parts == []
    assert chain.unread and all(item.text == in_words for item in chain.unread)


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


# --- the spill: every group about one talk ---

GROUPS = groups_of(OURS.values())
THE_FIRST = ("identity", "profile")
THE_REST = tuple(group for group in GROUPS if group not in THE_FIRST)
NO_RECORDS = '{"records": []}'
_OWN = (("Обнови профиль человека.", "profile"), ("Образ ассистента.", "identity"))
_OWN += (("Характер ассистента:", "soul"),)


def _group_asked(asked: str) -> str:
    """The group a request is of, told by its text."""
    found = re.search(r"Ты отвечаешь только за группу (\w+)", asked)
    if found:
        return found.group(1)
    return next(group for mark, group in _OWN if mark in asked)


class Gathering:
    """The client of the door for a spill: answers by `judge(group, talk)` and holds every
    request of a wave until all of the wave are in flight -- `waves` are their sizes. A wave that
    never gathers fails its requests after a short wait."""

    def __init__(self, judge=None, waves=()):
        self.judge = judge or (lambda group, talk: A_PAGE if group == "life" else NO_RECORDS)
        self.sizes = list(waves)
        self.gathered = [asyncio.Event() for _ in self.sizes]
        self.bodies = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    @property
    def order(self):
        return [_group_asked(body["messages"][0]["content"]) for body in self.bodies]

    def asked(self, group: str) -> str:
        (text,) = [
            body["messages"][0]["content"]
            for body in self.bodies
            if _group_asked(body["messages"][0]["content"]) == group
        ]
        return text

    async def _create(self, **body):
        self.bodies.append(body)
        _not_without_end(self.bodies)
        number, before = len(self.bodies), 0
        for size, gathered in zip(self.sizes, self.gathered, strict=True):
            if number <= before + size:
                if number == before + size:
                    gathered.set()
                try:
                    await asyncio.wait_for(gathered.wait(), 1)
                except asyncio.TimeoutError:
                    pass
                # Raised after the `except` is left: an error raised inside it would carry the
                # time-out as its context, and the chain would wait that out as a storm.
                if not gathered.is_set():
                    raise AssertionError(f"the wave of {size} requests never gathered")
                break
            before += size
        asked, talk = body["messages"][0]["content"], body["messages"][1]["content"]
        answer = self.judge(_group_asked(asked), talk)
        if isinstance(answer, BaseException):
            raise answer
        message = SimpleNamespace(content=str(answer), tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None
        )


class _Laid:
    """The memory of the samples in Viking's storage over a folder of the test; `lay` puts a
    file of the one-file kinds in, as the storage keeps it."""

    def __init__(self, tmp_path):
        data = tmp_path / "data"
        self.place = data / "viking" / ACCOUNT / "user" / USER / "memories"
        shutil.copytree(SAMPLES / "memory" / "full", self.place)
        agfs = create_agfs_client(
            RagfsBindingConfig(agfs=AGFSConfig(path=str(data), backend="local"))
        )
        self.files = VikingFS(agfs=agfs)

    def lay(self, kind: str, text: str, name: str) -> None:
        raw = _file(text, kind, name=json.dumps(name, ensure_ascii=False))
        (self.place / f"{kind}.md").write_text(raw, encoding="utf-8")


@pytest.fixture
def laid(tmp_path):
    """The memory of the samples with both names in it: «Вит» and «Эва»."""
    memory = _Laid(tmp_path)
    memory.lay("profile", "- живёт у моря", "Вит")
    memory.lay("identity", "- рыжая", "Эва")
    return memory


PROFILE_HELD = Held(whole={"profile": "- живёт у моря"})
IDENTITY_HELD = Held(whole={"identity": "- рыжая"})


async def _spill(vlm, files, schemas=None, messages=TALKED, **how):
    schemas = OURS.values() if schemas is None else schemas
    return await spill.spill(vlm, schemas, messages, ROOT, files, CTX, **how)


def _of_life(**names) -> str:
    return request("life", OURS.values(), HELD["life"], ranges=True, days=THE_TALK.table, **names)


async def test_with_both_names_every_group_is_asked_at_once(monkeypatch, laid, no_time):
    door = Gathering(waves=[len(GROUPS)])
    told = Told()
    spilt = await _spill(_backend(monkeypatch, door), laid.files, **told.both)

    # One wave: all the groups were in flight together.
    assert sorted(door.order) == list(GROUPS)
    assert list(spilt.chains) == list(GROUPS)
    assert [chain.group for chain in spilt.chains.values()] == list(GROUPS)
    assert [chain.fell for chain in spilt.chains.values()] == [""] * len(GROUPS)
    assert (spilt.user, spilt.assistant, spilt.first, spilt.left_out) == ("Вит", "Эва", (), {})
    # The names are in the request, and no hint about a name is.
    assert door.asked("life") == _of_life(user="Вит", assistant="Эва")
    assert door.asked("profile") == request("profile", OURS.values(), PROFILE_HELD, ranges=True)
    assert door.asked("identity") == request("identity", OURS.values(), IDENTITY_HELD, ranges=True)
    (part,) = spilt.chains["life"].parts
    assert [record.address for record in part.answer.records] == [f"{DIARY}/2026/09/20.md"]
    assert told.refused == told.fell == []


@pytest.mark.parametrize("written", [True, False])
async def test_without_a_name_the_two_files_of_the_names_are_asked_first(
    monkeypatch, laid, no_time, written
):
    laid.lay("profile", "- живёт у моря", "")

    def judge(group, talk):
        if group == "profile" and written:
            # What the writing of the files will do with the name the profile gave.
            laid.lay("profile", "- живёт у моря", "Вит")
        return A_PAGE if group == "life" else NO_RECORDS

    door = Gathering(judge, waves=[len(THE_FIRST), len(THE_REST)])
    spilt = await _spill(_backend(monkeypatch, door), laid.files)

    # The first wave is the two alone, the second all the others.
    assert sorted(door.order[: len(THE_FIRST)]) == list(THE_FIRST)
    assert sorted(door.order[len(THE_FIRST) :]) == list(THE_REST)
    assert spilt.first == THE_FIRST and list(spilt.chains) == list(GROUPS)
    # Each wave gathered: every group of it was in flight with the others, and none fell.
    assert [chain.fell for chain in spilt.chains.values()] == [""] * len(GROUPS)
    # The hint goes to the one without a name only.
    assert door.asked("profile") == request(
        "profile", OURS.values(), PROFILE_HELD, ranges=True, unnamed=True
    )
    assert OURS["profile"].piqnyx_name_hint in door.asked("profile")
    assert door.asked("identity") == request("identity", OURS.values(), IDENTITY_HELD, ranges=True)
    # The names are read again after the first wave: what it wrote the others are asked with.
    user = "Вит" if written else ""
    assert door.asked("life") == _of_life(user=user, assistant="Эва")
    assert (spilt.user, spilt.assistant) == (user, "Эва")


async def test_without_both_names_both_are_asked_for(monkeypatch, laid, no_time):
    laid.lay("profile", "- живёт у моря", "")
    laid.lay("identity", "- рыжая", "")
    door = Gathering(waves=[len(THE_FIRST), len(THE_REST)])
    spilt = await _spill(_backend(monkeypatch, door), laid.files)

    for kind, held in (("profile", PROFILE_HELD), ("identity", IDENTITY_HELD)):
        assert door.asked(kind) == request(kind, OURS.values(), held, ranges=True, unnamed=True)
    assert door.asked("life") == _of_life()
    assert (spilt.user, spilt.assistant, spilt.first) == ("", "", THE_FIRST)
    assert [chain.fell for chain in spilt.chains.values()] == [""] * len(GROUPS)


async def test_a_spill_without_the_two_kinds_of_the_names_is_one_wave(monkeypatch, laid, no_time):
    schemas = [kind for name, kind in OURS.items() if name not in THE_FIRST]
    door = Gathering(waves=[len(THE_REST)])
    spilt = await _spill(_backend(monkeypatch, door), laid.files, schemas)

    assert sorted(door.order) == list(THE_REST) == list(spilt.chains)
    assert (spilt.user, spilt.assistant, spilt.first) == ("", "", ())
    assert "человек" in door.asked("life") and "«Вит»" not in door.asked("life")
    assert [chain.fell for chain in spilt.chains.values()] == [""] * len(THE_REST)


async def test_a_kind_left_out_is_told_of_and_is_in_no_request(monkeypatch, laid, no_time, journal):
    shipped = _shipped()
    door = Gathering(waves=[len(GROUPS)])
    schemas = [shipped["tools"], *OURS.values(), shipped["skills"]]
    spilt = await _spill(_backend(monkeypatch, door), laid.files, schemas)

    assert list(spilt.left_out) == ["tools", "skills"] and list(spilt.chains) == list(GROUPS)
    for kind in ("tools", "skills"):
        assert [
            line
            for level, line, _traced in journal
            if level == "WARNING" and f"the kind {kind} is left out" in line
        ]
    # Not a group of its own, and not a line among the other kinds.
    assert door.asked("life") == _of_life(user="Вит", assistant="Эва")
    assert not [body for body in door.bodies if "- tools" in body["messages"][0]["content"]]


async def test_a_chain_that_fell_does_not_stop_the_others(monkeypatch, laid, no_time):
    refusal = DoorAnswer(400, POLICY)
    door = Gathering(lambda group, talk: refusal if group == "life" else NO_RECORDS)
    told = Told()
    spilt = await _spill(_backend(monkeypatch, door), laid.files, **told.both)

    assert "messages refused in one run" in spilt.chains["life"].fell
    assert [group for group, chain in spilt.chains.items() if chain.fell] == ["life"]
    assert [len(chain.parts) for group, chain in spilt.chains.items() if group != "life"] == [1] * 7
    assert [(group, type(error)) for group, error in told.fell] == [("life", RefusedBeyondMeasure)]


async def test_when_every_chain_fell_the_spill_raises_in_words_of_its_own(
    monkeypatch, laid, no_time
):
    door = Gathering(lambda group, talk: DoorAnswer(400, POLICY))
    told = Told()
    with pytest.raises(spill.EveryChainFell) as raised:
        await _spill(_backend(monkeypatch, door), laid.files, **told.both)

    error = raised.value
    assert str(error) == "every group of the mini extraction fell"
    assert sorted(group for group, _error in told.fell) == list(GROUPS)
    # The step over the spill judges an error by its words and by its causes: this one is
    # neither a storm to wait out nor a content to cut, and holds no cause.
    assert error.__cause__ is None and error.__context__ is None
    assert curable(error) is None
    assert not refused_for_its_content(error)
    assert classify_api_error(error) == "unknown"


async def test_every_group_leaves_the_message_out_by_itself(monkeypatch, laid, no_time):
    refusal = DoorAnswer(400, POLICY)
    door = Gathering(lambda group, talk: refusal if "яд" in talk else NO_RECORDS)
    told = Told()
    spilt = await _spill(_backend(monkeypatch, door), laid.files, **told.both)

    assert sorted((group, name) for group, name, _error in told.refused) == [
        (group, "m2") for group in GROUPS
    ]
    assert [chain.refused for chain in spilt.chains.values()] == [[("m2", str(refusal))]] * 8


async def test_no_messages_no_spill(monkeypatch):
    door = Gathering()
    spilt = await _spill(_backend(monkeypatch, door), _Broken(RuntimeError("gone")), messages=[])

    assert spilt == spill.Spill() and door.bodies == []
    assert (spilt.chains, spilt.left_out, spilt.user, spilt.assistant, spilt.first) == (
        {},
        {},
        "",
        "",
        (),
    )


@pytest.mark.parametrize("given", [[], ["tools", "skills"]])
async def test_no_kinds_no_spill(monkeypatch, given):
    shipped = _shipped()
    door = Gathering()
    files = _Broken(RuntimeError("gone"))
    spilt = await _spill(_backend(monkeypatch, door), files, [shipped[name] for name in given])

    assert spilt.chains == {} and list(spilt.left_out) == given and door.bodies == []


async def test_a_message_with_a_peer_is_asked_about_as_any_other(
    monkeypatch, laid, no_time, journal
):
    of_a_peer = Message(
        id="m8", role="user", parts=[TextPart("Привет от деда.")], peer_id="ded", created_at=None
    )
    door = Gathering(waves=[len(GROUPS)])
    spilt = await _spill(_backend(monkeypatch, door), laid.files, messages=[*TALKED, of_a_peer])

    assert "Привет от деда." in door.bodies[0]["messages"][1]["content"]
    assert [len(chain.parts) for chain in spilt.chains.values()] == [1] * len(GROUPS)
    assert [
        line
        for level, line, _traced in journal
        if level == "WARNING" and "1 message" in line and "peer" in line
    ]


def _summed_up(journal) -> list:
    """What the spill says of the whole of it: the lines of the groups are told apart."""
    return [
        line
        for level, line, _traced in journal
        if level == "INFO" and not line.startswith("mini extraction of ")
    ]


def _of_memory(journal) -> dict:
    """What every chain says of the memory it read, by the group."""
    told = {}
    for level, line, _traced in journal:
        if level == "INFO" and line.startswith("mini extraction of "):
            group, said = line[len("mini extraction of ") :].split(": ", 1)
            assert group not in told
            told[group] = said
    return told


def _size(folders: int, files: int, whole: int, shown: str) -> str:
    lines = shown.count("\n") + 1 if shown else 0
    return (
        f"memory holds {folders} folders, {files} files and {whole} whole files for the group; "
        f"the request shows them in {lines} lines, {len(shown)} characters"
    )


async def test_the_spill_tells_what_came_of_it(monkeypatch, laid, no_time, journal):
    refusal = DoorAnswer(400, POLICY)

    def judge(group, talk):
        if group == "person":
            return refusal
        return refusal if "яд" in talk else A_PAGE if group == "life" else NO_RECORDS

    await _spill(_backend(monkeypatch, Gathering(judge)), laid.files)

    # Eight groups; the pages of the life of three parts; seven messages left out by the groups
    # that stand, three by the one that fell.
    assert _summed_up(journal) == [
        "mini extraction: 8 groups asked, 3 records, 0 thrown away, 10 messages left out, "
        "1 groups fell"
    ]


async def test_the_spill_counts_the_records_the_rules_threw_away(
    monkeypatch, laid, no_time, journal
):
    # The life answers with a page and with a record whose path lies under no kind of the group.
    page = json.loads(A_PAGE)["records"][0]
    stray = {**page, "path": "nowhere/at/all.md"}
    with_a_stray = json.dumps({"records": [page, stray, stray]}, ensure_ascii=False)

    def judge(group, talk):
        return with_a_stray if group == "life" else NO_RECORDS

    spilt = await _spill(_backend(monkeypatch, Gathering(judge)), laid.files)

    assert [len(part.answer.records) for part in spilt.chains["life"].parts] == [1]
    assert _summed_up(journal) == [
        "mini extraction: 8 groups asked, 1 records, 2 thrown away, 0 messages left out, "
        "0 groups fell"
    ]


async def test_every_chain_tells_how_much_of_memory_its_group_is_shown(
    monkeypatch, laid, no_time, journal
):
    # TZ-mini 5.4.20: the growth of the list is seen in the journal long before it stops fitting.
    await _spill(_backend(monkeypatch, Gathering(lambda group, talk: NO_RECORDS)), laid.files)

    def listed(group: str) -> str:
        asked = request(group, OURS.values(), HELD[group])
        return asked.split("уже есть:\n")[1].split("\n\nКак ответить.")[0]

    soul = (SAMPLES / "memory" / "full" / "soul.md").read_text(encoding="utf-8")
    soul = soul.split("<!-- MEMORY_FIELDS")[0].strip()
    told = _of_memory(journal)
    assert told == {
        "events": _size(3, 1, 0, listed("events")),
        "identity": _size(0, 0, 1, "- рыжая"),
        "life": _size(3, 2, 0, listed("life")),
        "motto": _size(0, 0, 1, "motto.md — файл целиком:\nДелай хорошо."),
        "notes": _size(1, 1, 0, listed("notes")),
        "person": _size(4, 5, 0, listed("person")),
        "profile": _size(0, 0, 1, "- живёт у моря"),
        "soul": _size(0, 0, 1, soul),
    }
    # Counted apart from the code: the text the measured builder wrote, and the folder on the disk.
    assert told["person"] == (
        "memory holds 4 folders, 5 files and 0 whole files for the group; "
        "the request shows them in 9 lines, 414 characters"
    )
    assert told["profile"].endswith("the request shows them in 1 lines, 14 characters")
    assert set(told) == set(GROUPS)


async def test_a_chain_that_fell_while_asking_has_told_of_memory_all_the_same(
    monkeypatch, memory, no_time, journal
):
    # The line is said as soon as memory is read: what came of the asking does not take it away.
    door = Judging(lambda asked, talk: DoorAnswer(400, POLICY))

    chain = await _chain(_backend(monkeypatch, door), memory)

    listed = request("life", OURS.values(), HELD["life"])
    listed = listed.split("уже есть:\n")[1].split("\n\nКак ответить.")[0]
    assert chain.fell
    assert _of_memory(journal) == {"life": _size(3, 2, 0, listed)}


async def test_a_chain_over_an_empty_memory_says_that_nothing_is_shown(
    monkeypatch, storage, no_time, journal
):
    door = Judging(lambda asked, talk: NO_RECORDS)

    for group in ("life", "profile"):
        await _chain(_backend(monkeypatch, door), storage(), group)

    assert _of_memory(journal) == {
        "life": _size(0, 0, 0, ""),
        "profile": _size(0, 0, 0, ""),
    }
    assert _of_memory(journal)["life"].endswith("in 0 lines, 0 characters")


async def test_a_chain_that_could_not_read_memory_says_nothing_of_its_size(
    monkeypatch, memory, no_time, journal
):
    async def broken(*_args, **_kwargs):
        raise RuntimeError("the storage is away")

    monkeypatch.setattr(memory, "tree", broken)

    chain = await _chain(_backend(monkeypatch, Judging(lambda asked, talk: A_PAGE)), memory)

    assert chain.fell == "the storage is away"
    assert _of_memory(journal) == {}


async def test_a_cancel_goes_through_the_spill(monkeypatch, laid, no_time):
    door = Gathering(lambda group, talk: asyncio.CancelledError() if group == "life" else A_PAGE)
    with pytest.raises(asyncio.CancelledError):
        await _spill(_backend(monkeypatch, door), laid.files)


async def test_an_answer_no_one_waits_for_stops_the_spill(monkeypatch, laid, no_time):
    door = Gathering(lambda group, talk: DoorAnswer(503, "The model is overloaded."))
    told = Told()
    with answer_wanted_while(lambda: False):
        with pytest.raises(AnswerNoLongerWanted):
            await _spill(_backend(monkeypatch, door), laid.files, **told.both)

    assert told.fell == []


async def test_names_that_could_not_be_read_stop_the_spill_before_the_door(monkeypatch):
    door = Gathering()
    with pytest.raises(RuntimeError, match="the disk is gone"):
        await _spill(_backend(monkeypatch, door), _Broken(RuntimeError("the disk is gone")))

    assert door.bodies == []


# --- what a spill brought, laid as a file ---


async def test_what_a_spill_brought_is_laid_as_a_file_to_read(monkeypatch, laid, no_time):
    refusal = DoorAnswer(400, POLICY)

    def judge(group, talk):
        if group == "person":
            return refusal
        return refusal if "яд" in talk else A_PAGE if group == "life" else NO_RECORDS

    laid.lay("profile", "- живёт у моря", "")
    door = Gathering(judge)
    shipped = _shipped()
    spilt = await _spill(
        _backend(monkeypatch, door), laid.files, [*OURS.values(), shipped["tools"]]
    )
    folder = f"viking://user/{USER}/sessions/s1/history/archive_001"

    uri = await dump.lay(spilt, folder, laid.files, CTX)
    told = json.loads(await laid.files.read_file(uri, ctx=CTX))

    assert uri == f"{folder}/mini_extraction.json"
    assert told["names"] == {"user": "", "assistant": "Эва"}
    assert told["first"] == list(THE_FIRST) and list(told["left_out"]) == ["tools"]
    assert list(told["groups"]) == list(GROUPS)
    # Every request in the file is one the door got, to the letter, and every talk too.
    asked = [part["asked"] for group in told["groups"].values() for part in group["parts"]]
    assert asked and set(asked) <= {body["messages"][0]["content"] for body in door.bodies}
    assert set(told["talks"]) <= {body["messages"][1]["content"] for body in door.bodies}
    assert OURS["profile"].piqnyx_name_hint in told["groups"]["profile"]["parts"][0]["asked"]
    # The chain of the life was cut around the message the door would not read.
    life = told["groups"]["life"]
    assert [part["messages"] for part in life["parts"]] == [["m0", "m1"], ["m3"], _ids(TALKED[4:])]
    assert life["refused"] == [{"message": "m2", "reason": str(refusal)}]
    assert [told["talks"][part["talk"]] for part in life["parts"]] == [
        talk_of(ExtractContext(list(part)).messages).text
        for part in (TALKED[:2], TALKED[3:4], TALKED[4:])
    ]
    assert [[record["address"] for record in part["records"]] for part in life["parts"]] == [
        [f"{DIARY}/2026/09/20.md"],
        [f"{DIARY}/2026/09/20.md"],
        [f"{DIARY}/2026/09/21.md"],
    ]
    assert life["parts"][0]["answer"] == A_PAGE
    # The group that fell tells why and what it had left out before.
    person = told["groups"]["person"]
    assert "messages refused in one run" in person["fell"] and person["parts"] == []
    assert [left["message"] for left in person["refused"]] == ["m0", "m1", "m2"]


# --- a group asked in parts of its kinds (TZ-mini 5.4.20, the second rung) ---
#
# The list of a group of several kinds does not fit the door, and leaving out the old days is not
# enough: the group is asked in parts of its kinds, a chain a part, one after another. The door
# of these tests weighs a request by its characters.

P_WORK, P_HEALTH = "person/character/values/work", "person/body/health/other"
P_GOALS = "person/drive/goals/now"


def _headings(asked: str) -> tuple:
    return tuple(line[4:] for line in asked.splitlines() if line.startswith("### "))


def _files_listed(asked: str) -> list:
    return re.findall(r"(?m)^(\S+\.md) — ", asked)


class Weighing:
    """The client of a door that weighs: a request of more than `ceiling` tokens -- a token for
    two characters -- is refused in the words of the door, with the weight; `refusing` are the
    kinds whose request it refuses for its content; any other request gets no records."""

    def __init__(self, ceiling, refusing=()):
        self.ceiling, self.refusing = ceiling, tuple(refusing)
        self.bodies = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    @property
    def of_person(self):
        asked = [body["messages"][0]["content"] for body in self.bodies]
        return [one for one in asked if "только за группу person" in one]

    async def _create(self, **body):
        self.bodies.append(body)
        _not_without_end(self.bodies)
        asked, talk = (message["content"] for message in body["messages"])
        weight = (len(asked) + len(talk) + 1) // 2
        if weight > self.ceiling:
            raise DoorAnswer(
                400,
                f"The input token count ({weight}) exceeds the maximum number of tokens "
                f"allowed ({self.ceiling}).",
            )
        if self.refusing and _headings(asked) == self.refusing:
            raise DoorAnswer(400, POLICY)
        message = SimpleNamespace(content=NO_RECORDS, tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None
        )


@pytest.fixture
def crowded(laid):
    """The memory of the samples with a crowd in the group «person»: sixty files more of the
    values (sixty-four with those of the samples), three hundred more of the health (three
    hundred and one) and three hundred of the goals. By the paths of their folders the kinds run
    health, values, goals."""
    for number in range(60):
        title = f"Дело {number}: " + "о нём сказано много, " * 6
        (laid.place / P_WORK / f"delo_{number:02d}.md").write_text(f"# {title}\n", encoding="utf-8")
    for number in range(300):
        title = f"Болезнь {number}: " + "о ней много слов, " * 6
        path = laid.place / P_HEALTH / f"bolezn_{number:03d}.md"
        path.write_text(f"# {title}\n", encoding="utf-8")
    (laid.place / P_GOALS).mkdir(parents=True)
    for number in range(300):
        title = f"Цель {number}: " + "о ней много слов, " * 6
        (laid.place / P_GOALS / f"tsel_{number:03d}.md").write_text(
            f"# {title}\n", encoding="utf-8"
        )
    return laid


def _room_for_the_values(talk: str) -> int:
    """A ceiling the values pass under with all their files, and the health does not."""
    held = Held(folders=HELD["person"].folders, files={f"{P_WORK}/x.md": ""})
    least = request("person", OURS.values(), held, ranges=True, only=["values"])
    return (len(least) + len(talk)) // 2 + 6000


async def test_a_group_whose_list_does_not_fit_is_asked_in_parts_of_its_kinds(
    monkeypatch, crowded, no_time, journal
):
    door, watching = Weighing(_room_for_the_values(THE_TALK.text)), Watching()

    spilt = await _spill(_backend(monkeypatch, door), crowded.files, on_stage=watching.on_stage)

    # The group is not there by its own name: its parts are, where it stood, by their kinds.
    assert list(spilt.chains) == [
        group
        for name in GROUPS
        for group in (
            ["person[health]", "person[values]", "person[goals]"] if name == "person" else [name]
        )
    ]
    assert [spilt.chains[name].kinds for name in spilt.chains if name.startswith("person")] == [
        ("health",),
        ("values",),
        ("goals",),
    ]
    assert not any(chain.fell for chain in spilt.chains.values())
    # The road of the group, along the tree: whole -- too heavy; the health -- too heavy, and one
    # kind is narrowed; the values and the goals -- too heavy, parted again; the values; the
    # goals -- too heavy, narrowed. One after another.
    assert [_headings(asked) for asked in door.of_person] == [
        ("goals", "health", "values"),
        ("health",),
        ("health",),
        ("goals", "values"),
        ("values",),
        ("goals",),
        ("goals",),
    ]
    whole, health, narrowed, half, values, goals, fewer_goals = door.of_person
    assert len(_files_listed(values)) == 64 and "Список неполный" not in values
    assert 0 < len(_files_listed(narrowed)) < 300 and len(_files_listed(health)) == 301
    assert 0 < len(_files_listed(fewer_goals)) < 300 and len(_files_listed(goals)) == 300
    assert len(_files_listed(half)) == 364
    # The parts say so: of the one that was narrowed -- how many files it did not show.
    (part,) = spilt.chains["person[health]"].parts
    assert part.answer.not_shown == 301 - len(_files_listed(narrowed))
    assert [p.answer.not_shown for p in spilt.chains["person[values]"].parts] == [0]
    # A part names the kinds left out of it among the other kinds.
    assert "\n- health — " in values and "\n- goals — " in values
    assert "\n- health — " not in whole


async def test_a_parting_is_told_of_in_the_journal_and_to_whoever_watches(
    monkeypatch, crowded, no_time, journal
):
    door, watching = Weighing(_room_for_the_values(THE_TALK.text)), Watching()

    await _spill(_backend(monkeypatch, door), crowded.files, on_stage=watching.on_stage)

    parted = [line for level, line, _ in journal if level == "WARNING" and "in parts" in line]
    assert parted == [
        "mini extraction of person: its list of memory does not fit the door with the talk; "
        "the group is asked in parts of its kinds: health | goals, values",
        "mini extraction of person[goals,values]: its list of memory does not fit the door "
        "with the talk; the group is asked in parts of its kinds: values | goals",
    ]
    assert [(g, w) for g, w in watching.said if w.startswith("asking in parts")] == [
        ("person", "asking in parts of the kinds: health | goals, values"),
        ("person[goals,values]", "asking in parts of the kinds: values | goals"),
    ]
    # The narrowing of one kind is told of by the name of its part.
    assert [g for g, w in watching.said if w.startswith("narrowing")] == [
        "person[health]",
        "person[goals]",
    ]
    # The spill counts the chains: seven groups as they were and three parts.
    assert _summed_up(journal) == [
        "mini extraction: 10 groups asked, 0 records, 0 thrown away, 0 messages left out, "
        "0 groups fell"
    ]
    # Every chain tells of the memory it was to show; the parts -- of their own.
    told = _of_memory(journal)
    assert set(told) == set(GROUPS) | {
        "person[goals,values]",
        "person[goals]",
        "person[health]",
        "person[values]",
    }
    assert told["person[goals]"].startswith("memory holds 1 folders, 300 files and 0 whole files")
    assert told["person[values]"].startswith("memory holds 3 folders, 64 files and 0 whole files")


async def test_the_memory_of_a_group_asked_in_parts_is_read_once(monkeypatch, crowded, no_time):
    read = []
    tree = crowded.files.tree

    async def counting(uri, *args, **kwargs):
        read.append(uri)
        return await tree(uri, *args, **kwargs)

    monkeypatch.setattr(crowded.files, "tree", counting)
    door = Weighing(_room_for_the_values(THE_TALK.text))

    await _spill(_backend(monkeypatch, door), crowded.files)

    assert read.count(f"{ROOT}/person") == 1


async def test_a_part_that_fell_is_told_of_by_its_name_and_the_other_parts_stand(
    monkeypatch, crowded, no_time
):
    told = Told()
    door = Weighing(_room_for_the_values(THE_TALK.text), refusing=("values",))

    spilt = await _spill(_backend(monkeypatch, door), crowded.files, **told.both)

    assert [name for name, chain in spilt.chains.items() if chain.fell] == ["person[values]"]
    assert [group for group, _error in told.fell] == ["person[values]"]
    assert {group for group, _id, _error in told.refused} == {"person[values]"}
    assert spilt.chains["person[health]"].parts and spilt.chains["person[goals]"].parts
    # The file of the spill tells of the parts as of groups, each with its kinds.
    file = json.loads(dump.text_of(spilt))["groups"]
    assert file["person[health]"]["kinds"] == ["health"] and "person" not in file
    assert file["person[values]"]["fell"] and file["person[values]"]["parts"] == []


async def test_a_chain_asked_about_a_part_tells_the_sign_up_with_the_memory_it_read(
    monkeypatch, crowded, no_time
):
    # `chain_of` itself: a fall is its own to tell of, the sign is not a fall.
    told = Told()
    door = Weighing(_room_for_the_values(THE_TALK.text))

    with pytest.raises(GroupInParts) as raised:
        await _chain(_backend(monkeypatch, door), crowded.files, "person", **told.both)

    assert raised.value.parts == (["health"], ["values", "goals"])
    assert len(raised.value.memory.files) == 665 and told.fell == []
    # Asked about a part by its name, with the memory handed in: nothing is read anew.
    monkeypatch.setattr(crowded.files, "tree", None)
    chain = await _chain(
        _backend(monkeypatch, door),
        crowded.files,
        "person",
        only=["values"],
        name="person[values]",
        memory=raised.value.memory,
    )
    assert (chain.group, chain.kinds, chain.fell) == ("person[values]", ("values",), "")


async def test_a_telling_of_a_parting_that_fails_parts_the_group_all_the_same(
    monkeypatch, crowded, no_time, journal
):
    async def on_stage(group, words):
        raise RuntimeError("the store of the tasks is away")

    door = Weighing(_room_for_the_values(THE_TALK.text))

    spilt = await _spill(_backend(monkeypatch, door), crowded.files, on_stage=on_stage)

    assert [name for name in spilt.chains if name.startswith("person")] == [
        "person[health]",
        "person[values]",
        "person[goals]",
    ]
    assert not any(chain.fell for chain in spilt.chains.values())
    assert [
        line
        for level, line, _traced in journal
        if level == "WARNING" and line.startswith("mini extraction of person: could not tell")
    ]
