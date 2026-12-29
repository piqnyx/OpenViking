# piqnyx: an answer the door cut at the output limit is not an answer (PLAN-forma, кусок 3).
# SPDX-License-Identifier: AGPL-3.0
"""What becomes of an answer of the model that ran into the output limit
(`finish_reason` "length") on the ways of the extraction and of the merge.

Upstream's backend hands a request with no tools the text alone: the reason the answer
ended is dropped, and the loop never looks at it either. The parse mends the cut JSON
without a word, and half of the memory is written while the rest is lost in silence. The
proxy hands such an answer on as it came when it cannot cure it itself. Here the cut
answer is an `UnusableAnswer` of its own kind, raised at once and never asked again: the
same request would run into the same limit (Вит: cure it not by a repeat, but by cutting
the part in two). It goes the ready way: for the extraction the part is cut in halves at
once; for the merge the patches of its group go to «unclassified», with one attempt
written down. An answer that was not cut goes as it went, with one request; the loops
nobody asked for take a cut answer as they always did.

The seam: the real OpenAI backend over a stand client of the door, the real loop; phase 2
of a real `Session` over the real compressor, loop and updater (`piqnyx_memory_stand`).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from piqnyx_memory_stand import (
    EXTRACTION,
    GARBAGE,
    MERGE,
    Cut,
    Door,
    Request,
    SessionStand,
    archive,
    assistant,
    honest,
    remember,
    user,
    write_config,
)

from openviking.models.vlm.backends import openai_vlm
from openviking.models.vlm.backends.openai_vlm import OpenAIVLM
from openviking.models.vlm.base import VLMResponse
from openviking.service.task_tracker import TaskStatus
from openviking.session.memory.dataclass import MemoryTypeSchema
from openviking.session.memory.extract_loop import ExtractLoop
from openviking.session.memory.utils.memory_file_utils import MemoryFileUtils
from openviking.utils.piqnyx_persistence import UnusableAnswer, curable, refused_for_its_content
from openviking_cli.utils.config.open_viking_config import OpenVikingConfigSingleton

EXTRACTION_UNUSABLE = "memory extraction: the model's final answer could not be used"
MERGE_UNUSABLE = "memory merge: the model's final answer could not be used"
# An answer that cannot be used and was not cut (`test_piqnyx_unusable_answer.py`): the loop
# asks a merge twice before it gives up, the merge repeats the loop three times more at once
# (`_MEMORY_EXTRACTION_MAX_RETRIES`). A cut answer is asked once.
ASKS_OF_A_MERGE = 2
RUNS_OF_A_STEP = 4
# The kind of the error a cut answer raises; told by its name, so that a test of it on code
# without it fails on what it says, not on an import.
CUT_KIND = "AnswerCutAtTheLimit"


def entity(name: str) -> str:
    return f"viking://user/default/memories/entities/person/{name}.md"


def cut_short(answer: str) -> Cut:
    """An answer of several entities as the door cuts it: right after the first one. The
    parse mends what is left into an answer of that one entity alone."""
    return Cut(answer[: answer.index("}, {") + 1])


@pytest.fixture(autouse=True)
def config_of_its_own(monkeypatch, tmp_path):
    config = tmp_path / "ov.conf"
    monkeypatch.setenv("OPENVIKING_CONFIG_FILE", str(config))
    write_config(config, tmp_path / "data")
    yield
    OpenVikingConfigSingleton.reset_instance()


def refused(stand: SessionStand, index: int = 1):
    return (stand.storage.marker(archive(index), ".meta.json") or {}).get("refused_messages") or []


def done_ids(stand: SessionStand, index: int = 1):
    done = stand.storage.marker(archive(index), ".done")
    return None if done is None else done["completed_memory_steps"].get("long_term")


# --- the backend: the reason the answer ended reaches whoever asked ---


class _Client:
    """The client of the door for the backend alone: the same words and end every time."""

    def __init__(self, content, finish, model=None):
        self.content = content
        self.finish = finish
        self.model = model
        self.bodies = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **body):
        self.bodies.append(body)
        message = SimpleNamespace(content=self.content, tool_calls=None)
        said = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason=self.finish)], usage=None
        )
        if self.model is not None:
            said.model = self.model
        return said


def _backend(monkeypatch, client: _Client) -> OpenAIVLM:
    # The price handle of the proxy is not asked: nothing of a test leaves the process.
    monkeypatch.setenv("OPENVIKING_PHASE2_PRICE_URL", "")
    vlm = OpenAIVLM(
        {
            "provider": "openai",
            "api_key": "none",
            "api_base": "http://127.0.0.1:9/v1",
            "model": "none",
        }
    )
    monkeypatch.setattr(vlm, "get_async_client", lambda: client)
    return vlm


@pytest.mark.asyncio
async def test_a_cut_answer_with_no_tools_is_its_text_and_says_it_was_cut(monkeypatch):
    client = _Client('  <think>thoughts</think>{"entities": [  ', "length")
    answer = await _backend(monkeypatch, client).get_completion_async(
        messages=[{"role": "user", "content": "words"}]
    )

    # The text is what it always was: the thoughts and the blanks taken off.
    assert isinstance(answer, str)
    assert answer == '{"entities": ['
    assert getattr(answer, "finish_reason", None) == "length"
    assert len(client.bodies) == 1 and "tools" not in client.bodies[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", ["stop", None])
async def test_an_answer_that_ended_as_it_should_is_the_same_plain_string(monkeypatch, finish):
    answer = await _backend(monkeypatch, _Client(" words ", finish)).get_completion_async(
        messages=[{"role": "user", "content": "words"}]
    )

    assert type(answer) is str
    assert answer == "words"
    assert not hasattr(answer, "finish_reason")


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", ["content_filter", "tool_calls", "anything else"])
@pytest.mark.parametrize("content", [" words ", "", None])
async def test_an_answer_the_door_stopped_is_its_text_and_says_why(monkeypatch, finish, content):
    # piqnyx (TZ-mini 7.1, шаг О5): an answer ended neither at its end nor at the output limit --
    # stopped for its content in the middle of the text, as the proxy hands such an answer on.
    answer = await _backend(monkeypatch, _Client(content, finish)).get_completion_async(
        messages=[{"role": "user", "content": "words"}]
    )

    # A string for every caller, as before; the door's reason stays on it for whoever asks.
    assert isinstance(answer, str)
    assert answer == (content or "").strip()
    assert getattr(answer, "finish_reason", None) == finish


@pytest.mark.asyncio
async def test_a_cut_answer_with_tools_still_says_so_as_it_did(monkeypatch):
    tools = [{"type": "function", "function": {"name": "read", "parameters": {}}}]
    answer = await _backend(monkeypatch, _Client("words", "length")).get_completion_async(
        messages=[{"role": "user", "content": "words"}], tools=tools, tool_choice="auto"
    )

    assert isinstance(answer, VLMResponse)
    assert answer.content == "words" and answer.finish_reason == "length"


# --- the loop: ours raises it, upstream's goes as it went ---


class _PlainProvider:
    """A provider with no tools, as the merge's is."""

    read_file_contents: dict = {}

    def get_memory_schemas(self, ctx):
        return [
            MemoryTypeSchema(
                memory_type="preferences",
                description="Preferences",
                directory="viking://user/{user_space}/memories/preferences",
                filename_template="{topic}.md",
                fields=[],
            )
        ]

    def get_tools(self):
        return []

    def get_extract_context(self):
        return Mock()

    def get_output_language(self):
        return "en"

    def instruction(self):
        return "Extract memory operations."

    async def prefetch(self):
        return []


class _Model:
    """A model that gives the loop one answer, as it is, every time."""

    model = "test-model"

    def __init__(self, answer):
        self.answer = answer
        self.asked = 0

    async def get_completion_async(self, **kwargs):
        self.asked += 1
        return self.answer


def _loop(model, **kwargs) -> ExtractLoop:
    return ExtractLoop(
        vlm=model,
        viking_fs=Mock(),
        context_provider=_PlainProvider(),
        isolation_handler=SimpleNamespace(get_read_scope=lambda: None),
        **kwargs,
    )


READABLE = '{"preferences": [], "delete_ids": []}'


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [READABLE, '{"preferences": [', "", None])
async def test_our_loop_takes_a_cut_answer_from_the_backend_for_one_that_cannot_be_used(
    monkeypatch, content
):
    client = _Client(content, "length")
    loop = _loop(_backend(monkeypatch, client), max_iterations=1, unusable_answer_as="memory merge")
    with pytest.raises(UnusableAnswer) as caught:
        await loop.run()

    error = caught.value
    assert str(error) == f"{MERGE_UNUSABLE} (length)"
    assert type(error).__name__ == CUT_KIND
    # Raised at the first cut answer, with no ask for the format after it.
    assert len(client.bodies) == 1
    # The step's way with it: a refusal of that content -- the part is cut; never a thing to
    # wait out.
    assert refused_for_its_content(error) is True
    assert curable(error) is None
    assert error.__cause__ is None and error.__context__ is None
    assert all("tools" not in body for body in client.bodies)


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [READABLE, '{"preferences": [', "", None])
async def test_our_loop_takes_a_cut_answer_with_tools_for_one_that_cannot_be_used(content):
    model = _Model(VLMResponse(content=content, finish_reason="length"))
    with pytest.raises(UnusableAnswer) as caught:
        await _loop(model, max_iterations=1, unusable_answer_as="memory extraction").run()

    assert str(caught.value) == f"{EXTRACTION_UNUSABLE} (length)"
    assert type(caught.value).__name__ == CUT_KIND
    assert model.asked == 1


@pytest.mark.asyncio
async def test_our_loop_raises_a_cut_answer_at_once_even_before_its_last_round():
    # Three rounds and the read tool given, as the extraction has them: the first cut answer
    # ends the run.
    model = _Model(VLMResponse(content=READABLE, finish_reason="length"))
    with pytest.raises(UnusableAnswer) as caught:
        await _loop(model, max_iterations=3, unusable_answer_as="memory extraction").run()

    assert type(caught.value).__name__ == CUT_KIND
    assert model.asked == 1


@pytest.mark.asyncio
async def test_our_loop_still_takes_an_answer_that_was_not_cut(monkeypatch):
    client = _Client(READABLE, "stop")
    operations, _tools = await _loop(
        _backend(monkeypatch, client), max_iterations=1, unusable_answer_as="memory merge"
    ).run()

    assert operations.upsert_operations == [] and operations.errors == []
    assert len(client.bodies) == 1


@pytest.mark.asyncio
async def test_the_loop_nobody_asked_still_reads_a_cut_answer_as_it_did(monkeypatch):
    # The agent kinds, v2, training and upstream's tests use the loop as it was.
    client = _Client(READABLE, "length")
    operations, _tools = await _loop(_backend(monkeypatch, client), max_iterations=1).run()

    assert operations.upsert_operations == [] and operations.errors == []
    assert len(client.bodies) == 1


# --- the seam: phase 2 of a session ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "eager_prefetch, tools_given",
    # Upstream's default prefetches the files and gives no tools: the answer comes back as
    # text. Without it the first ask of a run carries the read tool and its answer comes back
    # whole (`VLMResponse`).
    [(None, {False}), (False, {True})],
)
async def test_a_cut_extraction_is_cut_in_halves_at_once_and_nothing_is_lost(
    monkeypatch, tmp_path, eager_prefetch, tools_given
):
    # The answer for both turns runs into the limit; the answer for one turn fits.
    def too_long_for_two(request: Request):
        if len(request.names) > 1:
            return cut_short(honest(request))
        return honest(request)

    stand = SessionStand(
        monkeypatch,
        tmp_path,
        door=Door(extraction=too_long_for_two),
        eager_prefetch=eager_prefetch,
    )
    turns = [remember(1, "anna"), assistant(1), remember(2, "boris"), assistant(2)]
    await stand.run(1, turns, "t1")
    await stand.close()

    # Upstream writes anna and loses boris in silence, with one request.
    assert stand.storage.memories() == [entity("anna"), entity("boris")]
    assert refused(stand) == []
    assert done_ids(stand) == ["a1", "a2", "u1", "u2"]
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
    # The whole part is asked once and not again; then each half once, with no merge (one
    # entity an answer).
    whole = stand.door.requests[:1]
    assert sorted(whole[0].names) == ["anna", "boris"]
    halves = stand.door.requests[1:]
    assert [request.names for request in halves] == [["anna"], ["boris"]]
    assert [request.kind for request in stand.door.requests] == [EXTRACTION] * 3
    # The cut reaches the loop on either way the answer comes back.
    assert {bool(request.tools) for request in whole} == tools_given


@pytest.mark.asyncio
async def test_the_message_whose_answer_never_fits_is_left_out_with_a_record(monkeypatch, tmp_path):
    # The answer for one message runs into the limit whatever stands beside it. The part is
    # cut down to that message, one request a part; the others give their facts, and the one
    # left out is written into the archive's meta, as for an answer that cannot be used.
    def long_for_boris(request: Request):
        answer = honest(request)
        if any("long" in words for words in request.said):
            return Cut(answer[: len(answer) // 2])
        return answer

    stand = SessionStand(monkeypatch, tmp_path, door=Door(extraction=long_for_boris))
    turns = [
        remember(1, "anna"),
        assistant(1),
        user(2, "long remember boris"),
        assistant(2),
        remember(3, "vera"),
        assistant(3),
    ]
    await stand.run(1, turns, "t1")
    await stand.close()

    assert stand.storage.memories() == [entity("anna"), entity("vera")]
    records = refused(stand)
    assert [(record["step"], record["message_id"]) for record in records] == [
        ("long_term_memory_extraction", "u2")
    ]
    assert records[0]["reason"] == f"{EXTRACTION_UNUSABLE} (length)"
    assert done_ids(stand) == ["a1", "a2", "a3", "u1", "u2", "u3"]
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
    # Four parts hold the long one on the way down (all six, the last two turns, the second
    # turn, its question alone), one request each; three parts fit, one request each.
    assert len(stand.door.requests) == 4 + 3


@pytest.mark.asyncio
async def test_a_cut_merge_lays_its_patches_in_unclassified_at_once(monkeypatch, tmp_path):
    stand = SessionStand(
        monkeypatch, tmp_path, door=Door(merge=lambda request: cut_short(honest(request)))
    )
    turn = [remember(1, "anna", "boris"), assistant(1)]
    await stand.run(1, turn, "t1")
    await stand.close()

    # Upstream lays anna and loses boris in silence.
    assert [uri for uri in stand.storage.memories() if "/unclassified/" not in uri] == []
    laid_aside = [uri for uri in stand.storage.memories() if "/memories/unclassified/" in uri]
    assert len(laid_aside) == 2
    for uri in laid_aside:
        mark = MemoryFileUtils.read(stand.storage.files[uri]).extra_fields["unclassified"]
        assert mark["details"]["error"] == f"{MERGE_UNUSABLE} (length)"
        # One attempt, and the record says so.
        assert mark["details"]["attempts"] == 1
        assert mark["why"] == f"попыток: 1, годного ответа нет ({MERGE_UNUSABLE} (length))"
    # One extraction, one merge: the merge is not asked again.
    assert [request.kind for request in stand.door.requests] == [EXTRACTION, MERGE]
    assert done_ids(stand) == ["a1", "u1"]
    assert refused(stand) == []
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_answers_that_were_not_cut_go_as_they_went(monkeypatch, tmp_path):
    stand = SessionStand(monkeypatch, tmp_path, door=Door())
    turn = [remember(1, "anna", "boris"), assistant(1)]
    await stand.run(1, turn, "t1")
    await stand.close()

    assert stand.storage.memories() == [entity("anna"), entity("boris")]
    assert [request.kind for request in stand.door.requests] == [EXTRACTION, MERGE]
    assert refused(stand) == []
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_a_merge_answer_that_cannot_be_read_is_still_asked_again_and_says_four(
    monkeypatch, tmp_path
):
    # An answer that cannot be used and was not cut goes as it went: the merge is asked again,
    # and the record tells the attempts of the main run and the quick repeats.
    stand = SessionStand(monkeypatch, tmp_path, door=Door(merge=lambda request: GARBAGE))
    turn = [remember(1, "anna", "boris"), assistant(1)]
    await stand.run(1, turn, "t1")
    await stand.close()

    laid_aside = [uri for uri in stand.storage.memories() if "/memories/unclassified/" in uri]
    assert len(laid_aside) == 2
    for uri in laid_aside:
        mark = MemoryFileUtils.read(stand.storage.files[uri]).extra_fields["unclassified"]
        assert mark["details"]["attempts"] == RUNS_OF_A_STEP
        assert mark["why"].startswith(f"попыток: {RUNS_OF_A_STEP}, годного ответа нет ")
    assert [request.kind for request in stand.door.requests] == [EXTRACTION] + [MERGE] * (
        RUNS_OF_A_STEP * ASKS_OF_A_MERGE
    )


# --- which model answered (TZ-mini 14.1, шаг О8) ---


@pytest.mark.asyncio
async def test_the_backend_remembers_which_model_gave_the_last_answer(monkeypatch):
    # The settings ask for the model «none»; the answer of the door names the one that gave it.
    backend = _backend(monkeypatch, _Client(" words ", "stop", model="a-lesser-model"))
    answer = await backend.get_completion_async(messages=[{"role": "user", "content": "words"}])

    # What the backend gives is what it always was; who answered is beside it.
    assert type(answer) is str and answer == "words"
    assert openai_vlm.answered_by() == "a-lesser-model"

    openai_vlm.forget_who_answered()
    assert openai_vlm.answered_by() == ""


@pytest.mark.asyncio
async def test_an_answer_that_names_no_model_is_remembered_as_such(monkeypatch):
    named = _backend(monkeypatch, _Client("words", "stop", model="the-other"))
    await named.get_completion_async(messages=[{"role": "user", "content": "words"}])
    unnamed = _backend(monkeypatch, _Client("words", "stop"))
    await unnamed.get_completion_async(messages=[{"role": "user", "content": "words"}])

    assert openai_vlm.answered_by() == ""
