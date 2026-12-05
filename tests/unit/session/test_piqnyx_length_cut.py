# piqnyx: an answer the door cut at the output limit is not an answer (PLAN-forma, кусок 3).
# SPDX-License-Identifier: AGPL-3.0
"""What becomes of an answer of the model that ran into the output limit
(`finish_reason` "length") on the ways of the extraction and of the merge.

Upstream's backend hands a request with no tools the text alone: the reason the answer
ended is dropped, and the loop never looks at it either. The parse mends the cut JSON
without a word, and half of the memory is written while the rest is lost in silence. The
proxy hands such an answer on as it came when it cannot cure it itself. Here the cut
answer is an `UnusableAnswer`, the way an empty one is, and goes the ready way: for the
extraction the step's quick repeats, then the part cut in halves; for the merge its own
repeats, then the patches of its group in «unclassified». An answer that was not cut
goes as it went, with one request; the loops nobody asked for take a cut answer as they
always did.

The seam: the real OpenAI backend over a stand client of the door, the real loop; phase 2
of a real `Session` over the real compressor, loop and updater (`piqnyx_memory_stand`).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from piqnyx_memory_stand import (
    EXTRACTION,
    MERGE,
    Cut,
    Door,
    Request,
    SessionStand,
    archive,
    assistant,
    honest,
    remember,
    write_config,
)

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
# As for an empty answer (`test_piqnyx_unusable_answer.py`): the loop asks an extraction four
# times before it gives up, a merge twice; the step and the merge repeat a loop three times
# more at once (`_MEMORY_EXTRACTION_MAX_RETRIES`).
ASKS_OF_AN_EXTRACTION = 4
ASKS_OF_A_MERGE = 2
RUNS_OF_A_STEP = 4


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

    def __init__(self, content, finish):
        self.content = content
        self.finish = finish
        self.bodies = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **body):
        self.bodies.append(body)
        message = SimpleNamespace(content=self.content, tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason=self.finish)], usage=None
        )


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
@pytest.mark.parametrize("finish", ["stop", "content_filter", "tool_calls", None])
async def test_an_answer_that_was_not_cut_is_the_same_plain_string(monkeypatch, finish):
    answer = await _backend(monkeypatch, _Client(" words ", finish)).get_completion_async(
        messages=[{"role": "user", "content": "words"}]
    )

    assert type(answer) is str
    assert answer == "words"
    assert not hasattr(answer, "finish_reason")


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
    # The step's way with it, as with an empty answer: asked again at once, then a refusal
    # of that content; never a thing to wait out.
    assert refused_for_its_content(error) is True
    assert curable(error) is None
    assert error.__cause__ is None and error.__context__ is None
    assert len(client.bodies) == ASKS_OF_A_MERGE
    assert all("tools" not in body for body in client.bodies)


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [READABLE, '{"preferences": [', "", None])
async def test_our_loop_takes_a_cut_answer_with_tools_for_one_that_cannot_be_used(content):
    model = _Model(VLMResponse(content=content, finish_reason="length"))
    with pytest.raises(UnusableAnswer) as caught:
        await _loop(model, max_iterations=1, unusable_answer_as="memory extraction").run()

    assert str(caught.value) == f"{EXTRACTION_UNUSABLE} (length)"
    assert model.asked == ASKS_OF_A_MERGE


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
    # Upstream's default prefetches the files and gives no tools: every answer comes back as
    # text. Without it the first ask of a run carries the read tool and its answer comes back
    # whole (`VLMResponse`); the asks after it carry none.
    [(None, {False}), (False, {True, False})],
)
async def test_a_cut_extraction_is_repeated_then_its_part_is_cut_in_halves_and_nothing_is_lost(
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
    # The whole part: the loop's four asks in each of the step's four runs; then each half
    # once, with no merge (one entity an answer).
    whole = stand.door.requests[: RUNS_OF_A_STEP * ASKS_OF_AN_EXTRACTION]
    assert all(sorted(request.names) == ["anna", "boris"] for request in whole)
    halves = stand.door.requests[RUNS_OF_A_STEP * ASKS_OF_AN_EXTRACTION :]
    assert [request.names for request in halves] == [["anna"], ["boris"]]
    assert [request.kind for request in stand.door.requests] == [EXTRACTION] * (
        RUNS_OF_A_STEP * ASKS_OF_AN_EXTRACTION + 2
    )
    # The cut reaches the loop on either way the answer comes back.
    assert {bool(request.tools) for request in whole} == tools_given


@pytest.mark.asyncio
async def test_a_cut_extraction_asked_again_in_the_loop_keeps_every_fact(monkeypatch, tmp_path):
    # Cut once: the loop asks again at once, as for an empty answer, and the next answer fits.
    answers = [True]

    def cut_once(request: Request):
        if answers:
            answers.pop()
            return cut_short(honest(request))
        return honest(request)

    stand = SessionStand(monkeypatch, tmp_path, door=Door(extraction=cut_once))
    turn = [remember(1, "anna", "boris"), assistant(1)]
    await stand.run(1, turn, "t1")
    await stand.close()

    assert stand.storage.memories() == [entity("anna"), entity("boris")]
    # Two entities of one kind in one answer go to the door to be merged.
    assert [request.kind for request in stand.door.requests] == [EXTRACTION, EXTRACTION, MERGE]
    assert refused(stand) == []
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_a_cut_merge_is_asked_again_then_its_patches_lie_in_unclassified(
    monkeypatch, tmp_path
):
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
    # One extraction; then the merge alone, its two asks in each of its four runs.
    assert [request.kind for request in stand.door.requests] == [EXTRACTION] + [MERGE] * (
        RUNS_OF_A_STEP * ASKS_OF_A_MERGE
    )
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
