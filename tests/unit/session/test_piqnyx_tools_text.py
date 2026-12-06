# piqnyx: the words about tools match the tools the request carries (PLAN-instrumenty, step 1).
# SPDX-License-Identifier: AGPL-3.0
"""What the model is told about tools, read off the body that goes to the door.

Upstream's extraction text tells the model to use read and search tools, and the server
gives it none (`memory.eager_prefetch`, on by default) or only `read`. A weak model lets
that pass; gemini-4-hydrogen answered a live conversation with nothing, twice
(MALFORMED_FUNCTION_CALL, 27.11.2026). The merge request opened with «You have reached
the maximum number of tool call iterations» on its first and only round.

The seam is the request body: the compressor, the providers, the loop, the updater and
the OpenAI backend are real (`piqnyx_memory_stand`), the door's client writes down what
it was handed. Every claim about tools is checked against the `tools` key of that body.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from piqnyx_memory_stand import (
    EXTRACTION,
    GARBAGE,
    MERGE,
    Door,
    MemoryStand,
    Request,
    assistant,
    call_read,
    honest,
    remember,
    user,
    write_config,
)

from openviking.session.memory.agent_trajectory_context_provider import (
    AgentTrajectoryContextProvider,
)
from openviking.session.memory.dataclass import MemoryTypeSchema
from openviking.session.memory.extract_loop import ExtractLoop
from openviking.session.memory.patch_merge_context_provider import PatchMergeContextProvider
from openviking.session.memory.session_extract_context_provider import (
    SessionExtractContextProvider,
)
from openviking_cli.utils.config.open_viking_config import OpenVikingConfigSingleton

# The sentence measured on gemini-4-hydrogen and on the lite, 27-29.11.2026.
MEASURED = (
    "No tools are available in this request: the pre-fetched search and read results below "
    "are all the existing memory you get. Do not call any function."
)
# The measured text from «## Workflow» to «## Target Output Language», letter for letter
# (`system-our-fix.workflow.txt` of the measuring session, sha256 b0726c02...0bef4b4).
MEASURED_BLOCK = """## Workflow
1. Analyze the conversation and pre-fetched context
2. Output ONLY a JSON object (no extra text before or after)

## Critical
- No tools are available in this request: the pre-fetched search and read results below are all the existing memory you get. Do not call any function.

## Target Output Language
"""
# Upstream's four lines about tools in the extraction text.
USE_TOOLS = "If you need more information, use the available tools (read/search)"
ONLY_READ_AND_SEARCH = "ONLY read and search tools are available - DO NOT use write tool"
READ_BEFORE_EDIT = (
    "Before editing ANY existing memory file, you MUST first read its complete content"
)
READ_ONLY_LISTED = "ONLY read URIs that are explicitly listed in ls/search tool results"
FOUR_LINES = (USE_TOOLS, ONLY_READ_AND_SEARCH, READ_BEFORE_EDIT, READ_ONLY_LISTED)

AFTER_EXPLORING = "After exploring, analyze the conversation"
ALL_IN_ONE = "output ALL memory write/edit/delete operations in a single response"
READ_TOOL_ACCEPTS = (
    "The read tool accepts `uri`, optional `offset` (0-indexed), and optional `limit`."
)
READ_RESULT_SHAPE = "each visible line is prefixed with `line_number<TAB>`"
ITERATIONS = (
    "You have reached the maximum number of tool call iterations. Do not call any more tools."
)
NONE_NOW = "No tools are available in this request. Do not call any function."
NONE_FROM_NOW = "No tools are available from this request on. Do not call any function."
FINAL = "Return your final result now as ONLY a valid JSON object matching the required schema."
ASK_AGAIN = "Your previous output could not be parsed as valid JSON."
UNREAD_NOTE = (
    "Note: The files above were automatically read because they exist and you didn't read "
    "them before deciding to write. Please consider the existing content when making write "
    "decisions. You can now output updated operations."
)
ANNA = "viking://user/default/memories/entities/person/anna.md"

# Words that offer a tool, and words that deny there is one.
OFFERS = (
    "use the available tools",
    "tool is available",
    "tools are available -",
    READ_TOOL_ACCEPTS,
)
DENIALS = ("No tools are available", "Do not call tools.")


def words_match_the_body(request: Request) -> None:
    """The last thing the request says about tools is what its body carries."""
    text = request.text
    last_offer = max(text.rfind(words) for words in OFFERS)
    last_denial = max(text.rfind(words) for words in DENIALS)
    if request.tools:
        assert "tool_choice" in request.body
        assert last_offer >= 0, f"request {request.number} carries tools and never says so"
        assert last_denial < 0, f"request {request.number} carries tools and says there are none"
    else:
        assert "tools" not in request.body and "tool_choice" not in request.body
        assert last_denial >= 0, f"request {request.number} carries no tools and never says so"
        assert last_offer < last_denial, (
            f"request {request.number} carries no tools, and the last word on tools offers one"
        )


@pytest.fixture(autouse=True)
def config_of_its_own(monkeypatch, tmp_path):
    config = tmp_path / "ov.conf"
    monkeypatch.setenv("OPENVIKING_CONFIG_FILE", str(config))
    write_config(config, tmp_path / "data")
    yield
    OpenVikingConfigSingleton.reset_instance()


@pytest.fixture
def stands(monkeypatch, tmp_path):
    def make(**kwargs) -> MemoryStand:
        return MemoryStand(monkeypatch, tmp_path, **kwargs)

    return make


@pytest.mark.asyncio
async def test_extraction_with_no_tools_is_told_there_are_none(stands):
    # The server's case: `eager_prefetch` is not set, so it is on, and the body has no tools.
    stand = stands(door=Door())
    await stand.extract([remember(1, "anna"), assistant(1)])
    await stand.close()

    assert [request.kind for request in stand.door.requests] == [EXTRACTION]
    request = stand.door.requests[0]
    assert request.tools == [] and "tools" not in request.body
    assert MEASURED in MEASURED_BLOCK and MEASURED_BLOCK in request.system
    for line in FOUR_LINES:
        assert line not in request.text, line
    assert "When you have enough information" not in request.text
    assert AFTER_EXPLORING not in request.text
    assert READ_TOOL_ACCEPTS not in request.text
    # What is true without tools stays: the shape of the read results that are prefetched,
    # and the ask to answer with everything at once.
    assert READ_RESULT_SHAPE in request.system
    assert ALL_IN_ONE in request.text
    words_match_the_body(request)
    assert stand.storage.memories() == [ANNA]


@pytest.mark.asyncio
async def test_extraction_with_the_read_tool_names_that_tool_and_no_other(stands):
    stand = stands(door=Door(), eager_prefetch=False)
    await stand.extract([remember(1, "anna"), assistant(1)])
    await stand.close()

    request = stand.door.requests[0]
    assert request.kind == EXTRACTION and request.tools == ["read"]
    assert "If you need more information, use the available tools (read)" in request.system
    assert "ONLY the read tool is available - DO NOT use write tool" in request.system
    assert USE_TOOLS not in request.text and ONLY_READ_AND_SEARCH not in request.text
    assert "search tools are available" not in request.text
    # With `read` in hand these are things the model can do, and they stay.
    assert READ_BEFORE_EDIT in request.system and READ_ONLY_LISTED in request.system
    assert AFTER_EXPLORING in request.text
    assert READ_TOOL_ACCEPTS in request.system
    assert MEASURED not in request.text
    words_match_the_body(request)


@pytest.mark.asyncio
async def test_the_merge_request_speaks_of_no_tool_call_rounds_it_never_had(stands):
    # Two entities in one answer: the updater asks the door to merge them, once, and that
    # one round is the loop's last.
    stand = stands(door=Door())
    await stand.extract([remember(1, "anna", "boris"), assistant(1)])
    await stand.close()

    assert [request.kind for request in stand.door.requests] == [EXTRACTION, MERGE]
    merge = stand.door.requests[1]
    assert merge.tools == [] and "tools" not in merge.body
    assert "tool call iterations" not in merge.text
    assert "Do not call any more tools" not in merge.text
    assert READ_TOOL_ACCEPTS not in merge.text
    assert "Do not call tools. Output JSON only." in merge.system
    last = merge.messages[-1]["content"]
    assert last.startswith(f"{NONE_NOW} {FINAL}")
    assert '"entities": []' in last and '"delete_ids": []' in last
    words_match_the_body(merge)
    words_match_the_body(stand.door.requests[0])
    assert stand.storage.memories() == [ANNA, ANNA.replace("anna", "boris")]


@pytest.mark.asyncio
async def test_the_last_round_of_an_extraction_with_no_tools_speaks_of_none(stands):
    # Three answers that cannot be read bring the loop to its last round; the fourth is good.
    answers = [GARBAGE, GARBAGE, GARBAGE]

    def flaky(request: Request):
        return answers.pop(0) if answers else honest(request)

    stand = stands(door=Door(extraction=flaky))
    await stand.extract([remember(1, "anna"), assistant(1)])
    await stand.close()

    requests = stand.door.requests
    assert [request.kind for request in requests] == [EXTRACTION] * 4
    assert ASK_AGAIN in requests[1].messages[-1]["content"]
    last = requests[3].messages[-1]["content"]
    assert last.startswith(f"{NONE_NOW} {FINAL}")
    for request in requests:
        assert "tool call iterations" not in request.text
        assert "Do not call any more tools" not in request.text
        words_match_the_body(request)
    assert stand.storage.memories() == [ANNA]


@pytest.mark.asyncio
async def test_tools_taken_away_after_a_bad_answer_are_said_to_be_gone(stands):
    # With `read` given, an answer that cannot be read makes the loop stop giving tools.
    # The system text still offers `read`; the next request must say it is gone.
    answers = [GARBAGE]

    def flaky(request: Request):
        return answers.pop(0) if answers else honest(request)

    stand = stands(door=Door(extraction=flaky), eager_prefetch=False)
    await stand.extract([remember(1, "anna"), assistant(1)])
    await stand.close()

    first, second = stand.door.requests
    assert first.tools == ["read"] and second.tools == []
    assert [message["content"] for message in second.messages[-2:]] == [
        (
            "Your previous output could not be parsed as valid JSON. "
            "Please output ONLY a valid JSON object matching the required schema. "
            "Do not include any explanation, markdown formatting, or text outside the JSON."
        ),
        NONE_FROM_NOW,
    ]
    words_match_the_body(first)
    words_match_the_body(second)


@pytest.mark.asyncio
async def test_tools_gone_are_said_to_be_gone_once_however_many_rounds_follow(stands):
    # piqnyx (PLAN-forma, кусок 5): once taken away, the tools stay away for the rest of the
    # run, and the next answers cannot be read either: two rounds without tools follow before
    # the last. The words that they are gone are said once, on the first of them; every later
    # request carries them once still, as part of the conversation, not once more a round.
    answers = [GARBAGE, GARBAGE, GARBAGE]

    def flaky(request: Request):
        return answers.pop(0) if answers else honest(request)

    stand = stands(door=Door(extraction=flaky), eager_prefetch=False)
    await stand.extract([remember(1, "anna"), assistant(1)])
    await stand.close()

    requests = stand.door.requests
    assert [request.tools for request in requests] == [["read"], [], [], []]
    assert [request.text.count(NONE_FROM_NOW) for request in requests] == [0, 1, 1, 1]
    assert requests[1].messages[-1]["content"] == NONE_FROM_NOW
    for request in requests:
        words_match_the_body(request)
    assert stand.storage.memories() == [ANNA]


@pytest.mark.asyncio
async def test_the_last_round_with_tools_keeps_upstreams_words_and_the_next_says_they_are_gone(
    stands,
):
    # The model reads on every round, the last one too; the loop then gives one round
    # more, with no tools. Upstream's words about the rounds are true on the third
    # request and are kept; the fourth carries no tools and says so.
    missing = "viking://user/default/memories/entities/person/nobody.md"
    reads = [call_read(missing), call_read(missing), call_read(missing)]

    def reader(request: Request):
        return reads.pop(0) if reads else honest(request)

    stand = stands(door=Door(extraction=reader), eager_prefetch=False)
    await stand.extract([remember(1, "anna"), assistant(1)])
    await stand.close()

    requests = stand.door.requests
    assert [request.tools for request in requests] == [["read"], ["read"], ["read"], []]
    assert requests[2].messages[-1]["content"].startswith(f"{ITERATIONS} {FINAL}")
    assert requests[3].messages[-1]["content"].startswith(f"{NONE_NOW} {FINAL}")
    assert NONE_FROM_NOW not in requests[3].text
    for request in requests:
        words_match_the_body(request)


# What upstream's bridge writes into a session when a resource is deleted
# (`resource_memory_link_service._build_resource_deletion_message`).
RESOURCE_DELETED = (
    "## Resource Deletion\n"
    "Resource URI: viking://resources/images/ryoma\n"
    "Deleted at: 2026-12-03T00:00:00+00:00\n"
    "Recursive delete: false\n"
    "Affected memory URIs:\n"
    f"- {ANNA}\n\n"
    "Update existing mutable memories that mention or depend on this resource."
)
WHAT_TO_DO_ABOUT_IT = (
    "For `## Resource Deletion` blocks, update existing mutable memories that mention or "
    "depend on the deleted resource."
)
MAY_ALSO_BE_READ = (
    "returned by previous tool calls, or listed under the system-generated "
    "`## Resource Deletion` block's `Affected memory URIs`"
)


@pytest.mark.asyncio
async def test_a_deleted_resource_with_no_tools_keeps_the_measured_words(stands):
    # Upstream hangs on its line about reading a list of what else may be read: the
    # memories a deleted resource touches. With no tools there is no such line and
    # nothing to read with: the measured text stands as it is. What to do about the
    # deletion is said in a section of its own, and that stays.
    stand = stands(door=Door())
    await stand.extract([user(1, RESOURCE_DELETED)])
    await stand.close()

    request = stand.door.requests[0]
    assert request.tools == []
    assert MEASURED_BLOCK in request.system
    assert "## Resource URI Handling" in request.system
    assert WHAT_TO_DO_ABOUT_IT in request.system
    assert "block's `Affected memory URIs`" not in request.system
    words_match_the_body(request)


@pytest.mark.asyncio
async def test_a_deleted_resource_with_the_read_tool_keeps_upstreams_list_of_what_to_read(stands):
    stand = stands(door=Door(), eager_prefetch=False)
    await stand.extract([user(1, RESOURCE_DELETED)])
    await stand.close()

    request = stand.door.requests[0]
    assert request.tools == ["read"]
    assert f"{READ_ONLY_LISTED}, {MAY_ALSO_BE_READ}\n" in request.system
    assert WHAT_TO_DO_ABOUT_IT in request.system
    words_match_the_body(request)


async def _answer_about_a_file_the_search_did_not_bring(stands, **kwargs) -> Request:
    """An answer that writes to a memory file which exists and was not prefetched: the
    loop reads the file itself, tells the model so and asks again. That second ask."""
    stand = stands(door=Door(), **kwargs)
    await stand.extract([remember(1, "anna"), assistant(1)])
    stand.storage.hidden_from_search.add(ANNA)
    await stand.extract([remember(2, "anna"), assistant(2)], archive_index=2)
    await stand.close()

    first, second, third = stand.door.requests
    assert ANNA not in second.text and ANNA in third.text
    words_match_the_body(third)
    return third


@pytest.mark.asyncio
async def test_a_file_read_for_a_model_with_no_tools_is_not_held_against_it(stands):
    request = await _answer_about_a_file_the_search_did_not_bring(stands)

    assert request.tools == []
    assert request.messages[-1]["content"] == (
        "Note: The files above were automatically read because they already exist. "
        "Please consider the existing content when making write decisions. "
        "You can now output updated operations."
    )
    assert "you didn't read them" not in request.text


@pytest.mark.asyncio
async def test_a_file_read_for_a_model_with_the_read_tool_keeps_upstreams_note(stands):
    request = await _answer_about_a_file_the_search_did_not_bring(stands, eager_prefetch=False)

    assert request.tools == ["read"]
    assert request.messages[-1]["content"] == UNREAD_NOTE


# --- what must not change: the others who use the same loop and the same provider ---


def _switched(provider) -> bool:
    """Whether the provider asks for words that follow the tools; off when it has no say."""
    return getattr(provider, "tools_told_as_given", False) is True


# Upstream's extraction text down to where the words about tools end, letter for letter.
UPSTREAM_HEAD = """You are a memory extraction agent. Your task is to analyze conversations and update memories.

## Workflow
1. Analyze the conversation and pre-fetched context
2. If you need more information, use the available tools (read/search)
3. When you have enough information, output ONLY a JSON object (no extra text before or after)

## Critical
- ONLY read and search tools are available - DO NOT use write tool
- Before editing ANY existing memory file, you MUST first read its complete content
- ONLY read URIs that are explicitly listed in ls/search tool results, returned by previous tool calls

## Target Output Language
"""
UPSTREAM_TAIL = (
    "\n\nAfter exploring, analyze the conversation and output ALL memory write/edit/delete "
    "operations in a single response. Do not output operations one at a time - gather all "
    "changes first, then return them together."
)
UPSTREAM_READ_RULES = (
    "## Read Format Rules\n"
    "- The read tool accepts `uri`, optional `offset` (0-indexed), and optional `limit`.\n"
    "- Read content is returned in Claude Code format: each visible line is prefixed with "
    "`line_number<TAB>`.\n"
)
UPSTREAM_LAST_ROUND = (
    "You have reached the maximum number of tool call iterations. "
    "Do not call any more tools. Return your final result now as ONLY a valid JSON object "
    "matching the required schema. Do not include explanations or markdown. "
    "If there are no memory changes, return this exact empty-shape JSON with all fields present:\n"
    '{\n  "delete_ids": [],\n  "preferences": []\n}'
)


@pytest.mark.parametrize("switch", ["untouched", "a mock", "one"])
def test_a_provider_nobody_switched_keeps_upstreams_words(switch):
    # Only the value True switches, on the provider as in the loop.
    provider = SessionExtractContextProvider(messages=[remember(1, "anna")])
    if switch == "a mock":
        provider.tools_told_as_given = Mock()
    elif switch == "one":
        provider.tools_told_as_given = 1
    assert _switched(provider) is False
    assert provider.instruction().startswith(UPSTREAM_HEAD)
    assert provider._build_conversation_message()["content"].endswith(UPSTREAM_TAIL)


def test_the_agent_providers_are_not_switched():
    trajectories = AgentTrajectoryContextProvider(messages=[remember(1, "anna")])
    assert _switched(trajectories) is False
    assert _switched(trajectories._skill_provider) is False
    assert trajectories.instruction() == (
        "You are an extraction agent. Analyze the archived conversation, use read when "
        "needed, and output only JSON that matches the schema descriptions."
    )
    assert trajectories._build_conversation_message()["content"].endswith(UPSTREAM_TAIL)
    merge = PatchMergeContextProvider(memory_type="entities", patches=[])
    assert _switched(merge) is False


class _PlainProvider:
    """A provider of somebody else's, as upstream's tests write one: no switch on it."""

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
    model = "test-model"

    def __init__(self):
        self.seen = []

    async def get_completion_async(self, **kwargs):
        self.seen.append([dict(message) for message in kwargs["messages"]])
        return '{"preferences": [], "delete_ids": []}'


@pytest.mark.asyncio
@pytest.mark.parametrize("switch", ["absent", "a mock", "one"])
async def test_the_loop_keeps_upstreams_words_for_a_provider_that_is_not_switched(switch):
    # Only the value True switches: a Mock stands for a provider in upstream's tests, and
    # any attribute of a Mock is truthy.
    provider = _PlainProvider()
    if switch == "a mock":
        provider.tools_told_as_given = Mock()
    elif switch == "one":
        provider.tools_told_as_given = 1
    model = _Model()
    loop = ExtractLoop(
        vlm=model,
        viking_fs=Mock(),
        context_provider=provider,
        isolation_handler=SimpleNamespace(get_read_scope=lambda: None),
        max_iterations=1,
    )
    await loop.run()

    (messages,) = model.seen
    assert UPSTREAM_READ_RULES in messages[0]["content"]
    assert messages[-1]["content"] == UPSTREAM_LAST_ROUND
