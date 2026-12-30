# piqnyx: the commit tests of upstream that stood on the old summary, by our rules (TZ-mini, the
# server stage; PLAN-gorizont 3ж).
# SPDX-License-Identifier: AGPL-3.0
"""Seven tests of upstream, rewritten for the rules our summary of an archive lives by.

Upstream wrote them when the summary of an archive (the working memory) swallowed its own
failures: a model that could not be reached, or settings that were a mock, left a stub in its
place and the commit went on. Ours swallows nothing (PIQNYX.md, the stage of 3ж): a model that
cannot be reached is waited for, a failure for good marks the archive, a message the model will
not serve is left out with a record. So the tests stopped reaching what they were written to
check -- the task never ended, or ended «failed» at the summary.

Here they are with the same scenes and the same checks, and one change: the summary answers. Six
come from `tests/session/test_session_commit.py`, word for word but for that; the seventh, from
`tests/session/test_session_retention_integration.py`, checks the outcome our rule gives where
upstream's rule gave another. The seven are taken out of the files of upstream: a test of ours
runs in our image only, and the comparison of the two images no longer stops on them.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from openviking import AsyncOpenViking
from openviking.message import TextPart
from openviking.service.task_tracker import get_task_tracker
from openviking.session import Session
from tests.session.test_session_commit import _marker_exists, _wait_for_task
from tests.session.test_session_retention_integration import _text_message, _write_archive

THE_SUMMARY = "# Working Memory\n\n## Current State\nThe talk so far, in a line."


@pytest.fixture
def summary_answers(monkeypatch):
    """The summary of an archive answers at once, on whichever session the second phase runs.

    Set on the class: a summary set on the test's own session does not reach the second phase.
    """
    asked = []

    async def answered(self, messages, latest_archive_overview="", checkpoint_requests=None):
        del self, latest_archive_overview
        asked.append((len(messages), len(checkpoint_requests or [])))
        return THE_SUMMARY

    monkeypatch.setattr(Session, "_generate_archive_summary_async", answered)
    return asked


@pytest.mark.usefixtures("summary_answers")
class TestCommitWithASummaryThatAnswers:
    """Six tests of `TestCommit`, as upstream wrote them, with a summary that answers."""

    async def test_commit_default_disables_agent_memory_but_keeps_archive(
        self, session_with_messages: Session
    ):
        session_with_messages._agent_evolution_enabled_provider = lambda: False
        session_with_messages._session_compressor.extract_long_term_memories = AsyncMock(
            return_value=[]
        )

        result = await session_with_messages.commit_async()
        task_result = await _wait_for_task(result["task_id"])

        assert result["archived"] is True
        assert task_result["status"] == "completed"
        assert task_result["result"]["agent_evolution_enabled"] is False
        assert "cases" not in task_result["result"]["effective_memory_types"]
        assert "trajectories" not in task_result["result"]["effective_memory_types"]
        assert "experiences" not in task_result["result"]["effective_memory_types"]
        assert task_result["result"]["agent_memory_skip_reason"] == ("agent_evolution_disabled")
        call_kwargs = (
            session_with_messages._session_compressor.extract_long_term_memories.call_args.kwargs
        )
        assert call_kwargs["agent_evolution_enabled"] is False
        assert "cases" not in call_kwargs["allowed_memory_types"]
        assert "trajectories" not in call_kwargs["allowed_memory_types"]
        assert "experiences" not in call_kwargs["allowed_memory_types"]

    async def test_commit_uses_global_setting_and_enables_agent_memory(
        self, session_with_messages: Session
    ):
        session_with_messages._agent_evolution_enabled = True
        session_with_messages._session_compressor.extract_long_term_memories = AsyncMock(
            return_value=[]
        )

        result = await session_with_messages.commit_async()
        task_result = await _wait_for_task(result["task_id"])

        assert task_result["status"] == "completed"
        assert task_result["result"]["agent_evolution_enabled"] is True
        assert "cases" in task_result["result"]["effective_memory_types"]
        assert "trajectories" in task_result["result"]["effective_memory_types"]
        assert "experiences" in task_result["result"]["effective_memory_types"]
        call_kwargs = (
            session_with_messages._session_compressor.extract_long_term_memories.call_args.kwargs
        )
        assert call_kwargs["agent_evolution_enabled"] is True
        assert call_kwargs["allowed_memory_types"] is None

    async def test_commit_skips_session_skills_without_execution_memory_type(
        self, session_with_messages: Session, monkeypatch
    ):
        config = MagicMock()
        config.memory.extraction_enabled = True
        config.memory.session_skill_extraction_enabled = True
        monkeypatch.setattr("openviking.session.session.get_openviking_config", lambda: config)

        session_with_messages._session_compressor.extract_long_term_memories = AsyncMock(
            return_value=[]
        )
        if hasattr(session_with_messages._session_compressor, "extract_execution_memories"):
            session_with_messages._session_compressor.extract_execution_memories = AsyncMock(
                return_value={
                    "contexts": [],
                    "session_skills": [{"uri": "viking://user/test/skills/code-review"}],
                }
            )

        session_with_messages._meta.memory_policy = {"memory_types": ["profile"]}

        result = await session_with_messages.commit_async()
        task_result = await _wait_for_task(result["task_id"])

        assert task_result["status"] == "completed"
        assert task_result["result"]["memories_extracted"] == {}
        assert task_result["result"]["session_skills_extracted"] == 0
        assert "memory_diff_uri" not in task_result["result"]
        session_with_messages._session_compressor.extract_long_term_memories.assert_awaited_once()
        if hasattr(session_with_messages._session_compressor, "extract_execution_memories"):
            session_with_messages._session_compressor.extract_execution_memories.assert_not_awaited()

    async def test_commit_skips_session_skill_extraction_when_disabled(
        self, session_with_messages: Session, monkeypatch
    ):
        config = MagicMock()
        config.memory.extraction_enabled = True
        config.memory.session_skill_extraction_enabled = False
        monkeypatch.setattr("openviking.session.session.get_openviking_config", lambda: config)

        session_with_messages._session_compressor.extract_long_term_memories = AsyncMock(
            return_value=[]
        )
        if hasattr(session_with_messages._session_compressor, "extract_execution_memories"):
            session_with_messages._session_compressor.extract_execution_memories = AsyncMock(
                return_value={"contexts": [], "session_skills": []}
            )

        result = await session_with_messages.commit_async()
        task_result = await _wait_for_task(result["task_id"])

        assert task_result["status"] == "completed"
        assert task_result["result"]["session_skills_extracted"] == 0
        assert task_result["result"]["session_skill_uris"] == []
        assert "memory_diff_uri" not in task_result["result"]
        session_with_messages._session_compressor.extract_long_term_memories.assert_awaited_once()
        if hasattr(session_with_messages._session_compressor, "extract_execution_memories"):
            session_with_messages._session_compressor.extract_execution_memories.assert_awaited_once()
            call_kwargs = session_with_messages._session_compressor.extract_execution_memories.call_args.kwargs
            assert call_kwargs["include_session_skills"] is False

    async def test_commit_routes_peer_memory_with_single_full_context_pass(
        self,
        client: AsyncOpenViking,
        monkeypatch,
    ):
        """Peer memory uses one full-context extraction and operation-level routing."""
        config = MagicMock()
        config.memory.extraction_enabled = True
        config.memory.session_skill_extraction_enabled = True
        monkeypatch.setattr("openviking.session.session.get_openviking_config", lambda: config)

        session = client.session(session_id="peer_memory_role_routing_test")
        long_term_calls: list[dict] = []
        execution_calls: list[dict] = []

        async def fake_extract(
            *,
            messages,
            ctx,
            allowed_memory_types,
            allow_self_memory=True,
            allowed_peer_ids=None,
            **kwargs,
        ):
            del ctx, kwargs
            long_term_calls.append(
                {
                    "allowed_memory_types": set(allowed_memory_types or set()),
                    "allow_self_memory": allow_self_memory,
                    "allowed_peer_ids": set(allowed_peer_ids or set()),
                    "roles": [message.role for message in messages],
                    "peer_ids": [message.peer_id for message in messages],
                }
            )
            return []

        async def fake_execution_extract(
            *,
            messages,
            allowed_memory_types,
            include_session_skills=None,
            **kwargs,
        ):
            del kwargs
            execution_calls.append(
                {
                    "allowed_memory_types": set(allowed_memory_types or set()),
                    "include_session_skills": include_session_skills,
                    "roles": [message.role for message in messages],
                }
            )
            return {"contexts": [], "session_skills": []}

        monkeypatch.setattr(session._session_compressor, "extract_long_term_memories", fake_extract)
        if hasattr(session._session_compressor, "extract_execution_memories"):
            monkeypatch.setattr(
                session._session_compressor, "extract_execution_memories", fake_execution_extract
            )

        session.add_message(
            "user",
            [TextPart("我是 Alice，后续发票问题请优先邮件联系我，邮箱是 alice@example.com。")],
            peer_id="web-visitor-alice",
        )
        session.add_message(
            "assistant",
            [TextPart("收到，我会优先通过邮件联系你，并继续跟进发票问题。")],
            peer_id="web-visitor-alice",
        )

        session._meta.memory_policy = {
            "self": {"enabled": False},
            "peer": {"enabled": True},
            "memory_types": ["profile"],
        }

        result = await session.commit_async()
        task_result = await _wait_for_task(result["task_id"])

        assert task_result["status"] == "completed"
        assert task_result["result"]["memories_extracted"] == {}
        assert long_term_calls == [
            {
                "allowed_memory_types": {
                    "profile",
                },
                "allow_self_memory": False,
                "allowed_peer_ids": {"web-visitor-alice"},
                "roles": ["user", "assistant"],
                "peer_ids": ["web-visitor-alice", "web-visitor-alice"],
            },
        ]
        assert execution_calls == []

    async def test_commit_failed_after_long_term_extraction_failure_does_not_block(
        self, client: AsyncOpenViking
    ):
        """Binary archive outcome: if long-term extraction fails (after retries),
        the whole archive is marked .failed.json and skipped — there is no
        partial state — but a failed archive must not block the next commit.
        """
        session = client.session(session_id="failed_archive_does_not_block_commit")

        async def failing_extract(*args, **kwargs):
            del args, kwargs
            raise RuntimeError("synthetic extraction failure")

        session._session_compressor.extract_long_term_memories = failing_extract

        session.add_message("user", [TextPart("First round message")])
        result = await session.commit_async()
        task_result = await _wait_for_task(result["task_id"])

        assert task_result["status"] == "failed"

        archive_uri = result["archive_uri"]
        assert await _marker_exists(session, archive_uri, ".failed.json")
        assert not await _marker_exists(session, archive_uri, ".done")
        assert not await _marker_exists(session, archive_uri, ".partial.json")

        failed_payload = json.loads(
            await session._viking_fs.read_file(
                f"{archive_uri}/.failed.json",
                ctx=session.ctx,
            )
        )
        assert failed_payload.get("skipped") is True
        assert "synthetic extraction failure" in failed_payload["error"]

        # A failed archive is a skippable terminal state and must not block the
        # next commit (this previously raised FailedPreconditionError).
        session.add_message("user", [TextPart("Second round message")])
        second = await session.commit_async()
        assert second["status"] == "accepted"


async def test_a_step_whose_checkpoint_the_model_will_not_give_is_left_out_and_the_archive_closes(
    client: AsyncOpenViking,
    monkeypatch,
):
    """Upstream's `test_missing_required_checkpoint_keeps_archive_raw_uncovered`, by our rule.

    The plan of the retention asks for a note of the archived step «a1», and the model gives a
    summary without it, every time. Upstream failed the archive. Ours takes such an answer for
    one that cannot be used (`UnusableAnswer`): it is asked again, the part is cut down to the
    one message, and the message the model will not serve is left out with a record -- the
    archive closes, and nothing is lost from it (PIQNYX.md, the stage of 3ж: a failed archive
    is replayed by the next one, and the same step fails it again, without end).
    """
    session = client.session(session_id="missing_required_checkpoint_by_our_rule")
    await session.ensure_exists()
    anchor = _text_message("u1", "user", "investigate the outage")
    early = _text_message("a1", "assistant", "checking the first signal")
    tail = _text_message("a2", "assistant", "the latest raw step")
    archive_uri = await _write_archive(
        session,
        1,
        [anchor, early],
        meta={
            "retention_plan": {
                "mode": "turn_budget",
                "partial_turn": True,
                "turn_anchor_message_id": "u1",
                "checkpoint_source_message_ids": ["a1"],
                "retained_message_token_budget": 6000,
                "estimated_active_tokens": 100,
            }
        },
    )
    session._messages = [anchor, tail]
    await session._write_to_agfs_async(messages=session._messages)
    asked = []

    async def a_summary_without_the_note(
        messages, latest_archive_overview="", checkpoint_requests=None
    ):
        # A model that returns the overview alone, whatever note it was asked for.
        del latest_archive_overview
        asked.append(([message.id for message in messages], len(checkpoint_requests or [])))
        return "# Working Memory\n\n## Current State\nPool saturation confirmed."

    config = SimpleNamespace(
        memory=SimpleNamespace(
            extraction_enabled=False,
            session_skill_extraction_enabled=False,
        )
    )
    monkeypatch.setattr("openviking.session.session.get_openviking_config", lambda: config)
    monkeypatch.setattr(session, "_generate_archive_summary_async", a_summary_without_the_note)

    task_id = str(uuid4())
    await get_task_tracker().create(
        "session_commit",
        resource_id=session.session_id,
        account_id=session.ctx.account_id,
        user_id=session.ctx.user.user_id,
        task_id=task_id,
    )
    await session._run_memory_extraction(
        task_id=task_id,
        archive_uri=archive_uri,
        messages=[anchor, early],
        usage_records=[],
        first_message_id="u1",
        last_message_id="a1",
        memory_policy={"working_memory": {"enabled": True}},
    )

    # Asked of the whole part first, more than once; then of each message by itself: «u1»
    # carries no note and is summed up, «a1» with its note is the last thing asked.
    assert asked[0] == (["u1", "a1"], 1) and asked.count((["u1", "a1"], 1)) > 1
    assert (["u1"], 0) in asked
    assert asked[-1] == (["a1"], 1) and asked.count((["a1"], 1)) > 1

    # The archive closes, with the message on record; no note is made up for it.
    assert await session._viking_fs.exists(f"{archive_uri}/.done", ctx=session.ctx)
    assert not await session._viking_fs.exists(f"{archive_uri}/.failed.json", ctx=session.ctx)
    meta = json.loads(
        await session._viking_fs.read_file(f"{archive_uri}/.meta.json", ctx=session.ctx)
    )
    assert meta["refused_messages"] == [
        {
            "step": "archive_summary",
            "message_id": "a1",
            "reason": "Working Memory output returned 0 checkpoint summaries for 1 requests",
        }
    ]
    assert meta["checkpoints"] == []
    assert (await get_task_tracker().get(task_id)).status.value == "completed"

    # Nothing is lost from the archive; the context shows what upstream's rule showed too --
    # the anchor and the live tail, no step «a1», no note in its place.
    raw = await session._read_archive_messages(archive_uri)
    assert [message.id for message in raw] == ["u1", "a1"]
    context = await session.get_session_context()
    assert [message["id"] for message in context["messages"]] == ["u1", "a2"]
    assert not any(message.get("message_kind") == "checkpoint" for message in context["messages"])
