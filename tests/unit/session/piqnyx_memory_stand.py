# piqnyx: the stand for memory extraction and merge on the seam the data really crosses.
# SPDX-License-Identifier: AGPL-3.0
"""Everything of ours and of upstream is real here: the v3 compressor, the context
providers, the extract loop, the streaming updater with its batcher, the memory updater,
the OpenAI backend built from the config. Two things are stands: the storage (a dict) and
the client of the door (`OpenAIVLM.get_async_client`), which writes down the very body
handed to `chat.completions.create` and answers by a script.

A conversation is made of lines the door can read back out of the request: a user saying
`remember <name>` makes the extraction answer with one entity of that name. Two entities
in one answer make the updater ask the door to merge them (`classify_memory_merge_mode`:
more than one patch of a kind); one entity goes the fast way with no merge request.

Not a test file: pytest does not collect it, the tests beside it import it by its name.
"""

from __future__ import annotations

import asyncio
import json
import re
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

# `openviking.session` as the first import of the package fails on a circular import, in the
# untouched tag too (PIQNYX.md); the tracker's module before it is what our stands lean on,
# not a conftest having imported something.
from openviking.message import Message, TextPart
from openviking.models.vlm.backends.openai_vlm import OpenAIVLM
from openviking.server.identity import RequestContext, Role
from openviking.service.task_tracker import TaskTracker, set_task_tracker
from openviking.session.compressor_v3 import SessionCompressorV3
from openviking.session.memory import StreamingMemoryUpdaterConfig
from openviking.session.memory import streaming_memory_updater as streaming_module
from openviking.session.session import Session
from openviking.storage import viking_fs as viking_fs_module
from openviking_cli.session.user_id import UserIdentifier
from openviking_cli.utils.config.open_viking_config import OpenVikingConfigSingleton

URI = "viking://user/sessions/s1"
HISTORY = f"{URI}/history"

EXTRACTION = "extraction"
MERGE = "merge"
GARBAGE = "this is not json"


def archive(index: int) -> str:
    return f"{HISTORY}/archive_{index:03d}"


def user(i, text: Optional[str] = None) -> Message:
    return Message(id=f"u{i}", role="user", parts=[TextPart(text or f"question {i}")])


def assistant(i, text: Optional[str] = None) -> Message:
    return Message(id=f"a{i}", role="assistant", parts=[TextPart(text or f"answer {i}")])


def remember(i, *names: str) -> Message:
    """A user's message that carries facts: one entity for every name."""
    return user(i, " ".join(f"remember {name}" for name in names))


def write_config(path, workspace, *, eager_prefetch: Optional[bool] = None) -> None:
    """A config of the test's own: a model at an address nobody listens at."""
    config: Dict[str, Any] = {
        "storage": {"workspace": str(workspace)},
        "embedding": {
            "dense": {
                "provider": "openai",
                "api_key": "none",
                "api_base": "http://127.0.0.1:9/v1",
                "model": "none",
                "dimension": 1024,
            }
        },
        "vlm": {
            "provider": "openai",
            "api_key": "none",
            "api_base": "http://127.0.0.1:9/v1",
            "model": "none",
        },
    }
    if eager_prefetch is not None:
        config["memory"] = {"eager_prefetch": eager_prefetch}
    path.write_text(json.dumps(config))
    OpenVikingConfigSingleton.reset_instance()


class Storage:
    """The session's files and the memory files in one dict. A call the stand does not
    know fails loudly: nothing is swallowed by a stand that answers anything."""

    def __init__(self):
        self.files: Dict[str, str] = {}
        self._async_agfs = _Locks()
        # Files a search does not bring up, as a real one leaves most of the memory out.
        self.hidden_from_search: set = set()

    def _uri_to_path(self, uri, ctx=None):
        return uri

    async def read_file(self, uri, ctx=None, **_kwargs):
        if uri not in self.files:
            raise FileNotFoundError(f"File not found: {uri}")
        return self.files[uri]

    async def write_file(self, uri, content, ctx=None, lease_ref=None, **_kwargs):
        self.files[uri] = content

    async def write_context(self, uri, content="", abstract="", overview="", ctx=None, **_kwargs):
        """A folder with its descriptions, as `VikingFS.write_context` lays them."""
        if content:
            self.files[f"{uri}/content.md"] = content
        if abstract:
            self.files[f"{uri}/.abstract.md"] = abstract
        if overview:
            self.files[f"{uri}/.overview.md"] = overview

    async def rm(self, uri, recursive=False, ctx=None, lease_ref=None, **_kwargs):
        self.files.pop(uri, None)

    async def exists(self, uri, ctx=None):
        return uri in self.files

    async def link(self, *_args, **_kwargs):
        return None

    async def ls(self, uri, ctx=None, **_kwargs):
        prefix = uri.rstrip("/") + "/"
        names = sorted(
            {key[len(prefix) :].split("/")[0] for key in self.files if key.startswith(prefix)}
        )
        if uri.rstrip("/").startswith(URI):
            # The session reads names; the memory side reads entries.
            return names
        return [
            {"name": name, "uri": prefix + name, "isDir": (prefix + name) not in self.files}
            for name in names
        ]

    async def search(self, query, target_uri="", limit=10, ctx=None, **_kwargs):
        """Every memory file under the directories asked, as a search would list them."""
        roots = target_uri if isinstance(target_uri, list) else [target_uri]
        found = [
            {"uri": key, "score": 0.9}
            for key in sorted(self.files)
            if key not in self.hidden_from_search
            and any(root and key.startswith(root.rstrip("/") + "/") for root in roots)
        ]
        return SimpleNamespace(to_dict=lambda: {"memories": found})

    def marker(self, archive_uri, name):
        raw = self.files.get(f"{archive_uri}/{name}")
        return json.loads(raw) if raw else None

    def memories(self) -> List[str]:
        """The memory files written, without the overviews the updater makes of folders."""
        return sorted(
            key
            for key in self.files
            if "/memories/" in key and not key.rsplit("/", 1)[-1].startswith(".")
        )


class _Locks:
    def __getattr__(self, name):
        async def anything(*_args, **_kwargs):
            return object()

        return anything


class _TaskStore:
    def __init__(self):
        self.tasks = {}

    async def create(self, task):
        self.tasks[task.task_id] = task

    async def update(self, task):
        self.tasks[task.task_id] = task

    async def get(self, task_id, *, account_id=None, user_id=None):
        return self.tasks.get(task_id)

    async def list(self, account_id, *, user_id=None):
        return list(self.tasks.values())

    async def delete(self, task_id, *, account_id, user_id=None):
        self.tasks.pop(task_id, None)


_LINE = re.compile(r"^\[\d+\]\[(user|assistant)\]\[[^\]]*\]: (.*)$", re.MULTILINE)
_NAME = re.compile(r"remember (\w+)")
_PATCH_NAME = re.compile(r"^  name:\n    @@[^\n]*\n    \+(\w+)$", re.MULTILINE)


class Request:
    """One body that went to the door, as the tests read it."""

    def __init__(self, body: Dict[str, Any], number: int):
        self.body = body
        self.number = number
        self.messages: List[Dict[str, Any]] = list(body["messages"])
        self.system: str = self.messages[0]["content"] if self.messages else ""
        if "memory patch merge agent" in self.system:
            self.kind = MERGE
        elif "memory extraction agent" in self.system:
            self.kind = EXTRACTION
        else:
            self.kind = "other"

    @property
    def tools(self) -> List[str]:
        """The names of the tools the body carries; none when it carries no `tools`."""
        return [tool["function"]["name"] for tool in self.body.get("tools") or []]

    @property
    def text(self) -> str:
        """Every word of the request, the system text first."""
        return "\n".join(str(message.get("content") or "") for message in self.messages)

    @property
    def said(self) -> List[str]:
        """What the conversation in the request says, line by line."""
        return [words for _role, words in _LINE.findall(self.text)]

    @property
    def names(self) -> List[str]:
        """The entities the request speaks of: in the conversation or in the patches."""
        if self.kind == MERGE:
            return _PATCH_NAME.findall(self.text)
        return [name for words in self.said for name in _NAME.findall(words)]


def entities(*names: str) -> str:
    """The answer a model gives: one new entity for every name, nothing to delete."""
    return json.dumps(
        {
            "entities": [
                {
                    "category": "person",
                    "name": name,
                    "content": f"# {name}\n{name} was spoken of.",
                    "page_id": 100 + index,
                }
                for index, name in enumerate(names)
            ],
            "delete_ids": [],
        }
    )


NOTHING = json.dumps({"entities": [], "delete_ids": []})


class Cut(str):
    """An answer the door cut at the output limit (PLAN-forma, кусок 3): the door sends these
    words and ends the answer with `finish_reason` "length"."""


def call_read(uri: str) -> Dict[str, Any]:
    """An answer that calls the read tool instead of answering."""
    return {"tool": "read", "arguments": {"uri": uri}}


def honest(request: Request) -> str:
    """The answer of a model that works: the entities the request speaks of."""
    return entities(*request.names)


class Door:
    """The client of the door: writes down every body and answers by the script.

    `extraction` and `merge` take the request and give the answer: text, or what
    `call_read` makes. Without a script the door answers honestly."""

    def __init__(
        self,
        *,
        extraction: Optional[Callable[[Request], Any]] = None,
        merge: Optional[Callable[[Request], Any]] = None,
    ):
        self.extraction = extraction or honest
        self.merge = merge or honest
        self.requests: List[Request] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def of(self, kind: str) -> List[Request]:
        return [request for request in self.requests if request.kind == kind]

    async def _create(self, **body):
        request = Request(body, len(self.requests) + 1)
        self.requests.append(request)
        if request.kind == MERGE:
            answer = self.merge(request)
        elif request.kind == EXTRACTION:
            answer = self.extraction(request)
        else:
            raise AssertionError(f"the stand does not know this request: {request.system[:200]}")
        if isinstance(answer, dict):
            message = SimpleNamespace(
                content=None,
                tool_calls=[
                    SimpleNamespace(
                        id=f"call{request.number}",
                        function=SimpleNamespace(
                            name=answer["tool"], arguments=json.dumps(answer["arguments"])
                        ),
                    )
                ],
            )
            finish = "tool_calls"
        elif isinstance(answer, Cut):
            message = SimpleNamespace(content=str(answer), tool_calls=None)
            finish = "length"
        else:
            message = SimpleNamespace(content=answer, tool_calls=None)
            finish = "stop"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason=finish)], usage=None
        )


class MemoryStand:
    """The real compressor over the stand storage and the stand door."""

    def __init__(
        self,
        monkeypatch,
        tmp_path,
        *,
        door: Door,
        eager_prefetch: Optional[bool] = None,
        vikingdb: Any = None,
        write_the_config: bool = True,
    ):
        config = tmp_path / "ov.conf"
        monkeypatch.setenv("OPENVIKING_CONFIG_FILE", str(config))
        # The price handle of the proxy is not asked: nothing of a test leaves the process.
        monkeypatch.setenv("OPENVIKING_PHASE2_PRICE_URL", "")
        if write_the_config:
            write_config(config, tmp_path / "data", eager_prefetch=eager_prefetch)
        self.storage = Storage()
        self.door = door
        monkeypatch.setattr(viking_fs_module, "_instance", self.storage)
        monkeypatch.setattr(OpenAIVLM, "get_async_client", lambda _vlm: door)
        # The updaters live for the process, one a user; a test gets its own.
        monkeypatch.setattr(streaming_module, "_streaming_memory_updater_registry", {})
        # The vector index: none by default, as upstream's manual path has it; a test that
        # looks for what was indexed gives one of its own.
        self.compressor = SessionCompressorV3(vikingdb=vikingdb)
        # The batch window of upstream is ten seconds; a test does not wait that long.
        self.compressor.streaming_memory_updater_config = StreamingMemoryUpdaterConfig(
            max_wait_seconds=0.05, timer_check_interval_seconds=0.01
        )
        self.ctx = RequestContext(user=UserIdentifier.the_default_user("default"), role=Role.ROOT)

    async def extract(self, messages: List[Message], *, archive_index: int = 1, session_id="s1"):
        """One extraction as the session's step asks for it."""
        return await self.compressor.extract_long_term_memories(
            messages=list(messages),
            ctx=self.ctx,
            session_id=session_id,
            strict_extract_errors=True,
            archive_uri=archive(archive_index),
            allowed_memory_types={"entities"},
            agent_evolution_enabled=False,
        )

    async def close(self) -> None:
        """Stop the timers of the updaters this test made."""
        for updater in list(streaming_module._streaming_memory_updater_registry.values()):
            await updater.close()


class SessionStand(MemoryStand):
    """Phase 2 of a session commit over the real compressor: the archive's outcome."""

    POLICY = {"memory_types": ["entities"], "working_memory": {"enabled": False}}

    def __init__(
        self,
        monkeypatch,
        tmp_path,
        *,
        door: Door,
        eager_prefetch: Optional[bool] = None,
        vikingdb: Any = None,
    ):
        super().__init__(
            monkeypatch, tmp_path, door=door, eager_prefetch=eager_prefetch, vikingdb=vikingdb
        )
        self.storage.files[f"{URI}/.meta.json"] = json.dumps({"session_id": "s1"})
        self.session = Session(
            viking_fs=self.storage,
            session_id="s1",
            session_uri=URI,
            session_compressor=self.compressor,
        )
        self.ctx = self.session.ctx
        real_sleep = asyncio.sleep

        async def no_time(_seconds, *_args, **_kwargs):
            await real_sleep(0)

        monkeypatch.setattr(asyncio, "sleep", no_time)
        self.tracker = TaskTracker(_TaskStore())
        self.account = self.session.ctx.account_id
        self.user = self.session.ctx.user.user_id
        self.stages: List[str] = []
        real_update = self.tracker.update_stage

        async def remember_stage(task_id, stage, **kwargs):
            self.stages.append(stage)
            return await real_update(task_id, stage, **kwargs)

        self.tracker.update_stage = remember_stage

    def archive_with(self, index: int, messages: List[Message]) -> str:
        uri = archive(index)
        self.storage.files[f"{uri}/messages.jsonl"] = "".join(m.to_jsonl() + "\n" for m in messages)
        return uri

    async def run(self, index: int, messages: List[Message], task_id: str) -> None:
        self.archive_with(index, messages)
        set_task_tracker(self.tracker)
        try:
            await self.tracker.create(
                "session_commit",
                resource_id="s1",
                task_id=task_id,
                account_id=self.account,
                user_id=self.user,
            )
            await self.session._run_memory_extraction(
                task_id=task_id,
                archive_uri=archive(index),
                messages=messages,
                usage_records=[],
                first_message_id=messages[0].id,
                last_message_id=messages[-1].id,
                memory_policy=dict(self.POLICY),
                agent_evolution_enabled=False,
            )
        finally:
            set_task_tracker(None)

    async def task(self, task_id: str):
        return await self.tracker.get(task_id, account_id=self.account, user_id=self.user)
