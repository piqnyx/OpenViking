# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Streaming updater for ordinary user memories.

This module provides a realtime batching layer for session user-memory writes.
Multiple concurrent commits can submit resolved memory operations; the updater
buffers them for a small count/time window, merges patches with the generic
PatchMergeContextProvider, then applies the merged operations with MemoryUpdater.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Hashable

from openviking.core.peer_id import safe_peer_id
from openviking.message import Message
from openviking.server.identity import RequestContext
from openviking.session.memory.dataclass import (
    MemoryFile,
    MemoryOperationSource,
    MemoryTypeSchema,
    ResolvedOperation,
    ResolvedOperations,
    StoredLink,
)
from openviking.session.memory.extract_loop import ExtractLoop
from openviking.session.memory.memory_isolation_handler import (
    MemoryIsolationHandler,
    peer_user_space,
)
from openviking.session.memory.memory_type_registry import (
    MemoryTypeRegistry,
    create_default_registry,
)
from openviking.session.memory.memory_updater import (
    ExtractContext,
    MemoryUpdater,
    MemoryUpdateResult,
    _same_batch_delete_conflict_key,
    remap_stored_links,
    write_stored_links,
)
from openviking.session.memory.merge_op import MergeOp, MergeOpFactory
from openviking.session.memory.patch_merge_context_provider import (
    PatchMergeContextProvider,
    PatchMergePatch,
)
from openviking.session.memory.piqnyx_answer_shape import (
    MERGE,
    LossyAnswer,
    unclassified_of_loss,
)
from openviking.session.memory.piqnyx_batch_ranges import operations_in_one_list
from openviking.session.memory.piqnyx_page_fields import (
    ALSO_FROM,
    DELETED,
    READ_GONE,
    TAKEN_OUT_WHOLE,
    fields_of_taken_out,
    fields_of_the_address,
    replaced_of_the_extraction,
    sums_of_the_extraction,
    texts_not_brought,
)
from openviking.session.memory.piqnyx_patch_ranges import (
    drawing_context_of,
    ranges_of_the_extraction,
)
from openviking.session.memory.piqnyx_template_head import text_without_frames
from openviking.session.memory.piqnyx_unclassified import (
    Unclassified,
    memory_root_of,
    put_unclassified,
)
from openviking.session.memory.piqnyx_write_losses import (
    HeldDelete,
    SetAsidePatch,
    Source,
    _left_out_words,
    _patch_fields,
    failure_uris,
    failure_words,
    left_out,
    set_aside_words,
    to_be_laid,
    unclassified_of_held_delete,
    unclassified_of_set_aside,
    unclassified_of_write_failure,
)
from openviking.session.memory.session_extract_context_provider import SessionExtractContextProvider
from openviking.session.memory.utils.json_parser import DroppedPart
from openviking.session.memory.utils.memory_file_utils import MemoryFileUtils, next_memory_version
from openviking.session.memory.utils.streaming_batcher import (
    StreamingBatcher,
    StreamingBatcherConfig,
)
from openviking.storage.viking_fs import get_viking_fs
from openviking.telemetry import tracer
from openviking.telemetry.tracer import get_trace_id
from openviking.utils.model_retry import retry_async
from openviking.utils.piqnyx_persistence import AnswerCutAtTheLimit, UnusableAnswer
from openviking_cli.utils import get_logger
from openviking_cli.utils.config import get_openviking_config

logger = get_logger(__name__)

# piqnyx (PLAN-neraz): where a batch's result keeps what its merge laid aside, for the scope of
# each submitter (`scope_memory_update_result_to_submitter`).
_LAID_ASIDE = "unclassified"


@dataclass(slots=True)
class StreamingMemoryUpdaterConfig:
    """Configuration for automatic streaming ordinary-memory updates."""

    max_operations_per_update: int = 8
    max_wait_seconds: float = 10.0
    timer_check_interval_seconds: float = 1.0
    trace_console: bool = False

    def __post_init__(self) -> None:
        if self.max_operations_per_update <= 0:
            raise ValueError("max_operations_per_update must be > 0")
        if self.max_wait_seconds <= 0:
            raise ValueError("max_wait_seconds must be > 0")
        if self.timer_check_interval_seconds <= 0:
            raise ValueError("timer_check_interval_seconds must be > 0")


@dataclass(frozen=True, slots=True)
class StreamingMemoryUpdaterKey:
    """Process-local registry key for one shared user-memory updater."""

    account_id: str
    user_id: str


@dataclass(frozen=True, slots=True)
class MemoryMergeGroupKey:
    """Per-scope/type batching key for second-stage memory merges."""

    peer_id: str | None
    memory_type: str


@dataclass(slots=True)
class MemoryUpdateRequest:
    """One commit's resolved user-memory update request."""

    operations: ResolvedOperations
    messages: list[Message]
    ctx: RequestContext
    strict_extract_errors: bool = False
    isolation_options: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StreamingMemoryUpdateResult:
    """Result returned when a submit triggers a flush."""

    operations: ResolvedOperations
    apply_result: MemoryUpdateResult
    request_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class MergeGivenUp:
    """piqnyx (PLAN-neraz): a group whose merge could not be used after the main run and the
    step's quick repeats. Its patches go to the folder «unclassified» instead of being lost,
    and the extraction they came from is not repeated for it."""

    peer_id: str | None
    memory_type: str
    operations: list[ResolvedOperation]
    delete_files: list[MemoryFile]
    error: BaseException
    attempts: int


@dataclass(slots=True)
class MergeLostParts:
    """piqnyx (PLAN-forma, Ш5): a group whose merge answer the parse still read with losses after
    the main run and the step's quick repeats. What the last answer held went into the merge as
    a good answer; what the parse threw away of it (`dropped`) goes to the folder
    «unclassified». The group's patches tell whose answer it was."""

    peer_id: str | None
    memory_type: str
    operations: list[ResolvedOperation]
    delete_files: list[MemoryFile]
    dropped: list[DroppedPart]
    attempts: int


@dataclass(slots=True)
class MergePatchesAside:
    """piqnyx (PLAN-forma, кусок 4): a group whose merge answer held «find and replace»
    patches that did not find their text after the asks to mend them. The rest of the answer
    went into the merge; these (`patches`) go to the folder «unclassified». The group's patches
    tell whose answer it was. (кусок 4, починка): with them -- the deletes the loop held back
    (`HeldDelete`)."""

    peer_id: str | None
    memory_type: str
    operations: list[ResolvedOperation]
    delete_files: list[MemoryFile]
    patches: list[SetAsidePatch | HeldDelete]


@dataclass(slots=True)
class MergeSilent:
    """piqnyx (PLAN-forma, кусок 4, три дыры; Vit's decision of 06.12, «да, делаем Б»): the
    patches and the deletes of a group whose address its merge answer does not name
    (`_patches_the_answer_is_silent_of`; perhaps merged into another file). They go to the
    folder «unclassified» by stage 9's way (`_lay_the_silent_aside`), those that change the
    memory; the answer is not asked again."""

    peer_id: str | None
    memory_type: str
    operations: list[ResolvedOperation]
    delete_files: list[MemoryFile]


@dataclass(slots=True)
class MergeFieldsApart:
    """piqnyx (PLAN-forma, «Поля правки по странице», (б3); Vit's decision of 06.12): the
    extraction's patches of one address give different values of a `replace` field and the merge
    answer gives none -- the field stays as the file has it, and each value goes to the folder
    «unclassified» as a patch of that field alone (`replaced_of_the_extraction`)."""

    peer_id: str | None
    memory_type: str
    field: str
    values: list[Any]
    operations: list[ResolvedOperation]
    delete_files: list[MemoryFile]
    # (второй проверяющий, п. 4) the file the dispute is of, and whether the merge answer gave
    # the field none ("none") or gave the file's value back ("given back").
    uri: str | None = None
    merge_answer: str = "none"


@dataclass(slots=True)
class MergeTextAside:
    """piqnyx (третий проверяющий, 06.12; волна 2): the text of an extraction's patch the merge
    did not bring to the file, field by field (`texts_not_brought`) -- one patch of the text
    alone, to the folder «unclassified». `case`: its address's merge patch was taken out whole
    (`TAKEN_OUT_WHOLE`), the merge answer deletes the address (`DELETED`, Vit 06.12), or it does
    not give the fields or gives them back as they were; `fields` -- the fields not brought."""

    peer_id: str | None
    memory_type: str
    operations: list[ResolvedOperation]
    delete_files: list[MemoryFile]
    case: str = TAKEN_OUT_WHOLE
    fields: list[str] = field(default_factory=list)


@dataclass(slots=True)
class StreamingMemoryUpdater:
    """Long-lived ordinary-memory updater with count/time window batching."""

    registry: MemoryTypeRegistry | None = None
    vikingdb: Any = None
    config: StreamingMemoryUpdaterConfig = field(default_factory=StreamingMemoryUpdaterConfig)
    _group_batchers: dict[
        MemoryMergeGroupKey,
        StreamingBatcher[MemoryUpdateRequest, StreamingMemoryUpdateResult],
    ] = field(init=False, repr=False)
    _group_batchers_lock: asyncio.Lock = field(init=False, repr=False)
    _apply_lock: asyncio.Lock = field(init=False, repr=False)
    _last_result: StreamingMemoryUpdateResult | None = field(init=False, default=None, repr=False)
    _closed: bool = field(init=False, default=False, repr=False)

    def __post_init__(self) -> None:
        self.registry = self.registry or create_default_registry()
        self._group_batchers = {}
        self._group_batchers_lock = asyncio.Lock()
        self._apply_lock = asyncio.Lock()
        self._last_result = None
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    async def get_buffered_operation_count(self) -> int:
        async with self._group_batchers_lock:
            batchers = list(self._group_batchers.values())
        sizes = await asyncio.gather(*(batcher.get_buffered_size() for batcher in batchers))
        return sum(sizes)

    async def close(self) -> StreamingMemoryUpdateResult | None:
        if self._closed:
            return None
        self._closed = True
        async with self._group_batchers_lock:
            batchers = list(self._group_batchers.values())
            self._group_batchers = {}
        results = await asyncio.gather(*(batcher.close() for batcher in batchers))
        return combine_streaming_memory_results(*results)

    @tracer("memory.streaming_updater.submit", ignore_result=True, ignore_args=True)
    async def submit(self, request: MemoryUpdateRequest) -> StreamingMemoryUpdateResult:
        """Submit one resolved update request.

        The request is buffered and flushed by the shared count/time window.
        ``submit`` waits until the batch containing this request is merged and
        applied, preserving session.commit's "write is visible on return"
        semantics while still allowing concurrent commits to batch together.
        """

        if self._closed:
            raise RuntimeError("StreamingMemoryUpdater is closed")
        if request.ctx is None:
            raise ValueError("MemoryUpdateRequest.ctx is required")
        attach_source_to_request_operations(request)
        append_only_request, merge_request = self._split_append_only_request(request)
        append_result = (
            await self._apply_append_only_request_now(append_only_request)
            if append_only_request is not None
            else None
        )
        merge_result = (
            await self._submit_grouped_merge_request(merge_request)
            if merge_request is not None
            else None
        )
        result = combine_streaming_memory_results(
            append_result,
            merge_result,
            fallback_request_count=1,
        )
        self._last_result = result
        scoped_result = scope_memory_update_result_to_submitter(result, request)
        tracer.info(
            "StreamingMemoryUpdater submit finished "
            f"batch_id={result.metadata.get('batch_id')} "
            f"batch_trace_id={result.metadata.get('batch_trace_id')} "
            f"flush_reason={result.metadata.get('flush_reason')} "
            f"request_count={result.request_count} "
            f"operation_count={result.metadata.get('operation_count')} "
            f"written_uris={scoped_result.apply_result.written_uris} "
            f"edited_uris={scoped_result.apply_result.edited_uris} "
            f"deleted_uris={scoped_result.apply_result.deleted_uris} "
            f"errors={scoped_result.apply_result.errors}",
            console=self.config.trace_console,
        )
        return scoped_result

    async def _submit_grouped_merge_request(
        self,
        request: MemoryUpdateRequest,
    ) -> StreamingMemoryUpdateResult | None:
        grouped_requests = split_request_by_merge_group(request)
        if not grouped_requests:
            return None
        # piqnyx (PLAN-razliv, 10.12): every batch is fetched (under a lock) before any merge is
        # started, so a cancel while fetching leaves no merge running with no one to cancel it.
        batchers = [await self._get_group_batcher(group_key) for group_key, _ in grouped_requests]
        submissions = [
            asyncio.ensure_future(batcher.submit(group_request))
            for batcher, (_, group_request) in zip(batchers, grouped_requests, strict=True)
        ]
        try:
            group_results = list(await asyncio.gather(*submissions))
        except BaseException:
            # piqnyx (PLAN-razliv, 10.12): `gather` raises the first failure and leaves the other
            # memory types' merges running. The step then cuts the part and extracts it again, while
            # a sibling waiting out a storm would later write the whole part's patches: merged twice.
            # The siblings not yet done are cancelled; their batches see no one waiting.
            for submission in submissions:
                if not submission.done():
                    submission.cancel()
            await asyncio.gather(*submissions, return_exceptions=True)
            raise
        result = combine_streaming_memory_results(*group_results, fallback_request_count=1)
        await self._apply_post_group_links(request, result)
        return result

    async def _apply_post_group_links(
        self,
        request: MemoryUpdateRequest,
        result: StreamingMemoryUpdateResult,
    ) -> None:
        links = merge_link_lists(list(getattr(request.operations, "resolved_links", []) or []))
        if not links:
            return
        # piqnyx (PLAN-razliv, 11.12): and a new file the merge renamed (`_renamed_new_files`).
        links = remap_stored_links(
            links,
            {
                **dict(getattr(result.operations, "piqnyx_renamed", {}) or {}),
                **dict(getattr(result.operations, "delete_replacements", {}) or {}),
            },
        )
        valid_links = await filter_valid_links(
            links,
            upsert_operations=result.operations.upsert_operations,
            delete_file_contents=result.operations.delete_file_contents,
            ctx=request.ctx,
            trace_console=self.config.trace_console,
        )
        if not valid_links:
            return
        viking_fs = safe_get_viking_fs()
        if viking_fs is not None:
            updated_uris = await write_stored_links(valid_links, request.ctx, viking_fs)
            for uri in dict.fromkeys(updated_uris):
                result.apply_result.add_edited(uri)
        result.operations.resolved_links = merge_link_lists(
            list(getattr(result.operations, "resolved_links", []) or []),
            valid_links,
        )

    async def _get_group_batcher(
        self,
        group_key: MemoryMergeGroupKey,
    ) -> StreamingBatcher[MemoryUpdateRequest, StreamingMemoryUpdateResult]:
        async with self._group_batchers_lock:
            batcher = self._group_batchers.get(group_key)
            if batcher is not None:
                return batcher

            batcher = self._create_group_batcher(group_key)
            self._group_batchers[group_key] = batcher
            return batcher

    def _create_group_batcher(
        self,
        group_key: MemoryMergeGroupKey,
    ) -> StreamingBatcher[MemoryUpdateRequest, StreamingMemoryUpdateResult]:
        async def process_batch(
            requests: list[MemoryUpdateRequest],
            reason: str,
        ) -> StreamingMemoryUpdateResult:
            return await self._process_batch(group_key, requests, reason)

        batcher = StreamingBatcher(
            name=(
                "openviking-streaming-memory-updater:"
                f"{group_key.peer_id or 'self'}:{group_key.memory_type}"
            ),
            process_batch=process_batch,
            config=StreamingBatcherConfig(
                max_items_per_batch=self.config.max_operations_per_update,
                max_wait_seconds=self.config.max_wait_seconds,
                timer_check_interval_seconds=self.config.timer_check_interval_seconds,
            ),
            item_size=lambda request: _operation_count(request.operations),
            result_metadata=lambda result: result.metadata,
        )
        return batcher

    def _split_append_only_request(
        self, request: MemoryUpdateRequest
    ) -> tuple[MemoryUpdateRequest | None, MemoryUpdateRequest | None]:
        operations = request.operations
        registry = self.registry or create_default_registry()
        append_ops: list[ResolvedOperation] = []
        merge_ops: list[ResolvedOperation] = []
        for op in list(operations.upsert_operations or []):
            schema = registry.get(op.memory_type)
            if op.uris and getattr(schema, "operation_mode", None) == "add_only":
                append_ops.append(op)
            else:
                merge_ops.append(op)

        append_links, merge_links = split_links_for_append_only_ops(
            list(getattr(operations, "resolved_links", []) or []),
            append_ops=append_ops,
            merge_ops=merge_ops,
        )
        append_request = None
        if append_ops:
            append_request = clone_memory_update_request(
                request,
                operations=ResolvedOperations(
                    upsert_operations=append_ops,
                    delete_file_contents=[],
                    errors=[],
                    resolved_links=append_links,
                ),
            )

        merge_request = None
        if merge_ops or operations.delete_file_contents or operations.errors:
            merge_request = clone_memory_update_request(
                request,
                operations=ResolvedOperations(
                    upsert_operations=merge_ops,
                    delete_file_contents=list(operations.delete_file_contents or []),
                    errors=list(operations.errors or []),
                    resolved_links=merge_links,
                    delete_replacements=dict(getattr(operations, "delete_replacements", {}) or {}),
                ),
            )
        return append_request, merge_request

    async def _apply_append_only_request_now(
        self,
        request: MemoryUpdateRequest,
    ) -> StreamingMemoryUpdateResult:
        tracer.info(
            "StreamingMemoryUpdater fast path started "
            f"reason=append_only operation_count={_operation_count(request.operations)}",
            console=self.config.trace_console,
        )
        operations = request.operations.model_copy(deep=True)
        operations.resolved_links = await filter_valid_links(
            merge_link_lists(list(getattr(operations, "resolved_links", []) or [])),
            upsert_operations=operations.upsert_operations,
            delete_file_contents=operations.delete_file_contents,
            ctx=request.ctx,
            trace_console=self.config.trace_console,
        )
        write_failures: list[dict[str, Any]] = []
        apply_result = await self._apply_operations(
            operations=operations,
            request=request,
            messages=request.messages,
            write_failures=write_failures,
        )
        # piqnyx (PLAN-forma, кусок 4): what the write could not lay goes to «unclassified»,
        # after the write (the lock is let go); the submitter is told of it as of anything
        # written.
        laid_aside = (
            await self._lay_write_failures(write_failures, [request]) if write_failures else []
        )
        for entry in laid_aside:
            if entry["uri"] not in apply_result.written_uris:
                apply_result.add_written(entry["uri"])
        result = StreamingMemoryUpdateResult(
            operations=operations,
            apply_result=apply_result,
            request_count=1,
            metadata={
                "flush_reason": "append_only_fast_path",
                "operation_count": _operation_count(operations),
                "fast_path": True,
                "append_only_operation_count": _operation_count(operations),
            },
        )
        if laid_aside:
            result.metadata[_LAID_ASIDE] = laid_aside
        tracer.info(
            "StreamingMemoryUpdater fast path finished "
            f"written_uris={apply_result.written_uris} "
            f"edited_uris={apply_result.edited_uris} "
            f"deleted_uris={apply_result.deleted_uris} "
            f"errors={apply_result.errors}",
            console=self.config.trace_console,
        )
        return result

    async def _process_batch(
        self,
        group_key: MemoryMergeGroupKey,
        requests: list[MemoryUpdateRequest],
        reason: str,
    ) -> StreamingMemoryUpdateResult:
        input_operations = sum(_operation_count(request.operations) for request in requests)
        input_patches = sum(
            len(getattr(request.operations, "upsert_operations", []) or []) for request in requests
        )
        input_deletes = sum(
            len(getattr(request.operations, "delete_file_contents", []) or [])
            for request in requests
        )
        tracer.info(
            "StreamingMemoryUpdater flush started "
            f"group={group_key} reason={reason} request_count={len(requests)} "
            f"input_operations={input_operations} "
            f"input_patches={input_patches} "
            f"input_deletes={input_deletes}",
            console=self.config.trace_console,
        )
        given_up: list[MergeGivenUp] = []
        shape_losses: list[MergeLostParts] = []
        patches_aside: list[MergePatchesAside] = []
        silent_patches: list[MergeSilent] = []
        fields_apart: list[MergeFieldsApart] = []
        text_aside: list[MergeTextAside] = []
        merged_operations = await self._merge_requests(
            requests,
            given_up=given_up,
            shape_losses=shape_losses,
            patches_aside=patches_aside,
            silent_patches=silent_patches,
            fields_apart=fields_apart,
            text_aside=text_aside,
        )
        first_request = requests[0]
        write_failures: list[dict[str, Any]] = []
        apply_result = await self._apply_operations(
            operations=merged_operations,
            request=first_request,
            messages=_combined_request_messages(requests),
            write_failures=write_failures,
        )
        # piqnyx (PLAN-neraz): what the merge could not lay in its place is laid aside, and
        # each submitter is told of its own files as of anything written (memory_diff.json of
        # its archive, the count of what was extracted).
        laid_aside = await self._lay_aside(given_up, requests) if given_up else []
        # piqnyx (PLAN-forma, кусок 4, три дыры): and the patches whose address a merge answer
        # does not name.
        if silent_patches:
            laid_aside += await self._lay_the_silent_aside(silent_patches, requests)
        # piqnyx (PLAN-forma, «Поля правки по странице», (б3)): and the values of a field the
        # extraction's patches disagree on and the merge answer does not give.
        if fields_apart:
            laid_aside += await self._lay_the_fields_apart_aside(fields_apart, requests)
        # (третий проверяющий, 06.12): and the extraction's text of an address whose merge patch
        # was taken out whole with none of its text laid aside.
        if text_aside:
            laid_aside += await self._lay_the_text_aside(text_aside, requests)
        # piqnyx (PLAN-forma, Ш5): and what the parse threw away of a merge's last answer.
        if shape_losses:
            laid_aside += await self._lay_the_losses_aside(shape_losses, requests)
        # piqnyx (PLAN-forma, кусок 4): the merge's patches that did not find their text, and
        # what the write could not lay.
        if patches_aside:
            laid_aside += await self._lay_patches_set_aside(patches_aside, requests)
        if write_failures:
            laid_aside += await self._lay_write_failures(write_failures, requests)
        for entry in laid_aside:
            if entry["uri"] not in apply_result.written_uris:
                apply_result.add_written(entry["uri"])
        result = StreamingMemoryUpdateResult(
            operations=merged_operations,
            apply_result=apply_result,
            request_count=len(requests),
            metadata={
                "flush_reason": reason,
                "operation_count": _operation_count(merged_operations),
                "merge_group": _merge_group_key_label(group_key),
            },
        )
        if laid_aside:
            result.metadata[_LAID_ASIDE] = laid_aside
        self._last_result = result
        tracer.info(
            "StreamingMemoryUpdater flush finished "
            f"group={group_key} reason={reason} request_count={len(requests)} "
            f"written_uris={apply_result.written_uris} "
            f"edited_uris={apply_result.edited_uris} "
            f"deleted_uris={apply_result.deleted_uris} "
            f"errors={apply_result.errors}",
            console=self.config.trace_console,
        )
        return result

    async def _apply_operations(
        self,
        *,
        operations: ResolvedOperations,
        request: MemoryUpdateRequest,
        messages: list[Message],
        write_failures: list[dict[str, Any]] | None = None,
    ) -> MemoryUpdateResult:
        updater = MemoryUpdater(
            registry=self.registry,
            vikingdb=self.vikingdb,
            # piqnyx (PLAN-forma, кусок 4): the write tells what did not land.
            write_failures=write_failures,
        )
        extract_context = ExtractContext(messages)
        isolation_handler = _make_isolation_handler(request, extract_context)
        async with self._apply_lock:
            return await updater.apply_operations(
                operations,
                request.ctx,
                extract_context=extract_context,
                isolation_handler=isolation_handler,
            )

    async def lay_unclassified(self, items: list[Unclassified], *, ctx: Any) -> list[str]:
        """piqnyx (PLAN-forma, Ш3): lay things into the folder «unclassified» of their memory
        (`put_unclassified`), under the lock the writes of memory take: a folder and its records
        for the search are never written by two at once. Every path of ours lays through here.
        Gives back the address of each thing's file, in the order of the things."""
        async with self._apply_lock:
            return await put_unclassified(
                items,
                ctx=ctx,
                viking_fs=safe_get_viking_fs(),
                vikingdb=self.vikingdb,
                registry=self.registry,
            )

    async def _lay_aside(
        self,
        given_up: list[MergeGivenUp],
        requests: list[MemoryUpdateRequest],
    ) -> list[dict[str, Any]]:
        """piqnyx (PLAN-neraz): the patches of the groups whose merge gave up go to the folder
        «unclassified» of their memory, one file a patch, with the mark of why and from where:
        a new file as the write would make it, an edit as what was and what becomes, a delete
        as a short record of it (`_laid_aside_content`). A patch that would change nothing is
        not laid: there is nothing of it to lose, and a copy would only double what the memory
        holds. Gives back, for every file, its address and the source it belongs to, for the
        scope of each submitter."""

        def nothing_to_lay(group: MergeGivenUp) -> None:
            logger.warning(
                "[streaming_memory_updater] merge of %s (peer=%s) gave up after %d attempts, "
                "and none of its %d patches changes the memory: nothing to lay aside",
                group.memory_type,
                group.peer_id or "self",
                group.attempts,
                len(group.operations) + len(group.delete_files),
            )

        entries, uris = await self._lay_the_effects_aside(
            given_up,
            requests,
            why=lambda group: f"попыток: {group.attempts}, годного ответа нет ({group.error})",
            details=lambda group: {"error": str(group.error), "attempts": group.attempts},
            nothing_to_lay=nothing_to_lay,
        )
        if not entries:
            return []
        logger.warning(
            "[streaming_memory_updater] the merge gave up: %d patches laid in unclassified: %s",
            len(uris),
            list(dict.fromkeys(uris)),
        )
        return entries

    async def _lay_the_silent_aside(
        self,
        silent_patches: list[MergeSilent],
        requests: list[MemoryUpdateRequest],
    ) -> list[dict[str, Any]]:
        """piqnyx (PLAN-forma, кусок 4, три дыры; Vit's decision of 06.12, «да, делаем Б»): the
        patches and deletes whose address a merge answer does not name go to the folder
        «unclassified», by stage 9's way (`_lay_the_effects_aside`): those that change the
        memory, one file each, marked «в ответе слияния нет адреса этой правки; возможно, она
        сведена в другой файл» (Vit, 06.12: the mark says what is known). A patch the model merged
        into another file lies there too, a double -- the price Vit took. The answer is not asked
        again."""
        entries, uris = await self._lay_the_effects_aside(
            silent_patches,
            requests,
            why=lambda group: (
                "в ответе слияния нет адреса этой правки; возможно, она сведена в другой файл"
            ),
            details=lambda group: {"answer": "address not named"},
            nothing_to_lay=lambda group: None,
        )
        if not entries:
            return []
        logger.warning(
            "[streaming_memory_updater] the merge answer names no address of %d patch(es) that "
            "change the memory, perhaps merged into another file; laid in unclassified: %s",
            len(uris),
            list(dict.fromkeys(uris)),
        )
        return entries

    async def _lay_the_fields_apart_aside(
        self,
        fields_apart: list[MergeFieldsApart],
        requests: list[MemoryUpdateRequest],
    ) -> list[dict[str, Any]]:
        """piqnyx (PLAN-forma, «Поля правки по странице», (б3); Vit's decision of 06.12): each
        value of a field the extraction's patches of one address disagree on, the merge answer
        giving none, goes to the folder «unclassified» as the change of that field alone (stage
        9's way, `_lay_the_effects_aside`): the file keeps its value, no value is lost."""
        entries, uris = await self._lay_the_effects_aside(
            fields_apart,
            requests,
            why=lambda group: (
                f"правки вытаскивания одного адреса дают разные значения поля {group.field}; "
                + (
                    "ответ слияния повторил значение поля из файла"
                    if group.merge_answer == "given back"
                    else "ответ слияния его не дал"
                )
            ),
            details=lambda group: {"field": group.field, "values": list(group.values)},
            nothing_to_lay=lambda group: None,
        )
        if not entries:
            return []
        for group in fields_apart:
            logger.warning(
                "[streaming_memory_updater] the extraction's patches of %s disagree on the field "
                "%s, the merge answer %s; laid in unclassified: %s",
                group.uri,
                group.field,
                (
                    "gives the file's value back"
                    if group.merge_answer == "given back"
                    else "does not give it"
                ),
                list(group.values),
            )
        return entries

    async def _lay_the_text_aside(
        self,
        text_aside: list[MergeTextAside],
        requests: list[MemoryUpdateRequest],
    ) -> list[dict[str, Any]]:
        """piqnyx (третий проверяющий, 06.12; волна 2): the extraction's text the merge did not
        bring to the file goes to the folder «unclassified» (stage 9's way,
        `_lay_the_effects_aside`), a patch a file, a WARNING a patch; a patch with nothing to
        lay is told of by a WARNING of its own, not dropped silently."""

        def where(group: MergeTextAside) -> str | None:
            return next((uri for op in group.operations for uri in op.uris or [] if uri), None)

        def case_words(group: MergeTextAside) -> str:
            if group.case == TAKEN_OUT_WHOLE:
                return "its merge patch was taken out whole"
            if group.case == DELETED:
                return "the merge answer deletes the address"
            return "the merge answer does not give the field(s) or gives them back as they were"

        def parts(group: MergeTextAside) -> tuple[bool, bool]:
            """(находка З) Whether the fields not brought hold the text, other fields, or both."""
            schema = (self.registry or create_default_registry()).get(group.memory_type)
            texts = {
                field_def.name
                for field_def in getattr(schema, "fields", None) or []
                if field_def.merge_op == MergeOp.PATCH
            }
            return (
                any(name in texts for name in group.fields),
                any(name not in texts for name in group.fields),
            )

        def brought(group: MergeTextAside) -> str:
            text_too, fields_too = parts(group)
            if text_too and fields_too:
                return "brought neither the text nor the fields"
            return "brought no fields" if fields_too else "brought no text"

        def nothing_to_lay(group: MergeTextAside) -> None:
            logger.warning(
                "[streaming_memory_updater] the merge %s of the extraction's patch "
                "of %s to the file (field(s) %s; %s), and it changes nothing to lay aside",
                brought(group),
                where(group),
                list(group.fields),
                case_words(group),
            )

        def laid(group: MergeTextAside, uri: str) -> None:
            logger.warning(
                "[streaming_memory_updater] the merge %s of the extraction's patch "
                "of %s to the file (field(s) %s; %s); laid in unclassified: %s",
                brought(group),
                where(group),
                list(group.fields),
                case_words(group),
                uri,
            )

        def why(group: MergeTextAside) -> str:
            if group.case == TAKEN_OUT_WHOLE:
                return (
                    "правку слияния этого адреса цикл вынул целиком; текст правки вытаскивания "
                    "в файл не лёг"
                )
            if group.case == DELETED:
                # (находка З) what of the patch did not reach the file: its text, its fields, or
                # both.
                text_too, fields_too = parts(group)
                what = (
                    "текст и поля правки вытаскивания в файл не легли"
                    if text_too and fields_too
                    else "поля правки вытаскивания в файл не легли"
                    if fields_too
                    else "текст правки вытаскивания в файл не лёг"
                )
                return f"ответ слияния удалил этот адрес; {what}"
            fields = ", ".join(group.fields)
            if len(group.fields) == 1:
                return (
                    f"ответ слияния не дал поле {fields} этого адреса или вернул его как было; "
                    "текст правки вытаскивания в файл не лёг"
                )
            return (
                f"ответ слияния не дал поля {fields} этого адреса или вернул их как были; "
                "текст правки вытаскивания в файл не лёг"
            )

        entries, _ = await self._lay_the_effects_aside(
            text_aside,
            requests,
            why=why,
            details=lambda group: {
                "answer": {
                    TAKEN_OUT_WHOLE: "merge patch taken out whole",
                    DELETED: "address deleted",
                }.get(group.case, "fields not given or given back"),
                "fields": list(group.fields),
            },
            nothing_to_lay=nothing_to_lay,
            on_laid=laid,
        )
        return entries

    async def _lay_the_effects_aside(
        self,
        groups: list[Any],
        requests: list[MemoryUpdateRequest],
        *,
        why: Any,
        details: Any,
        nothing_to_lay: Any,
        on_laid: Any = None,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        """piqnyx (PLAN-neraz; split out in кусок 4, три дыры): the patches of `groups` that
        change the memory (`_patch_effects_on_the_memory`), laid in «unclassified» one file a
        patch (`_laid_aside_content`), marked with `why(group)` and `details(group)`; a group of
        none -- `nothing_to_lay(group)`. Gives back the entries for the submitters and the
        addresses laid. (третий проверяющий, волна 2) With `on_laid`, each file laid is told of
        with its group: `on_laid(group, uri)`."""
        registry = self.registry or create_default_registry()
        messages = _combined_request_messages(requests)
        extract_context = ExtractContext(messages)
        ctx = requests[0].ctx
        items: list[Unclassified] = []
        entries: list[dict[str, Any]] = []
        groups_of_items: list[Any] = []
        also_of_items: list[list[tuple[Any, ...]]] = []
        for group in groups:
            effects = await _patch_effects_on_the_memory(
                group.operations,
                group.delete_files,
                schema=registry.get(group.memory_type),
                extract_context=extract_context,
                ctx=ctx,
            )
            if not effects:
                nothing_to_lay(group)
            for effect in effects:
                request, extraction_id, archive_uri, session_id, trace_id = _source_of_patch(
                    effect.patch, requests
                )
                source_messages = list(request.messages if request is not None else messages)
                # (Вит 06.12, находка В) The other patches that brought the very same text are
                # its sources too: their messages are where it came from, and each is told.
                also = [
                    _source_of_patch(other, requests)
                    for other in getattr(effect.patch, ALSO_FROM, None) or []
                ]
                for other_request, *_ in also:
                    for message in (other_request.messages if other_request else None) or []:
                        if not any(message is known for known in source_messages):
                            source_messages.append(message)
                content, fields = _laid_aside_content(effect)
                items.append(
                    Unclassified(
                        content=content,
                        kind="memory_merge",
                        step="слияние памяти",
                        why=why(group),
                        memory_root=(
                            memory_root_of(effect.uri) or _memory_root_of_group(ctx, group.peer_id)
                        ),
                        archive_uri=archive_uri,
                        session_id=session_id,
                        message_ids=[str(message.id) for message in source_messages or []],
                        intended_memory_type=group.memory_type,
                        intended_uri=effect.uri,
                        intended_action=effect.action,
                        intended_fields=fields,
                        also_from=[
                            {
                                "archive_uri": other_archive,
                                "session_id": other_session,
                                "extraction_id": other_extraction,
                            }
                            for _, other_extraction, other_archive, other_session, _ in also
                        ],
                        details={
                            **details(group),
                            # (третий проверяющий, волна 2, п. 3) the blocks that did not land.
                            **(
                                {
                                    "blocks_not_laid": {
                                        name: [block.model_dump() for block in blocks]
                                        for name, blocks, _ in effect.missed
                                    }
                                }
                                if effect.missed
                                else {}
                            ),
                            "extraction_id": extraction_id,
                            "trace_id": trace_id,
                            "peer_id": group.peer_id,
                        },
                    )
                )
                entries.append(
                    {
                        "extraction_id": extraction_id,
                        "archive_uri": archive_uri,
                        "session_id": session_id,
                    }
                )
                also_of_items.append(also)
                groups_of_items.append(group)
        if not items:
            return [], []
        uris = await self.lay_unclassified(items, ctx=ctx)
        for entry, uri in zip(entries, uris, strict=True):
            entry["uri"] = uri
        # (находка В) every other source of the same text is told of the same file.
        for also, uri in zip(also_of_items, uris, strict=True):
            for _, extraction_id, archive_uri, session_id, _ in also:
                entries.append(
                    {
                        "extraction_id": extraction_id,
                        "archive_uri": archive_uri,
                        "session_id": session_id,
                        "uri": uri,
                    }
                )
        if on_laid is not None:
            for group, uri in zip(groups_of_items, uris, strict=True):
                on_laid(group, uri)
        return entries, uris

    async def _lay_the_losses_aside(
        self,
        shape_losses: list[MergeLostParts],
        requests: list[MemoryUpdateRequest],
    ) -> list[dict[str, Any]]:
        """piqnyx (PLAN-forma, Ш5): what the parse threw away of a merge's last answer goes to the
        folder «unclassified» of the group's memory, a file a loss (`unclassified_of_loss`). An
        answer of the merge speaks for its whole group: its source is every request whose
        patches were in the group (none found -- every request of the batch); the mark names
        their messages together, and an archive, a session, an extraction only when all of them
        share it. Each of these requests is told of each file, as of its own patches laid aside.
        Gives back, for every file and request, the file's address and the request's source."""
        ctx = requests[0].ctx
        # The merge's answer came in the batch's own trace (`StreamingBatcher.flush`).
        trace_id = get_trace_id() or None
        entries: list[dict[str, Any]] = []
        for group in shape_losses:
            sources: list[MemoryUpdateRequest] = []
            for patch in [*group.operations, *group.delete_files]:
                request = _request_of_patch(patch, requests)
                if request is not None and not any(request is known for known in sources):
                    sources.append(request)
            sources = sources or list(requests)
            scopes = [_memory_submitter_scope_from_request(request) for request in sources]

            def shared(name: str, scopes=scopes) -> str | None:
                values = {getattr(scope, name) for scope in scopes}
                return values.pop() if len(values) == 1 else None

            message_ids = list(
                dict.fromkeys(
                    str(message.id) for request in sources for message in request.messages or []
                )
            )
            items = [
                unclassified_of_loss(
                    part,
                    way=MERGE,
                    attempts=group.attempts,
                    memory_root=_memory_root_of_group(ctx, group.peer_id),
                    archive_uri=shared("archive_uri"),
                    session_id=shared("session_id"),
                    message_ids=message_ids,
                    extraction_id=shared("extraction_id"),
                    trace_id=trace_id,
                    peer_id=group.peer_id,
                )
                for part in group.dropped
            ]
            uris = list(dict.fromkeys(await self.lay_unclassified(items, ctx=ctx)))
            for uri in uris:
                for scope in scopes:
                    entries.append(
                        {
                            "extraction_id": scope.extraction_id,
                            "archive_uri": scope.archive_uri,
                            "session_id": scope.session_id,
                            "uri": uri,
                        }
                    )
            logger.warning(
                "[streaming_memory_updater] memory merge of %s (%s): after %d attempts the parse "
                "still left %d part(s) of the answer out; laid in unclassified: %s",
                group.memory_type,
                f"peer={group.peer_id}" if group.peer_id else "peer=self",
                group.attempts,
                len(group.dropped),
                uris,
            )
        return entries

    async def _lay_patches_set_aside(
        self,
        patches_aside: list[MergePatchesAside],
        requests: list[MemoryUpdateRequest],
    ) -> list[dict[str, Any]]:
        """piqnyx (PLAN-forma, кусок 4): the «find and replace» patches of a merge's answer that
        did not find their text after the asks to mend them go to the folder «unclassified» of
        their file's memory, a file a patch (`unclassified_of_set_aside`). An answer of the merge
        speaks for its whole group, as `_lay_the_losses_aside` takes it: its source is every
        request whose patches were in the group (none found -- every request of the batch);
        each of them is told of each file.

        (кусок 4, починка): so does a record of each delete the loop held back with a
        replacement set aside (`HeldDelete`); a delete held with a patch that changed nothing is
        only held. The log line says what was laid, of any mix (`set_aside_words`)."""
        ctx = requests[0].ctx
        # The merge's answer came in the batch's own trace (`StreamingBatcher.flush`).
        trace_id = get_trace_id() or None
        entries: list[dict[str, Any]] = []
        for group in patches_aside:
            laid_aside = to_be_laid(group.patches)
            if not laid_aside:
                continue
            sources: list[MemoryUpdateRequest] = []
            for patch in [*group.operations, *group.delete_files]:
                request = _request_of_patch(patch, requests)
                if request is not None and not any(request is known for known in sources):
                    sources.append(request)
            sources = sources or list(requests)
            scopes = [_memory_submitter_scope_from_request(request) for request in sources]

            def shared(name: str, scopes=scopes) -> str | None:
                values = {getattr(scope, name) for scope in scopes}
                return values.pop() if len(values) == 1 else None

            source = Source(
                archive_uri=shared("archive_uri"),
                session_id=shared("session_id"),
                message_ids=list(
                    dict.fromkeys(
                        str(message.id) for request in sources for message in request.messages or []
                    )
                ),
                extraction_id=shared("extraction_id"),
                trace_id=trace_id,
            )
            items = [
                (
                    unclassified_of_held_delete
                    if isinstance(patch, HeldDelete)
                    else unclassified_of_set_aside
                )(
                    patch,
                    step="слияние памяти",
                    memory_root=(
                        memory_root_of(patch.uri) or _memory_root_of_group(ctx, group.peer_id)
                    ),
                    source=source,
                    peer_id=group.peer_id,
                )
                for patch in laid_aside
            ]
            uris = list(dict.fromkeys(await self.lay_unclassified(items, ctx=ctx)))
            for uri in uris:
                for scope in scopes:
                    entries.append(
                        {
                            "extraction_id": scope.extraction_id,
                            "archive_uri": scope.archive_uri,
                            "session_id": scope.session_id,
                            "uri": uri,
                        }
                    )
            logger.warning(
                "[streaming_memory_updater] memory merge of %s (%s): %s; laid in unclassified: %s",
                group.memory_type,
                f"peer={group.peer_id}" if group.peer_id else "peer=self",
                set_aside_words(laid_aside),
                uris,
            )
        return entries

    async def _lay_write_failures(
        self,
        write_failures: list[dict[str, Any]],
        requests: list[MemoryUpdateRequest],
    ) -> list[dict[str, Any]]:
        """piqnyx (PLAN-forma, кусок 4): what the write could not lay goes to the folder
        «unclassified» of its file's memory, a file an address (`unclassified_of_write_failure`):
        a field (the rest of its patch was written), a whole patch, a delete. A field of a patch
        that failed whole is in that patch. The source of each is its patch's, as stage 9 finds
        it (`_request_of_patch`), and that request is told of the file. The failure itself is
        not raised: the step is not repeated for it (its events would be written twice); a
        WARNING a thing. A failure to lay aside goes up as it came, as stage 9's does."""
        registry = self.registry or create_default_registry()
        ctx = requests[0].ctx
        failed_whole = [
            failure["operation"] for failure in write_failures if failure["what"] == "operation"
        ]
        items: list[Unclassified] = []
        entries: list[dict[str, Any]] = []
        told: list[tuple[str, str]] = []
        for failure in write_failures:
            if failure["what"] in ("field", "blocks") and any(
                failure["operation"] is op for op in failed_whole
            ):
                continue
            patch = (
                failure["file"]
                if failure["what"] in ("delete", "delete_skipped")
                else failure["operation"]
            )
            request = _request_of_patch(patch, requests)
            source_of_patch = getattr(patch, "source", None)
            metadata = dict(getattr(request, "metadata", None) or {})
            extraction_id = _optional_str(
                getattr(source_of_patch, "extraction_id", None)
                or (
                    source_extraction_id_for_operation(patch)
                    if isinstance(patch, ResolvedOperation)
                    else None
                )
                or metadata.get("source_extraction_id")
                or metadata.get("extraction_id")
            )
            archive_uri = _optional_str(
                getattr(source_of_patch, "archive_uri", None) or metadata.get("archive_uri")
            )
            session_id = _optional_str(
                getattr(source_of_patch, "session_id", None) or metadata.get("session_id")
            )
            trace_id = _optional_str(
                getattr(source_of_patch, "trace_id", None) or metadata.get("trace_id")
            )
            messages = (
                request.messages if request is not None else _combined_request_messages(requests)
            )
            source = Source(
                archive_uri=archive_uri,
                session_id=session_id,
                message_ids=[str(message.id) for message in messages or []],
                extraction_id=extraction_id,
                trace_id=trace_id,
            )
            memory_type = getattr(patch, "memory_type", None) or (
                getattr(patch, "extra_fields", None) or {}
            ).get("memory_type")
            for uri in failure_uris(failure):
                peer_id = _peer_id_from_uri(uri)
                item = unclassified_of_write_failure(
                    failure,
                    uri,
                    schema=registry.get(memory_type) if memory_type else None,
                    memory_root=memory_root_of(uri) or _memory_root_of_group(ctx, peer_id),
                    source=source,
                    peer_id=peer_id,
                )
                items.append(item)
                told.append((failure_words(failure, uri), item.why))
                entries.append(
                    {
                        "extraction_id": extraction_id,
                        "archive_uri": archive_uri,
                        "session_id": session_id,
                    }
                )
        if not items:
            return []
        uris = await self.lay_unclassified(items, ctx=ctx)
        for entry, uri, (what, why) in zip(entries, uris, told, strict=True):
            entry["uri"] = uri
            logger.warning(
                "[streaming_memory_updater] the write of memory: %s did not land (%s); laid in "
                "unclassified: %s",
                what,
                why,
                uri,
            )
        return entries

    async def _merge_requests(
        self,
        requests: list[MemoryUpdateRequest],
        given_up: list[MergeGivenUp] | None = None,
        shape_losses: list[MergeLostParts] | None = None,
        patches_aside: list[MergePatchesAside] | None = None,
        silent_patches: list[MergeSilent] | None = None,
        fields_apart: list[MergeFieldsApart] | None = None,
        text_aside: list[MergeTextAside] | None = None,
    ) -> ResolvedOperations:
        all_ops = ResolvedOperations(
            upsert_operations=[],
            delete_file_contents=[],
            errors=[],
            resolved_links=[],
            delete_replacements={},
        )
        # piqnyx (PLAN-forma, «Дата шапки дневника», В1): the merge and its write count
        # `ranges` in the glued messages of the requests; a batch of several requests gets
        # each patch's numbers moved to its request's place there (copies).
        if len(requests) > 1:
            operations_of_requests = operations_in_one_list(requests)
        else:
            operations_of_requests = [request.operations for request in requests]
        for ops in operations_of_requests:
            all_ops.upsert_operations.extend(list(ops.upsert_operations or []))
            all_ops.delete_file_contents.extend(list(ops.delete_file_contents or []))
            all_ops.errors.extend(list(ops.errors or []))
            all_ops.resolved_links.extend(list(getattr(ops, "resolved_links", []) or []))
            all_ops.delete_replacements.update(dict(getattr(ops, "delete_replacements", {}) or {}))
        return await merge_memory_operations(
            operations=all_ops,
            messages=_combined_request_messages(requests),
            ctx=requests[0].ctx,
            registry=self.registry or create_default_registry(),
            strict_extract_errors=any(request.strict_extract_errors for request in requests),
            trace_console=self.config.trace_console,
            given_up=given_up,
            shape_losses=shape_losses,
            patches_aside=patches_aside,
            silent_patches=silent_patches,
            fields_apart=fields_apart,
            text_aside=text_aside,
        )


def _apart_by_field(
    apart: list[ResolvedOperation], schema: MemoryTypeSchema | None
) -> list[MergeFieldsApart]:
    """piqnyx (PLAN-forma, (б3); второй проверяющий, п. 4): the patches of one field each
    (`replaced_of_the_extraction`), by the dispute they are of -- the file, the field, what the
    merge answer gave -- each a group with its own values (peer and kind left to the caller)."""
    del schema
    groups: dict[tuple[Any, str, str], list[ResolvedOperation]] = {}
    for op in apart:
        dispute = getattr(op, "_piqnyx_dispute", None)
        if dispute is not None:
            groups.setdefault(dispute, []).append(op)
    return [
        MergeFieldsApart(
            peer_id=None,
            memory_type="",
            field=name,
            values=[op.memory_fields[name] for op in ops],
            operations=ops,
            delete_files=[],
            uri=uri,
            merge_answer=merge_answer,
        )
        for (uri, name, merge_answer), ops in groups.items()
    ]


def split_request_by_merge_group(
    request: MemoryUpdateRequest,
) -> list[tuple[MemoryMergeGroupKey, MemoryUpdateRequest]]:
    """Split one commit request into per-(peer_id, memory_type) merge requests.

    A submit/session.commit awaits all returned group requests, so commits touching
    multiple memory types still return only after every affected group is merged
    and applied.
    """
    operations = request.operations
    upsert_groups: dict[MemoryMergeGroupKey, list[ResolvedOperation]] = {}
    delete_groups: dict[MemoryMergeGroupKey, list[MemoryFile]] = {}
    passthrough_upserts: list[ResolvedOperation] = []

    for op in list(operations.upsert_operations or []):
        if not op.uris:
            passthrough_upserts.append(op)
            continue
        peer_id = _peer_id_for_operation(op)
        for uri in op.uris:
            single_uri_op = clone_operation_for_uri(op, uri)
            group_key = MemoryMergeGroupKey(peer_id=peer_id, memory_type=single_uri_op.memory_type)
            upsert_groups.setdefault(group_key, []).append(single_uri_op)

    for file in list(operations.delete_file_contents or []):
        group_key = MemoryMergeGroupKey(
            peer_id=_peer_id_for_memory_file(file),
            memory_type=file.memory_type or "",
        )
        delete_groups.setdefault(group_key, []).append(file)

    group_keys = list(dict.fromkeys(list(upsert_groups.keys()) + list(delete_groups.keys())))
    grouped_requests: list[tuple[MemoryMergeGroupKey, MemoryUpdateRequest]] = []
    for group_key in group_keys:
        group_upserts = upsert_groups.get(group_key, [])
        group_deletes = delete_groups.get(group_key, [])
        grouped_requests.append(
            (
                group_key,
                clone_memory_update_request(
                    request,
                    operations=ResolvedOperations(
                        upsert_operations=group_upserts,
                        delete_file_contents=group_deletes,
                        errors=list(operations.errors or []),
                        resolved_links=[],
                        delete_replacements={
                            file.uri: replacement_uri
                            for file in group_deletes
                            if file.uri
                            if (
                                replacement_uri := (
                                    getattr(operations, "delete_replacements", {}) or {}
                                ).get(file.uri)
                            )
                        },
                    ),
                ),
            )
        )

    if passthrough_upserts:
        group_key = MemoryMergeGroupKey(peer_id=None, memory_type="")
        grouped_requests.append(
            (
                group_key,
                clone_memory_update_request(
                    request,
                    operations=ResolvedOperations(
                        upsert_operations=passthrough_upserts,
                        delete_file_contents=[],
                        errors=list(operations.errors or []),
                        resolved_links=[],
                        delete_replacements={},
                    ),
                ),
            )
        )
    return grouped_requests


def _merge_group_key_label(group_key: MemoryMergeGroupKey) -> str:
    peer_label = group_key.peer_id or "self"
    memory_type = group_key.memory_type or "unknown"
    return f"peer={peer_label},memory_type={memory_type}"


async def merge_memory_operations(
    *,
    operations: ResolvedOperations,
    messages: list[Message],
    ctx: RequestContext,
    registry: MemoryTypeRegistry | None = None,
    strict_extract_errors: bool = False,
    trace_console: bool = False,
    given_up: list[MergeGivenUp] | None = None,
    shape_losses: list[MergeLostParts] | None = None,
    patches_aside: list[MergePatchesAside] | None = None,
    silent_patches: list[MergeSilent] | None = None,
    fields_apart: list[MergeFieldsApart] | None = None,
    text_aside: list[MergeTextAside] | None = None,
) -> ResolvedOperations:
    """Merge resolved memory operations by memory type/URI using patch context.

    piqnyx (PLAN-neraz): a group whose merge answer cannot be used is asked again, the merge
    alone (`_merge_asking_again`). If it still cannot be used and the caller gave `given_up`,
    the group goes there and none of it into the result: the caller lays its patches aside.
    Without `given_up` such a group goes upstream's way, as any failed merge.

    piqnyx (PLAN-forma, Ш5): so is a group whose merge answer the parse read with losses. If
    the last attempt still lost parts of it, what it read goes into the result as a good
    answer, and the group with what was lost goes to `shape_losses`: the caller lays the
    losses aside. Without `shape_losses` the losses are not kept, as before.

    piqnyx (PLAN-forma, кусок 4): with `patches_aside`, the merge's loop asks the model to mend
    a «find and replace» patch that does not land the main time and three more, and takes out
    of its answer what still does not land; the group with these patches goes to
    `patches_aside`, the caller lays them aside. Without it the loop mends once and the patch
    goes on as it is, as before.

    piqnyx (PLAN-forma, кусок 4, три дыры): with `silent_patches`, the patches and deletes of
    a group whose address the model's answer does not name go there (`MergeSilent`), judged
    once the group has given the answer its addresses; the caller lays those that change the
    memory aside; the answer is not asked again. Without it -- as before.

    piqnyx (PLAN-forma, «Поля правки по странице», (б3)): with `fields_apart`, the values of a
    `replace` field the extraction's patches of an address disagree on, the merge answer giving
    none, go there (`MergeFieldsApart`, a patch of that field alone a value); the caller lays them
    aside. Without it -- as before (the file's value stays).
    """

    if operations.has_errors():
        tracer.info(
            "[streaming_memory_updater] merge skipped reason=operation_errors "
            f"error_count={len(operations.errors)} "
            f"patch_count={len(operations.upsert_operations or [])} "
            f"delete_count={len(operations.delete_file_contents or [])}",
            console=trace_console,
        )
        return operations

    # Group by (peer_id, memory_type) — peer_id is None for self memories.
    # Upserts get peer_id from memory_fields; deletes get it from extra_fields.
    # Types with ranges (e.g. events) pop peer_id from memory_fields, but those are
    # add_only and skip merge entirely, so they never reach this grouping.
    upsert_groups: dict[tuple[str | None, str], list[ResolvedOperation]] = {}
    delete_groups: dict[tuple[str | None, str], list[MemoryFile]] = {}
    passthrough_upserts: list[ResolvedOperation] = []
    for op in operations.upsert_operations:
        if not op.uris:
            passthrough_upserts.append(op)
            continue
        peer_id = _peer_id_for_operation(op)
        for uri in op.uris:
            single_uri_op = clone_operation_for_uri(op, uri)
            upsert_groups.setdefault((peer_id, single_uri_op.memory_type), []).append(single_uri_op)
    for df in operations.delete_file_contents:
        peer_id = _peer_id_for_memory_file(df)
        memory_type = df.memory_type or ""
        delete_groups.setdefault((peer_id, memory_type), []).append(df)

    # Union all group keys from both upserts and deletes
    all_group_keys = list(dict.fromkeys(list(upsert_groups.keys()) + list(delete_groups.keys())))

    tracer.info(
        "[streaming_memory_updater] merge batch "
        f"patch_count={len(operations.upsert_operations or [])} "
        f"delete_count={len(operations.delete_file_contents or [])} "
        f"passthrough_upserts={len(passthrough_upserts)} "
        f"group_count={len(all_group_keys)} "
        f"groups={sorted(str(k) for k in all_group_keys)}",
        console=trace_console,
    )

    merged_upserts = list(passthrough_upserts)
    merged_deletes: list[MemoryFile] = []
    merged_delete_replacements: dict[str, str] = {}
    merged_renames: dict[str, str] = {}
    merged_links = merge_link_lists(list(getattr(operations, "resolved_links", []) or []))
    registry = registry or create_default_registry()
    # piqnyx (PLAN-forma, кусок 4): what each group's merge took out of its answer, when the
    # caller lays it aside.
    set_aside_of: dict[tuple[str | None, str], list[SetAsidePatch | HeldDelete]] = {
        key: [] for key in all_group_keys
    }
    # piqnyx (PLAN-forma, кусок 4, три дыры): whether each group's merge came to the model's
    # answer.
    answered_of: dict[tuple[str | None, str], list[bool]] = {key: [] for key in all_group_keys}
    # (третий проверяющий, 06.12): the patches of each group's answer its loop took out whole.
    taken_out_of: dict[tuple[str | None, str], list[ResolvedOperation]] = {
        key: [] for key in all_group_keys
    }
    merge_results = await asyncio.gather(
        *[
            _merge_asking_again(
                memory_type=memory_type,
                operations=upsert_groups.get((peer_id, memory_type), []),
                delete_files=delete_groups.get((peer_id, memory_type), []),
                messages=messages,
                ctx=ctx,
                registry=registry,
                peer_id=peer_id,
                trace_console=trace_console,
                **(
                    {"set_aside": set_aside_of[(peer_id, memory_type)]}
                    if patches_aside is not None
                    else {}
                ),
                **(
                    {"answered": answered_of[(peer_id, memory_type)]}
                    if silent_patches is not None
                    else {}
                ),
                **(
                    {"taken_out": taken_out_of[(peer_id, memory_type)]}
                    if patches_aside is not None
                    else {}
                ),
            )
            for (peer_id, memory_type) in all_group_keys
        ],
        return_exceptions=True,
    )

    for (peer_id, memory_type), group_key, merge_result in zip(
        all_group_keys, all_group_keys, merge_results, strict=True
    ):
        ops_list = upsert_groups.get(group_key, [])
        lost: list[DroppedPart] = []
        if isinstance(merge_result, LossyAnswer):
            # piqnyx (PLAN-forma, Ш5): the last attempt was read with losses (the earlier ones
            # are not kept: the last decides). What it read is merged as a good answer.
            lost = merge_result.dropped
            merge_result = merge_result.result
        if not isinstance(merge_result, Exception):
            merged = merge_result
            enforce_merge_group_peer_id(
                merged.upsert_operations,
                peer_id=peer_id,
                memory_type=memory_type,
                registry=registry,
                ctx=ctx,
            )
            if silent_patches is not None:
                # piqnyx (PLAN-razliv, 11.12): a new file the merge only renamed is the same
                # patch -- the matches by address below (provenance, ranges, fields, «silent»)
                # find it under the merge's name, and the extraction's links follow it.
                merged_renames.update(
                    _renamed_new_files(ops_list, merged, registry.get(memory_type))
                )
            _inherit_source_metadata_to_merged_operations(ops_list, merged.upsert_operations)
            # piqnyx (PLAN-forma, «Дата шапки дневника», В2): and the extraction's numbers of
            # messages, by the same address.
            ranges_of_the_extraction(ops_list, merged.upsert_operations)
            if patches_aside is not None:
                # piqnyx (PLAN-forma, «Поля правки по странице»): a count is the additions of
                # the extraction's patches of the address, not the total the merge was shown.
                sums_of_the_extraction(
                    ops_list, merged.upsert_operations, registry.get(memory_type)
                )
                # (по проверяющему, 06.12; (а2), (б3)) and the values of `replace` fields
                # against the extraction's patches of the address.
                apart = replaced_of_the_extraction(
                    ops_list, merged.upsert_operations, registry.get(memory_type)
                )
                # (второй проверяющий, п. 2; (А1)) a patch of the merge its loop took out whole
                # loses no field of the extraction: a patch of the fields alone is written.
                written, apart_of_taken_out = fields_of_taken_out(
                    taken_out_of[group_key],
                    set_aside_of[group_key],
                    merged.upsert_operations,
                    ops_list,
                    registry.get(memory_type),
                )
                if written:
                    enforce_merge_group_peer_id(
                        written,
                        peer_id=peer_id,
                        memory_type=memory_type,
                        registry=registry,
                        ctx=ctx,
                    )
                    _inherit_source_metadata_to_merged_operations(ops_list, written)
                    ranges_of_the_extraction(ops_list, written)
                    merged.upsert_operations.extend(written)
                if text_aside is not None:
                    # (третий проверяющий, волна 2; Vit, п. 5 -- «да») the extraction's text the
                    # merge did not bring to the file, field by field, once.
                    for text, case, fields in texts_not_brought(
                        ops_list,
                        merged,
                        set_aside_of[group_key],
                        taken_out_of[group_key],
                        registry.get(memory_type),
                    ):
                        text_aside.append(
                            MergeTextAside(
                                peer_id=peer_id,
                                memory_type=memory_type,
                                operations=[text],
                                delete_files=[],
                                case=case,
                                fields=fields,
                            )
                        )
                apart = apart + apart_of_taken_out
                if apart and fields_apart is not None:
                    for dispute in _apart_by_field(apart, registry.get(memory_type)):
                        dispute.peer_id = peer_id
                        dispute.memory_type = memory_type
                        fields_apart.append(dispute)
            merged_upserts.extend(merged.upsert_operations)
            merged_deletes.extend(merged.delete_file_contents)
            merged_delete_replacements.update(
                dict(getattr(merged, "delete_replacements", {}) or {})
            )
            merged_links = merge_link_lists(
                merged_links,
                list(getattr(merged, "resolved_links", []) or []),
            )
            if patches_aside is not None and set_aside_of[group_key]:
                # piqnyx (PLAN-forma, кусок 4): the caller lays these patches aside.
                patches_aside.append(
                    MergePatchesAside(
                        peer_id=peer_id,
                        memory_type=memory_type,
                        operations=list(ops_list),
                        delete_files=list(delete_groups.get(group_key, [])),
                        patches=list(set_aside_of[group_key]),
                    )
                )
            silent = (
                _patches_the_answer_is_silent_of(
                    ops_list,
                    delete_groups.get(group_key, []),
                    merged,
                    set_aside_of[group_key],
                    taken_out_of[group_key],
                )
                if silent_patches is not None and answered_of[group_key]
                else []
            )
            if silent:
                # piqnyx (PLAN-forma, кусок 4, три дыры; правки по общему проверяющему): judged
                # by the addresses the group has just given the answer
                # (`enforce_merge_group_peer_id` above) -- a peer's group too, whose loop leaves a
                # patch the model gave no `peer_id` without one. The caller lays these aside.
                silent_patches.append(
                    MergeSilent(
                        peer_id=peer_id,
                        memory_type=memory_type,
                        operations=[
                            patch for patch in silent if isinstance(patch, ResolvedOperation)
                        ],
                        delete_files=[patch for patch in silent if isinstance(patch, MemoryFile)],
                    )
                )
            if lost and shape_losses is not None:
                # piqnyx (PLAN-forma, Ш5): the caller lays what was lost aside; the group's
                # patches tell whose answer it was.
                shape_losses.append(
                    MergeLostParts(
                        peer_id=peer_id,
                        memory_type=memory_type,
                        operations=list(ops_list),
                        delete_files=list(delete_groups.get(group_key, [])),
                        dropped=list(lost),
                        attempts=_the_steps_quick_repeats()[0] + 1,
                    )
                )
            continue

        peer_label = f"peer={peer_id}" if peer_id else "peer=self"
        if given_up is not None and isinstance(merge_result, UnusableAnswer):
            # piqnyx (PLAN-neraz): asked the main run and the step's quick repeats, and still
            # no answer that can be used. Not raised: the step would repeat the extraction and
            # write its events again; not laid unmerged in their places either. The caller
            # lays the group's patches into «unclassified».
            # piqnyx (PLAN-forma, кусок 3): an answer cut at the output limit is not asked
            # again (`_merge_asking_again`): one attempt, and the record says so.
            attempts = (
                1
                if isinstance(merge_result, AnswerCutAtTheLimit)
                else _the_steps_quick_repeats()[0] + 1
            )
            given_up.append(
                MergeGivenUp(
                    peer_id=peer_id,
                    memory_type=memory_type,
                    operations=list(ops_list),
                    delete_files=list(delete_groups.get(group_key, [])),
                    error=merge_result,
                    attempts=attempts,
                )
            )
            tracer.info(
                "[streaming_memory_updater] merge gave up "
                f"memory_type={memory_type} {peer_label} mode=unclassified "
                f"attempts={attempts} patch_count={len(ops_list)} "
                f"delete_count={len(delete_groups.get(group_key, []))} error={merge_result}",
                console=trace_console,
            )
            logger.warning(
                "[streaming_memory_updater] merge of %s (%s) gave up after %d attempts: %s; "
                "its patches go to unclassified",
                memory_type,
                peer_label,
                attempts,
                merge_result,
            )
            continue
        tracer.info(
            "[streaming_memory_updater] merge fallback "
            f"memory_type={memory_type} {peer_label} mode=fallback_original "
            f"reason=llm_merge_failed patch_count={len(ops_list)} "
            f"target_count={len(_unique_operation_uris(ops_list))} error={merge_result}",
            console=trace_console,
        )
        logger.warning(
            "[streaming_memory_updater] merge failed for %s (%s): %s",
            memory_type,
            peer_label,
            merge_result,
        )
        if strict_extract_errors or is_cross_extraction_group(ops_list):
            raise merge_result
        # Fallback: keep original operations and delete files for this group
        merged_upserts.extend(ops_list)
        fallback_deletes = delete_groups.get(group_key, [])
        merged_deletes.extend(fallback_deletes)
        for delete_file in fallback_deletes:
            replacement_uri = dict(getattr(operations, "delete_replacements", {}) or {}).get(
                delete_file.uri
            )
            if replacement_uri:
                merged_delete_replacements[delete_file.uri] = replacement_uri

    merged_links = await filter_valid_links(
        merged_links,
        upsert_operations=merged_upserts,
        delete_file_contents=merged_deletes,
        ctx=ctx,
        trace_console=trace_console,
    )
    return ResolvedOperations(
        upsert_operations=merged_upserts,
        delete_file_contents=merged_deletes,
        errors=list(operations.errors),
        resolved_links=merged_links,
        delete_replacements=merged_delete_replacements,
        piqnyx_renamed=merged_renames,
    )


async def merge_one_memory_type_operations(
    *,
    memory_type: str,
    operations: list[ResolvedOperation],
    delete_files: list[MemoryFile] | None = None,
    messages: list[Message],
    ctx: RequestContext,
    registry: MemoryTypeRegistry | None = None,
    peer_id: str | None = None,
    trace_console: bool = False,
    set_aside: list[SetAsidePatch | HeldDelete] | None = None,
    answered: list[bool] | None = None,
    taken_out: list[ResolvedOperation] | None = None,
) -> ResolvedOperations:
    """piqnyx (третий проверяющий, 06.12): with `taken_out`, the patches of the answer the loop
    took out whole go there -- and an answer whose patches were all taken out so is not one that
    holds nothing (the model answered «no change»).

    piqnyx (PLAN-forma, кусок 4): with `set_aside`, the loop mends a «find and replace»
    patch the main time and three more, and what it then takes out of the answer is put in
    `set_aside` (the list is filled anew by each run). Without it -- upstream's one ask.

    (кусок 4, три дыры; правки по общему проверяющему): with `answered`, a run that came to the
    model's answer and past the check of an empty one says so (`[True]`): the caller then looks
    for the group's patches whose address the answer does not name, once the group has given the
    answer its addresses (`merge_memory_operations`). Without it -- nothing."""
    registry = registry or create_default_registry()
    schema = registry.get(memory_type)
    delete_files = list(delete_files or [])
    patch_count = len(operations)
    target_uris = _unique_operation_uris(operations)
    target_count = len(target_uris)
    existing_file_count = sum(
        1 for op in operations if getattr(op, "old_memory_file_content", None) is not None
    )
    delete_count = len(delete_files)
    duplicate_target_count = patch_count - target_count
    operation_mode = (
        getattr(schema, "operation_mode", "unknown") if schema is not None else "unknown"
    )

    # Fast path: no upserts, only deletes — passthrough directly
    if not operations and delete_files:
        tracer.info(
            "[streaming_memory_updater] memory_type merge decision "
            f"memory_type={memory_type} mode=no_merge "
            f"reason=delete_only delete_count={delete_count}",
            console=trace_console,
        )
        return ResolvedOperations(
            upsert_operations=[],
            delete_file_contents=list(delete_files),
            errors=[],
            resolved_links=[],
            delete_replacements={},
        )
    if operation_mode == "add_only":
        tracer.info(
            "[streaming_memory_updater] memory_type merge decision "
            f"memory_type={memory_type} mode=no_merge "
            f"reason=add_only operation_mode={operation_mode} "
            f"patch_count={patch_count} target_count={target_count} "
            f"duplicate_target_count={duplicate_target_count} "
            f"existing_file_count={existing_file_count}",
            console=trace_console,
        )
        return ResolvedOperations(
            upsert_operations=list(operations),
            delete_file_contents=[],
            errors=[],
            resolved_links=[],
            delete_replacements={},
        )

    fast_path, fast_path_reason = classify_memory_merge_mode(operations, schema=schema)
    if fast_path:
        tracer.info(
            "[streaming_memory_updater] memory_type merge decision "
            f"memory_type={memory_type} mode=no_merge "
            f"reason={fast_path_reason} operation_mode={operation_mode} "
            f"patch_count={patch_count} target_count={target_count} "
            f"duplicate_target_count={duplicate_target_count} "
            f"existing_file_count={existing_file_count}",
            console=trace_console,
        )
        return ResolvedOperations(
            upsert_operations=list(operations),
            delete_file_contents=[],
            errors=[],
            resolved_links=[],
            delete_replacements={},
        )

    tracer.info(
        "[streaming_memory_updater] memory_type merge decision "
        f"memory_type={memory_type} mode=llm_merge "
        f"reason={fast_path_reason} operation_mode={operation_mode} "
        f"patch_count={patch_count} delete_count={delete_count} "
        f"target_count={target_count} "
        f"duplicate_target_count={duplicate_target_count} "
        f"existing_file_count={existing_file_count}",
        console=trace_console,
    )

    if schema is None:
        raise ValueError(f"Memory schema not found: {memory_type}")

    extract_context = ExtractContext(messages)
    # Existing files: both upsert old_content and delete files count as "existing"
    required_file_uris = list(
        dict.fromkeys(
            [
                uri
                for op in operations
                for uri in op.uris
                if getattr(op, "old_memory_file_content", None) is not None
            ]
            + [df.uri for df in delete_files if df.uri]
        )
    )
    patches = [
        operation_to_patch(op, schema=schema, extract_context=extract_context) for op in operations
    ] + [
        memory_file_to_delete_patch(df, schema=schema, extract_context=extract_context)
        for df in delete_files
    ]
    provider = PatchMergeContextProvider(
        memory_type=memory_type,
        required_file_uris=required_file_uris,
        patches=patches,
        output_language=merge_output_language_from_messages(messages),
    )
    provider._ctx = ctx
    provider._viking_fs = safe_get_viking_fs()
    provider._extract_context = extract_context
    # piqnyx (PLAN-instrumenty): the merge is given no tools, and the loop's words say so
    # instead of speaking of rounds of tool calls on the first and only request.
    provider.tools_told_as_given = True
    # piqnyx (PLAN-forma, второй проверяющий, п. 1): the merge IS shown a file's `ranges` --
    # the field is required in its answer, and its numbers are not taken for the head
    # (`ranges_of_the_extraction`); the extraction alone is not shown them (`compressor_v3.py`).
    # Build isolation handler matching this group's peer scope.
    # peer_id=None → self scope; peer_id set → peer-only scope.
    if peer_id:
        isolation_handler = MemoryIsolationHandler(
            ctx,
            extract_context,
            allowed_memory_types={memory_type},
            allow_self=False,
            allowed_peer_ids={peer_id},
        )
    else:
        isolation_handler = MemoryIsolationHandler(
            ctx,
            extract_context,
            allowed_memory_types={memory_type},
            allow_self=True,
        )
    isolation_handler.prepare_messages()
    provider._isolation_handler = isolation_handler
    seed_patch_merge_read_contents(provider, operations)
    # Also seed delete files into read_contents so LLM can see their content
    for df in delete_files:
        if df.uri:
            provider.read_file_contents[df.uri] = df
    prefetch_messages = await provider.prefetch()

    async def _prefetch():
        return list(prefetch_messages)

    provider.prefetch = _prefetch
    vlm = get_openviking_config().vlm.get_vlm_instance()
    tracer.info(
        "[streaming_memory_updater] llm merge input "
        f"memory_type={memory_type} required_file_count={len(required_file_uris)} "
        f"required_files={required_file_uris} patch_count={len(patches)} "
        f"target_count={target_count}",
        console=trace_console,
    )
    orchestrator = ExtractLoop(
        vlm=vlm,
        viking_fs=safe_get_viking_fs(),
        ctx=ctx,
        context_provider=provider,
        isolation_handler=isolation_handler,
        max_iterations=1,
        # piqnyx (PLAN-instrumenty, PLAN-neraz): a merge answer that cannot be read is raised,
        # not laid as an empty list in place of the group's patches. The merge alone is asked
        # again (`_merge_asking_again`: the main run and the step's quick repeats); if it still
        # cannot be used, the batch lays the group's patches into «unclassified»
        # (`merge_memory_operations` with `given_up`, `_process_batch`), and the extraction is
        # not repeated. A caller that gives no `given_up` gets upstream's way: raised under
        # `strict_extract_errors` or for a group of several extractions, else the patches are
        # laid unmerged.
        unusable_answer_as="memory merge",
        # piqnyx (PLAN-forma, кусок 4): asks to mend a patch by the step's own numbers, when the
        # caller lays aside what still does not land.
        patch_repairs_then_aside=(_the_steps_quick_repeats()[0] if set_aside is not None else None),
        # piqnyx (PLAN-forma, «Поля правки по странице»): so does a patch by a file's page keep
        # the model's `replace` and `sum` values.
        page_fields_from_the_model=set_aside is not None,
    )
    merged, _ = await orchestrator.run()
    merged = merged or ResolvedOperations(upsert_operations=[], delete_file_contents=[], errors=[])
    taken_out_whole = getattr(orchestrator, "patches_taken_out", None)
    taken_out_whole = list(taken_out_whole) if isinstance(taken_out_whole, list) else []
    if taken_out is not None:
        taken_out[:] = taken_out_whole
    else:
        taken_out_whole = []
    taken_out = getattr(orchestrator, "patches_set_aside", None)
    taken_out = list(taken_out) if isinstance(taken_out, list) else []
    if set_aside is not None:
        set_aside[:] = taken_out
    tracer.info(
        "[streaming_memory_updater] llm merge output "
        f"memory_type={memory_type} upserts={len(merged.upsert_operations)} "
        f"deletes={len(merged.delete_file_contents)} errors={len(merged.errors)}",
        console=trace_console,
    )
    if (
        not merged.upsert_operations
        and not merged.delete_file_contents
        and not taken_out
        and not taken_out_whole
    ):
        # piqnyx (PLAN-forma, кусок 4): an answer whose patches were taken out to be laid aside
        # is not one that holds nothing; nor is one whose delete was held back with them
        # (кусок 4, починка: the delete and the patch of the same file were in the answer).
        # piqnyx (PLAN-neraz): an answer that can be read and holds nothing lays an empty list
        # in place of the group's patches. That is lawful only when the patches change
        # nothing; when they would change the memory, it is an answer that cannot be used,
        # asked again and then laid aside like any other. The words of the error are ours
        # alone: the step tells a storm from a refusal by the words of an error.
        # (третий проверяющий, волна 2, п. 3) only what changes the memory: a block that cannot
        # land is no reason to ask the merge again -- its words lie aside by the way «no
        # address» (`_patch_effects_on_the_memory`, `missed`).
        effects = [
            effect
            for effect in await _patch_effects_on_the_memory(
                operations,
                delete_files,
                schema=schema,
                extract_context=extract_context,
                ctx=ctx,
            )
            if effect.changes
        ]
        if effects:
            logger.warning(
                "[streaming_memory_updater] memory merge of %s: the answer holds no operations, "
                "and %d of the %d patches change the memory",
                memory_type,
                len(effects),
                len(operations) + len(delete_files),
            )
            raise UnusableAnswer(
                "memory merge: the model's answer laid none of the patches, "
                "and they change the memory"
            )
    if answered is not None:
        # piqnyx (PLAN-forma, кусок 4, три дыры): before a loss of the parse is raised -- the
        # answer read with it is the one merged.
        answered[:] = [True]
    # piqnyx (PLAN-forma, Ш5): an answer the parse read with losses is asked again -- after the
    # check above, which comes first: an answer that lays none of the patches that change the
    # memory cannot be used, losses or not. A wrapper of the loop's run (a test's) may leave
    # something else under that name: no loss then.
    dropped = getattr(orchestrator, "dropped_of_final_answer", None)
    if isinstance(dropped, list) and dropped:
        raise LossyAnswer(MERGE, merged, dropped)
    return merged


def _renamed_new_files(
    operations: list[ResolvedOperation],
    answer: ResolvedOperations,
    schema: MemoryTypeSchema | None,
) -> dict[str, str]:
    """piqnyx (PLAN-razliv, 11.12): the extraction's new files the merge answer only renamed.
    Upstream sends several new files through the merge to even their names out
    (`classify_memory_merge_mode`), and the answer names no patch it came from. A patch of a new
    file whose address the answer does not name, and a new file of the answer no patch is of,
    are one file when every field the answer gives, but those of the address, is the patch's,
    and neither has another such pair. The patch takes the answer's address and its fields of
    the address -- the name stays the merge's; a recount of the address from them gives it too.
    Anything less sure is left as it was («silent»). Gives back the old address -> the new."""
    if schema is None:
        return {}
    address = fields_of_the_address(schema)
    compared = {field.name for field in schema.fields} - address
    if not address or not compared:
        return {}

    def keys(op: ResolvedOperation) -> set[str]:
        return {_same_batch_delete_conflict_key(uri) for uri in op.uris or [] if uri}

    answered = set().union(*(keys(op) for op in answer.upsert_operations))
    asked = set().union(*(keys(op) for op in operations))
    patches = [
        op
        for op in operations
        if op.uris and op.old_memory_file_content is None and not keys(op) & answered
    ]
    files = [
        op
        for op in answer.upsert_operations
        if op.uris and op.old_memory_file_content is None and not keys(op) & asked
    ]

    def same(patch: ResolvedOperation, file: ResolvedOperation) -> bool:
        names = [name for name in compared if name in (file.memory_fields or {})]
        return bool(names) and all(
            (patch.memory_fields or {}).get(name) == file.memory_fields.get(name) for name in names
        )

    renamed: dict[str, str] = {}
    for patch in patches:
        pairs = [file for file in files if same(patch, file)]
        if len(pairs) != 1 or sum(1 for other in patches if same(other, pairs[0])) != 1:
            continue
        [file] = pairs
        for name in address:
            if name in file.memory_fields:
                patch.memory_fields[name] = file.memory_fields[name]
        renamed.update({uri: file.uris[0] for uri in patch.uris if uri})
        patch.uris = list(file.uris)
    return renamed


def _patches_the_answer_is_silent_of(
    operations: list[ResolvedOperation],
    delete_files: list[MemoryFile],
    answer: ResolvedOperations,
    taken_out: list[Any],
    taken_out_whole: list[ResolvedOperation] | None = None,
) -> list[ResolvedOperation | MemoryFile]:
    """piqnyx (PLAN-forma, кусок 4, три дыры): the patches and the deletes of a group whose
    address the model's merge answer names nowhere: no patch of the answer writes it, no delete
    of it removes it, and the loop took nothing of the answer about it out to lay aside
    (`SetAsidePatch`, `HeldDelete`). Addresses are matched as upstream's guard matches a delete
    with what a batch wrote (`_same_batch_delete_conflict_key`). Nothing is guessed of the
    words: a patch the model merged into another file is «silent» here too.

    (третий проверяющий, волна 2) A patch of the answer the loop took out whole
    (`taken_out_whole`) names its address too -- as the check of an answer that holds nothing
    counts it (`merge_one_memory_type_operations`): the extraction's text of it goes field by
    field (`texts_not_brought`), not whole a second time."""
    named: set[str] = set()
    for op in answer.upsert_operations:
        named.update(_same_batch_delete_conflict_key(uri) for uri in op.uris or [])
    for file in answer.delete_file_contents:
        if file.uri:
            named.add(_same_batch_delete_conflict_key(file.uri))
    for item in taken_out:
        uris = [item.uri] if isinstance(item, HeldDelete) else [item.uri, *item.operation.uris]
        named.update(_same_batch_delete_conflict_key(uri) for uri in uris if uri)
    # (Вит 06.12, находка Г) A patch taken out whole names its address for the patches alone: a
    # delete the extraction proposed there, which the answer neither does nor holds, is still
    # silent -- told of as before («Предлагалось удалить …; файл оставлен на месте»).
    named_for_deletes = set(named)
    for op in taken_out_whole or []:
        named.update(_same_batch_delete_conflict_key(uri) for uri in op.uris or [] if uri)
    silent: list[ResolvedOperation | MemoryFile] = [
        op
        for op in operations
        if op.uris and not any(_same_batch_delete_conflict_key(uri) in named for uri in op.uris)
    ]
    silent += [
        file
        for file in delete_files
        if file.uri and _same_batch_delete_conflict_key(file.uri) not in named_for_deletes
    ]
    return silent


class _RepeatLines:
    """The log `retry_async` writes the repeats of a merge to: its line for an answer that
    cannot be used, as it always was. An attempt read with losses has a line of its own
    (`_merge_asking_again`) and is not told of twice."""

    @staticmethod
    def warning(message: str, *args: Any) -> None:
        if not any(isinstance(arg, LossyAnswer) for arg in args):
            logger.warning(message, *args)


async def _merge_asking_again(**kwargs: Any) -> ResolvedOperations:
    """piqnyx (PLAN-neraz): a merge whose answer cannot be used is asked again, the merge
    alone, the way the session's step asks its extraction again: the main run and the step's
    quick repeats, by the step's own numbers. Only such an answer is asked again here; the
    door's, the storage's and our own errors go up at once, as they always went.

    piqnyx (PLAN-forma, Ш5): so is one the parse read with losses (`LossyAnswer`), a line of
    the log an attempt. The last attempt decides; if it still lost parts of its answer, the
    error goes up to `merge_memory_operations`, which takes what was read."""
    retries, base_delay, max_delay = _the_steps_quick_repeats()
    attempts = retries + 1
    attempt = 0
    memory_type = kwargs.get("memory_type")
    peer_id = kwargs.get("peer_id")
    # piqnyx (PLAN-forma, кусок 4): the caller's list gets what the last attempt set aside.
    set_aside = kwargs.pop("set_aside", None)
    set_aside_of_last: list[SetAsidePatch | HeldDelete] = []
    # (кусок 4, три дыры): and whether the last attempt came to the model's answer.
    answered = kwargs.pop("answered", None)
    answered_by_last: list[bool] = []
    # (третий проверяющий, 06.12): and the patches the last attempt's loop took out whole.
    taken_out = kwargs.pop("taken_out", None)
    taken_out_by_last: list[ResolvedOperation] = []

    async def one_attempt() -> ResolvedOperations:
        nonlocal attempt, set_aside_of_last, answered_by_last, taken_out_by_last
        attempt += 1
        set_aside_of_last = []
        answered_by_last = []
        taken_out_by_last = []
        more = {} if set_aside is None else {"set_aside": set_aside_of_last}
        if answered is not None:
            more["answered"] = answered_by_last
        if taken_out is not None:
            more["taken_out"] = taken_out_by_last
        try:
            return await merge_one_memory_type_operations(**kwargs, **more)
        except LossyAnswer as lossy:
            logger.warning(
                "[streaming_memory_updater] memory merge of %s (%s), attempt %d of %d: the parse "
                "left %d part(s) of the model's answer out (%s)",
                memory_type,
                f"peer={peer_id}" if peer_id else "peer=self",
                attempt,
                attempts,
                len(lossy.dropped),
                ", ".join(sorted({part.kind for part in lossy.dropped})),
            )
            raise

    try:
        return await retry_async(
            one_attempt,
            max_retries=retries,
            base_delay=base_delay,
            max_delay=max_delay,
            # piqnyx (PLAN-forma, кусок 3): not an answer cut at the output limit -- the same
            # request runs into it again.
            is_retryable=lambda error: (
                isinstance(error, (UnusableAnswer, LossyAnswer))
                and not isinstance(error, AnswerCutAtTheLimit)
            ),
            logger=_RepeatLines(),
            operation_name=f"memory merge of {memory_type}",
        )
    finally:
        if set_aside is not None:
            set_aside[:] = set_aside_of_last
        if answered is not None:
            answered[:] = answered_by_last
        if taken_out is not None:
            taken_out[:] = taken_out_by_last


def _the_steps_quick_repeats() -> tuple[int, float, float]:
    """The quick repeats of the session's step (`session.py`): how many, and the waits."""
    # Read at the call: `session.py` imports this package (`openviking.session.memory`), whose
    # `__init__` imports this module, so an import at the top would close a circle.
    from openviking.session import session as session_module

    return (
        session_module._MEMORY_EXTRACTION_MAX_RETRIES,
        session_module._MEMORY_EXTRACTION_RETRY_BASE_DELAY_SECONDS,
        session_module._MEMORY_EXTRACTION_RETRY_MAX_DELAY_SECONDS,
    )


# Fields every write changes and no memory is held in.
_BOOKKEEPING_FIELDS = frozenset(
    {"version", "source_extraction_id", "source_extraction_ids", "last_update_trace_id"}
)


@dataclass(slots=True)
class _PatchEffect:
    """piqnyx (PLAN-neraz): what one patch of a group would do to the memory, as the write
    would do it: `write` -- make the file, which is not there; `edit` -- change the file that
    is there; `delete` -- remove the file that is there. `before` is that file as it is on
    disk (`edit`, `delete`); `after` is the file the patch would leave (`write`, `edit`).

    (третий проверяющий, волна 2, п. 3) `missed` -- the «find and replace» blocks the write
    would not lay on that file (`left_out`), a field, its blocks and why each; `changes` --
    whether the patch changes the memory at all (a patch of blocks that do not land changes
    nothing, yet has words to keep)."""

    patch: ResolvedOperation | MemoryFile
    action: str
    uri: str | None
    before: MemoryFile | None
    after: MemoryFile | None
    missed: list[tuple[str, list[Any], str]] = field(default_factory=list)
    changes: bool = True


def _held_fields(file: MemoryFile) -> dict[str, Any]:
    return {
        key: value
        for key, value in dict(file.extra_fields or {}).items()
        if key not in _BOOKKEEPING_FIELDS
    }


def _holds_the_same(before: MemoryFile, after: MemoryFile) -> bool:
    return before.plain_content().strip() == after.plain_content().strip() and _held_fields(
        before
    ) == _held_fields(after)


async def _memory_file_at(
    viking_fs: Any, uri: str | None, ctx: RequestContext
) -> MemoryFile | None:
    """The file at an address as the write reads it first (`MemoryUpdater._apply_upsert`)."""
    if viking_fs is None or not uri:
        return None
    try:
        content = await viking_fs.read_file(uri, ctx=ctx)
        return MemoryFileUtils.read(content, uri=uri) if content else None
    except Exception:
        return None


async def _patch_effects_on_the_memory(
    operations: list[ResolvedOperation],
    delete_files: list[MemoryFile],
    *,
    schema: MemoryTypeSchema,
    extract_context: ExtractContext,
    ctx: RequestContext,
) -> list[_PatchEffect]:
    """piqnyx (PLAN-neraz): the patches of a group that would change the memory, each with the
    file it would leave, judged as the write would apply it (`MemoryUpdater._apply_upsert`):
    the file is read from its address first, the extraction's snapshot only when there is
    none; the patch is laid on it by the very preview the merge shows the model
    (`render_operation_after_file`, which keeps a field it cannot lay as it was, as the write
    does). It changes nothing when the text, links aside (the write keeps them), and every
    field but the bookkeeping stay as they were. A delete changes the memory when its file is
    there. A patch whose file is on disk is an edit of it; one whose file is not there would
    make it, whole, as a new file. Anything else that breaks here is an error of ours and goes
    up as it came.

    (третий проверяющий, волна 2, п. 3) A block the write would not lay on that file is no
    «nothing»: a patch with such blocks is an effect too, its blocks in `missed` (judged as the
    loop and the write judge them, `left_out`), `changes` telling whether it changes the memory
    besides."""
    viking_fs = safe_get_viking_fs()
    effects: list[_PatchEffect] = []
    for op in operations:
        uri = _first_uri(getattr(op, "uris", []) or [])
        on_disk = await _memory_file_at(viking_fs, uri, ctx)
        current = on_disk or getattr(op, "old_memory_file_content", None)
        after = render_operation_after_file(
            op.model_copy(update={"old_memory_file_content": current}),
            schema=schema,
            extract_context=extract_context,
        )
        missed = _blocks_not_laid(op, current, schema)
        changes = current is None or not _holds_the_same(current, after)
        if not changes and not missed:
            continue
        # (Вит 06.12, находка Б) The text of an address the merge answer deleted (`READ_GONE`):
        # an edit of the file the extraction read -- the change lies aside, not the file whole.
        before = on_disk if on_disk is not None or not getattr(op, READ_GONE, False) else current
        action = "edit" if before is not None else "write"
        effects.append(_PatchEffect(op, action, uri, before, after, missed, changes))
    for file in delete_files:
        current = await _memory_file_at(viking_fs, file.uri, ctx)
        if current is None:
            continue
        effects.append(_PatchEffect(file, "delete", file.uri, current, None))
    return effects


def _blocks_not_laid(
    op: ResolvedOperation, current: MemoryFile | None, schema: MemoryTypeSchema | None
) -> list[tuple[str, list[Any], str]]:
    """piqnyx (третий проверяющий, волна 2, п. 3): the «find and replace» blocks of a patch the
    write would not lay on `current` (None -- a new file, which takes the first block alone), a
    field each, as the loop and the write judge them (`left_out`)."""
    missed: list[tuple[str, list[Any], str]] = []
    for field_def in _patch_fields(op, schema):
        name = field_def.name
        if current is None:
            value = None
        elif name == "content":
            value = current.plain_content()
        else:
            value = (current.extra_fields or {}).get(name)
        out = left_out(MergeOpFactory.from_field(field_def), value, op.memory_fields.get(name))
        if out is not None:
            missed.append((name, list(out.blocks), out.reason))
    return missed


def _missed_words(effect: _PatchEffect) -> list[str]:
    """piqnyx (третий проверяющий, волна 2, п. 3): the blocks that would not land, every letter,
    a field each, with why."""
    parts: list[str] = []
    for name, blocks, reason in effect.missed:
        why = _left_out_words(name, reason, new_file=effect.before is None)
        found = "\n\n".join(
            f"Найти:\n{block.search}\nЗаменить на:\n{block.replace}" for block in blocks
        )
        parts.append(f"{why[:1].upper()}{why[1:]}:\n{found}")
    return parts


def _laid_aside_content(effect: _PatchEffect) -> tuple[str, dict[str, Any]]:
    """piqnyx (PLAN-neraz): what lies aside of one patch, and the fields its mark keeps for the
    code. A new file: the file as the write would make it. An edit: the edit itself, what was
    and what becomes (`_edit_words`), not a copy of the file. A delete: a short record that it
    was proposed, and no fields -- the file stays in its place and nothing of it is copied.
    (третий проверяющий, волна 2, п. 3) Then the blocks that would not land (`_missed_words`)."""
    if effect.action == "delete":
        return f"Предлагалось удалить {effect.uri}; файл оставлен на месте.", {}
    if effect.action == "edit":
        words = [_edit_words(effect.before, effect.after)]
    else:
        words = [effect.after.content]
    words = [part for part in words + _missed_words(effect) if part]
    return "\n\n".join(words), _held_fields(effect.after)


def _edit_words(before: MemoryFile, after: MemoryFile) -> str:
    """piqnyx (PLAN-neraz): an edit as what was and what becomes, judged as `_holds_the_same`
    judges it: the lines of the text, links aside, that change, and then every field but the
    bookkeeping that changes. The text is split at line ends alone, so a change of any letter
    shows; the lines that stay are not repeated. Every letter of the new is here."""
    parts: list[str] = []
    was = before.plain_content().strip().split("\n")
    becomes = after.plain_content().strip().split("\n")
    matcher = difflib.SequenceMatcher(None, was, becomes, autojunk=False)
    for tag, was_from, was_to, becomes_from, becomes_to in matcher.get_opcodes():
        if tag == "equal":
            continue
        parts.append(
            f"Было:\n{_lines_words(was[was_from:was_to])}\n"
            f"Стало:\n{_lines_words(becomes[becomes_from:becomes_to])}"
        )
    held_before, held_after = _held_fields(before), _held_fields(after)
    for name in sorted(set(held_before) | set(held_after)):
        if held_before.get(name) != held_after.get(name):
            parts.append(
                f"Поле {name}. Было: {_field_words(held_before, name)}. "
                f"Стало: {_field_words(held_after, name)}."
            )
    return "\n\n".join(parts)


def _lines_words(lines: list[str]) -> str:
    return "\n".join(lines) if lines else "(ничего)"


def _field_words(fields: dict[str, Any], name: str) -> str:
    if name not in fields:
        return "(нет)"
    return json.dumps(fields[name], ensure_ascii=False, sort_keys=True, default=str)


def _source_of_patch(
    patch: ResolvedOperation | MemoryFile,
    requests: list[MemoryUpdateRequest],
) -> tuple[MemoryUpdateRequest | None, str | None, str | None, str | None, str | None]:
    """piqnyx: the request a patch came in, and its extraction, archive, session and trace --
    from the patch's source, else from the request (as `_lay_the_effects_aside` always took
    them)."""
    request = _request_of_patch(patch, requests)
    source = getattr(patch, "source", None)
    metadata = dict(getattr(request, "metadata", None) or {})
    extraction_id = _optional_str(
        getattr(source, "extraction_id", None)
        or metadata.get("source_extraction_id")
        or metadata.get("extraction_id")
    )
    archive_uri = _optional_str(getattr(source, "archive_uri", None) or metadata.get("archive_uri"))
    session_id = _optional_str(getattr(source, "session_id", None) or metadata.get("session_id"))
    trace_id = _optional_str(getattr(source, "trace_id", None) or metadata.get("trace_id"))
    return request, extraction_id, archive_uri, session_id, trace_id


def _request_of_patch(
    patch: ResolvedOperation | MemoryFile,
    requests: list[MemoryUpdateRequest],
) -> MemoryUpdateRequest | None:
    """The request a patch came in: by its extraction, else by its address, else the only one."""
    if isinstance(patch, ResolvedOperation):
        extraction_id = source_extraction_id_for_operation(patch)
        uri = _first_uri(getattr(patch, "uris", []) or [])
    else:
        extraction_id = None
        uri = getattr(patch, "uri", None)
    if extraction_id:
        for request in requests:
            metadata = dict(request.metadata or {})
            if str(metadata.get("source_extraction_id") or metadata.get("extraction_id") or "") == (
                extraction_id
            ):
                return request
    if uri:
        for request in requests:
            if uri in _request_uri_set(request):
                return request
    return requests[0] if len(requests) == 1 else None


def _memory_root_of_group(ctx: RequestContext, peer_id: str | None) -> str:
    """The memory root of a group's space, for a patch whose address names none."""
    user_id = getattr(getattr(ctx, "user", None), "user_id", None) or "default"
    space = peer_user_space(user_id, peer_id) if peer_id else user_id
    return f"viking://user/{space}/memories"


def merge_output_language_from_messages(messages: list[Message]) -> str | None:
    if not any(
        getattr(part, "text", None)
        for message in messages or []
        for part in getattr(message, "parts", [])
    ):
        return None
    return SessionExtractContextProvider(messages=messages).get_output_language()


def clone_operation_for_uri(op: ResolvedOperation, uri: str) -> ResolvedOperation:
    old_file = getattr(op, "old_memory_file_content", None)
    if old_file is not None and getattr(old_file, "uri", None) not in (None, uri):
        old_file = None
    return op.model_copy(
        update={
            "uris": [uri],
            "memory_fields": dict(getattr(op, "memory_fields", {}) or {}),
            "old_memory_file_content": old_file,
            "source": getattr(op, "source", None),
        },
        deep=True,
    )


def memory_file_to_delete_patch(
    mf: MemoryFile,
    *,
    schema: MemoryTypeSchema,
    extract_context: ExtractContext,
) -> PatchMergePatch:
    """Convert a delete-file MemoryFile to a PatchMergePatch.

    The before_file is the original content; after_file is empty content,
    representing a deletion proposal. The merge LLM should put deleted files
    in delete_ids.
    """
    after_file = MemoryFile(
        uri=mf.uri,
        memory_type=mf.memory_type,
        content="",
        extra_fields=dict(mf.extra_fields or {}),
    )
    return PatchMergePatch(
        before_file=mf,
        after_file=after_file,
    )


def operation_to_patch(
    op: ResolvedOperation,
    *,
    schema: MemoryTypeSchema,
    extract_context: ExtractContext,
) -> PatchMergePatch:
    old_file = getattr(op, "old_memory_file_content", None)
    after_file = render_operation_after_file(
        op,
        schema=schema,
        extract_context=extract_context,
    )
    return PatchMergePatch(
        before_file=old_file,
        after_file=after_file,
    )


def render_operation_after_file(
    op: ResolvedOperation,
    *,
    schema: MemoryTypeSchema,
    extract_context: ExtractContext,
) -> MemoryFile:
    after_content = render_operation_after_file_content(
        op,
        schema=schema,
        extract_context=extract_context,
    )
    return MemoryFileUtils.read(after_content, uri=_first_uri(getattr(op, "uris", []) or []))


def render_operation_after_file_content(
    op: ResolvedOperation,
    *,
    schema: MemoryTypeSchema,
    extract_context: ExtractContext,
) -> str:
    old_content = getattr(op, "old_memory_file_content", None)
    metadata: dict[str, Any] = dict(getattr(op, "memory_fields", {}) or {})
    source_extraction_id = source_extraction_id_for_operation(op)
    if source_extraction_id:
        metadata["source_extraction_id"] = source_extraction_id
    source_trace_id = source_trace_id_for_operation(op)
    if source_trace_id:
        metadata["last_update_trace_id"] = source_trace_id
    for field_def in schema.fields:
        if field_def.name not in metadata:
            continue
        if old_content is None:
            current_value = None
        elif field_def.name == "content":
            current_value = old_content.plain_content()
        else:
            current_value = old_content.extra_fields.get(field_def.name)
        try:
            metadata[field_def.name] = MergeOpFactory.from_field(field_def).apply(
                current_value,
                metadata[field_def.name],
            )
        except Exception as exc:
            logger.debug(
                "Failed to preview memory patch field: memory_type=%s field=%s",
                op.memory_type,
                field_def.name,
                exc_info=True,
            )
            tracer.info(
                "[streaming_memory_updater] skipping preview field update after merge_op failure "
                f"memory_type={op.memory_type} field={field_def.name} error={exc}"
            )
            if current_value is None:
                metadata.pop(field_def.name, None)
            else:
                metadata[field_def.name] = current_value

    if old_content and old_content.extra_fields:
        schema_field_names = {field.name for field in schema.fields} | {"content", "memory_type"}
        for key, value in old_content.extra_fields.items():
            if key not in schema_field_names and key not in metadata and value is not None:
                metadata[key] = value
    metadata["version"] = next_memory_version(old_content)
    metadata.setdefault("memory_type", op.memory_type)
    mf = MemoryFile.from_parsed(uri=_first_uri(op.uris), parsed=dict(metadata))
    # piqnyx (PLAN-forma, «Заголовки шаблона»; «Дата шапки дневника», В2): as the write does
    # (`_apply_upsert`).
    drawing_context = drawing_context_of(
        op, extract_context, old_file=old_content, fields=mf.extra_fields
    )
    mf.content = text_without_frames(
        mf,
        schema.content_template,
        extract_context=drawing_context,
        old_file=old_content,
    )
    return MemoryFileUtils.write(
        mf,
        content_template=schema.content_template,
        extract_context=drawing_context,
    )


def classify_memory_merge_mode(
    operations: list[ResolvedOperation],
    *,
    schema: MemoryTypeSchema | None = None,
) -> tuple[bool, str]:
    if not operations:
        return True, "empty_batch"

    uris = [_first_uri(op.uris) for op in operations]
    unique_uri_count = len(set(uris))
    duplicate_target_count = len(uris) - unique_uri_count
    all_new_files = all(getattr(op, "old_memory_file_content", None) is None for op in operations)
    operation_mode = getattr(schema, "operation_mode", "") if schema is not None else ""

    if operation_mode == "add_only":
        return True, "add_only"
    if is_cross_extraction_group(operations):
        return False, "cross_extraction_batch"
    # Multi-patch batches always go through LLM merge even if all files are new and
    # URIs are unique — the LLM handles semantic deduplication and directory name
    # normalization (e.g. activity vs activities, art_form vs art_forms).
    if len(operations) > 1:
        return False, "multi_patch_semantic_merge"
    if all_new_files and duplicate_target_count == 0:
        return True, "unique_new_files"

    op = operations[0]
    old_file = getattr(op, "old_memory_file_content", None)
    if old_file is None:
        return True, "single_new_file"
    fields = dict(getattr(op, "memory_fields", {}) or {})
    if "content" not in fields:
        return False, "single_existing_non_content_patch"
    old_plain_content = old_file.plain_content().strip()
    if schema is not None:
        try:
            after_content = render_operation_after_file_content(
                op,
                schema=schema,
                extract_context=ExtractContext([]),
            )
            after_file = MemoryFileUtils.read(
                after_content, uri=_first_uri(getattr(op, "uris", []) or [])
            )
            if old_plain_content == after_file.plain_content().strip():
                return True, "single_existing_content_unchanged"
        except Exception as exc:
            logger.debug(
                "Failed to render memory patch preview for merge-mode classification: "
                "memory_type=%s",
                getattr(op, "memory_type", None),
                exc_info=True,
            )
            tracer.info(
                "[streaming_memory_updater] merge-mode preview failed; falling back to "
                f"raw content comparison memory_type={getattr(op, 'memory_type', None)} "
                f"error={exc}"
            )
    if old_plain_content == str(fields.get("content") or "").strip():
        return True, "single_existing_content_unchanged"
    return False, "single_existing_content_changed"


def _inherit_source_metadata_to_merged_operations(
    input_operations: list[ResolvedOperation],
    merged_operations: list[ResolvedOperation],
) -> None:
    """Best-effort provenance restore after patch-merge LLM output.

    Patch merge hides system provenance fields from the model, so generated
    operations can lose source_extraction_id. Reattach it by exact URI match
    where possible. If a merged output has no URI match but only one input
    source exists, copy that source; otherwise record all input source IDs as an
    ambiguous multi-source operation.
    """

    input_by_uri: dict[str, list[ResolvedOperation]] = {}
    all_source_ids: set[str] = set()
    for input_op in input_operations or []:
        op_source_ids = _operation_source_extraction_ids(input_op)
        all_source_ids.update(op_source_ids)
        for uri in list(getattr(input_op, "uris", []) or []):
            if uri:
                input_by_uri.setdefault(uri, []).append(input_op)

    if not all_source_ids:
        return

    for merged_op in merged_operations or []:
        if _operation_source_extraction_ids(merged_op):
            continue
        matched_inputs: list[ResolvedOperation] = []
        for uri in list(getattr(merged_op, "uris", []) or []):
            matched_inputs.extend(input_by_uri.get(uri, []))
        matched_ids = {
            source_id
            for input_op in matched_inputs
            for source_id in _operation_source_extraction_ids(input_op)
        }
        if len(matched_ids) == 1:
            _set_operation_source_extraction_id(merged_op, next(iter(matched_ids)))
        elif len(matched_ids) > 1:
            merged_op.memory_fields["source_extraction_ids"] = sorted(matched_ids)
        elif len(all_source_ids) == 1:
            _set_operation_source_extraction_id(merged_op, next(iter(all_source_ids)))
        else:
            merged_op.memory_fields["source_extraction_ids"] = sorted(all_source_ids)


def _set_operation_source_extraction_id(op: ResolvedOperation, extraction_id: str) -> None:
    op.memory_fields["source_extraction_id"] = extraction_id
    source = getattr(op, "source", None)
    if source is None:
        op.source = MemoryOperationSource(extraction_id=extraction_id)
    elif not getattr(source, "extraction_id", None):
        source.extraction_id = extraction_id


def enforce_merge_group_peer_id(
    operations: list[ResolvedOperation],
    *,
    peer_id: str | None,
    memory_type: str,
    registry: MemoryTypeRegistry,
    ctx: RequestContext,
) -> None:
    """Pin merged operations to the peer scope selected by group-by.

    The second-stage merge LLM may omit or hallucinate peer_id. The group key is
    authoritative because it is decided before merge from the original request
    routing; all merged upserts must therefore be rewritten to that scope.
    """
    schema = registry.get(memory_type)
    effective_peer_id = peer_id if getattr(schema, "peer_enabled", True) else None
    for op in operations or []:
        if op.memory_type != memory_type:
            continue
        if effective_peer_id:
            op.memory_fields["peer_id"] = effective_peer_id
        else:
            op.memory_fields.pop("peer_id", None)
        if schema is not None:
            op.uris = _uris_for_merge_group_operation(
                op,
                schema=schema,
                ctx=ctx,
                peer_id=effective_peer_id,
            )


def _uris_for_merge_group_operation(
    op: ResolvedOperation,
    *,
    schema: MemoryTypeSchema,
    ctx: RequestContext,
    peer_id: str | None,
) -> list[str]:
    fields = dict(op.memory_fields or {})
    user_id = getattr(getattr(ctx, "user", None), "user_id", None) or fields.get("user_id")
    if not user_id:
        return list(op.uris or [])
    fields["user_id"] = user_id
    if peer_id:
        fields["peer_id"] = peer_id
        user_space = f"{user_id}/peers/{peer_id}"
    else:
        fields.pop("peer_id", None)
        user_space = user_id
    try:
        from openviking.session.memory.utils.uri import generate_uri

        return [
            generate_uri(
                memory_type=schema,
                fields=fields,
                user_space=user_space,
            )
        ]
    except Exception as exc:
        tracer.info(
            "[streaming_memory_updater] failed to enforce merge group uri "
            f"memory_type={op.memory_type} peer_id={peer_id} old_uris={op.uris} error={exc}"
        )
        return list(op.uris or [])


def _peer_id_from_uri(uri: str | None) -> str | None:
    if not uri:
        return None
    match = re.search(r"/peers/([^/]+)/memories/", uri)
    if not match:
        return None
    return safe_peer_id(match.group(1))


def _peer_id_for_operation(op: ResolvedOperation) -> str | None:
    """Get peer_id from a resolved operation, falling back to peer URI scope.

    Returns None for self (user-level) memories.
    """
    fields = dict(getattr(op, "memory_fields", {}) or {})
    peer_id = safe_peer_id(fields.get("peer_id"))
    if peer_id:
        return peer_id
    old_file = getattr(op, "old_memory_file_content", None)
    if old_file is not None:
        old_peer_id = safe_peer_id((old_file.extra_fields or {}).get("peer_id"))
        if old_peer_id:
            return old_peer_id
        old_uri_peer_id = _peer_id_from_uri(getattr(old_file, "uri", None))
        if old_uri_peer_id:
            return old_uri_peer_id
    for uri in getattr(op, "uris", []) or []:
        uri_peer_id = _peer_id_from_uri(uri)
        if uri_peer_id:
            return uri_peer_id
    return None


def _peer_id_for_memory_file(mf: MemoryFile) -> str | None:
    """Get peer_id from a MemoryFile, falling back to peer URI scope.

    Returns None for self (user-level) memories.
    """
    peer_id = safe_peer_id((mf.extra_fields or {}).get("peer_id"))
    return peer_id or _peer_id_from_uri(mf.uri)


def _unique_operation_uris(operations: list[ResolvedOperation]) -> list[str]:
    return list(dict.fromkeys(uri for op in operations for uri in (op.uris or []) if uri))


def attach_source_to_request_operations(request: MemoryUpdateRequest) -> None:
    source = memory_operation_source_from_request(request)
    if source is None:
        return
    for op in list(getattr(request.operations, "upsert_operations", []) or []):
        if getattr(op, "source", None) is None:
            op.source = source
        source_extraction_id = getattr(op.source, "extraction_id", None)
        if source_extraction_id:
            op.memory_fields.setdefault("source_extraction_id", source_extraction_id)
        source_trace_id = getattr(op.source, "trace_id", None)
        if source_trace_id:
            op.memory_fields.setdefault("last_update_trace_id", source_trace_id)


def memory_operation_source_from_request(
    request: MemoryUpdateRequest,
) -> MemoryOperationSource | None:
    metadata = dict(getattr(request, "metadata", {}) or {})
    extraction_id = metadata.get("source_extraction_id") or metadata.get("extraction_id")
    if not extraction_id:
        return None
    return MemoryOperationSource(
        extraction_id=str(extraction_id),
        session_id=_optional_str(metadata.get("session_id")),
        archive_uri=_optional_str(metadata.get("archive_uri")),
        task_id=_optional_str(metadata.get("task_id")),
        trace_id=_optional_str(metadata.get("trace_id")),
        extracted_at=_optional_str(metadata.get("extracted_at")),
    )


def source_extraction_id_for_operation(op: ResolvedOperation) -> str | None:
    source = getattr(op, "source", None)
    extraction_id = getattr(source, "extraction_id", None) if source is not None else None
    if extraction_id:
        return str(extraction_id)
    fields = dict(getattr(op, "memory_fields", {}) or {})
    field_value = fields.get("source_extraction_id")
    return str(field_value) if field_value else None


def source_trace_id_for_operation(op: ResolvedOperation) -> str | None:
    source = getattr(op, "source", None)
    trace_id = getattr(source, "trace_id", None) if source is not None else None
    if trace_id:
        return str(trace_id)
    fields = dict(getattr(op, "memory_fields", {}) or {})
    field_value = fields.get("last_update_trace_id") or fields.get("trace_id")
    if field_value:
        return str(field_value)
    current_trace_id = get_trace_id()
    return current_trace_id or None


def is_cross_extraction_group(operations: list[ResolvedOperation]) -> bool:
    extraction_ids = {
        extraction_id
        for extraction_id in (source_extraction_id_for_operation(op) for op in operations)
        if extraction_id
    }
    return len(extraction_ids) > 1


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text else None


def seed_patch_merge_read_contents(
    provider: PatchMergeContextProvider, operations: list[ResolvedOperation]
) -> None:
    for op in operations:
        old_file = getattr(op, "old_memory_file_content", None)
        uri = _first_uri(getattr(op, "uris", []) or [])
        if old_file is not None and uri:
            provider.read_file_contents[uri] = old_file


def safe_get_viking_fs() -> Any | None:
    try:
        return get_viking_fs()
    except Exception:
        return None


def merge_link_lists(*link_lists: list[StoredLink]) -> list[StoredLink]:
    """Merge links by endpoint/type/anchor, preferring stronger metadata."""

    merged: dict[tuple[str, str, str, str | None], StoredLink] = {}
    for links in link_lists:
        for link in links or []:
            key = (link.from_uri, link.to_uri, link.link_type, link.match_text)
            current = merged.get(key)
            if current is None:
                merged[key] = link
                continue
            current_weight = float(current.weight or 0.0)
            new_weight = float(link.weight or 0.0)
            if new_weight > current_weight:
                current.weight = link.weight
            if len(link.description or "") > len(current.description or ""):
                current.description = link.description
            if not current.created_at and link.created_at:
                current.created_at = link.created_at
    return list(merged.values())


async def filter_valid_links(
    links: list[StoredLink],
    *,
    upsert_operations: list[ResolvedOperation],
    delete_file_contents: list[MemoryFile],
    ctx: RequestContext,
    trace_console: bool = False,
) -> list[StoredLink]:
    """Drop links whose endpoints are deleted or missing from storage."""

    if not links:
        return []
    upsert_uris = {uri for op in upsert_operations for uri in (op.uris or []) if uri}
    deleted_uris = {file.uri for file in delete_file_contents if getattr(file, "uri", None)}
    viking_fs = safe_get_viking_fs()
    endpoint_exists_cache: dict[str, bool] = {}

    async def _endpoint_exists(uri: str) -> bool:
        if not uri or uri in deleted_uris:
            return False
        if uri in upsert_uris:
            return True
        if uri in endpoint_exists_cache:
            return endpoint_exists_cache[uri]
        if viking_fs is None:
            endpoint_exists_cache[uri] = False
            return False
        try:
            content = await viking_fs.read_file(uri, ctx=ctx)
            exists = bool(content)
        except Exception:
            exists = False
        endpoint_exists_cache[uri] = exists
        return exists

    valid_links: list[StoredLink] = []
    dropped = 0
    for link in merge_link_lists(links):
        if await _endpoint_exists(link.from_uri) and await _endpoint_exists(link.to_uri):
            valid_links.append(link)
        else:
            dropped += 1

    tracer.info(
        "[streaming_memory_updater] links filtered "
        f"input_links={len(links)} output_links={len(valid_links)} dropped_links={dropped}",
        console=trace_console,
    )
    return valid_links


def split_links_for_append_only_ops(
    links: list[StoredLink],
    *,
    append_ops: list[ResolvedOperation],
    merge_ops: list[ResolvedOperation],
) -> tuple[list[StoredLink], list[StoredLink]]:
    append_uris = {uri for op in append_ops for uri in (op.uris or []) if uri}
    merge_uris = {uri for op in merge_ops for uri in (op.uris or []) if uri}
    append_links: list[StoredLink] = []
    merge_links: list[StoredLink] = []
    for link in links:
        touches_append = link.from_uri in append_uris or link.to_uri in append_uris
        touches_merge = link.from_uri in merge_uris or link.to_uri in merge_uris
        if touches_append and not touches_merge:
            append_links.append(link)
        else:
            merge_links.append(link)
    return append_links, merge_links


def clone_memory_update_request(
    request: MemoryUpdateRequest,
    *,
    operations: ResolvedOperations,
) -> MemoryUpdateRequest:
    return MemoryUpdateRequest(
        operations=operations,
        messages=list(request.messages or []),
        ctx=request.ctx,
        strict_extract_errors=request.strict_extract_errors,
        isolation_options=dict(request.isolation_options or {}),
        metadata=dict(request.metadata or {}),
    )


def scope_memory_update_result_to_submitter(
    result: StreamingMemoryUpdateResult,
    request: MemoryUpdateRequest,
) -> StreamingMemoryUpdateResult:
    """Return the submitting request's view of a shared streaming flush.

    StreamingBatcher intentionally resolves every waiter in one flush with the
    same aggregate batch result. Per-session consumers (archive memory_diff,
    contexts, case URI mapping) must not see writes/deletes that were produced
    by other concurrently flushed commits.
    """

    scope = _memory_submitter_scope_from_request(request)
    if scope.is_empty:
        return result

    scoped_operations = _scope_operations_to_submitter(result.operations, scope=scope)
    operation_uris = _operation_uri_set(scoped_operations)
    submitter_uris = _request_uri_set(request)
    scoped_link_uris = _link_endpoint_uri_set(
        getattr(scoped_operations, "resolved_links", []) or []
    )
    # piqnyx (PLAN-neraz): the files the merge laid aside for this submitter's patches.
    laid_aside = [
        entry
        for entry in list((result.metadata or {}).get(_LAID_ASIDE) or [])
        if _laid_aside_matches_scope(entry, scope=scope)
    ]
    scoped_uris = (
        operation_uris
        | submitter_uris
        | scoped_link_uris
        | {str(entry["uri"]) for entry in laid_aside}
    )

    scoped_apply_result = _scope_apply_result_to_uris(
        result.apply_result,
        scoped_uris=scoped_uris,
    )
    metadata = dict(result.metadata or {})
    if _LAID_ASIDE in metadata:
        metadata[_LAID_ASIDE] = laid_aside
    metadata.update(
        {
            "batch_request_count": result.request_count,
            "batch_operation_count": metadata.get("operation_count"),
            "request_count": 1,
            "operation_count": _operation_count(scoped_operations),
            "source": "streaming_memory_scoped",
            "scoped_to_submitter": True,
        }
    )
    if scope.extraction_id:
        metadata["scoped_to_source_extraction_id"] = scope.extraction_id
    if scope.archive_uri:
        metadata["scoped_to_archive_uri"] = scope.archive_uri
    if scope.session_id:
        metadata["scoped_to_session_id"] = scope.session_id
    metadata["unscoped_written_uris"] = list(getattr(result.apply_result, "written_uris", []) or [])
    metadata["unscoped_edited_uris"] = list(getattr(result.apply_result, "edited_uris", []) or [])
    metadata["unscoped_deleted_uris"] = list(getattr(result.apply_result, "deleted_uris", []) or [])

    return StreamingMemoryUpdateResult(
        operations=scoped_operations,
        apply_result=scoped_apply_result,
        request_count=1,
        metadata=metadata,
    )


@dataclass(frozen=True, slots=True)
class _MemorySubmitterScope:
    extraction_id: str | None = None
    session_id: str | None = None
    archive_uri: str | None = None
    request_uris: frozenset[str] = frozenset()

    @property
    def is_empty(self) -> bool:
        return (
            not self.extraction_id
            and not self.session_id
            and not self.archive_uri
            and not self.request_uris
        )


def _memory_submitter_scope_from_request(request: MemoryUpdateRequest) -> _MemorySubmitterScope:
    metadata = dict(getattr(request, "metadata", {}) or {})
    source = memory_operation_source_from_request(request)
    extraction_id = _optional_str(
        metadata.get("source_extraction_id")
        or metadata.get("extraction_id")
        or getattr(source, "extraction_id", None)
    )
    return _MemorySubmitterScope(
        extraction_id=extraction_id,
        session_id=_optional_str(metadata.get("session_id") or getattr(source, "session_id", None)),
        archive_uri=_optional_str(
            metadata.get("archive_uri") or getattr(source, "archive_uri", None)
        ),
        request_uris=frozenset(_request_uri_set(request)),
    )


def _scope_operations_to_submitter(
    operations: ResolvedOperations,
    *,
    scope: _MemorySubmitterScope,
) -> ResolvedOperations:
    upserts = [
        op
        for op in list(getattr(operations, "upsert_operations", []) or [])
        if _operation_matches_scope(op, scope=scope)
    ]
    deletes = [
        file
        for file in list(getattr(operations, "delete_file_contents", []) or [])
        if _memory_file_matches_scope(file, scope=scope)
    ]
    kept_uris = _operation_uri_set(
        ResolvedOperations(upsert_operations=upserts, delete_file_contents=deletes, errors=[])
    )
    request_uris = set(scope.request_uris)
    return ResolvedOperations(
        upsert_operations=upserts,
        delete_file_contents=deletes,
        errors=list(getattr(operations, "errors", []) or []),
        resolved_links=[
            link
            for link in list(getattr(operations, "resolved_links", []) or [])
            if _link_matches_scoped_uris(link, scoped_uris=kept_uris, request_uris=request_uris)
        ],
        delete_replacements={
            str(deleted_uri): str(replacement_uri)
            for deleted_uri, replacement_uri in dict(
                getattr(operations, "delete_replacements", {}) or {}
            ).items()
            if str(deleted_uri) in kept_uris or str(replacement_uri) in kept_uris
        },
    )


def _scope_apply_result_to_uris(
    apply_result: MemoryUpdateResult,
    *,
    scoped_uris: set[str],
) -> MemoryUpdateResult:
    scoped = MemoryUpdateResult()
    scoped.written_uris = [
        uri for uri in list(getattr(apply_result, "written_uris", []) or []) if uri in scoped_uris
    ]
    scoped.edited_uris = [
        uri for uri in list(getattr(apply_result, "edited_uris", []) or []) if uri in scoped_uris
    ]
    scoped.deleted_uris = [
        uri for uri in list(getattr(apply_result, "deleted_uris", []) or []) if uri in scoped_uris
    ]
    scoped.errors = [
        error
        for error in list(getattr(apply_result, "errors", []) or [])
        if _apply_error_matches_scoped_uris(error, scoped_uris=scoped_uris)
    ]
    return scoped


def _operation_matches_scope(op: ResolvedOperation, *, scope: _MemorySubmitterScope) -> bool:
    if scope.extraction_id and scope.extraction_id in _operation_source_extraction_ids(op):
        return True
    source = getattr(op, "source", None)
    if (
        scope.archive_uri
        and _optional_str(getattr(source, "archive_uri", None)) == scope.archive_uri
    ):
        return True
    if scope.session_id and _optional_str(getattr(source, "session_id", None)) == scope.session_id:
        return True
    if scope.request_uris and any(
        uri in scope.request_uris for uri in list(getattr(op, "uris", []) or [])
    ):
        return True
    return False


def _laid_aside_matches_scope(entry: dict[str, Any], *, scope: _MemorySubmitterScope) -> bool:
    """piqnyx (PLAN-neraz): a file laid aside belongs to the submitter its patch came from --
    told the way a patch is (`_operation_matches_scope`): its extraction, archive or session."""
    if scope.extraction_id and entry.get("extraction_id") == scope.extraction_id:
        return True
    if scope.archive_uri and entry.get("archive_uri") == scope.archive_uri:
        return True
    if scope.session_id and entry.get("session_id") == scope.session_id:
        return True
    return False


def _memory_file_matches_scope(file: MemoryFile, *, scope: _MemorySubmitterScope) -> bool:
    fields = dict(getattr(file, "extra_fields", {}) or {})
    if scope.extraction_id and scope.extraction_id in _source_extraction_ids_from_fields(fields):
        return True
    uri = getattr(file, "uri", None)
    return bool(uri and uri in scope.request_uris)


def _operation_source_extraction_ids(op: ResolvedOperation) -> set[str]:
    fields = dict(getattr(op, "memory_fields", {}) or {})
    ids = _source_extraction_ids_from_fields(fields)
    source_id = source_extraction_id_for_operation(op)
    if source_id:
        ids.add(source_id)
    return ids


def _source_extraction_ids_from_fields(fields: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    value = fields.get("source_extraction_id")
    if value:
        ids.add(str(value))
    values = fields.get("source_extraction_ids")
    if isinstance(values, (list, tuple, set)):
        ids.update(str(item) for item in values if item)
    elif values:
        ids.add(str(values))
    return ids


def _request_uri_set(request: MemoryUpdateRequest) -> set[str]:
    return _operation_uri_set(getattr(request, "operations", None))


def _operation_uri_set(operations: ResolvedOperations | None) -> set[str]:
    if operations is None:
        return set()
    uris = {
        uri
        for op in list(getattr(operations, "upsert_operations", []) or [])
        for uri in list(getattr(op, "uris", []) or [])
        if uri
    }
    uris.update(
        str(file.uri)
        for file in list(getattr(operations, "delete_file_contents", []) or [])
        if getattr(file, "uri", None)
    )
    return uris


def _link_endpoint_uri_set(links: list[StoredLink]) -> set[str]:
    uris: set[str] = set()
    for link in links or []:
        from_uri = str(getattr(link, "from_uri", "") or "")
        to_uri = str(getattr(link, "to_uri", "") or "")
        if from_uri:
            uris.add(from_uri)
        if to_uri:
            uris.add(to_uri)
    return uris


def _link_matches_scoped_uris(
    link: StoredLink,
    *,
    scoped_uris: set[str],
    request_uris: set[str],
) -> bool:
    if not scoped_uris:
        return False
    from_uri = str(getattr(link, "from_uri", "") or "")
    to_uri = str(getattr(link, "to_uri", "") or "")
    # Keep links between this submitter's touched files and their neighbors, but
    # do not leak links that only connect other submitters' files.
    return (
        from_uri in scoped_uris
        or to_uri in scoped_uris
        or from_uri in request_uris
        or to_uri in request_uris
    )


def _apply_error_matches_scoped_uris(error: Any, *, scoped_uris: set[str]) -> bool:
    if not scoped_uris:
        return False
    try:
        uri = error[0]
    except Exception:
        return True
    return str(uri) in scoped_uris or str(uri) == "unknown"


def combine_streaming_memory_results(
    *results: StreamingMemoryUpdateResult | None,
    fallback_request_count: int = 0,
) -> StreamingMemoryUpdateResult:
    present_results = [result for result in results if result is not None]
    if not present_results:
        return StreamingMemoryUpdateResult(
            operations=ResolvedOperations(upsert_operations=[], delete_file_contents=[], errors=[]),
            apply_result=MemoryUpdateResult(),
            request_count=fallback_request_count,
            metadata={"flush_reason": "empty", "operation_count": 0},
        )
    if len(present_results) == 1:
        return present_results[0]

    combined_operations = ResolvedOperations(
        upsert_operations=[],
        delete_file_contents=[],
        errors=[],
        resolved_links=[],
        delete_replacements={},
    )
    combined_apply_result = MemoryUpdateResult()
    metadata: dict[str, Any] = {
        "flush_reason": "+".join(
            str(result.metadata.get("flush_reason", "unknown")) for result in present_results
        ),
        "combined_result": True,
    }
    request_count = 0
    for result in present_results:
        request_count += result.request_count
        combined_operations.upsert_operations.extend(result.operations.upsert_operations or [])
        combined_operations.delete_file_contents.extend(
            result.operations.delete_file_contents or []
        )
        combined_operations.errors.extend(result.operations.errors or [])
        combined_operations.resolved_links = merge_link_lists(
            combined_operations.resolved_links,
            list(getattr(result.operations, "resolved_links", []) or []),
        )
        combined_operations.delete_replacements.update(
            dict(getattr(result.operations, "delete_replacements", {}) or {})
        )
        combined_operations.piqnyx_renamed.update(
            dict(getattr(result.operations, "piqnyx_renamed", {}) or {})
        )
        combined_apply_result.written_uris.extend(result.apply_result.written_uris)
        combined_apply_result.edited_uris.extend(result.apply_result.edited_uris)
        combined_apply_result.deleted_uris.extend(result.apply_result.deleted_uris)
        combined_apply_result.errors.extend(result.apply_result.errors)
        for key in ("batch_id", "batch_trace_id"):
            if result.metadata.get(key):
                metadata.setdefault(key, result.metadata.get(key))
        if result.metadata.get("fast_path"):
            metadata["fast_path"] = True
        if result.metadata.get(_LAID_ASIDE):
            # piqnyx (PLAN-neraz): what each group laid aside stays known for the scope.
            metadata.setdefault(_LAID_ASIDE, []).extend(result.metadata[_LAID_ASIDE])
    metadata["operation_count"] = _operation_count(combined_operations)
    return StreamingMemoryUpdateResult(
        operations=combined_operations,
        apply_result=combined_apply_result,
        request_count=request_count or fallback_request_count,
        metadata=metadata,
    )


def _combined_request_messages(items: list[MemoryUpdateRequest]) -> list[Message]:
    messages: list[Message] = []
    for item in items:
        messages.extend(item.messages)
    return messages


def _make_isolation_handler(
    request: MemoryUpdateRequest,
    extract_context: ExtractContext,
) -> MemoryIsolationHandler:
    options = dict(request.isolation_options or {})
    return MemoryIsolationHandler(
        request.ctx,
        extract_context,
        allowed_memory_types=options.get("allowed_memory_types"),
        allow_self=options.get("allow_self", True),
        allowed_peer_ids=options.get("allowed_peer_ids"),
    )


def _operation_count(operations: ResolvedOperations) -> int:
    return len(operations.upsert_operations or []) + len(operations.delete_file_contents or [])


def _first_uri(uris: list[str] | None) -> str | None:
    return uris[0] if uris else None


_streaming_memory_updater_registry: dict[Hashable, StreamingMemoryUpdater] = {}
_streaming_memory_updater_registry_lock = threading.RLock()


async def get_streaming_memory_updater(
    *,
    key: StreamingMemoryUpdaterKey | Hashable,
    registry: MemoryTypeRegistry | None = None,
    vikingdb: Any = None,
    config: StreamingMemoryUpdaterConfig | None = None,
) -> StreamingMemoryUpdater:
    """Get or create the process-global streaming updater for one user key."""

    with _streaming_memory_updater_registry_lock:
        existing = _streaming_memory_updater_registry.get(key)
        if existing is not None:
            # Redo recovery can create the process-global updater before the
            # service compressor is available, using ``vikingdb=None``.  Do
            # not let that degraded first caller permanently disable
            # vectorization for later normal commits with the same user key.
            if vikingdb is not None and existing.vikingdb is not vikingdb:
                existing.vikingdb = vikingdb
            return existing
        updater = StreamingMemoryUpdater(
            registry=registry,
            vikingdb=vikingdb,
            config=config or StreamingMemoryUpdaterConfig(),
        )
        _streaming_memory_updater_registry[key] = updater
        return updater


def make_streaming_memory_updater_key(*, request_context: Any) -> StreamingMemoryUpdaterKey:
    user = getattr(request_context, "user", None)
    account_id = (
        getattr(request_context, "account_id", None)
        or getattr(user, "account_id", None)
        or "default"
    )
    user_id = getattr(request_context, "user_id", None) or getattr(user, "user_id", None) or ""
    return StreamingMemoryUpdaterKey(account_id=str(account_id), user_id=str(user_id))
