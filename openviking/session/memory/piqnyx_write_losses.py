# piqnyx: a patch that does not land when memory is written is not lost silently (PLAN-forma, кусок 4).
# SPDX-License-Identifier: AGPL-3.0
"""What of a patch could not be laid in its memory file, set aside for the folder «unclassified».

Three ways a patch failed to land without a word (Vit's decisions of 03.12 and 05.12):

1. A «find and replace» patch whose text is not in the file (or is there more than once). Our
   loops ask the model to mend it the main time and three more (the step's own numbers); what
   still does not land is taken out of the operations (`set_patches_aside`) and laid aside:
   what was searched and what was to replace it, with the address. The file is not written
   for nothing.
2. One field the write could not lay (the merge of its value failed). The write keeps the field
   as it was and writes the rest, as always; the field is laid aside.
3. A whole patch, or a delete, the write failed on. The patch is laid aside whole, the delete as
   a record of it; the step is not repeated.

The write tells of 2 and 3 through the collector our path gives it (`MemoryUpdater`,
`write_failures`): a record a failure, `what` -- `field`, `operation` or `delete`. The things are
laid through the updater (`StreamingMemoryUpdater.lay_unclassified`), in one queue with its
writes of memory. The body holds every letter the patch carried, in words, without a retelling.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from openviking.session.memory.dataclass import (
    MemoryFile,
    MemoryTypeSchema,
    ResolvedOperation,
    ResolvedOperations,
)
from openviking.session.memory.merge_op import MergeOp, MergeOpFactory
from openviking.session.memory.merge_op.base import SearchReplaceBlock, StrPatch
from openviking.session.memory.merge_op.patch_handler import (
    PatchParseError,
    apply_str_patch,
    unescape_markers,
)
from openviking.session.memory.piqnyx_unclassified import Unclassified

NOT_FOUND = "not_found"
MANY = "many"

_STEP_OF_THE_WRITE = "запись памяти"
_KIND_NOT_FOUND = "memory_patch_not_found"
_KIND_FIELD = "memory_write_field"
_KIND_WRITE = "memory_write"
# Fields every write sets and no memory is held in, and the fields that say whose it is (the
# address and the mark say it).
_NOT_THE_MEMORY = frozenset(
    {
        "version",
        "source_extraction_id",
        "source_extraction_ids",
        "last_update_trace_id",
        "memory_type",
        "user_id",
        "user_ids",
        "peer_id",
    }
)


@dataclass
class SetAsidePatch:
    """One field of an operation whose «find and replace» patch did not land on the file the
    loop checked it against, after the asks to mend it. `operation` is the operation as it was
    before the field was taken out of it."""

    operation: ResolvedOperation
    uri: Optional[str]
    field: str
    value: Any
    reason: str
    attempts: int
    found_in_other_uris: List[str] = field(default_factory=list)


def _blocks_of(value: Any) -> List[SearchReplaceBlock]:
    """The blocks of a patch value, the way the loop's check reads them
    (`ExtractLoop._validate_patch_operations`)."""
    if isinstance(value, StrPatch):
        return list(value.blocks)
    blocks: List[SearchReplaceBlock] = []
    if isinstance(value, dict) and "blocks" in value:
        for raw in value.get("blocks", []):
            if isinstance(raw, SearchReplaceBlock):
                blocks.append(raw)
            elif isinstance(raw, dict):
                blocks.append(SearchReplaceBlock(**raw))
    return blocks


def _changes_nothing(blocks: Sequence[SearchReplaceBlock]) -> bool:
    """Every block puts back what it searches for (the way `apply_str_patch` compares them)."""
    return all(
        unescape_markers(block.search) == unescape_markers(block.replace) for block in blocks
    )


def _why_it_did_not_land(current: str, blocks: Sequence[SearchReplaceBlock]) -> str:
    """`MANY` when the patch raises for a text found more than once, else `NOT_FOUND`."""
    try:
        apply_str_patch(current, StrPatch(blocks=list(blocks)))
    except PatchParseError as error:
        if str(error).startswith("SEARCH content matched"):
            return MANY
    except Exception:
        pass
    return NOT_FOUND


def _would_change(op: ResolvedOperation, schema: MemoryTypeSchema) -> bool:
    """Whether the fields the operation still carries change the file it was checked against,
    each merged as the write merges it (`MemoryUpdater._apply_upsert`). A field whose merge
    fails would change it: the write tries it, and tells of it if it fails."""
    old = op.old_memory_file_content
    for field_def in schema.fields:
        if field_def.merge_op != MergeOp.PATCH or field_def.name not in op.memory_fields:
            continue
        if field_def.name == "content":
            current = old.plain_content()
        else:
            current = old.extra_fields.get(field_def.name)
        try:
            new = MergeOpFactory.from_field(field_def).apply(
                current, op.memory_fields[field_def.name]
            )
        except Exception:
            return True
        if new != current:
            return True
    return False


def set_patches_aside(
    operations: ResolvedOperations,
    patch_errors: List[Dict[str, Any]],
    *,
    schemas: Dict[str, MemoryTypeSchema],
    attempts: int,
) -> List[SetAsidePatch]:
    """Take out of `operations` every field the loop's check found not landing after the asks
    to mend it (`patch_errors`, `ExtractLoop._validate_patch_operations`), and give back those
    that carry something to lose. A field whose every block puts back what it searches for
    carries nothing and is only taken out. An operation left with nothing that changes its file
    is taken out whole: it is not written for nothing."""
    set_aside: List[SetAsidePatch] = []
    touched: List[ResolvedOperation] = []
    for error in patch_errors:
        op = next(
            (
                candidate
                for candidate in operations.upsert_operations
                if candidate.old_memory_file_content is not None
                and error["field"] in candidate.memory_fields
                and (candidate.uris[0] if candidate.uris else candidate.old_memory_file_content.uri)
                == error["uri"]
                and candidate.page_id == error["page_id"]
            ),
            None,
        )
        if op is None:
            continue
        before = op.model_copy(deep=True)
        value = op.memory_fields.pop(error["field"])
        if not any(op is known for known in touched):
            touched.append(op)
        blocks = _blocks_of(value)
        if not blocks or _changes_nothing(blocks):
            continue
        set_aside.append(
            SetAsidePatch(
                operation=before,
                uri=error["uri"],
                field=error["field"],
                value=value,
                reason=_why_it_did_not_land(op.old_memory_file_content.content or "", blocks),
                attempts=attempts,
                found_in_other_uris=list(error.get("found_in_other_uris") or []),
            )
        )
    for op in touched:
        schema = schemas.get(op.memory_type)
        if schema is not None and not _would_change(op, schema):
            operations.upsert_operations = [
                kept for kept in operations.upsert_operations if kept is not op
            ]
    return set_aside


def _dumped(value: Any) -> Any:
    """A value as JSON can hold it: a patch as its blocks."""
    if isinstance(value, StrPatch):
        return value.model_dump()
    if isinstance(value, dict):
        return {key: _dumped(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_dumped(item) for item in value]
    if isinstance(value, SearchReplaceBlock):
        return value.model_dump()
    return value


def value_words(name: str, value: Any) -> str:
    """A field and its value, every letter: a «find and replace» patch block by block, a text as
    it is, anything else as JSON."""
    blocks = _blocks_of(value) if isinstance(value, (StrPatch, dict)) else []
    if blocks:
        parts = [f"Найти:\n{block.search}\nЗаменить на:\n{block.replace}" for block in blocks]
        return f"Поле {name}, правка «найди и замени»:\n" + "\n\n".join(parts)
    if isinstance(value, str):
        return f"Поле {name}:\n{value}"
    return f"Поле {name}: {json.dumps(_dumped(value), ensure_ascii=False, sort_keys=True, default=str)}"


def _memory_fields_in_order(
    op: ResolvedOperation, schema: Optional[MemoryTypeSchema]
) -> Dict[str, Any]:
    """The fields of the memory an operation carries: the kind's own in its order, then the
    rest by name; nothing of the bookkeeping."""
    fields = {
        name: value
        for name, value in dict(op.memory_fields or {}).items()
        if name not in _NOT_THE_MEMORY
    }
    ordered: Dict[str, Any] = {}
    for field_def in getattr(schema, "fields", None) or []:
        if field_def.name in fields:
            ordered[field_def.name] = fields.pop(field_def.name)
    for name in sorted(fields):
        ordered[name] = fields[name]
    return ordered


@dataclass(frozen=True)
class Source:
    """Where a thing laid aside came from, as the path knows it."""

    archive_uri: Optional[str] = None
    session_id: Optional[str] = None
    message_ids: Sequence[str] = ()
    extraction_id: Optional[str] = None
    trace_id: Optional[str] = None


def unclassified_of_set_aside(
    item: SetAsidePatch,
    *,
    step: str,
    memory_root: str,
    source: Source,
    peer_id: Optional[str] = None,
) -> Unclassified:
    """A patch that did not find its text, as a thing for «unclassified» (case 1). `step` -- the
    loop it came from, in the words of the mark."""
    what = "нашла текст в файле не один раз" if item.reason == MANY else "не нашла текст в файле"
    why = f"правка «найди и замени» поля {item.field} {what}; попыток: {item.attempts}"
    if item.found_in_other_uris:
        why += f"; этот текст есть в другом файле: {', '.join(item.found_in_other_uris)}"
    return Unclassified(
        content=value_words(item.field, item.value),
        kind=_KIND_NOT_FOUND,
        step=step,
        why=why,
        memory_root=memory_root,
        archive_uri=source.archive_uri,
        session_id=source.session_id,
        message_ids=list(source.message_ids),
        intended_memory_type=item.operation.memory_type,
        intended_uri=item.uri,
        intended_action="edit",
        intended_fields={item.field: _dumped(item.value)},
        details={
            "field": item.field,
            "reason": item.reason,
            "found_in_other_uris": list(item.found_in_other_uris),
            "page_id": item.operation.page_id,
            "attempts": item.attempts,
            "extraction_id": source.extraction_id,
            "trace_id": source.trace_id,
            "peer_id": peer_id,
        },
    )


def error_words(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def _field_error_words(error: BaseException) -> str:
    """Why a field did not land: the two ways a «find and replace» patch fails in short words
    (the error's own text carries the whole file), anything else as it came."""
    if isinstance(error, PatchParseError):
        if str(error).startswith("SEARCH content matched"):
            return "текст для поиска встречается в файле не один раз"
        if str(error).startswith("Patch application failed"):
            return "текст для поиска не найден в файле"
    return error_words(error)


def failure_uris(failure: Dict[str, Any]) -> List[str]:
    """The addresses a failure of the write speaks of."""
    if failure["what"] == "operation":
        return list(failure["operation"].uris or [])
    return [failure["uri"]]


def unclassified_of_write_failure(
    failure: Dict[str, Any],
    uri: str,
    *,
    schema: Optional[MemoryTypeSchema],
    memory_root: str,
    source: Source,
    peer_id: Optional[str] = None,
) -> Unclassified:
    """A failure of the write at the address `uri`, as a thing for «unclassified»: a field
    (case 2), a whole operation or a delete (case 3)."""
    error = failure["error"]
    details: Dict[str, Any] = {
        "error": error_words(error),
        "extraction_id": source.extraction_id,
        "trace_id": source.trace_id,
        "peer_id": peer_id,
    }
    if failure["what"] == "field":
        op = failure["operation"]
        why = f"поле {failure['field']} не легло при записи: {_field_error_words(error)}"
        content = value_words(failure["field"], failure["value"])
        kind, action, memory_type = _KIND_FIELD, "edit", op.memory_type
        fields = {failure["field"]: _dumped(failure["value"])}
        details["field"] = failure["field"]
        details["error"] = _field_error_words(error)
    elif failure["what"] == "operation":
        op = failure["operation"]
        why = f"правка не легла при записи: {error_words(error)}"
        ordered = _memory_fields_in_order(op, schema)
        content = "\n\n".join(value_words(name, value) for name, value in ordered.items())
        kind, memory_type = _KIND_WRITE, op.memory_type
        action = "edit" if op.old_memory_file_content is not None else "write"
        fields = {name: _dumped(value) for name, value in ordered.items()}
    else:
        file: MemoryFile = failure["file"]
        why = f"удаление не удалось: {error_words(error)}"
        content = f"Предлагалось удалить {uri}; файл оставлен на месте."
        kind, action, fields = _KIND_WRITE, "delete", {}
        memory_type = file.memory_type or (file.extra_fields or {}).get("memory_type")
    return Unclassified(
        content=content,
        kind=kind,
        step=_STEP_OF_THE_WRITE,
        why=why,
        memory_root=memory_root,
        archive_uri=source.archive_uri,
        session_id=source.session_id,
        message_ids=list(source.message_ids),
        intended_memory_type=memory_type,
        intended_uri=uri,
        intended_action=action,
        intended_fields=fields,
        details=details,
    )


def failure_words(failure: Dict[str, Any], uri: str) -> str:
    """What did not land, in the words of the log line."""
    if failure["what"] == "field":
        return f"the field {failure['field']} of {uri}"
    if failure["what"] == "operation":
        return f"the operation on {uri}"
    return f"the delete of {uri}"
