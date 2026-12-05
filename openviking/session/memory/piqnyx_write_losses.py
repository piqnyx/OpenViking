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
from openviking.session.memory.merge_op.base import FieldType, SearchReplaceBlock, StrPatch
from openviking.session.memory.merge_op.patch_handler import (
    PatchParseError,
    apply_str_patch,
    unescape_markers,
)
from openviking.session.memory.piqnyx_unclassified import Unclassified

NOT_FOUND = "not_found"
MANY = "many"
EMPTY = "empty"
NEW_FILE = "new_file"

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
    """Blocks of a «find and replace» patch of one field that did not land on the file the loop
    checked it against: after the asks to mend them (`attempts`), or at once for a new file,
    whose write takes the first block alone (`attempts` None). `operation` is the operation as it
    was before the blocks were taken out of it; `value` holds only the blocks that did not land.
    `out_of` is the number of the field's blocks when some of them did land, else None."""

    operation: ResolvedOperation
    uri: Optional[str]
    field: str
    value: Any
    reason: str
    attempts: Optional[int]
    found_in_other_uris: List[str] = field(default_factory=list)
    out_of: Optional[int] = None


@dataclass
class LeftOut:
    """Blocks of a patch the write would not lay (`left_out`): which, out of how many, whether
    any other block did land, and why (`NOT_FOUND`, `MANY`, `EMPTY`, `NEW_FILE`)."""

    blocks: List[SearchReplaceBlock]
    out_of: int
    some_landed: bool
    reason: str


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


def _puts_back(block: SearchReplaceBlock) -> bool:
    """The block puts back what it searches for (the way `apply_str_patch` compares them)."""
    return unescape_markers(block.search) == unescape_markers(block.replace)


def _changes_nothing(blocks: Sequence[SearchReplaceBlock]) -> bool:
    return all(_puts_back(block) for block in blocks)


def _why_it_did_not_land(current: str, blocks: Sequence[SearchReplaceBlock]) -> str:
    """`EMPTY` when no block has a text to search; `MANY` when the blocks with one raise for a
    text found more than once; else `NOT_FOUND`."""
    searched = [block for block in blocks if block.search]
    if not searched:
        return EMPTY
    try:
        apply_str_patch(current, StrPatch(blocks=searched))
    except PatchParseError as error:
        if str(error).startswith("SEARCH content matched"):
            return MANY
    except Exception:
        pass
    return NOT_FOUND


def left_out(merge_op: Any, current: Any, value: Any) -> Optional[LeftOut]:
    """The blocks of a «find and replace» patch the write would not lay, judged by the very
    merge the write runs (`merge_op.apply`, `MemoryUpdater._apply_upsert`) on the value it runs
    it on (`current`; None -- a new file). A new file takes the first block alone: the others
    are left out. A file that is there: a patch that changes nothing (or fails) leaves out every
    block but those that put back what they search for; one that changes something leaves out
    each block without which it ends the same. None -- nothing is left out, or the value is no
    patch."""
    blocks = _blocks_of(value) if isinstance(value, (StrPatch, dict)) else []
    if not blocks:
        return None
    if current is None:
        if len(blocks) < 2:
            return None
        return LeftOut(list(blocks[1:]), len(blocks), True, NEW_FILE)
    counted = [block for block in blocks if not _puts_back(block)]
    if not counted:
        return None

    def laid(kept: List[SearchReplaceBlock]) -> Any:
        try:
            return merge_op.apply(current, StrPatch(blocks=kept))
        except Exception:
            return current

    whole = laid(blocks)
    if whole == current:
        missing = counted
    else:
        missing = [
            block
            for block in counted
            if laid([other for other in blocks if other is not block]) == whole
        ]
    if not missing:
        return None
    text = current if isinstance(current, str) else ""
    return LeftOut(
        missing,
        len(blocks),
        len(missing) < len(counted),
        _why_it_did_not_land(text, missing),
    )


def _current_of(op: ResolvedOperation, name: str) -> Any:
    """The value of a field the write merges a patch onto (`MemoryUpdater._apply_upsert`), as
    the file the loop checked the operation against holds it; None -- a new file."""
    old = op.old_memory_file_content
    if old is None:
        return None
    if name == "content":
        return old.plain_content()
    return old.extra_fields.get(name)


def _patch_fields(op: ResolvedOperation, schema: Optional[MemoryTypeSchema]) -> List[Any]:
    """The fields of the kind a «find and replace» patch can be given for, that the operation
    carries."""
    return [
        field_def
        for field_def in getattr(schema, "fields", None) or []
        if field_def.merge_op == MergeOp.PATCH
        and field_def.field_type == FieldType.STRING
        and field_def.name in op.memory_fields
    ]


def blocks_errors(
    operations: ResolvedOperations,
    known: List[Dict[str, Any]],
    *,
    schemas: Dict[str, MemoryTypeSchema],
    read_files: Dict[str, MemoryFile],
) -> List[Dict[str, Any]]:
    """Fields of the files that are there whose patch the write would lay only in part, or not
    at all for want of a text to search, that the loop's check (`known`) does not name: in the
    check's own form, the first block left out named, for the same asks to mend them."""
    named = {(error["uri"], error["page_id"], error["field"]) for error in known}
    errors: List[Dict[str, Any]] = []
    for op in operations.upsert_operations:
        if op.old_memory_file_content is None:
            continue
        uri = op.uris[0] if op.uris else op.old_memory_file_content.uri
        for field_def in _patch_fields(op, schemas.get(op.memory_type)):
            if (uri, op.page_id, field_def.name) in named:
                continue
            if _current_of(op, field_def.name) is None:
                # An empty field takes the first block alone: nothing to mend, laid at once.
                continue
            out = left_out(
                MergeOpFactory.from_field(field_def),
                _current_of(op, field_def.name),
                op.memory_fields[field_def.name],
            )
            if out is None:
                continue
            search = out.blocks[0].search or ""
            errors.append(
                {
                    "uri": uri,
                    "page_id": op.page_id,
                    "field": field_def.name,
                    "search": search,
                    "found_in_other_uris": [
                        other
                        for other, memory_file in (read_files or {}).items()
                        if search and other != uri and search in (memory_file.content or "")
                    ],
                }
            )
    return errors


def _would_change(op: ResolvedOperation, schema: MemoryTypeSchema) -> bool:
    """Whether the fields the operation still carries change the file it was checked against,
    each merged as the write merges it (`MemoryUpdater._apply_upsert`). A field whose merge
    fails would change it: the write tries it, and tells of it if it fails."""
    for field_def in schema.fields:
        if field_def.merge_op != MergeOp.PATCH or field_def.name not in op.memory_fields:
            continue
        current = _current_of(op, field_def.name)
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
    """Take out of `operations` the blocks the write would not lay, and give back those that
    carry something to lose.

    The fields the loop's checks found not landing after the asks to mend them (`patch_errors`):
    the blocks left out (`left_out`) are taken out, the others stay in the patch and are
    written; a field with no block left that changes anything is taken out whole. A field
    whose every block puts back what it searches for carries nothing and is only taken out;
    one the write would lay after all stays as it is. An operation left with nothing that
    changes its file is taken out whole: it is not written for nothing.

    New files and empty fields, at once (nothing to mend): a patch of several blocks keeps the
    first, as the write takes it, and the others are given back."""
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
        name = error["field"]
        value = op.memory_fields[name]
        blocks = _blocks_of(value)
        if not blocks or _changes_nothing(blocks):
            op.memory_fields.pop(name)
            if not any(op is known for known in touched):
                touched.append(op)
            continue
        field_def = next(
            (
                candidate
                for candidate in getattr(schemas.get(op.memory_type), "fields", None) or []
                if candidate.name == name
            ),
            None,
        )
        if field_def is None:
            continue
        out = left_out(
            MergeOpFactory.from_field(field_def), _current_of(op, name), StrPatch(blocks=blocks)
        )
        if out is None:
            continue
        before = op.model_copy(deep=True)
        if out.some_landed:
            op.memory_fields[name] = StrPatch(
                blocks=[block for block in blocks if not any(block is gone for gone in out.blocks)]
            )
        else:
            op.memory_fields.pop(name)
        if not any(op is known for known in touched):
            touched.append(op)
        set_aside.append(
            SetAsidePatch(
                operation=before,
                uri=error["uri"],
                field=name,
                value=StrPatch(blocks=list(out.blocks)),
                reason=out.reason,
                attempts=attempts,
                found_in_other_uris=list(error.get("found_in_other_uris") or []),
                out_of=out.out_of if out.some_landed else None,
            )
        )
    for op in operations.upsert_operations:
        for field_def in _patch_fields(op, schemas.get(op.memory_type)):
            if _current_of(op, field_def.name) is not None:
                continue
            blocks = _blocks_of(op.memory_fields[field_def.name])
            out = left_out(MergeOpFactory.from_field(field_def), None, StrPatch(blocks=blocks))
            if out is None:
                continue
            before = op.model_copy(deep=True)
            op.memory_fields[field_def.name] = StrPatch(blocks=blocks[:1])
            set_aside.append(
                SetAsidePatch(
                    operation=before,
                    uri=op.uris[0] if op.uris else None,
                    field=field_def.name,
                    value=StrPatch(blocks=list(out.blocks)),
                    reason=out.reason,
                    attempts=None,
                    out_of=out.out_of,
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
    """Blocks of a patch that did not land, as a thing for «unclassified» (case 1 and its kin).
    `step` -- the loop it came from, in the words of the mark."""
    why = _left_out_words(
        item.field, item.reason, new_file=item.operation.old_memory_file_content is None
    )
    if item.out_of is not None:
        why += f"; не легло блоков: {len(_blocks_of(item.value))} из {item.out_of}"
    if item.attempts is not None:
        why += f"; попыток: {item.attempts}"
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
        intended_action="edit" if item.operation.old_memory_file_content is not None else "write",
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


def _left_out_words(name: str, reason: str, *, new_file: bool = False) -> str:
    """Why blocks of a patch did not land, in the words of the mark of the loop's path."""
    if reason == MANY:
        return f"правка «найди и замени» поля {name} нашла текст в файле не один раз"
    if reason == EMPTY:
        return f"в правке «найди и замени» поля {name} нет текста для поиска"
    if reason == NEW_FILE and new_file:
        return f"новый файл: взят только первый блок правки поля {name}"
    if reason == NEW_FILE:
        return f"поле {name} было пустым: взят только первый блок правки"
    return f"правка «найди и замени» поля {name} не нашла текст в файле"


_WRITE_REASON_WORDS = {
    NOT_FOUND: "текст для поиска не найден в файле",
    MANY: "текст для поиска встречается в файле не один раз",
    EMPTY: "нет текста для поиска",
    NEW_FILE: "поле было пустым, взят только первый блок",
}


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


def blocks_left_out_by_the_write(
    field_def: Any, merge_op: Any, current: Any, value: Any
) -> Optional[LeftOut]:
    """What of a field's «find and replace» patch the write did not lay, for the write's
    collector (`MemoryUpdater`): only a string field merged as a patch."""
    if field_def.merge_op != MergeOp.PATCH or field_def.field_type != FieldType.STRING:
        return None
    return left_out(merge_op, current, value)


def failure_uris(failure: Dict[str, Any]) -> List[Optional[str]]:
    """The addresses a failure of the write speaks of; a patch with no place has none."""
    if failure["what"] == "operation":
        return list(failure["operation"].uris or [])
    if failure["what"] == "unplaced":
        return [None]
    return [failure["uri"]]


def unclassified_of_write_failure(
    failure: Dict[str, Any],
    uri: Optional[str],
    *,
    schema: Optional[MemoryTypeSchema],
    memory_root: str,
    source: Source,
    peer_id: Optional[str] = None,
) -> Unclassified:
    """A failure of the write at the address `uri`, as a thing for «unclassified»: a field
    (case 2), blocks of a field's patch it did not lay (`blocks`), a whole operation or a delete
    (case 3)."""
    error = failure.get("error")
    details: Dict[str, Any] = {
        "error": error_words(error) if error is not None else None,
        "extraction_id": source.extraction_id,
        "trace_id": source.trace_id,
        "peer_id": peer_id,
    }
    if failure["what"] == "blocks":
        op = failure["operation"]
        out: LeftOut = failure["left_out"]
        why = (
            f"в поле {failure['field']} не легли блоки правки при записи: "
            f"{_WRITE_REASON_WORDS[out.reason]}"
        )
        if out.some_landed and out.reason != NEW_FILE:
            why += f"; не легло блоков: {len(out.blocks)} из {out.out_of}"
        value = StrPatch(blocks=list(out.blocks))
        content = value_words(failure["field"], value)
        kind, memory_type = _KIND_FIELD, op.memory_type
        action = "write" if out.reason == NEW_FILE else "edit"
        fields = {failure["field"]: _dumped(value)}
        details["field"] = failure["field"]
        details["reason"] = out.reason
    elif failure["what"] == "field":
        op = failure["operation"]
        why = f"поле {failure['field']} не легло при записи: {_field_error_words(error)}"
        content = value_words(failure["field"], failure["value"])
        kind, action, memory_type = _KIND_FIELD, "edit", op.memory_type
        fields = {failure["field"]: _dumped(failure["value"])}
        details["field"] = failure["field"]
        details["error"] = _field_error_words(error)
    elif failure["what"] == "unplaced":
        op = failure["operation"]
        named = getattr(op, "_piqnyx_named_peer", None)
        named_words = (
            "модель собеседника не указала"
            if named in (None, "")
            else f"модель указала собеседника «{named}»"
        )
        why = f"место в памяти не определилось: {named_words}"
        ordered = _memory_fields_in_order(op, schema)
        content = "\n\n".join(value_words(name, value) for name, value in ordered.items())
        kind, memory_type, action = _KIND_WRITE, op.memory_type, "write"
        fields = {name: _dumped(value) for name, value in ordered.items()}
        details["place"] = "not determined"
        details["named_peer"] = named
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
        why = (
            "удаление не исполнено: в той же пачке правка без места в памяти"
            if failure["what"] == "delete_skipped"
            else f"удаление не удалось: {error_words(error)}"
        )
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
    if failure["what"] == "blocks":
        return f"blocks of the field {failure['field']} of {uri}"
    if failure["what"] == "field":
        return f"the field {failure['field']} of {uri}"
    if failure["what"] == "operation":
        return f"the operation on {uri}"
    if failure["what"] == "unplaced":
        return f"the operation with no place ({failure['operation'].memory_type})"
    return f"the delete of {uri}"
