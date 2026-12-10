# piqnyx: a patch by a file's page keeps the values the model gives for the fields a template
# replaces or adds up (PLAN-forma, «Поля правки по странице»).
# SPDX-License-Identifier: AGPL-3.0
"""A patch the model addresses by a file's page (the merge's always are) gets the file's
fields copied over its own (`extract_loop.py`, upstream): every field but the «find and
replace» ones. A `replace` field kept the file's value, the model's was thrown away; a `sum`
field got the file's value added to itself.

Vit's decision of 06.12 (А), for our loops (the loop's setting `page_fields_from_the_model`;
upstream's way without it):
- from the file come the `immutable` fields and the fields the address is made of (the merge
  counts the address of its patches from their fields again, `_uris_for_merge_group_operation`:
  a changed field of the address would move the file); `replace` and `sum` are the model's;
  a field the model does not give is None, and the write keeps the file's value;
- through the merge, a `sum` is the sum of the additions of the extraction's patches of the
  same address (the merge model is shown the total after the patch, not the addition); an
  address no extraction patch had -- the merge model's number.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Set

from jinja2 import Environment, meta

from openviking.session.memory.merge_op import MergeOp
from openviking.session.memory.merge_op.base import StrPatch


def _names_in(template: Optional[str]) -> Set[str]:
    """The names a template takes from outside; ValueError if it cannot be read."""
    if not template:
        return set()
    try:
        return set(meta.find_undeclared_variables(Environment().parse(template)))
    except Exception as error:
        raise ValueError(str(error)) from error


def fields_of_the_address(schema: Any) -> Set[str]:
    """piqnyx (PLAN-razliv, 11.12): the fields a file's address is made of -- the names its
    filename template and directory take. Nothing, when a template cannot be read."""
    try:
        return _names_in(schema.filename_template) | _names_in(schema.directory)
    except ValueError:
        return set()


def fields_kept_from_the_file(schema: Any) -> Set[str]:
    """The fields a patch by the file's page takes from the file: the `immutable` ones and
    those of the address. A template of the address that cannot be read -- every field but
    the «find and replace» ones, as upstream takes them."""
    not_patched = {field.name for field in schema.fields if field.merge_op != MergeOp.PATCH}
    try:
        address = _names_in(schema.filename_template) | _names_in(schema.directory)
    except ValueError:
        return not_patched
    return {
        field.name
        for field in schema.fields
        if field.merge_op == MergeOp.IMMUTABLE
        or (field.name in not_patched and field.name in address)
    }


def no_change_of_what_was_read(op: Any, schema: Any) -> None:
    """(третий проверяющий, п. 3; the rule of «a value read and given back is no change» --
    второй проверяющий, п. 3) Each `replace` field of the patch the model gives as the file it
    read has it (`old_memory_file_content`) is made None, «no change»: the write keeps what the
    file has then (`ReplaceOp`), so a value given back as read does not write over one another
    write gave the file since. The fields the file gives the patch (`fields_kept_from_the_file`:
    the immutable ones and those of the address) are not touched."""
    read = getattr(op, "old_memory_file_content", None)
    if schema is None or read is None:
        return
    in_the_file = getattr(read, "extra_fields", None) or {}
    kept = fields_kept_from_the_file(schema)
    fields = op.memory_fields or {}
    for field in schema.fields:
        name = field.name
        if field.merge_op != MergeOp.REPLACE or name in kept:
            continue
        if name in fields and name in in_the_file and fields[name] == in_the_file[name]:
            fields[name] = None


def _number(value: Any) -> Optional[Any]:
    """An addition as the write adds it (`merge_op/sum.py`); None -- none."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return value
    try:
        return int(value)
    except (TypeError, ValueError):
        pass
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def sums_of_the_extraction(
    input_operations: List[Any], merged_operations: List[Any], schema: Any
) -> None:
    """Give each `sum` field of each patch of the merge the sum of the additions of the
    extraction's patches of its address (None if they gave none); a patch of an address none
    of them had keeps the merge model's number. A patch the group passed on unmerged (no merge:
    the very patch of the extraction) keeps its own addition; a second patch of the merge for
    an address already given the additions gets none (they are added once)."""
    names = [
        field.name
        for field in getattr(schema, "fields", None) or []
        if field.merge_op == MergeOp.SUM
    ]
    if not names:
        return
    by_uri: Dict[str, List[Any]] = {}
    for op in input_operations or []:
        for uri in list(getattr(op, "uris", []) or []):
            if uri:
                by_uri.setdefault(uri, []).append(op)
    additions_of = {
        id(op): {name: _number((op.memory_fields or {}).get(name)) for name in names}
        for op in input_operations or []
    }
    given: set = set()
    for merged in merged_operations or []:
        if id(merged) in additions_of:
            continue
        matched: List[Any] = []
        for uri in list(getattr(merged, "uris", []) or []):
            for op in by_uri.get(uri, []):
                if not any(op is seen for seen in matched):
                    matched.append(op)
        if not matched:
            continue
        uris = [uri for uri in list(getattr(merged, "uris", []) or []) if uri]
        if any(uri in given for uri in uris):
            for name in names:
                merged.memory_fields[name] = None
            continue
        given.update(uris)
        for name in names:
            additions = [
                additions_of[id(op)][name]
                for op in matched
                if additions_of[id(op)][name] is not None
            ]
            merged.memory_fields[name] = sum(additions) if additions else None


def replaced_of_the_extraction(
    input_operations: List[Any], merged_operations: List[Any], schema: Any
) -> List[Any]:
    """(по проверяющему, 06.12; Vit's decision, (а2) and (б3)) The `replace` fields of the
    merge's patches against the values the extraction's patches of the same address give:
    - the merge answer gives none (None), the extraction's patches all give one and the same
      -- that one;
    - (а2) the merge answer gives the very value the file has, the extraction's patches all
      give another one and the same -- that one (the merge does not see the conversation and
      does not judge a change of a field: a value read from the file and given back is taken
      for silence);
    - (б3) the merge answer gives none, the extraction's patches give different values -- the
      field stays (the file's value), and each value goes back as a patch of that field alone
      (the other fields of the kind None: «no change»), one a value, for «unclassified»;
    - (в2, Vit 06.12) the merge answer gives the file's value back, the extraction's patches
      give different values -- silence too: as in (б3);
    - a value of the merge's own (neither none nor the file's) -- its own;
    - (второй проверяющий, п. 3) a value an extraction's patch gives back as it read it in the
      file (its `old_memory_file_content`) is no change, as none.
    A patch the group passed on unmerged is not touched. Gives back the patches to lay aside."""
    names = [
        field.name
        for field in getattr(schema, "fields", None) or []
        if field.merge_op == MergeOp.REPLACE
    ]
    apart: List[Any] = []
    if not names:
        return apart
    schema_names = [field.name for field in schema.fields]
    by_uri: Dict[str, List[Any]] = {}
    for op in input_operations or []:
        for uri in list(getattr(op, "uris", []) or []):
            if uri:
                by_uri.setdefault(uri, []).append(op)
    passed_on = {id(op) for op in input_operations or []}
    # (третий проверяющий, п. 2) the (address, field) whose dispute is laid aside already: a
    # second patch of the merge for the address has the same values (they are taken by the
    # address) and lays none again.
    disputed: Set[Any] = set()
    for merged in merged_operations or []:
        if id(merged) in passed_on:
            continue
        matched: List[Any] = []
        for uri in list(getattr(merged, "uris", []) or []):
            for op in by_uri.get(uri, []):
                if not any(op is seen for seen in matched):
                    matched.append(op)
        uris = [uri for uri in list(getattr(merged, "uris", []) or []) if uri]
        old = getattr(merged, "old_memory_file_content", None)
        for name in names:
            answered = (merged.memory_fields or {}).get(name)
            silent = answered in (None, "")
            given_back = (
                not silent
                and old is not None
                and name in (old.extra_fields or {})
                and answered == old.extra_fields[name]
            )
            if not silent and not given_back:
                continue
            given: List[Any] = []
            first_of: List[Any] = []
            for op in matched:
                value = (op.memory_fields or {}).get(name)
                if value in (None, "") or _as_it_read_it(op, name, value):
                    continue
                if value not in given:
                    given.append(value)
                    first_of.append(op)
            if len(given) == 1:
                if silent or given[0] != answered:
                    merged.memory_fields[name] = given[0]
            elif len(given) > 1:
                # (в2, Vit 06.12) the file's value given back is silence too.
                if any((uri, name) in disputed for uri in uris):
                    continue
                disputed.update((uri, name) for uri in uris)
                for value, op in zip(given, first_of, strict=True):
                    fields = {
                        key: item
                        for key, item in (op.memory_fields or {}).items()
                        if key not in schema_names
                    }
                    fields.update(dict.fromkeys(schema_names))
                    fields[name] = value
                    patch = op.model_copy(update={"memory_fields": fields})
                    # (второй проверяющий, п. 4) which dispute: the file, the field, and whether
                    # the merge answer gave none or the file's value back.
                    patch._piqnyx_dispute = (
                        _first_uri(merged),
                        name,
                        "given back" if given_back else "none",
                    )
                    apart.append(patch)
    return apart


def _first_uri(op: Any) -> Any:
    uris = [uri for uri in list(getattr(op, "uris", []) or []) if uri]
    return uris[0] if uris else None


def _as_it_read_it(op: Any, name: str, value: Any) -> bool:
    """Whether an extraction's patch gives the field back as it read it in the file."""
    read = getattr(op, "old_memory_file_content", None)
    fields = getattr(read, "extra_fields", None) or {}
    return name in fields and fields[name] == value


def fields_of_taken_out(
    taken_out: List[Any],
    set_aside: List[Any],
    merged_operations: List[Any],
    input_operations: List[Any],
    schema: Any,
) -> tuple:
    """(второй проверяющий, п. 2; Vit's decision (А1), 06.12; третий проверяющий) The merge's
    patches its loop took out whole (`set_patches_aside`: nothing left changes the file -- a
    «find and replace» that never landed, or one whose every block put back what it searched
    for) lose the extraction's fields with them. For each address of such a patch the answer
    writes no more: one patch of the fields alone -- the taken-out patch, its «find and replace»
    fields None (the text is not touched), its `replace`/`sum` fields as the merge answer gave
    them, then the extraction's by the same rules as any patch of the merge
    (`sums_of_the_extraction`, `replaced_of_the_extraction`). Gives back the patches that change
    the file (the loop's own judge, `_would_change`) and the patches of a dispute. (The text of
    the extraction goes by `texts_not_brought`, field by field -- волна 2.)"""
    from openviking.session.memory.memory_updater import _same_batch_delete_conflict_key
    from openviking.session.memory.piqnyx_write_losses import _would_change

    patched = [
        field.name
        for field in getattr(schema, "fields", None) or []
        if field.merge_op == MergeOp.PATCH
    ]

    def keys_of(op: Any) -> List[str]:
        return [
            _same_batch_delete_conflict_key(uri) for uri in getattr(op, "uris", []) or [] if uri
        ]

    answered = {key for op in merged_operations or [] for key in keys_of(op)}
    made: List[Any] = []
    seen: Set[str] = set()
    for op in taken_out or []:
        keys = keys_of(op)
        if not keys or any(key in answered or key in seen for key in keys):
            continue
        seen.update(keys)
        fields = dict(op.memory_fields or {})
        fields.update(dict.fromkeys(patched))
        made.append(op.model_copy(update={"memory_fields": fields}))
    if not made:
        return [], []
    sums_of_the_extraction(input_operations, made, schema)
    apart = replaced_of_the_extraction(input_operations, made, schema)
    return [op for op in made if _would_change(op, schema)], apart


# The cases of a text the merge did not bring (`texts_not_brought`).
TAKEN_OUT_WHOLE = "taken out whole"
NOT_GIVEN = "not given"
# (Вит 06.12, «согласен») the answer deletes the address and writes nothing there.
DELETED = "deleted"
# (Вит 06.12, находка В) The other patches that brought the very same text: sources of it too.
ALSO_FROM = "_piqnyx_also_from"
# (Вит 06.12, находка Б) A text of an address the merge answer deleted: what lies aside is the
# change to the file the extraction read, not that file whole as a new one.
READ_GONE = "_piqnyx_read_gone"


def _a_change_of_text(value: Any) -> bool:
    """Whether a «find and replace» field's value would change a text: a block that does not
    put back what it searches for, or a text given whole."""
    from openviking.session.memory.piqnyx_write_losses import _blocks_of, _changes_nothing

    if value is None or value == "":
        return False
    blocks = _blocks_of(value) if isinstance(value, (StrPatch, dict)) else []
    if blocks:
        return not _changes_nothing(blocks)
    return isinstance(value, str)


def texts_not_brought(
    input_operations: List[Any],
    answer: Any,
    set_aside: List[Any],
    taken_out: List[Any],
    schema: Any,
) -> List[tuple]:
    """(третий проверяющий, волна 2; Vit's decision of 06.12, п. 5 -- «да») The text of the
    extraction's patches the merge did not bring, field by field. A «find and replace» field of
    an extraction's patch whose blocks would change a text is brought when a patch of the merge
    answer of the same address gives that field (not None), or when the merge's blocks of that
    field of the address are laid aside (`SetAsidePatch`: they lie in «unclassified» on their
    own). Else -- given back as it was, not given, or its patch taken out whole -- it is not
    brought: the fields not brought of one patch make one patch of the text alone (every other
    field of the kind None, «no change»), to lay aside; the same patch of the text (the same
    address, the same fields with the same values) once.

    Only the addresses the answer names (writes, deletes, took out whole, laid aside --
    `_patches_the_answer_is_silent_of` judges the same): a patch of an address the answer does
    not name lies aside whole by that way. An address the answer deletes and does not write
    (Vit 06.12, «согласен»: a copy rather than a loss) -- its text too, the case `DELETED`. A
    patch the group passed on unmerged writes its own text. Gives back (the patch of the text,
    the case -- `TAKEN_OUT_WHOLE`, `DELETED` or `NOT_GIVEN`, the fields)."""
    from openviking.session.memory.memory_updater import _same_batch_delete_conflict_key
    from openviking.session.memory.piqnyx_write_losses import HeldDelete, SetAsidePatch, _dumped

    fields_of_the_kind = list(getattr(schema, "fields", None) or [])
    names = [field.name for field in fields_of_the_kind]
    patched = [field.name for field in fields_of_the_kind if field.merge_op == MergeOp.PATCH]
    # (чтение до конца, 06.12) A kind with no «find and replace» field still has fields an
    # address the merge deletes would lose: only a kind with no fields at all (no schema) has
    # nothing to bring.
    if not fields_of_the_kind:
        return []

    def keys_of(uris: Any) -> List[str]:
        return [_same_batch_delete_conflict_key(uri) for uri in uris or [] if uri]

    upserts = list(getattr(answer, "upsert_operations", None) or [])
    passed_on = {id(op) for op in input_operations or []}
    written: Dict[str, List[Any]] = {}
    named: Set[str] = set()
    for op in upserts:
        for key in keys_of(getattr(op, "uris", None)):
            named.add(key)
            if id(op) not in passed_on:
                written.setdefault(key, []).append(op)
    deleted = {
        key
        for file in getattr(answer, "delete_file_contents", None) or []
        for key in keys_of([getattr(file, "uri", None)])
    }
    named |= deleted
    laid: Set[tuple] = set()
    for item in set_aside or []:
        if isinstance(item, HeldDelete):
            named.update(keys_of([item.uri]))
        elif isinstance(item, SetAsidePatch):
            keys = keys_of([item.uri, *(item.operation.uris or [])])
            named.update(keys)
            laid.update((key, item.field) for key in keys)
    taken = {key for op in taken_out or [] for key in keys_of(getattr(op, "uris", None))}
    named |= taken
    kept_from_the_file = fields_kept_from_the_file(schema)
    replaced = {
        field.name
        for field in fields_of_the_kind
        if field.merge_op == MergeOp.REPLACE and field.name not in kept_from_the_file
    }
    changeable = [
        field.name
        for field in fields_of_the_kind
        if field.merge_op in (MergeOp.REPLACE, MergeOp.SUM) and field.name not in kept_from_the_file
    ]
    made: List[tuple] = []
    seen: Dict[str, Any] = {}
    for op in input_operations or []:
        if any(op is passed for passed in upserts):
            continue
        keys = keys_of(getattr(op, "uris", None))
        if not keys or not any(key in named for key in keys):
            continue
        own = op.memory_fields or {}
        not_brought = [
            name
            for name in patched
            if _a_change_of_text(own.get(name))
            and not any((key, name) in laid for key in keys)
            and not any(
                (brought.memory_fields or {}).get(name) not in (None, "")
                for key in keys
                for brought in written.get(key, [])
            )
        ]
        if any(key in taken for key in keys):
            case = TAKEN_OUT_WHOLE
        elif any(key in deleted for key in keys) and not any(key in written for key in keys):
            case = DELETED
        else:
            case = NOT_GIVEN
        # (Вит 06.12, «просто исправь», находка А) An address the answer deletes: the fields the
        # extraction changed go with its text -- no other way keeps them.
        changed = (
            [
                name
                for name in changeable
                if (
                    own.get(name) not in (None, "")
                    if name in replaced
                    # (находка Ж) an addition of 0 changes no count.
                    else _number(own.get(name)) not in (None, 0)
                )
                and not (name in replaced and _as_it_read_it(op, name, own.get(name)))
            ]
            if case == DELETED
            else []
        )
        if not not_brought and not changed:
            continue
        same = json.dumps(
            [sorted(keys), [[name, _dumped(own.get(name))] for name in not_brought + changed]],
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        if same in seen:
            # (находка В) The same text once, but every patch that brought it is its source.
            setattr(seen[same], ALSO_FROM, [*getattr(seen[same], ALSO_FROM, []), op])
            continue
        text = {key: value for key, value in own.items() if key not in names}
        text.update(dict.fromkeys(names))
        text.update({name: own.get(name) for name in not_brought + changed})
        patch = op.model_copy(update={"memory_fields": text})
        if case == DELETED:
            setattr(patch, READ_GONE, True)
        seen[same] = patch
        made.append((patch, case, not_brought + changed))
    return made
