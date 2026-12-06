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

from typing import Any, Dict, List, Optional, Set

from jinja2 import Environment, meta

from openviking.session.memory.merge_op import MergeOp


def _names_in(template: Optional[str]) -> Set[str]:
    """The names a template takes from outside; ValueError if it cannot be read."""
    if not template:
        return set()
    try:
        return set(meta.find_undeclared_variables(Environment().parse(template)))
    except Exception as error:
        raise ValueError(str(error)) from error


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
    for merged in merged_operations or []:
        if id(merged) in passed_on:
            continue
        matched: List[Any] = []
        for uri in list(getattr(merged, "uris", []) or []):
            for op in by_uri.get(uri, []):
                if not any(op is seen for seen in matched):
                    matched.append(op)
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
    set_aside: List[Any],
    merged_operations: List[Any],
    input_operations: List[Any],
    schema: Any,
) -> tuple:
    """(второй проверяющий, п. 2; Vit's decision (А1), 06.12) The merge's patches its loop took
    out whole (a «find and replace» that never landed, and nothing else the answer gives changes
    the file -- `set_patches_aside`) lose the extraction's fields with them. For each address the
    set-aside holds a patch of (`SetAsidePatch`) and the answer writes no more: one patch of the
    fields alone -- the set-aside patch of the merge, its «find and replace» fields None (the
    text is not touched: its blocks go aside as before), its `replace`/`sum` fields as the merge
    answer gave them, then the extraction's by the same rules as any patch of the merge
    (`sums_of_the_extraction`, `replaced_of_the_extraction`). Gives back the patches that change
    the file (the loop's own judge, `_would_change`) and the patches of a dispute to lay aside."""
    from openviking.session.memory.memory_updater import _same_batch_delete_conflict_key
    from openviking.session.memory.piqnyx_write_losses import SetAsidePatch, _would_change

    patched = [
        field.name
        for field in getattr(schema, "fields", None) or []
        if field.merge_op == MergeOp.PATCH
    ]
    answered = {
        _same_batch_delete_conflict_key(uri)
        for op in merged_operations or []
        for uri in getattr(op, "uris", []) or []
        if uri
    }
    made: List[Any] = []
    seen: Set[str] = set()
    for item in set_aside or []:
        if not isinstance(item, SetAsidePatch):
            continue
        keys = [
            _same_batch_delete_conflict_key(uri)
            for uri in getattr(item.operation, "uris", []) or []
            if uri
        ]
        if not keys or any(key in answered or key in seen for key in keys):
            continue
        seen.update(keys)
        fields = dict(item.operation.memory_fields or {})
        fields.update(dict.fromkeys(patched))
        made.append(item.operation.model_copy(update={"memory_fields": fields}))
    if not made:
        return [], []
    sums_of_the_extraction(input_operations, made, schema)
    apart = replaced_of_the_extraction(input_operations, made, schema)
    return [op for op in made if _would_change(op, schema)], apart
