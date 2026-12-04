# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""
JSON stable parsing - Five-Layer Fault Tolerance Architecture.

Layer 1: JSON Cleanup    - extract_json_content()
Layer 2: JSON Repair      - json_repair.loads() (handles markdown too)
Layer 3: Structure Tolerance - list→object conversion + field filtering
Layer 4: Value Tolerance  - value_fault_tolerance()
Layer 5: Validation Tolerance - TypeAdapter(strict=False) + list item filtering
"""

import copy
import json
from dataclasses import asdict, dataclass, is_dataclass
from types import UnionType
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    Type,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

import json_repair
from pydantic import BaseModel, TypeAdapter

from openviking.telemetry import tracer
from openviking_cli.utils import get_logger

logger = get_logger(__name__)


# Exported for testing
__all__ = [
    "extract_json_content",
    "parse_json_with_stability",
    "value_fault_tolerance",
    "parse_value_with_tolerance",
    "_get_origin_type",
    "_get_arg_type",
    "_any_to_str",
    "JsonUtils",
    "DroppedPart",
]


class PydanticEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, BaseModel):
            # 保存类名和属性值
            return {**obj.model_dump(mode="python")}
        elif is_dataclass(obj):
            return asdict(obj)
        return super().default(obj)


class JsonUtils:
    @staticmethod
    def dumps(obj, indent=4, ensure_ascii=False):
        if obj is None:
            return None
        return json.dumps(obj, ensure_ascii=ensure_ascii, indent=indent, cls=PydanticEncoder)

    @staticmethod
    def loads(json_str, clazz=None):
        if not json_str:
            return None
        if clazz:
            return TypeAdapter(clazz).validate_python(json_repair.loads(json_str), strict=False)
        return json_repair.loads(json_str)


def extract_json_content(s: str) -> str:
    """
    Layer 1: Extract JSON content from LLM response, removing both leading and trailing non-JSON content.

    Models often add thinking process, safety warnings, or explanations before or after the JSON.
    This function extracts only the valid JSON part from first {/[ to last }/].

    Args:
        s: Raw LLM response string

    Returns:
        String with only the JSON part (from first {/[ to last }/])
    """
    if not s:
        return s

    original_stripped = s.strip()
    if not original_stripped:
        return s

    temp_s = s

    # Find first { or [
    first_brace = temp_s.find("{")
    first_bracket = temp_s.find("[")

    start_idx = 0
    if first_brace != -1 and first_bracket != -1:
        start_idx = min(first_brace, first_bracket)
    elif first_brace != -1:
        start_idx = first_brace
    elif first_bracket != -1:
        start_idx = first_bracket
    else:
        # No JSON markers found, return original
        return s

    if start_idx > 0:
        temp_s = temp_s[start_idx:]

    # Find last } or ]
    last_brace = temp_s.rfind("}")
    last_bracket = temp_s.rfind("]")

    end_idx = len(temp_s)
    if last_brace != -1 and last_bracket != -1:
        end_idx = max(last_brace, last_bracket) + 1
    elif last_brace != -1:
        end_idx = last_brace + 1
    elif last_bracket != -1:
        end_idx = last_bracket + 1

    if end_idx < len(temp_s):
        temp_s = temp_s[:end_idx]

    result = temp_s.strip()

    # If we stripped everything, return original
    if not result:
        return s

    return result


def _get_origin_type(annotation) -> Type:
    """
    Extract base type from Optional or Union types.

    Similar to BaseModelCompat.get_origin_type().

    Args:
        annotation: Type annotation (could be Union, Optional, List, etc.)

    Returns:
        The underlying origin type
    """
    origin = get_origin(annotation)
    if origin is Union or origin is UnionType:
        args = get_args(annotation)
        # Handle Optional[T] which is Union[T, None]
        if len(args) == 2 and args[1] is type(None):
            return _get_origin_type(args[0])
    elif origin is list:
        return list
    return annotation


def _get_arg_type(annotation) -> Optional[Type]:
    """
    Extract item type from List annotations.

    Similar to BaseModelCompat.get_arg_type().

    Args:
        annotation: Type annotation

    Returns:
        The list item type if annotation is List[T], else None
    """
    origin = get_origin(annotation)
    if origin is Union or origin is UnionType:
        args = get_args(annotation)
        if len(args) == 2 and args[1] is type(None):
            return _get_arg_type(args[0])
    elif origin is list:
        args = get_args(annotation)
        if args:
            return args[0]
    return None


def _any_to_str(value) -> str:
    """
    Convert any value to string, with special handling for containers.

    Similar to BaseModelCompat.any_to_str().

    Args:
        value: Any value

    Returns:
        String representation
    """
    if value is None:
        return ""
    if isinstance(value, list):
        return ",".join(map(str, value))
    elif isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    elif isinstance(value, (int, bool, float)):
        return f"{value}"
    return str(value)


def value_fault_tolerance(field_type, value):
    """
    Layer 4: Value-level fault tolerance - automatic type conversion.

    Similar to BaseModelCompat.value_fault_tolerance().

    Handles common type mismatches:
    - 'None' → None (for non-str types)
    - list/dict/number → str (when target type is str)
    - str → int/float (when target type is number)
    - str/dict → list (when target type is list)

    Args:
        field_type: Target type annotation
        value: Raw value from JSON

    Returns:
        Converted value
    """
    origin_type = _get_origin_type(field_type)

    # Handle json_repair converting None to 'None'
    if value == "None":
        if origin_type is not str:
            return None

    if origin_type is str:
        # Convert any type to string
        return _any_to_str(value)
    elif origin_type is int:
        if isinstance(value, str):
            if value is None or value == "None":
                return 0
            try:
                return int(value)
            except (ValueError, TypeError):
                pass
    elif origin_type is float:
        if isinstance(value, str):
            if value is None or value == "None":
                return 0.0
            try:
                return float(value)
            except (ValueError, TypeError):
                pass
    elif origin_type is list:
        if isinstance(value, str):
            # Wrap single string in list
            return [value]
        elif isinstance(value, dict):
            # Wrap single dict in list
            return [value]

    return value


# piqnyx (PLAN-forma, Ш1): what the parse threw away.
#
# The parse keeps what it can of the model's answer and drops the rest without a word. Given a
# list, it writes into it every piece it dropped, as the model sent it, so that the steps after
# it can ask the model again and lay aside what is still lost. What carries nothing is not a
# loss: the loop's last request itself asks for `"delete_ids": []`, where the schema may have
# no such field (`extract_loop.py`, `_build_final_operations_skeleton`).

LIST_EXTRA = "list_extra"  # an object of an answer sent as a list, past the first
FOREIGN_KEY = "foreign_key"  # a top-level key the schema does not keep
INVALID_ITEM = "invalid_item"  # an item of a list field that does not validate
INVALID_FIELD = "invalid_field"  # a field that does not validate at all
ITEM_FOREIGN_KEY = "item_foreign_key"  # keys the schema does not keep, inside a kept item

_AS_GIVEN = object()


@dataclass
class DroppedPart:
    """One piece of the model's answer the parse threw away.

    `raw` is the piece as the model sent it, taken before the model's own validation rewrote
    the parsed dict in place (it wraps a string into a list): for LIST_EXTRA the object; for
    FOREIGN_KEY and INVALID_FIELD the value under `field`; for INVALID_ITEM the item; for
    ITEM_FOREIGN_KEY the whole item, with the paths of the keys it lost in `keys` (`note`,
    `content.search`, `content.blocks[0].why`). `index` is the place in the answer's list
    (LIST_EXTRA) or in the field's list (the items; None for a field holding one object).
    `error` is pydantic's text, for the two kinds born of a failed validation.
    """

    kind: str
    raw: Any
    field: Optional[str] = None
    index: Optional[int] = None
    keys: Tuple[str, ...] = ()
    error: Optional[str] = None


def _carries_nothing(value) -> bool:
    """None, an empty or blank string, an empty list or object, and what is made only of such.

    Walked without recursion, as `_copy_sent`: a piece nested some five hundred levels deep
    would exhaust the recursion and fail a parse that goes through without the list."""
    pending = [value]
    while pending:
        value = pending.pop()
        if value is None:
            continue
        if isinstance(value, str):
            if value.strip():
                return False
            continue
        if isinstance(value, (list, tuple)):
            pending.extend(value)
            continue
        if isinstance(value, dict):
            pending.extend(value.values())
            continue
        return False
    return True


def _copy_sent(value):
    """A copy of a piece of the answer as parsed, as deep as `copy.deepcopy` makes it, but with
    no recursion through its dicts and lists: a piece nested some five hundred levels deep would
    exhaust it (two frames a level) and fail a parse that goes through without the list. What is
    not a plain dict or list is copied by `copy.deepcopy`, as before."""
    if type(value) not in (dict, list):
        return copy.deepcopy(value)
    copied = {} if type(value) is dict else []
    pending = [(value, copied)]
    while pending:
        source, target = pending.pop()
        for key, item in source.items() if type(source) is dict else enumerate(source):
            if type(item) in (dict, list):
                child = {} if type(item) is dict else []
                pending.append((item, child))
            else:
                child = copy.deepcopy(item)
            if type(target) is dict:
                target[key] = child
            else:
                target.append(child)
    return copied


def _keys_of(model) -> Tuple[Dict[str, str], bool]:
    """The keys a pydantic model takes (its fields' names and string aliases), each to its
    field's name, and whether it keeps any other key too (`extra="allow"`). Not a pydantic
    model: nothing is known of it, it is taken as keeping every key."""
    fields = getattr(model, "model_fields", None)
    if not isinstance(fields, dict):
        return {}, True
    names: Dict[str, str] = {}
    for name, info in fields.items():
        names[name] = name
        for alias in (info.alias, info.validation_alias):
            if isinstance(alias, str):
                names[alias] = name
    keeps_any = (getattr(model, "model_config", None) or {}).get("extra") == "allow"
    return names, keeps_any


def _unknown_keys(validated, raw, path: str = "") -> List[str]:
    """Paths of the keys of `raw` that carry something and that `validated` -- what the
    validation made of `raw` -- did not keep: a model against its own fields (so the branch of
    a union that was taken is the one asked), a list item by item."""
    found: List[str] = []
    if isinstance(validated, BaseModel) and isinstance(raw, dict):
        names, keeps_any = _keys_of(type(validated))
        for key, value in raw.items():
            where = f"{path}.{key}" if path else str(key)
            if key in names:
                found.extend(_unknown_keys(getattr(validated, names[key], None), value, where))
            elif not keeps_any and not _carries_nothing(value):
                found.append(where)
    elif isinstance(validated, list) and isinstance(raw, list) and len(validated) == len(raw):
        for index, (item, raw_item) in enumerate(zip(validated, raw, strict=True)):
            found.extend(_unknown_keys(item, raw_item, f"{path}[{index}]"))
    return found


def _raw_items(raw, items: list) -> list:
    """The items of a list field as the model sent them. The tolerance turns a lone string or
    object into a list of one and keeps the length of a list, so `raw` pairs with the items;
    were it ever not so, the items as they are now are the nearest there is."""
    if isinstance(raw, list) and len(raw) == len(items):
        return raw
    if not isinstance(raw, list) and len(items) == 1:
        return [raw]
    return copy.deepcopy(items)


def _carries_no_memory(path: str, field_name, index, raw_item) -> bool:
    """piqnyx (PLAN-forma, Ш7): a key of an item that only repeats the bookkeeping our code shows
    the model of every memory -- the file read by the tool (`MemoryFile.to_metadata`) and the
    field diffs of the merge carry `memory_type` and `version`, the item's schema has neither.
    Vit 05.12: a key of an item of a list itself (not deeper) -- `memory_type` equal to the name
    of the list, `version` a whole number as our code writes it (not `true`) -- is not a loss;
    another value of either is. A key of the item itself has its bare name for a path (deeper
    keys have `a.b`, `a[0]`), so `raw_item` is the dict that holds it."""
    if index is None:
        return False
    if path == "memory_type":
        return raw_item.get("memory_type") == field_name
    if path == "version":
        version = raw_item.get("version")
        return isinstance(version, int) and not isinstance(version, bool)
    return False


def _note_item_keys(dropped: list, field_name, index, validated_item, raw_item) -> None:
    keys = [
        path
        for path in _unknown_keys(validated_item, raw_item)
        if not _carries_no_memory(path, field_name, index, raw_item)
    ]
    if keys:
        dropped.append(
            DroppedPart(ITEM_FOREIGN_KEY, raw_item, field=field_name, index=index, keys=tuple(keys))
        )


def _note_kept_keys(dropped: list, field_name, validated, raw) -> None:
    """For a field that validated: the keys its items lost (one record per item)."""
    if isinstance(validated, list):
        raw_items = _raw_items(raw, validated)
        for index, item in enumerate(validated):
            _note_item_keys(dropped, field_name, index, item, raw_items[index])
    else:
        _note_item_keys(dropped, field_name, None, validated, raw)


def _note_foreign_keys(dropped: list, data: dict, model_class, expected_fields) -> None:
    """Top-level keys the parse drops: those out of `expected_fields` (when given, as the
    filter below has it), and those the model does not keep (pydantic drops them silently)."""
    if model_class is None:
        names, keeps_any = {}, True
    else:
        names, keeps_any = _keys_of(model_class)
    for key, value in data.items():
        filtered_out = bool(expected_fields) and key not in expected_fields
        not_kept = not keeps_any and key not in names
        if (filtered_out or not_kept) and not _carries_nothing(value):
            dropped.append(DroppedPart(FOREIGN_KEY, _copy_sent(value), field=key))


def parse_value_with_tolerance(
    value, annotation, *, dropped: Optional[list] = None, where=None, raw=_AS_GIVEN
):
    """
    Layer 4 & 5: Parse value with tolerance and validation.

    Similar to json_adapter.parse_value().

    Args:
        value: Raw value
        annotation: Target type annotation
        dropped: piqnyx (PLAN-forma, Ш1) -- when given, every list item the tolerance drops
            and the keys a kept item lost are added to it as `DroppedPart`s. What the
            function returns or raises does not change.
        where: The field's name, for those records.
        raw: The value as the model sent it, when `value` has been rewritten in place since
            (the model's validation wraps a string into a list); by default a copy of
            `value` taken on entry.

    Returns:
        Parsed and validated value

    Raises:
        Exception: If parsing fails even after tolerance attempts
    """
    if dropped is not None and raw is _AS_GIVEN:
        raw = _copy_sent(value)

    # Handle None string from json_repair
    if annotation is str or annotation is Optional[str]:
        if value is None:
            return None
        if isinstance(value, str):
            return value
        else:
            return (
                json.dumps(value, ensure_ascii=False)
                if isinstance(value, (dict, list))
                else str(value)
            )

    if value == "None":
        return None

    # Apply value fault tolerance (inline for efficiency)
    origin_type = _get_origin_type(annotation)
    if origin_type is str:
        parsed_value = _any_to_str(value)
    elif origin_type is int:
        if isinstance(value, str):
            if value == "None":
                parsed_value = 0
            else:
                try:
                    parsed_value = int(value)
                except (ValueError, TypeError):
                    parsed_value = value
        else:
            parsed_value = value
    elif origin_type is float:
        if isinstance(value, str):
            if value == "None":
                parsed_value = 0.0
            else:
                try:
                    parsed_value = float(value)
                except (ValueError, TypeError):
                    parsed_value = value
        else:
            parsed_value = value
    elif origin_type is list:
        if value is None:
            parsed_value = []
        elif isinstance(value, str):
            parsed_value = [value]
        elif isinstance(value, dict):
            parsed_value = [value]
        else:
            parsed_value = value
    else:
        parsed_value = value

    # Try validation with TypeAdapter
    try:
        validated = TypeAdapter(annotation).validate_python(parsed_value, strict=False)
    except Exception as e:
        tracer.info(f"TypeAdapter validation failed (recoverable): {e}")

        # For list types, try filtering invalid items
        if get_origin(annotation) is list and isinstance(parsed_value, list):
            filtered_items = []
            item_type = _get_arg_type(annotation)
            if item_type is not None:
                raw_items = _raw_items(raw, parsed_value) if dropped is not None else None
                for index, item in enumerate(parsed_value):
                    try:
                        validated_item = TypeAdapter(item_type).validate_python(item, strict=False)
                    except Exception as item_error:
                        tracer.info(f"Skipping invalid list item: {item}")
                        if dropped is not None and not _carries_nothing(raw_items[index]):
                            dropped.append(
                                DroppedPart(
                                    INVALID_ITEM,
                                    raw_items[index],
                                    field=where,
                                    index=index,
                                    error=str(item_error),
                                )
                            )
                        continue
                    filtered_items.append(validated_item)
                    if dropped is not None:
                        _note_item_keys(dropped, where, index, validated_item, raw_items[index])

            if filtered_items:
                return filtered_items
            else:
                tracer.info("All list items were filtered out, returning empty list")
                return []

        # Re-raise for non-list types
        raise e
    if dropped is not None:
        _note_kept_keys(dropped, where, validated, raw)
    return validated


def parse_json_with_stability(
    content: str,
    model_class: Optional[Type] = None,
    expected_fields: Optional[List[str]] = None,
    *,
    dropped: Optional[list] = None,
) -> Tuple[Optional[Any], Optional[str]]:
    """
    Five-layer JSON parsing with maximum stability.

    Layer 1: Extract JSON content (remove both leading and trailing non-JSON)
    Layer 2: Repair JSON with json_repair
    Layer 3: Structure tolerance (list→object, extra fields filtering)
    Layer 4: Value fault tolerance (type conversion)
    Layer 5: Validation tolerance (strict=False + list item filtering)

    Args:
        content: Raw LLM response string
        model_class: Optional Pydantic model class to validate against
        expected_fields: Optional list of field names to keep (filter out extra fields)
        dropped: piqnyx (PLAN-forma, Ш1) -- when given, every piece of the answer the parse
            threw away is added to it as a `DroppedPart`, and only when the parse succeeds:
            an answer it fails on is lost whole, and the error says so. What the function
            returns does not change.

    Returns:
        Tuple of (parsed_data, error_message). error_message is None on success.
    """
    found: Optional[List[DroppedPart]] = [] if dropped is not None else None
    result = _parse_json_with_stability(content, model_class, expected_fields, found)
    if found and result[1] is None:
        dropped.extend(found)
    return result


def _parse_json_with_stability(
    content: str,
    model_class: Optional[Type],
    expected_fields: Optional[List[str]],
    found: Optional[List[DroppedPart]],
) -> Tuple[Optional[Any], Optional[str]]:
    """The body of `parse_json_with_stability`; `found` is None, or the list it writes into."""
    if not content:
        return None, "Empty content"

    # Layer 1: Extract JSON content (both leading and trailing)
    try:
        cleaned_content = extract_json_content(content)
        if not cleaned_content:
            return None, "No JSON content found after cleanup"
    except Exception as e:
        tracer.error(f"Layer 1 cleanup failed: {e}")
        cleaned_content = content

    # Layer 2: Parse with json_repair
    parsed_data = None
    try:
        parsed_data = json_repair.loads(cleaned_content)
    except Exception as e:
        tracer.error(f"Layer 2 json_repair failed: {e}")
        # Fallback: try regular json.loads
        try:
            parsed_data = json.loads(cleaned_content)
        except Exception as e2:
            return None, f"JSON parsing failed: {e} (fallback also failed: {e2})"

    # Layer 3: Structure tolerance
    # Handle case where model returns [{"xxx": ...}] instead of {"xxx": ...}
    if isinstance(parsed_data, list) and len(parsed_data) > 0:
        if found is not None:
            for index, extra in enumerate(parsed_data[1:], start=1):
                if not _carries_nothing(extra):
                    found.append(DroppedPart(LIST_EXTRA, _copy_sent(extra), index=index))
        parsed_data = parsed_data[0]
        tracer.info("Extracted first item from list response")
    elif (
        isinstance(parsed_data, list)
        and len(parsed_data) == 0
        and getattr(model_class, "_allow_empty_list_response", False)
    ):
        # The operations model opts in (via _allow_empty_list_response) to treating a
        # bare `[]` as a valid "no operations" outcome: every field is default_factory=list,
        # so map [] to {} and let it validate to an empty-ops object instead of raising
        # downstream. Every other model keeps the fail-loud "Expected dict" path below.
        parsed_data = {}
        tracer.info("Empty list response treated as empty object (no operations)")

    if not isinstance(parsed_data, dict):
        return None, f"Expected dict after parsing, got {parsed_data}"

    if found is not None:
        _note_foreign_keys(found, parsed_data, model_class, expected_fields)

    # Filter to only expected fields if provided
    if expected_fields:
        filtered_data = {}
        for k, v in parsed_data.items():
            if k in expected_fields:
                filtered_data[k] = v
        parsed_data = filtered_data

    # If no model class, return the raw dict
    if model_class is None:
        return parsed_data, None

    # piqnyx (PLAN-forma, Ш1): the answer as sent; the validation below rewrites it in place.
    sent = _copy_sent(parsed_data) if found is not None else None

    # Layer 4 & 5: Validate with model
    try:
        # First try direct model validation
        validated = model_class.model_validate(parsed_data, strict=False)
    except Exception as e:
        tracer.info(f"Direct model validation failed, trying parse_value_with_tolerance: {e}")
        tracer.info(f"content={content}")
        # Fallback: Apply value fault tolerance to each field individually
        try:
            field_types = get_type_hints(model_class)
            tolerant_data = {}
            for field_name, field_value in parsed_data.items():
                if field_name in field_types:
                    field_raw = sent.get(field_name, field_value) if sent is not None else _AS_GIVEN
                    try:
                        tolerant_data[field_name] = parse_value_with_tolerance(
                            field_value,
                            field_types[field_name],
                            dropped=found,
                            where=field_name,
                            raw=field_raw,
                        )
                    except Exception as field_e:
                        tracer.error(f"Field {field_name} parsing failed: {field_e}")
                        if found is not None and not _carries_nothing(field_raw):
                            found.append(
                                DroppedPart(
                                    INVALID_FIELD, field_raw, field=field_name, error=str(field_e)
                                )
                            )
                        # Skip this field rather than failing the whole parse
                        continue

            # Now try validating with the tolerant data
            return model_class.model_validate(tolerant_data, strict=False), None
        except Exception as e2:
            return None, f"Model validation failed even after tolerance: {e} (fallback: {e2})"
    if found is not None:
        names, _ = _keys_of(model_class)
        for key, value in sent.items():
            if key in names:
                _note_kept_keys(found, key, getattr(validated, names[key], None), value)
    return validated, None
