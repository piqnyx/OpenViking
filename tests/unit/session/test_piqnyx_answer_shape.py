# piqnyx: the parse of the model's answer tells what it threw away (PLAN-forma, step Ш1).
# SPDX-License-Identifier: AGPL-3.0
"""The parse of an answer of the extraction or the merge is tolerant: it keeps what it can and
drops the rest without a word -- the second object of an answer sent as a list, a key the schema
does not have, an item or a field that does not validate, a key the schema does not have inside
an item (pydantic's `extra="ignore"`). Here the parse, given a list, writes into it every such
piece: what kind of loss, the field, the index, pydantic's text, and the piece as the model sent
it -- taken before the model's own validation rewrote the dict in place (a string, not the list
that validation wrapped it in). What carries nothing (None, an empty or blank string, an empty
list or object, and what is made only of such) is not a loss: the loop's last request itself
asks for `"delete_ids": []`. Without a list, and with one, the parse returns the very same thing.

The seam: `parse_json_with_stability` over the real operations models, built as the extract
loop builds them (`extract_loop.py:205-210`: the default schemas, `expected_fields` = the
model's fields); the merge's model has one kind, as the merge's provider gives it. The cases
are those of the probes of the reading step (`~/.cache/openviking-forma/probe1.py`, `probe2.py`,
`probe4.py`).

The extract loop (step Ш2) gives the parse a list of its own for every answer of the model and keeps
what was thrown away of the answer it ended with operations on, in `dropped_of_final_answer`. An
answer the loop replaced by the next one -- a file read for the model, a patch to mend -- is not the
final one. The loop does not ask again for a loss and raises nothing for it: what `run()` returns
and the number of requests stay as they were. That seam: the real compressor, loop and updater over
the stand (`piqnyx_memory_stand`), the loop caught by a wrapper of `ExtractLoop.run`.

Step Ш3 makes what the next steps lay aside with: a loss of the parse becomes a file of the folder
«unclassified» (the piece as the model sent it, under a mark of what the parse threw away and after
how many attempts), and the updater lays such files under the lock its writes of memory take. The
mark of a loss the rule of isolation found no place for (fork Г) says whom the model named. A lossy
answer is `LossyAnswer`, a mark for the ready repeats, in our words alone; nobody raises it yet. That
seam: the losses of the real parse, laid by the real updater into the stand's storage and index.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
from types import SimpleNamespace
from typing import Any, List, Optional
from unittest.mock import Mock, patch

import pytest
from piqnyx_memory_stand import (
    EXTRACTION,
    GARBAGE,
    MERGE,
    Door,
    MemoryStand,
    SessionStand,
    archive,
    assistant,
    entities,
    honest,
    remember,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError

# `openviking.session` as the first import of the package fails on a circular import (PIQNYX.md).
from openviking import AsyncOpenViking  # noqa: F401
from openviking.message import Message, TextPart
from openviking.service.task_tracker import TaskStatus
from openviking.session.compressor_v3 import SessionCompressorV3
from openviking.session.memory import streaming_memory_updater as streaming_module
from openviking.session.memory.extract_loop import ExtractLoop
from openviking.session.memory.memory_type_registry import create_default_registry
from openviking.session.memory.schema_model_generator import SchemaModelGenerator
from openviking.session.memory.streaming_memory_updater import (
    StreamingMemoryUpdater,
    StreamingMemoryUpdaterConfig,
)
from openviking.session.memory.utils.json_parser import (
    parse_json_with_stability,
    parse_value_with_tolerance,
)
from openviking.session.memory.utils.memory_file_utils import MemoryFileUtils
from openviking.utils.model_retry import retry_async
from openviking.utils.piqnyx_persistence import (
    UnusableAnswer,
    curable,
    refused_for_its_content,
)
from openviking_cli.utils.config.memory_config import MemoryConfig
from openviking_cli.utils.config.open_viking_config import OpenVikingConfigSingleton

ENT = {"page_id": 100, "category": "people", "name": "Вит", "content": "любит чай"}
ENT2 = {"page_id": 101, "category": "people", "name": "Эва", "content": "помощница"}
PREF = {"page_id": 102, "user": "vit", "topic": "чай", "content": "зелёный"}


def d(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


class Repeated(list):
    """An object of JSON as its (key, value) pairs, in order: a key may come more than once (Ш9)."""


def jtext(value: Any) -> str:
    """JSON text of a value whose objects may be `Repeated` -- a key written as often as given."""
    if isinstance(value, Repeated):
        return "{" + ", ".join(f"{d(key)}: {jtext(item)}" for key, item in value) + "}"
    if isinstance(value, dict):
        return jtext(Repeated(value.items()))
    if isinstance(value, list):
        return "[" + ", ".join(jtext(item) for item in value) + "]"
    return d(value)


def operations_model(kinds: Optional[List[str]] = None, *, links: bool = False):
    """The operations model and its fields, as `ExtractLoop.run` makes them. The config is
    the memory section's own defaults (no file is needed), links switched as asked."""
    config = SimpleNamespace(memory=MemoryConfig(link_enabled=links))
    with patch("openviking_cli.utils.config.get_openviking_config", return_value=config):
        registry = create_default_registry()
        if kinds is None:
            schemas = registry.list_all(include_disabled=False)
        else:
            schemas = [registry.get(kind) for kind in kinds]
        generator = SchemaModelGenerator(schemas, template_context={"language": "ru"})
        model = generator.create_structured_operations_model(None)
    return model, list(model.model_fields)


FULL = operations_model()
WITH_LINKS = operations_model(links=True)
MERGE_ENTITIES = operations_model(["entities"])
EVENTS_ONLY = operations_model(["events"])


def shown(result) -> str:
    """What the parse returned, whole: the data as JSON and the error."""
    data, error = result
    if data is None:
        body = None
    elif isinstance(data, BaseModel):
        body = [type(data).__name__, data.model_dump(mode="json")]
    else:
        body = data
    return json.dumps([body, error], ensure_ascii=False, sort_keys=True)


def parse(content: str, model_and_fields=FULL, *, fields: Any = "same"):
    """Parses once with a list and once without; both must return the very same thing."""
    model, model_fields = model_and_fields
    expected = model_fields if fields == "same" else fields
    dropped: list = []
    with_list = parse_json_with_stability(
        content, model_class=model, expected_fields=expected, dropped=dropped
    )
    without = parse_json_with_stability(content, model_class=model, expected_fields=expected)
    assert shown(with_list) == shown(without)
    return with_list, dropped


def brief(dropped) -> list:
    return [(p.kind, p.field, p.index, tuple(p.keys), p.raw) for p in dropped]


def errors_are_pydantics(dropped) -> None:
    """The kinds born of a failed validation carry pydantic's text; the others carry none."""
    for part in dropped:
        if part.kind in ("invalid_item", "invalid_field"):
            assert isinstance(part.error, str) and part.error.strip(), part
        else:
            assert part.error is None, part


def kept(result, field: str) -> list:
    data, error = result
    assert error is None
    return data.model_dump(mode="json")[field]


# ---- the second object of an answer sent as a list ----


def test_list_of_two_objects_is_one_object():  # Ш9: was «tells the second»
    result, dropped = parse(d([{"entities": [ENT]}, {"preferences": [PREF]}]))
    assert kept(result, "entities") == [ENT]
    assert kept(result, "preferences") == [PREF]
    assert dropped == []


def test_an_element_of_a_list_that_is_no_object_is_told():  # Ш9: the way of «list_extra»
    result, dropped = parse(d([{"entities": [ENT]}, "Вит любит зелёный чай"]))
    assert kept(result, "entities") == [ENT]
    assert brief(dropped) == [("list_extra", None, 1, (), "Вит любит зелёный чай")]
    errors_are_pydantics(dropped)


def test_two_json_objects_in_a_row_tell_the_second():
    result, dropped = parse(d({"entities": [ENT]}) + "\n" + d({"preferences": [PREF]}))
    assert kept(result, "entities") == [ENT]
    assert brief(dropped) == [("list_extra", None, 1, (), {"preferences": [PREF]})]


def test_list_whose_first_object_is_empty_is_the_second():  # Ш9: was «tells the second»
    result, dropped = parse(d([{}, {"entities": [ENT]}]))
    assert kept(result, "entities") == [ENT]
    assert dropped == []


def test_merge_answer_of_two_objects_is_one_object():  # Ш9: was «tells the second»
    second = {"entities": [dict(ENT, page_id=101, name="Эва")]}
    result, dropped = parse(d([{"entities": [ENT]}, second]), MERGE_ENTITIES)
    assert kept(result, "entities") == [ENT] + second["entities"]
    assert dropped == []


def test_one_object_in_a_list_loses_nothing():
    result, dropped = parse(d([{"entities": [ENT]}]))
    assert kept(result, "entities") == [ENT]
    assert dropped == []


def test_empty_second_object_is_not_a_loss():
    for second in ({}, {"entities": []}, {"entities": [{"note": None}]}, "  "):
        result, dropped = parse(d([{"entities": [ENT]}, second]))
        assert kept(result, "entities") == [ENT]
        assert dropped == [], second


# ---- a key the schema does not have, at the top ----


def test_foreign_key_beside_a_kind_is_told():
    facts = [{"text": "Вит живёт в Берлине"}]
    result, dropped = parse(d({"entities": [ENT], "facts": facts}))
    assert kept(result, "entities") == [ENT]
    assert brief(dropped) == [("foreign_key", "facts", None, (), facts)]
    errors_are_pydantics(dropped)


def test_everything_under_a_foreign_key_is_told():
    result, dropped = parse(d({"memories": [ENT, ENT2]}))
    assert kept(result, "entities") == []
    assert brief(dropped) == [("foreign_key", "memories", None, (), [ENT, ENT2])]


def test_reasoning_at_the_top_is_a_foreign_key():
    result, dropped = parse(d({"reasoning": "Вит сказал, что любит чай", "entities": [ENT]}))
    assert kept(result, "entities") == [ENT]
    assert brief(dropped) == [("foreign_key", "reasoning", None, (), "Вит сказал, что любит чай")]


def test_wrapper_object_is_a_foreign_key():
    result, dropped = parse(d({"operations": {"entities": [ENT]}}))
    assert kept(result, "entities") == []
    assert brief(dropped) == [("foreign_key", "operations", None, (), {"entities": [ENT]})]


def test_merge_patch_under_another_kind_is_a_foreign_key():
    result, dropped = parse(d({"entities": [ENT], "preferences": [PREF]}), MERGE_ENTITIES)
    assert kept(result, "entities") == [ENT]
    assert brief(dropped) == [("foreign_key", "preferences", None, (), [PREF])]


def test_key_the_model_lacks_is_told_without_expected_fields_too():
    facts = [{"text": "Вит живёт в Берлине"}]
    result, dropped = parse(d({"entities": [ENT], "facts": facts}), fields=None)
    assert kept(result, "entities") == [ENT]
    assert brief(dropped) == [("foreign_key", "facts", None, (), facts)]


def test_key_a_model_keeps_as_extra_is_not_a_loss():
    class Keeps(BaseModel):
        model_config = ConfigDict(extra="allow")
        entities: List[dict] = Field(default_factory=list)

    dropped: list = []
    data, error = parse_json_with_stability(
        d({"entities": [ENT], "facts": ["x"]}), model_class=Keeps, dropped=dropped
    )
    assert error is None and data.model_extra == {"facts": ["x"]}
    assert dropped == []


def test_empty_foreign_key_is_not_a_loss():
    # The loop's last request asks for `"delete_ids": []` where the schema has none.
    result, dropped = parse(
        d({"events": [], "delete_ids": [], "reasoning": " ", "x": {}, "y": None}), EVENTS_ONLY
    )
    assert result[1] is None
    assert dropped == []


def test_zero_and_false_under_a_foreign_key_are_not_empty():
    result, dropped = parse(d({"entities": [ENT], "count": 0, "flag": False}))
    assert brief(dropped) == [
        ("foreign_key", "count", None, (), 0),
        ("foreign_key", "flag", None, (), False),
    ]


# ---- an item that does not validate ----


def test_item_without_page_id_is_told():
    bad = {"category": "people", "name": "Эва", "content": "помощница"}
    result, dropped = parse(d({"entities": [ENT, bad]}))
    assert kept(result, "entities") == [ENT]
    assert brief(dropped) == [("invalid_item", "entities", 1, (), bad)]
    assert "page_id" in dropped[0].error
    errors_are_pydantics(dropped)


def test_string_instead_of_list_is_told_as_the_string():
    # The model's own validation wraps the string into a list in place before it fails.
    result, dropped = parse(d({"entities": "Вит любит чай", "preferences": [PREF]}))
    assert kept(result, "preferences") == [PREF]
    assert kept(result, "entities") == []
    assert brief(dropped) == [("invalid_item", "entities", 0, (), "Вит любит чай")]
    errors_are_pydantics(dropped)


def test_invalid_delete_id_is_told():
    result, dropped = parse(
        d(
            {
                "entities": [ENT],
                "delete_ids": [{"page": 3}, {"delete_page_id": 4, "replacement_page_id": None}],
            }
        )
    )
    assert kept(result, "delete_ids") == [{"delete_page_id": 4, "replacement_page_id": None}]
    assert brief(dropped) == [("invalid_item", "delete_ids", 0, (), {"page": 3})]


def test_string_item_is_told():
    result, dropped = parse(d({"entities": [ENT, "Эва -- помощница"]}))
    assert kept(result, "entities") == [ENT]
    assert brief(dropped) == [("invalid_item", "entities", 1, (), "Эва -- помощница")]


def test_item_without_its_immutable_field_is_told():
    bad = {"page_id": 103, "category": "people", "content": "x"}
    result, dropped = parse(d({"entities": [bad]}))
    assert kept(result, "entities") == []
    assert brief(dropped) == [("invalid_item", "entities", 0, (), bad)]


def test_item_with_a_number_for_text_is_told():
    bad = dict(ENT, content=42)
    result, dropped = parse(d({"entities": [bad]}))
    assert kept(result, "entities") == []
    assert brief(dropped) == [("invalid_item", "entities", 0, (), bad)]


def test_item_nested_in_a_list_is_told():
    result, dropped = parse(d({"entities": [[ENT]]}))
    assert kept(result, "entities") == []
    assert brief(dropped) == [("invalid_item", "entities", 0, (), [ENT])]


def test_item_with_a_broken_patch_is_told():
    bad = dict(ENT, content={"blocks": [{"search": "a"}]})
    result, dropped = parse(d({"entities": [bad]}))
    assert kept(result, "entities") == []
    assert brief(dropped) == [("invalid_item", "entities", 0, (), bad)]


def test_event_without_ranges_is_told():
    bad = {"page_id": 105, "event_name": "чай", "summary": "пили чай"}
    result, dropped = parse(d({"events": [bad]}))
    assert kept(result, "events") == []
    assert brief(dropped) == [("invalid_item", "events", 0, (), bad)]


def test_invalid_link_is_told_as_sent_not_as_normalized():
    # WikiLink's own validator rewrites `link_type` in the dict before `f` fails.
    bad = {"t": 100, "match_text": None, "link_type": "Friend Of"}
    result, dropped = parse(d({"entities": [ENT], "links": [bad]}), WITH_LINKS)
    assert kept(result, "links") == []
    assert brief(dropped) == [("invalid_item", "links", 0, (), bad)]


def test_empty_invalid_items_are_not_a_loss():
    for items in ([{}], [""], ["  "], [None], [{"page_id": None, "name": ""}], []):
        result, dropped = parse(d({"entities": [ENT] + items}))
        assert kept(result, "entities") == [ENT]
        assert dropped == [], items
    result, dropped = parse(d({"entities": {}}))
    assert kept(result, "entities") == []
    assert dropped == []


# ---- a field that does not validate at all ----


def test_number_instead_of_list_is_told():
    result, dropped = parse(d({"entities": 5, "preferences": [PREF]}))
    assert kept(result, "preferences") == [PREF]
    assert brief(dropped) == [("invalid_field", "entities", None, (), 5)]
    errors_are_pydantics(dropped)


def test_true_instead_of_list_is_told():
    result, dropped = parse(d({"entities": True, "preferences": [PREF]}))
    assert kept(result, "preferences") == [PREF]
    assert brief(dropped) == [("invalid_field", "entities", None, (), True)]


# ---- a key the schema does not have, inside an item ----


def test_foreign_key_inside_an_item_is_told_with_the_whole_item():
    item = dict(ENT2, note="важная деталь")
    result, dropped = parse(d({"entities": [item]}))
    assert kept(result, "entities") == [ENT2]
    assert brief(dropped) == [("item_foreign_key", "entities", 0, ("note",), item)]
    errors_are_pydantics(dropped)


def test_foreign_keys_of_one_item_make_one_record():
    item = dict(ENT2, note="важная деталь", why="сказал сам")
    result, dropped = parse(d({"entities": [ENT, item]}))
    assert brief(dropped) == [("item_foreign_key", "entities", 1, ("note", "why"), item)]


def test_patch_without_blocks_is_told():
    # `{"search", "replace"}` passes as an EMPTY patch: the edit is gone without a word.
    item = dict(ENT, content={"search": "любит кофе", "replace": "любит чай"})
    result, dropped = parse(d({"entities": [item]}))
    assert kept(result, "entities")[0]["content"] == {"blocks": []}
    assert brief(dropped) == [
        ("item_foreign_key", "entities", 0, ("content.search", "content.replace"), item)
    ]


def test_foreign_key_inside_a_block_is_told():
    item = dict(ENT, content={"blocks": [{"search": "a", "replace": "b", "why": "уточнил"}]})
    result, dropped = parse(d({"entities": [item]}))
    assert brief(dropped) == [("item_foreign_key", "entities", 0, ("content.blocks[0].why",), item)]


def test_foreign_key_inside_an_item_is_told_on_the_tolerant_path_too():
    # Another item fails, so the parse goes the tolerant way, item by item.
    item = dict(ENT2, note="важная деталь")
    result, dropped = parse(d({"entities": [item, "строка"], "preferences": [dict(PREF, x=1)]}))
    assert kept(result, "entities") == [ENT2]
    assert brief(dropped) == [
        ("item_foreign_key", "entities", 0, ("note",), item),
        ("invalid_item", "entities", 1, (), "строка"),
        ("item_foreign_key", "preferences", 0, ("x",), dict(PREF, x=1)),
    ]


def test_foreign_key_inside_a_single_object_item_is_told():
    item = dict(ENT2, note="важная деталь")
    result, dropped = parse(d({"entities": item}))
    assert kept(result, "entities") == [ENT2]
    assert brief(dropped) == [("item_foreign_key", "entities", 0, ("note",), item)]


def test_foreign_key_inside_a_link_and_a_delete_id_is_told():
    link = {"f": 100, "t": 101, "match_text": None, "note": "друзья"}
    delete = {"delete_page_id": 4, "replacement_page_id": None, "reason": "дубль"}
    result, dropped = parse(
        d({"entities": [ENT, ENT2], "links": [link], "delete_ids": [delete]}), WITH_LINKS
    )
    assert brief(dropped) == [
        ("item_foreign_key", "links", 0, ("note",), link),
        ("item_foreign_key", "delete_ids", 0, ("reason",), delete),
    ]


def test_empty_foreign_key_inside_an_item_is_not_a_loss():
    item = dict(ENT2, note="", extra=None, more=[], deep={"a": " "})
    result, dropped = parse(d({"entities": [item]}))
    assert kept(result, "entities") == [ENT2]
    assert dropped == []


# ---- the bookkeeping fields of a memory, inside an item (step Ш7) ----
#
# Our code shows the model every memory with two fields of its own bookkeeping, `memory_type` and
# `version`: the file read by the tool (`MemoryFile.to_metadata`) and the field diffs the merge is
# given. The schema of an item has neither. Vit 05.12: inside an item of a list, `memory_type` equal
# to the name of the list the item lies in, and `version` with a number as our code shows it (a whole
# number, never `true`), carry nothing -- not a loss. Another `memory_type`, a `version` that is not
# such a number -- a loss, as before. The keys of the item itself only, not deeper. What the parse
# returns does not change (`parse` checks it on every case).

SERVED = {"memory_type": "entities", "version": 1}


@pytest.mark.parametrize("model_and_fields", [FULL, MERGE_ENTITIES])
@pytest.mark.parametrize(
    "fields",
    [
        SERVED,
        {"memory_type": "entities", "version": 7},
        {"memory_type": "entities"},
        {"version": 2},
        {"version": 0},
        {"version": -3},
    ],
)
def test_bookkeeping_of_the_item_s_own_list_is_not_a_loss(model_and_fields, fields):
    item = dict(ENT2, **fields)
    result, dropped = parse(d({"entities": [ENT, item]}), model_and_fields)
    assert kept(result, "entities") == [ENT, ENT2]
    assert dropped == []


@pytest.mark.parametrize("model_and_fields", [FULL, MERGE_ENTITIES])
@pytest.mark.parametrize("memory_type", ["events", "Entities", "entity", ["entities"], 5, True])
def test_memory_type_of_another_list_is_a_loss(model_and_fields, memory_type):
    item = dict(ENT2, memory_type=memory_type, version=1)
    result, dropped = parse(d({"entities": [item]}), model_and_fields)
    assert kept(result, "entities") == [ENT2]
    assert brief(dropped) == [("item_foreign_key", "entities", 0, ("memory_type",), item)]


@pytest.mark.parametrize("model_and_fields", [FULL, MERGE_ENTITIES])
@pytest.mark.parametrize("version", ["2", 2.0, 2.5, True, False, [2], {"n": 2}])
def test_version_that_is_not_a_whole_number_is_a_loss(model_and_fields, version):
    item = dict(ENT2, memory_type="entities", version=version)
    result, dropped = parse(d({"entities": [item]}), model_and_fields)
    assert kept(result, "entities") == [ENT2]
    assert brief(dropped) == [("item_foreign_key", "entities", 0, ("version",), item)]


@pytest.mark.parametrize("model_and_fields", [FULL, MERGE_ENTITIES])
def test_bookkeeping_beside_another_foreign_key_leaves_only_it_told(model_and_fields):
    item = dict(ENT2, memory_type="entities", version=3, note="важная деталь")
    result, dropped = parse(d({"entities": [item]}), model_and_fields)
    assert kept(result, "entities") == [ENT2]
    # The item as sent, whole; the keys -- only the one that carries something.
    assert brief(dropped) == [("item_foreign_key", "entities", 0, ("note",), item)]
    other = dict(ENT2, memory_type="events", version="3", note="важная деталь")
    result, dropped = parse(d({"entities": [other]}), model_and_fields)
    assert brief(dropped) == [
        ("item_foreign_key", "entities", 0, ("memory_type", "version", "note"), other)
    ]


def test_bookkeeping_on_the_tolerant_path_goes_by_the_list_too():
    # Another item fails, so the parse goes the tolerant way: an item at a time in `entities`,
    # the field whole in `preferences`.
    item = dict(ENT2, **SERVED)
    own = dict(PREF, memory_type="preferences", version=2)
    alien = dict(PREF, page_id=103, memory_type="entities", version=2)
    result, dropped = parse(d({"entities": [item, "строка"], "preferences": [own, alien]}))
    assert kept(result, "entities") == [ENT2]
    assert kept(result, "preferences") == [PREF, dict(PREF, page_id=103)]
    assert brief(dropped) == [
        ("invalid_item", "entities", 1, (), "строка"),
        ("item_foreign_key", "preferences", 1, ("memory_type",), alien),
    ]


def test_bookkeeping_of_a_single_object_sent_for_the_list_is_not_a_loss():
    # The tolerance makes the lone object a list of one: it is an item of the list.
    item = dict(ENT2, **SERVED)
    result, dropped = parse(d({"entities": item}))
    assert kept(result, "entities") == [ENT2]
    assert dropped == []


def test_bookkeeping_deeper_than_the_item_is_a_loss_as_before():
    # The item itself carries them too: those are not a loss, the deeper ones are.
    content = {"blocks": [{"search": "a", "replace": "b", **SERVED}], **SERVED}
    item = dict(ENT, content=content, **SERVED)
    result, dropped = parse(d({"entities": [item]}))
    assert brief(dropped) == [
        (
            "item_foreign_key",
            "entities",
            0,
            (
                "content.blocks[0].memory_type",
                "content.blocks[0].version",
                "content.memory_type",
                "content.version",
            ),
            item,
        )
    ]


def test_bookkeeping_in_links_and_deletes_goes_by_their_own_list():
    link = {"f": 100, "t": 101, "match_text": None, "memory_type": "links", "version": 1}
    delete = {"delete_page_id": 4, "replacement_page_id": None, **SERVED}
    result, dropped = parse(
        d({"entities": [ENT, ENT2], "links": [link], "delete_ids": [delete]}), WITH_LINKS
    )
    assert brief(dropped) == [("item_foreign_key", "delete_ids", 0, ("memory_type",), delete)]


def test_bookkeeping_of_a_field_holding_one_object_is_a_loss():
    # Not an item of a list: there is no list to name. The operations model has no such field.
    class Entity(BaseModel):
        model_config = ConfigDict(extra="ignore")
        page_id: int
        name: str

    class One(BaseModel):
        model_config = ConfigDict(extra="ignore")
        entities: Entity

    item = {"page_id": 1, "name": "Вит", **SERVED}
    result, dropped = parse(d({"entities": item}), (One, ["entities"]))
    assert result[1] is None
    assert brief(dropped) == [
        ("item_foreign_key", "entities", None, ("memory_type", "version"), item)
    ]


def test_value_parse_without_a_name_takes_memory_type_for_a_loss():
    annotation = FULL[0].model_fields["entities"].annotation
    item = dict(ENT2, **SERVED)
    dropped: list = []
    parse_value_with_tolerance(json.loads(d([item])), annotation, dropped=dropped)
    assert brief(dropped) == [("item_foreign_key", None, 0, ("memory_type",), item)]
    dropped = []
    parse_value_with_tolerance(json.loads(d([item])), annotation, dropped=dropped, where="entities")
    assert dropped == []


# ---- what loses nothing ----


def test_honest_answers_lose_nothing():
    for content in (
        "[]",
        "{}",
        d({"entities": [ENT]}),
        d({"entities": ENT}),
        d({"entities": [dict(ENT, content={"blocks": [{"search": "a", "replace": "b"}]})]}),
        "Вот ответ:\n" + d({"entities": [ENT]}) + "\nГотово.",
    ):
        result, dropped = parse(content)
        assert result[1] is None
        assert dropped == [], content


# ---- an answer the parse fails on tells nothing: it goes the way of UnusableAnswer ----


def test_failed_parse_tells_nothing():
    for content in (
        "",
        "   ",
        "это не json",
        d(["текст", {"entities": [ENT]}]),
        d([[ENT], [ENT2]]),
    ):
        dropped: list = []
        data, error = parse_json_with_stability(
            content, model_class=FULL[0], expected_fields=FULL[1], dropped=dropped
        )
        assert data is None and error is not None, content
        assert dropped == [], content


def test_failed_tolerant_parse_tells_nothing_of_what_it_had_found():
    class Item(BaseModel):
        name: str

    class Needs(BaseModel):
        items: List[Item] = Field(default_factory=list)
        must: List[Item]

    content = d({"items": [{"name": "a"}, "строка"], "must": 5, "facts": ["x"]})
    dropped: list = []
    data, error = parse_json_with_stability(content, model_class=Needs, dropped=dropped)
    assert data is None and error is not None
    assert dropped == []


def test_list_given_is_only_added_to():
    old = object()
    dropped: list = [old]
    parse_json_with_stability(
        d({"entities": [ENT], "facts": ["x"]}),
        model_class=FULL[0],
        expected_fields=FULL[1],
        dropped=dropped,
    )
    assert dropped[0] is old
    assert brief(dropped[1:]) == [("foreign_key", "facts", None, (), ["x"])]


def test_parse_without_a_model_tells_list_and_foreign_keys():
    # Ш9: the element after the object is no object (an object would be merged in).
    dropped: list = []
    data, error = parse_json_with_stability(
        d([{"entities": [ENT], "facts": ["x"]}, ["b", 1]]),
        expected_fields=["entities"],
        dropped=dropped,
    )
    assert error is None and data == {"entities": [ENT]}
    assert brief(dropped) == [
        ("list_extra", None, 1, (), ["b", 1]),
        ("foreign_key", "facts", None, (), ["x"]),
    ]


# ---- the value parse alone ----


def test_value_parse_tells_its_invalid_items_and_returns_the_same():
    annotation = FULL[0].model_fields["entities"].annotation
    value = [ENT, "Эва", dict(ENT2, note="деталь")]
    dropped: list = []
    told = parse_value_with_tolerance(
        json.loads(d(value)), annotation, dropped=dropped, where="entities"
    )
    silent = parse_value_with_tolerance(json.loads(d(value)), annotation)
    assert [i.model_dump(mode="json") for i in told] == [i.model_dump(mode="json") for i in silent]
    assert brief(dropped) == [
        ("invalid_item", "entities", 1, (), "Эва"),
        ("item_foreign_key", "entities", 2, ("note",), dict(ENT2, note="деталь")),
    ]


def test_value_parse_raises_as_before_and_tells_nothing():
    annotation = FULL[0].model_fields["entities"].annotation
    dropped: list = []
    with pytest.raises(ValidationError):
        parse_value_with_tolerance(5, annotation, dropped=dropped, where="entities")
    with pytest.raises(ValidationError):
        parse_value_with_tolerance(5, annotation)
    assert dropped == []


# ---- the same return on every case, with the list and without ----


ALL_CASES = [
    d([{"entities": [ENT]}, {"preferences": [PREF]}]),
    d({"entities": [ENT], "facts": [{"text": "Вит живёт в Берлине"}]}),
    d({"entities": [ENT, {"category": "people", "name": "Эва", "content": "помощница"}]}),
    d({"entities": "Вит любит чай", "preferences": [PREF]}),
    d({"entities": [dict(ENT2, note="важная деталь")]}),
    d(
        {
            "entities": [ENT],
            "delete_ids": [{"page": 3}, {"delete_page_id": 4, "replacement_page_id": None}],
        }
    ),
    d({"memories": [ENT, ENT2]}),
    d([{"entities": [ENT]}]),
    "[]",
    "{}",
    d({"entities": [ENT, "Эва -- помощница"]}),
    d({"entities": ENT}),
    "Вот ответ:\n" + d({"entities": [ENT]}) + "\nГотово.",
    d({"entities": [ENT]}) + "\n" + d({"preferences": [PREF]}),
    d({"entities": [{"page_id": 103, "category": "people", "content": "x"}]}),
    d({"entities": [dict(ENT, content=42)]}),
    d([{}, {"entities": [ENT]}]),
    d({"entities": 5, "preferences": [PREF]}),
    d({"entities": True, "preferences": [PREF]}),
    d({"reasoning": "Вит сказал, что любит чай", "entities": [ENT]}),
    d({"operations": {"entities": [ENT]}}),
    d({"entities": [[ENT]]}),
    d({"entities": [dict(ENT, content={"blocks": [{"search": "a"}]})]}),
    d({"entities": [dict(ENT, content={"blocks": [{"search": "a", "replace": "b"}]})]}),
    d({"events": [{"page_id": 105, "event_name": "чай", "summary": "пили чай"}]}),
    d({"entities": [dict(ENT, content={"search": "любит кофе", "replace": "любит чай"})]}),
    d({"entities": [dict(ENT, content={"blocks": [{"search": "a", "replace": "b", "why": "x"}]})]}),
    d({"entities": [ENT], "links": [{"t": 100, "match_text": None, "link_type": "Friend Of"}]}),
    "",
    "это не json",
    d(["текст", {"entities": [ENT]}]),
    d({"entities": [dict(ENT2, memory_type="entities", version=1)]}),
    d({"entities": [dict(ENT2, memory_type="events", version="1", note="x")]}),
    d(
        {
            "entities": [dict(ENT2, memory_type="entities", version=1), "строка"],
            "preferences": [dict(PREF, memory_type="entities", version=2.0)],
        }
    ),
    d({"entities": dict(ENT2, memory_type="entities", version=1)}),
]


@pytest.mark.parametrize("model_and_fields", [FULL, WITH_LINKS, MERGE_ENTITIES, EVENTS_ONLY])
@pytest.mark.parametrize("content", ALL_CASES)
def test_the_list_changes_nothing_of_the_return(content, model_and_fields):
    parse(content, model_and_fields)


# ---- a piece nested deep: the list changes nothing there either (Ш1, fixed 04.12) ----
#
# The check whether a piece carries nothing and the copy of the piece as sent went down by
# recursion, two frames a level: given the list, the parse raised RecursionError from some 494-496
# levels on (recursion limit 1000), where without the list the same answer parsed. The depths here
# are above that and as deep as the parse without a list was seen to go (the probes of step Ш2,
# `~/.cache/openviking-forma/sh2/probe_depth.py`). The pieces are built and read without recursion:
# `json.dumps`, `==` and `repr` of such a piece would go down by recursion themselves.

DEPTHS = [600, 900]


def nested(depth: int, leaf: str = '"x"') -> str:
    """A piece of JSON: `depth` lists, one in another, with `leaf` at the bottom."""
    return "[" * depth + leaf + "]" * depth


def unnested(value) -> tuple:
    """How many lists of one, one in another, a piece is, and what lies at the bottom."""
    depth = 0
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
        depth += 1
    return depth, value


def deep_value(depth: int, leaf: Any = "x"):
    value = leaf
    for _ in range(depth):
        value = [value]
    return value


@pytest.mark.parametrize("depth", DEPTHS)
def test_deep_foreign_key_is_told(depth):
    result, dropped = parse('{"entities": [' + d(ENT) + '], "facts": ' + nested(depth) + "}")
    assert kept(result, "entities") == [ENT]
    assert [(p.kind, p.field, p.index, p.keys) for p in dropped] == [
        ("foreign_key", "facts", None, ())
    ]
    assert unnested(dropped[0].raw) == (depth, "x")


@pytest.mark.parametrize("depth", DEPTHS)
def test_deep_second_object_is_told(depth):
    result, dropped = parse("[" + d({"entities": [ENT]}) + ", " + nested(depth) + "]")
    assert kept(result, "entities") == [ENT]
    assert [(p.kind, p.field, p.index, p.keys) for p in dropped] == [("list_extra", None, 1, ())]
    assert unnested(dropped[0].raw) == (depth, "x")


@pytest.mark.parametrize("depth", DEPTHS)
def test_deep_key_inside_an_item_is_told(depth):
    item = d(ENT2)[:-1] + ', "note": ' + nested(depth) + "}"
    result, dropped = parse('{"entities": [' + item + "]}")
    assert kept(result, "entities") == [ENT2]
    assert [(p.kind, p.field, p.index, p.keys) for p in dropped] == [
        ("item_foreign_key", "entities", 0, ("note",))
    ]
    raw = dropped[0].raw
    assert {key: raw[key] for key in ENT2} == ENT2
    assert unnested(raw["note"]) == (depth, "x")


@pytest.mark.parametrize("depth", DEPTHS)
def test_deep_invalid_item_is_told(depth):
    result, dropped = parse('{"entities": [' + d(ENT) + ", " + nested(depth) + "]}")
    assert kept(result, "entities") == [ENT]
    assert [(p.kind, p.field, p.index, p.keys) for p in dropped] == [
        ("invalid_item", "entities", 1, ())
    ]
    assert unnested(dropped[0].raw) == (depth, "x")
    errors_are_pydantics(dropped)


@pytest.mark.parametrize("depth", DEPTHS)
def test_deep_empty_pieces_are_not_a_loss(depth):
    item = d(ENT2)[:-1] + ', "note": ' + nested(depth, "") + "}"
    content = (
        '{"entities": [' + item + "], "
        '"facts": ' + nested(depth, '"  "') + ", "
        '"more": ' + nested(depth, "{}") + "}"
    )
    result, dropped = parse(content)
    assert kept(result, "entities") == [ENT2]
    assert dropped == []


@pytest.mark.parametrize("depth", DEPTHS)
def test_deep_value_parse_tells_and_returns_the_same(depth):
    annotation = FULL[0].model_fields["entities"].annotation
    dropped: list = []
    told = parse_value_with_tolerance(
        [dict(ENT), deep_value(depth)], annotation, dropped=dropped, where="entities"
    )
    silent = parse_value_with_tolerance([dict(ENT), deep_value(depth)], annotation)
    assert [i.model_dump(mode="json") for i in told] == [i.model_dump(mode="json") for i in silent]
    assert [(p.kind, p.field, p.index, p.keys) for p in dropped] == [
        ("invalid_item", "entities", 1, ())
    ]
    assert unnested(dropped[0].raw) == (depth, "x")


# ---- the loop keeps what the parse threw away of its final answer (Ш2) ----

ANNA = "viking://user/default/memories/entities/person/anna.md"
BOB = "viking://user/default/memories/entities/person/bob.md"
REASONING = "anna was spoken of"
READ_FOR_THE_MODEL = "Note: The files above were automatically read because"
MEND_THE_PATCH = "Regenerate the complete operations JSON"
# Step Ш4: an extraction whose answer loses a part is asked again, a new loop each time -- the
# main run and the step's three quick repeats.
ATTEMPTS = 4


def placed(storage) -> List[str]:
    """The memory files written, without the folder «unclassified» (step Ш4 lays losses there)."""
    return [uri for uri in storage.memories() if "/unclassified/" not in uri]


def with_a_foreign_key(answer: str) -> str:
    """The same answer with a key the schema does not keep, at the top."""
    body = json.loads(answer)
    body["reasoning"] = REASONING
    return json.dumps(body)


WORDS_AFTER = "bob was spoken of too"
OTHER_WORDS = "anna was not spoken of"


def with_words_after(answer: str) -> str:
    """The same answer sent as a list, words after it (Ш9: an object after it would be merged in)."""
    return json.dumps([json.loads(answer), WORDS_AFTER])


def with_a_repeated_key(answer: str) -> str:
    """The same answer, the `content` of its first item given twice (Ш9): other words first, its
    own last -- the last of them is kept."""
    body = json.loads(answer)
    pairs = []
    for key, value in body["entities"][0].items():
        if key == "content":
            pairs.append((key, OTHER_WORDS))
        pairs.append((key, value))
    body["entities"][0] = Repeated(pairs)
    return jtext(body)


LOSS_OF = {
    "foreign_key": (with_a_foreign_key, [("foreign_key", "reasoning", None, (), REASONING)]),
    "list_extra": (with_words_after, [("list_extra", None, 1, (), WORDS_AFTER)]),
    "duplicate_key": (
        with_a_repeated_key,
        [("duplicate_key", "entities", None, ("entities[0].content",), OTHER_WORDS)],
    ),
}
LOSS = LOSS_OF["foreign_key"][1]


def lossy(request) -> str:
    """The honest answer with a loss."""
    return with_a_foreign_key(honest(request))


def patching(request) -> str:
    """The honest answer, but anna's card patched with words the card does not have."""
    body = json.loads(honest(request))
    body["entities"][0]["content"] = {
        "blocks": [{"search": "words the card does not have", "replace": "new words"}]
    }
    return json.dumps(body)


def patching_lossy(request) -> str:
    return with_a_foreign_key(patching(request))


def second_extraction(*answers) -> Door:
    """A door that answers the first extraction honestly and the next ones as given, the last
    of them for ever after."""
    asked: list = []

    def answer(request):
        asked.append(request)
        if len(asked) == 1:
            return honest(request)
        return answers[min(len(asked) - 2, len(answers) - 1)](request)

    return Door(extraction=answer)


@pytest.fixture
def stands(monkeypatch, tmp_path):
    """Stands of the test's own, each in its own folder with its own config."""

    def make(door: Door, place: str = "stand") -> MemoryStand:
        where = tmp_path / place
        where.mkdir()
        return MemoryStand(monkeypatch, where, door=door)

    yield make
    OpenVikingConfigSingleton.reset_instance()


@pytest.fixture
def no_waiting(monkeypatch):
    """The pauses between the quick repeats pass at once for a stand without a session."""
    real_sleep = asyncio.sleep

    async def no_time(_seconds, *_args, **_kwargs):
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", no_time)


@pytest.fixture
def loops(monkeypatch):
    """Every extract loop run, in the order the runs began, and what each run that returned
    gave back, dumped as it was returned (the compressor stamps its ids and time into the
    operations afterwards). The wrapper only writes down: the run is the real one."""
    seen = SimpleNamespace(runs=[], operations=[])
    run = ExtractLoop.run

    async def written_down(self):
        seen.runs.append(self)
        operations, tools_used = await run(self)
        seen.operations.append(operations.model_dump())
        return operations, tools_used

    monkeypatch.setattr(ExtractLoop, "run", written_down)
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", list(LOSS_OF))
async def test_the_loop_keeps_the_loss_of_its_final_answer(stands, loops, no_waiting, shape):
    spoil, loss = LOSS_OF[shape]
    clean = stands(Door(), "clean")
    await clean.extract([remember(1, "anna"), assistant(1)])
    await clean.close()
    spoiled = stands(Door(extraction=lambda request: spoil(honest(request))), "spoiled")
    await spoiled.extract([remember(1, "anna"), assistant(1)])
    await spoiled.close()

    # The loop does not ask again for it: one request a run, the same operations, the same
    # memory. The compressor asks again (step Ш4), a new loop each time.
    assert [request.kind for request in spoiled.door.requests] == [EXTRACTION] * ATTEMPTS
    assert placed(spoiled.storage) == placed(clean.storage) == [ANNA]
    of_clean, *of_spoiled = loops.operations
    assert of_spoiled == [of_clean] * ATTEMPTS
    loop_of_clean, *loops_of_spoiled = loops.runs
    assert [brief(loop.dropped_of_final_answer) for loop in loops_of_spoiled] == [loss] * ATTEMPTS
    assert loop_of_clean.dropped_of_final_answer == []


@pytest.mark.asyncio
@pytest.mark.parametrize("loss_in", ["replaced", "final"])
async def test_an_answer_replaced_after_a_file_was_read_for_the_model_is_not_the_final(
    stands, loops, no_waiting, loss_in
):
    answers = (lossy, honest) if loss_in == "replaced" else (honest, lossy)
    stand = stands(second_extraction(*answers))
    await stand.extract([remember(1, "anna"), assistant(1)])
    stand.storage.hidden_from_search.add(ANNA)
    await stand.extract([remember(2, "anna"), assistant(2)], archive_index=2)
    await stand.close()

    # The first run of the second extraction; a final answer with a loss is asked again after
    # it (step Ш4).
    _first, replaced, final = stand.door.requests[:3]
    assert READ_FOR_THE_MODEL not in replaced.text and READ_FOR_THE_MODEL in final.text
    assert placed(stand.storage) == [ANNA]
    expected = [] if loss_in == "replaced" else LOSS
    assert brief(loops.runs[1].dropped_of_final_answer) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("loss_in", ["replaced", "final"])
async def test_an_answer_replaced_to_mend_a_patch_is_not_the_final(
    stands, loops, no_waiting, loss_in
):
    answers = (patching_lossy, honest) if loss_in == "replaced" else (patching, lossy)
    stand = stands(second_extraction(*answers))
    await stand.extract([remember(1, "anna"), assistant(1)])
    await stand.extract([remember(2, "anna"), assistant(2)], archive_index=2)
    await stand.close()

    # The first run of the second extraction, as in the test above.
    _first, replaced, final = stand.door.requests[:3]
    assert MEND_THE_PATCH not in replaced.text and MEND_THE_PATCH in final.text
    assert placed(stand.storage) == [ANNA]
    expected = [] if loss_in == "replaced" else LOSS
    assert brief(loops.runs[1].dropped_of_final_answer) == expected


@pytest.mark.asyncio
async def test_an_answer_that_cannot_be_read_is_unusable_as_before_and_tells_no_loss(stands, loops):
    stand = stands(Door(extraction=lambda request: GARBAGE))
    with pytest.raises(UnusableAnswer):
        await stand.extract([remember(1, "anna"), assistant(1)])
    await stand.close()

    # Three rounds and one more for the format, as before.
    assert [request.kind for request in stand.door.requests] == [EXTRACTION] * 4
    assert loops.runs[-1].dropped_of_final_answer == []


@pytest.mark.asyncio
async def test_a_lossy_answer_replaced_by_ones_that_cannot_be_read_leaves_no_loss(stands, loops):
    # The lossy answer writes to a file the model has not read: the loop reads it and asks
    # again; every answer after that cannot be read. The final answer is none of them.
    stand = stands(second_extraction(lossy, lambda request: GARBAGE))
    await stand.extract([remember(1, "anna"), assistant(1)])
    stand.storage.hidden_from_search.add(ANNA)
    with pytest.raises(UnusableAnswer):
        await stand.extract([remember(2, "anna"), assistant(2)], archive_index=2)
    await stand.close()

    assert [request.kind for request in stand.door.requests] == [EXTRACTION] * 5
    assert READ_FOR_THE_MODEL in stand.door.requests[2].text
    assert loops.runs[-1].dropped_of_final_answer == []


@pytest.fixture
def upstream_loops(monkeypatch):
    """The extraction's loop made as upstream makes its loops: without `unusable_answer_as`.
    What each holds before its run is written down."""
    before_run: list = []
    make = SessionCompressorV3._get_or_create_react

    def upstreams(self, *args, **kwargs):
        loop = make(self, *args, **kwargs)
        loop.unusable_answer_as = None
        before_run.append(getattr(loop, "dropped_of_final_answer", "no such attribute"))
        return loop

    monkeypatch.setattr(SessionCompressorV3, "_get_or_create_react", upstreams)
    return before_run


@pytest.mark.asyncio
async def test_upstreams_loop_keeps_the_loss_and_asks_as_often_as_before(
    stands, loops, upstream_loops, no_waiting
):
    stand = stands(Door(extraction=lossy))
    await stand.extract([remember(1, "anna"), assistant(1)])
    await stand.close()

    # The loop asks once a run, as before. The compressor asks the extraction again for the
    # loss (step Ш4), whatever way its loop is made.
    assert [request.kind for request in stand.door.requests] == [EXTRACTION] * ATTEMPTS
    assert placed(stand.storage) == [ANNA]
    assert upstream_loops == [[]] * ATTEMPTS
    assert [brief(loop.dropped_of_final_answer) for loop in loops.runs] == [LOSS] * ATTEMPTS


@pytest.mark.asyncio
async def test_upstreams_loop_takes_an_answer_it_cannot_read_for_none_as_before(
    stands, loops, upstream_loops
):
    stand = stands(Door(extraction=lambda request: GARBAGE))
    await stand.extract([remember(1, "anna"), assistant(1)])
    await stand.close()

    assert [request.kind for request in stand.door.requests] == [EXTRACTION] * 4
    assert stand.storage.memories() == []
    (operations,) = loops.operations
    assert operations["upsert_operations"] == [] and len(operations["errors"]) == 1
    assert upstream_loops == [[]]
    assert loops.runs[-1].dropped_of_final_answer == []


@pytest.mark.asyncio
async def test_a_second_run_of_the_same_loop_keeps_no_loss_of_the_first(stands, loops, no_waiting):
    stand = stands(Door(extraction=lossy))
    await stand.extract([remember(1, "anna"), assistant(1)])
    # The compressor's own runs: a new loop for each (step Ш4); the last one is run again.
    assert len(loops.runs) == ATTEMPTS
    loop = loops.runs[-1]
    assert brief(loop.dropped_of_final_answer) == LOSS

    stand.door.extraction = lambda request: GARBAGE
    with pytest.raises(UnusableAnswer):
        await loop.run()
    await stand.close()

    assert [request.kind for request in stand.door.requests] == [EXTRACTION] * (ATTEMPTS + 4)
    assert loop.dropped_of_final_answer == []


@pytest.mark.asyncio
async def test_the_merge_loop_keeps_the_loss_of_its_answer(stands, loops, no_waiting):
    stand = stands(Door(merge=lossy))
    await stand.extract([remember(1, "anna", "bob"), assistant(1)])
    await stand.close()

    # The loop of the merge does not ask again for it: one request a run. The merge is asked
    # again (step Ш5), a new loop each time; the extraction is not.
    assert [request.kind for request in stand.door.requests] == [EXTRACTION] + [MERGE] * ATTEMPTS
    assert placed(stand.storage) == [ANNA, BOB]
    extraction, *merges = loops.runs
    assert [merge.unusable_answer_as for merge in merges] == ["memory merge"] * ATTEMPTS
    assert extraction.dropped_of_final_answer == []
    assert [brief(merge.dropped_of_final_answer) for merge in merges] == [LOSS] * ATTEMPTS


# ---- step Ш3: a loss laid aside, through the updater, under its lock ----

USER_ROOT = "viking://user/default/memories"
SHAPE_FILE = re.compile(r"^memory_(extraction|merge)_answer_[0-9a-f]{16}\.md$")
SOURCE = {
    "archive_uri": archive(1),
    "session_id": "s1",
    "message_ids": ["u1", "a1"],
    "extraction_id": "ex1",
    "trace_id": "tr1",
}
FROM_WHERE = f"Откуда: архив {archive(1)}; сессия s1; сообщения u1…a1 (2)."


def answer_shape():
    """The module of step Ш3, imported where it is used: the tests of Ш1 and Ш2 do not need it."""
    from openviking.session.memory import piqnyx_answer_shape

    return piqnyx_answer_shape


@pytest.fixture
def laying(monkeypatch, tmp_path):
    """The stand's storage and the index of the tests of the folder (stage 9), under a real
    updater with that index, as the compressor gets one."""
    from test_piqnyx_unclassified import IndexStand

    index = IndexStand()
    stand = MemoryStand(monkeypatch, tmp_path, door=Door(), vikingdb=index)
    yield SimpleNamespace(
        stand=stand,
        storage=stand.storage,
        index=index,
        updater=StreamingMemoryUpdater(vikingdb=index),
    )
    OpenVikingConfigSingleton.reset_instance()


def the_only_loss(answer: str, model_and_fields=FULL):
    result, dropped = parse(answer, model_and_fields)
    assert result[1] is None and len(dropped) == 1, brief(dropped)
    return dropped[0]


async def lay(laying, part, *, way: Optional[str] = None, no_place=None, peer_id=None):
    shape = answer_shape()
    item = shape.unclassified_of_loss(
        part,
        way=way or shape.EXTRACTION,
        attempts=4,
        memory_root=USER_ROOT,
        peer_id=peer_id,
        no_place=no_place,
        **SOURCE,
    )
    [uri] = await laying.updater.lay_unclassified([item], ctx=laying.stand.ctx)
    return uri, MemoryFileUtils.read(laying.storage.files[uri], uri=uri)


def as_laid(value) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


FACTS = [{"text": "Вит живёт в Берлине"}]
NO_PAGE = {"category": "people", "name": "Эва", "content": "помощница"}
NOTED = dict(ENT2, note="важная деталь")
NOTED_TWICE = dict(ENT2, note="важная деталь", why="сказал сам")
DELETE = {"delete_page_id": 4, "replacement_page_id": None}

# kind -> (answer, model, what the parse threw away in the words of the mark, the piece as laid)
LAID_OF = {
    "list_extra": (  # Ш9: an object after the first would be merged in; words are not
        d([{"entities": [ENT]}, "Вит любит зелёный чай"]),
        FULL,
        "лишний объект списка №2",
        "Вит любит зелёный чай",
    ),
    "duplicate_key": (  # Ш9
        jtext({"entities": [Repeated([*ENT.items(), ("content", "любит кофе")])]}),
        FULL,
        "иное значение повторённого ключа «entities[0].content»",
        "любит чай",
    ),
    "duplicate_key of an object of a list": (  # Ш9
        d([{"entities": ENT}, {"entities": ENT2}]),
        FULL,
        "иное значение повторённого ключа «entities» из объекта списка №2",
        ENT2,
    ),
    "foreign_key": (
        d({"entities": [ENT], "facts": FACTS}),
        FULL,
        "ключ «facts» вне схемы",
        {"facts": FACTS},
    ),
    "invalid_item": (
        d({"entities": [ENT, NO_PAGE]}),
        FULL,
        "негодный элемент entities[1]",
        NO_PAGE,
    ),
    "invalid_field": (
        d({"entities": 5, "preferences": [PREF]}),
        FULL,
        "негодное поле entities",
        {"entities": 5},
    ),
    "item_foreign_key": (
        d({"entities": [NOTED]}),
        FULL,
        "ключ вне схемы в элементе entities[0]: note",
        NOTED,
    ),
    "item_foreign_keys": (
        d({"entities": [ENT, NOTED_TWICE]}),
        FULL,
        "ключи вне схемы в элементе entities[1]: note, why",
        NOTED_TWICE,
    ),
}

# A loss in `delete_ids` is a record of a delete: no fact in it, kept out of the index.
DELETE_OF = {
    "invalid_item": (
        d({"entities": [ENT], "delete_ids": [{"page": 3}, DELETE]}),
        FULL,
        "негодный элемент delete_ids[0]",
        {"page": 3},
    ),
    "item_foreign_key": (
        d({"entities": [ENT], "delete_ids": [dict(DELETE, reason="дубль")]}),
        FULL,
        "ключ вне схемы в элементе delete_ids[0]: reason",
        dict(DELETE, reason="дубль"),
    ),
    "invalid_field": (
        d({"entities": [ENT], "delete_ids": 5}),
        FULL,
        "негодное поле delete_ids",
        {"delete_ids": 5},
    ),
    "foreign_key": (
        d({"events": [], "delete_ids": [DELETE]}),
        EVENTS_ONLY,
        "ключ «delete_ids» вне схемы",
        {"delete_ids": [DELETE]},
    ),
    "duplicate_key": (  # Ш9
        jtext(
            {
                "entities": [ENT],
                "delete_ids": [Repeated([("delete_page_id", 3), *DELETE.items()])],
            }
        ),
        FULL,
        "иное значение повторённого ключа «delete_ids[0].delete_page_id»",
        3,
    ),
}


def the_details(part, **more) -> dict:
    return {
        "loss": part.kind,
        "field": part.field,
        "index": part.index,
        "keys": list(part.keys),
        "error": part.error,
        "attempts": 4,
        "extraction_id": "ex1",
        "trace_id": "tr1",
        "peer_id": None,
        **more,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(LAID_OF))
async def test_every_loss_is_laid_aside_as_it_was_sent_under_its_mark(laying, case):
    answer, model, words, piece = LAID_OF[case]
    part = the_only_loss(answer, model)
    uri, file = await lay(laying, part)

    folder, name = uri.rsplit("/", 1)
    assert folder == f"{USER_ROOT}/unclassified" and SHAPE_FILE.match(name)
    assert name.startswith("memory_extraction_answer_")
    # The body: the mark, an empty line, the piece as the model sent it.
    assert file.content == (
        "Неразобранное. Шаг: вытаскивание памяти. Что не удалось: разбор ответа модели "
        f"выбросил {words}; попыток: 4.\n{FROM_WHERE}\n\n{as_laid(piece)}"
    )
    mark = file.extra_fields["unclassified"]
    assert mark["kind"] == "memory_extraction_answer"
    assert mark["step"] == "вытаскивание памяти"
    assert mark["why"] == f"разбор ответа модели выбросил {words}; попыток: 4"
    assert (mark["archive_uri"], mark["session_id"], mark["message_ids"]) == (
        archive(1),
        "s1",
        ["u1", "a1"],
    )
    # Where it was going is not known: nothing of it is said.
    assert mark["intended"] == {"memory_type": None, "uri": None, "action": "write", "fields": {}}
    assert mark["details"] == the_details(part)
    # Found by the search by the piece alone.
    from test_piqnyx_unclassified import _index_texts

    assert _index_texts(laying.index, uri) == (as_laid(piece),) * 3


def test_the_piece_of_a_foreign_key_is_laid_in_the_very_words_sent():
    # Not through the same json.dumps alone: the text a reader sees, written out.
    part = the_only_loss('{"entities": [], "facts": [{"text": "Вит живёт в Берлине", "n": 1}]}')
    item = answer_shape().unclassified_of_loss(
        part, way=answer_shape().EXTRACTION, attempts=4, memory_root=USER_ROOT
    )
    assert item.content == (
        '{\n  "facts": [\n    {\n      "text": "Вит живёт в Берлине",\n      "n": 1\n    }\n  ]\n}'
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(DELETE_OF))
async def test_a_loss_in_the_deletes_is_a_record_out_of_the_index(laying, case):
    answer, model, words, piece = DELETE_OF[case]
    part = the_only_loss(answer, model)
    assert part.field == "delete_ids"
    uri, file = await lay(laying, part)

    assert file.content == (
        "Неразобранное. Шаг: вытаскивание памяти. Что не удалось: разбор ответа модели "
        f"выбросил {words}; попыток: 4.\n{FROM_WHERE}\n\n{as_laid(piece)}"
    )
    mark = file.extra_fields["unclassified"]
    assert mark["intended"] == {"memory_type": None, "uri": None, "action": "delete", "fields": {}}
    assert mark["details"] == the_details(part)
    assert [key for key in laying.index.records if key[0] == uri] == []


@pytest.mark.asyncio
async def test_a_loss_of_the_merge_is_laid_aside_as_the_merge_s(laying):
    # Ш9: words after the object (an object after it would be merged in).
    second = "Эва -- помощница"
    part = the_only_loss(d([{"entities": [ENT]}, second]), MERGE_ENTITIES)
    shape = answer_shape()
    uri, file = await lay(laying, part, way=shape.MERGE, peer_id="main")

    assert uri.rsplit("/", 1)[-1].startswith("memory_merge_answer_")
    assert file.content == (
        "Неразобранное. Шаг: слияние памяти. Что не удалось: разбор ответа модели выбросил "
        f"лишний объект списка №2; попыток: 4.\n{FROM_WHERE}\n\n{as_laid(second)}"
    )
    mark = file.extra_fields["unclassified"]
    assert (mark["kind"], mark["step"]) == ("memory_merge_answer", "слияние памяти")
    assert mark["details"] == the_details(part, peer_id="main")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "named, words",
    [
        ("bob", "модель указала собеседника «bob»"),
        (None, "модель собеседника не указала"),
        ("", "модель собеседника не указала"),
    ],
)
async def test_a_loss_with_no_place_says_whom_the_model_named(laying, named, words):
    # Fork Г: the rule of isolation found no place; the loss lies in the user's own memory,
    # and its mark says so.
    shape = answer_shape()
    part = the_only_loss(d({"entities": [ENT], "facts": FACTS}))
    uri, file = await lay(laying, part, no_place=shape.NoPlace(named))

    why = (
        "разбор ответа модели выбросил ключ «facts» вне схемы; место в памяти не "
        f"определилось: {words}; попыток: 4"
    )
    assert file.content == (
        f"Неразобранное. Шаг: вытаскивание памяти. Что не удалось: {why}.\n{FROM_WHERE}\n\n"
        f"{as_laid({'facts': FACTS})}"
    )
    mark = file.extra_fields["unclassified"]
    assert mark["why"] == why
    assert mark["details"] == the_details(part, place="not determined", named_peer=named)


def test_a_way_not_known_is_refused():
    shape = answer_shape()
    part = the_only_loss(d({"entities": [ENT], "facts": FACTS}))
    with pytest.raises(KeyError):
        shape.unclassified_of_loss(part, way="other", attempts=4, memory_root=USER_ROOT)
    with pytest.raises(KeyError):
        shape.LossyAnswer("other", None, [part])


def test_a_loss_of_a_kind_not_known_is_refused_not_misnamed():
    # A kind the parse may learn later is not laid under the words of another.
    from openviking.session.memory.utils.json_parser import DroppedPart

    shape = answer_shape()
    with pytest.raises(ValueError, match="kind not known"):
        shape.unclassified_of_loss(
            DroppedPart("new_kind", {"x": 1}, field="x"),
            way=shape.EXTRACTION,
            attempts=4,
            memory_root=USER_ROOT,
        )


# ---- the lossy answer: a mark for the ready repeats ----

DOOR_WORDS = "timeout 429 500 400 403 413 quota limit moderation forbidden"


def test_a_lossy_answer_carries_the_result_and_the_losses_in_our_words_alone():
    shape = answer_shape()
    # The model's words that the step would read as the door's trouble, in the losses.
    # Ш9: words after the object, not an object (it would be merged in).
    result, dropped = parse(d([{"entities": [ENT], DOOR_WORDS: DOOR_WORDS}, DOOR_WORDS]))
    assert sorted(part.kind for part in dropped) == ["foreign_key", "list_extra"]
    error = shape.LossyAnswer(shape.EXTRACTION, result[0], dropped)

    assert isinstance(error, Exception) and not isinstance(error, UnusableAnswer)
    assert error.way == shape.EXTRACTION and error.result is result[0]
    assert error.dropped == dropped and error.dropped is not dropped
    assert str(error) == (
        "memory extraction: the model's answer was read, and the parse left parts of it out "
        "(foreign_key, list_extra)"
    )
    assert not re.search(r"\d", str(error))
    # Never the door's trouble, never a refusal of the content: were it ever to get up to the
    # step, it would go up as our own error.
    assert curable(error) is None
    assert refused_for_its_content(error) is False
    merge = shape.LossyAnswer(shape.MERGE, result[0], dropped)
    assert str(merge).startswith("memory merge: the model's answer was read, and the parse")


def test_a_copy_of_a_lossy_answer_keeps_what_it_carries():
    shape = answer_shape()
    part = the_only_loss(d({"entities": [ENT], "facts": FACTS}))
    error = shape.LossyAnswer(shape.MERGE, {"entities": [ENT]}, [part])
    again = copy.copy(error)
    assert type(again) is shape.LossyAnswer and str(again) == str(error)
    assert (again.way, again.result, again.dropped) == (error.way, error.result, error.dropped)


@pytest.mark.asyncio
async def test_the_ready_repeats_ask_a_lossy_answer_again_and_the_last_decides():
    shape = answer_shape()
    part = the_only_loss(d({"entities": [ENT], "facts": FACTS}))
    asked: list = []

    async def ask():
        asked.append(len(asked) + 1)
        raise shape.LossyAnswer(shape.MERGE, len(asked), [part])

    with pytest.raises(shape.LossyAnswer) as caught:
        await retry_async(
            ask,
            max_retries=3,
            base_delay=0,
            max_delay=0,
            is_retryable=lambda error: isinstance(error, shape.LossyAnswer),
        )
    assert asked == [1, 2, 3, 4] and caught.value.result == 4


# ---- the lock: what is laid aside goes in one queue with the writes of memory ----


def items(*texts: str) -> list:
    from openviking.session.memory.piqnyx_unclassified import Unclassified

    return [
        Unclassified(
            content=text, kind="memory_extraction_answer", step="s", why="w", memory_root=USER_ROOT
        )
        for text in texts
    ]


@pytest.mark.asyncio
async def test_laying_aside_waits_while_the_memory_is_written(laying):
    updater = laying.updater
    await updater._apply_lock.acquire()
    task = asyncio.create_task(updater.lay_unclassified(items("anna"), ctx=laying.stand.ctx))
    for _ in range(20):
        await asyncio.sleep(0)
    assert not task.done()
    assert [key for key in laying.storage.files if "/unclassified/" in key] == []
    updater._apply_lock.release()
    [uri] = await task
    assert _content_after_mark(laying.storage, uri) == "anna"


def _content_after_mark(storage, uri: str) -> str:
    return MemoryFileUtils.read(storage.files[uri], uri=uri).content.split("\n\n", 1)[1]


@pytest.mark.asyncio
async def test_two_layings_at_once_do_not_cross(laying, monkeypatch):
    # Every call of the storage gives way once, as a real one does on its road: without the
    # lock, the two layings would both find no folder and make it twice, writes interleaved.
    storage = laying.storage
    calls: list = []

    def giving_way(name):
        real = getattr(storage, name)

        async def call(uri, *args, **kwargs):
            calls.append((name, uri.rsplit("/", 1)[-1]))
            await asyncio.sleep(0)
            return await real(uri, *args, **kwargs)

        return call

    for name in ("exists", "write_context", "write_file"):
        monkeypatch.setattr(storage, name, giving_way(name))
    laying.updater.vikingdb = None
    first, second = await asyncio.gather(
        laying.updater.lay_unclassified(items("anna"), ctx=laying.stand.ctx),
        laying.updater.lay_unclassified(items("boris"), ctx=laying.stand.ctx),
    )

    assert calls == [
        ("exists", ".abstract.md"),
        ("write_context", "unclassified"),
        ("write_file", first[0].rsplit("/", 1)[-1]),
        ("exists", ".abstract.md"),
        ("write_file", second[0].rsplit("/", 1)[-1]),
    ]
    assert _content_after_mark(storage, first[0]) == "anna"
    assert _content_after_mark(storage, second[0]) == "boris"


@pytest.mark.asyncio
async def test_the_merge_that_gave_up_lays_its_patches_aside_through_the_updater(
    stands, monkeypatch
):
    # Stage 9's laying aside goes through the same method, so under the same lock: the folder
    # is written by one road only.
    real_sleep = asyncio.sleep

    async def no_time(_seconds, *_args, **_kwargs):
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", no_time)
    through: list = []
    method = StreamingMemoryUpdater.lay_unclassified

    async def written_down(self, laid, *, ctx):
        uris = await method(self, laid, ctx=ctx)
        through.append(uris)
        return uris

    monkeypatch.setattr(StreamingMemoryUpdater, "lay_unclassified", written_down)
    locked: list = []
    put = streaming_module.put_unclassified

    async def under_the_lock(*args, **kwargs):
        [updater] = streaming_module._streaming_memory_updater_registry.values()
        locked.append(updater._apply_lock.locked())
        return await put(*args, **kwargs)

    monkeypatch.setattr(streaming_module, "put_unclassified", under_the_lock)
    stand = stands(Door(merge=lambda request: GARBAGE))
    await stand.compressor.extract_long_term_memories(
        messages=[remember(1, "anna", "bob"), assistant(1)],
        ctx=stand.ctx,
        session_id="s1",
        archive_uri=f"{archive(1)}/manual_extract",
        allowed_memory_types={"entities"},
        agent_evolution_enabled=False,
    )
    await stand.close()

    laid = sorted(uri for uri in stand.storage.memories() if "/unclassified/" in uri)
    assert len(laid) == 2
    assert [sorted(uris) for uris in through] == [laid]
    assert locked == [True]


# ---- step Ш4: the extraction asked again for a loss; what the last answer loses is laid aside ----

PEER_ROOT = "viking://user/default/peers/main/memories"
PEER_ANNA = f"{PEER_ROOT}/entities/person/anna.md"
EXTRACTION_ID = re.compile(r"^[0-9a-f]{32}$")
SHAPE_LINE = "[v3_patch_merge] memory extraction"
# A loop asks an answer that cannot be read four times: three rounds and one more for the format.
ASKS_OF_A_LOOP = 4


def attempt_line(number: int, kinds: str = "foreign_key", count: int = 1) -> tuple:
    return (
        "WARNING",
        f"{SHAPE_LINE}, attempt {number} of {ATTEMPTS}: the parse left {count} part(s) of the "
        f"model's answer out ({kinds})",
    )


def laid_line(uris: List[str], count: int = 1) -> tuple:
    return (
        "WARNING",
        f"{SHAPE_LINE}: after {ATTEMPTS} attempts the parse still left {count} part(s) of the "
        f"answer out; laid in unclassified: {uris}",
    )


class EventsStand(SessionStand):
    POLICY = {"memory_types": ["entities", "events"], "working_memory": {"enabled": False}}


@pytest.fixture
def sessions(monkeypatch, tmp_path):
    """A session stand of the test's own, with its own config."""

    def make(door: Door, kind=SessionStand, **more) -> SessionStand:
        return kind(monkeypatch, tmp_path, door=door, **more)

    yield make
    OpenVikingConfigSingleton.reset_instance()


@pytest.fixture
def journal(monkeypatch):
    """The warnings the compressor writes to its log, as written. Its logger is wrapped, not
    given a handler: reading the config sets the package's loggers anew and drops handlers."""
    from openviking.session import compressor_v3

    lines: list = []
    real = compressor_v3.logger

    class Written:
        def __getattr__(self, name):
            return getattr(real, name)

        def warning(self, message, *args, **kwargs):
            lines.append(("WARNING", message % args))
            return real.warning(message, *args, **kwargs)

    monkeypatch.setattr(compressor_v3, "logger", Written())
    return lines


def shape_lines(journal: list) -> list:
    return [line for line in journal if line[1].startswith(SHAPE_LINE)]


def laid_in(storage, root: str = USER_ROOT) -> dict:
    """The files of the folder «unclassified» under one memory root, read as memory files."""
    prefix = f"{root}/unclassified/"
    return {
        uri: MemoryFileUtils.read(text, uri=uri)
        for uri, text in sorted(storage.files.items())
        if uri.startswith(prefix) and not uri.rsplit("/", 1)[-1].startswith(".")
    }


def everything_laid(storage) -> List[str]:
    """Every file of every folder «unclassified», without the folders' descriptions."""
    return [uri for uri in storage.memories() if "/unclassified/" in uri]


def diff_adds(storage, archive_uri: str) -> list:
    adds = json.loads(storage.files[f"{archive_uri}/memory_diff.json"])["operations"]["adds"]
    return sorted((add["uri"], add["memory_type"]) for add in adds)


def done_ids(stand: SessionStand):
    done = stand.storage.marker(archive(1), ".done")
    return None if done is None else done["completed_memory_steps"].get("long_term")


def refused(stand: SessionStand):
    return (stand.storage.marker(archive(1), ".meta.json") or {}).get("refused_messages") or []


def kinds(stand) -> List[str]:
    return [request.kind for request in stand.door.requests]


def by_script(*answers):
    """A door that answers the extraction as given, one by one, and honestly after them."""
    left = list(answers)

    def answer(request):
        return left.pop(0)(request) if left else honest(request)

    return answer


def garbage(request) -> str:
    return GARBAGE


@pytest.mark.asyncio
async def test_an_answer_that_always_loses_is_asked_four_times_and_the_loss_is_laid_aside(
    sessions, journal
):
    stand = sessions(Door(extraction=lossy))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.close()

    # The main run and three more, a request each; the last answer decides.
    assert kinds(stand) == [EXTRACTION] * ATTEMPTS
    assert placed(stand.storage) == [ANNA]
    [(uri, file)] = laid_in(stand.storage).items()
    assert everything_laid(stand.storage) == [uri]
    assert SHAPE_FILE.match(uri.rsplit("/", 1)[-1])
    why = "разбор ответа модели выбросил ключ «reasoning» вне схемы; попыток: 4"
    assert file.content == (
        f"Неразобранное. Шаг: вытаскивание памяти. Что не удалось: {why}.\n{FROM_WHERE}\n\n"
        f"{as_laid({'reasoning': REASONING})}"
    )
    mark = file.extra_fields["unclassified"]
    assert (mark["kind"], mark["why"]) == ("memory_extraction_answer", why)
    assert (mark["archive_uri"], mark["session_id"], mark["message_ids"]) == (
        archive(1),
        "s1",
        ["u1", "a1"],
    )
    details = mark["details"]
    assert (details["loss"], details["field"], details["attempts"], details["peer_id"]) == (
        "foreign_key",
        "reasoning",
        ATTEMPTS,
        None,
    )
    assert EXTRACTION_ID.match(details["extraction_id"]) and "trace_id" in details
    assert "place" not in details
    # The archive is told of the file as of anything written.
    assert diff_adds(stand.storage, archive(1)) == [(ANNA, "entities"), (uri, "unclassified")]
    assert done_ids(stand) == ["a1", "u1"]
    assert refused(stand) == []
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
    assert shape_lines(journal) == [attempt_line(n) for n in range(1, ATTEMPTS + 1)] + [
        laid_line([uri])
    ]


@pytest.mark.asyncio
async def test_an_answer_that_loses_once_is_asked_again_and_nothing_is_laid_aside(
    sessions, journal
):
    stand = sessions(Door(extraction=by_script(lossy)))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] * 2
    assert placed(stand.storage) == [ANNA]
    assert everything_laid(stand.storage) == []
    assert diff_adds(stand.storage, archive(1)) == [(ANNA, "entities")]
    assert done_ids(stand) == ["a1", "u1"]
    assert refused(stand) == []
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
    assert shape_lines(journal) == [attempt_line(1)]


@pytest.mark.asyncio
async def test_a_clean_answer_is_asked_once(sessions, journal):
    stand = sessions(Door())
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION]
    assert placed(stand.storage) == [ANNA]
    assert everything_laid(stand.storage) == []
    assert diff_adds(stand.storage, archive(1)) == [(ANNA, "entities")]
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
    assert shape_lines(journal) == []


def with_the_bookkeeping(answer: str, memory_type: Any = "entities") -> str:
    """The same answer, every item carrying the bookkeeping fields our code shows the model of
    every memory (step Ш7): `memory_type` (as given) and `version`."""
    body = json.loads(answer)
    for item in body["entities"]:
        item["memory_type"] = memory_type
        item["version"] = 1
    return json.dumps(body)


def served(request) -> str:
    """The honest answer, its items repeating the bookkeeping of their own list."""
    return with_the_bookkeeping(honest(request))


def served_wrong(request) -> str:
    """The honest answer, its items naming another kind of memory."""
    return with_the_bookkeeping(honest(request), "events")


@pytest.mark.asyncio
async def test_an_answer_repeating_the_bookkeeping_of_its_list_is_asked_once(sessions, journal):
    stand = sessions(Door(extraction=served))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION]
    assert placed(stand.storage) == [ANNA]
    assert everything_laid(stand.storage) == []
    assert diff_adds(stand.storage, archive(1)) == [(ANNA, "entities")]
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
    assert shape_lines(journal) == []


@pytest.mark.asyncio
async def test_an_answer_naming_another_kind_in_an_item_is_asked_again(sessions, journal):
    stand = sessions(Door(extraction=by_script(served_wrong)))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] * 2
    assert placed(stand.storage) == [ANNA]
    assert everything_laid(stand.storage) == []
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
    assert shape_lines(journal) == [attempt_line(1, "item_foreign_key")]


@pytest.mark.asyncio
async def test_an_event_is_written_once_however_often_the_extraction_is_asked(sessions):
    # Events are written at once, in `submit`; the extraction is asked again before it, so the
    # event of the last answer is the one written, whatever name the model gave it each time.
    names = iter(["alpha", "beta", "gamma", "delta", "epsilon", "zeta"])

    def extraction(request):
        answer = json.loads(entities("anna"))
        answer["events"] = [
            {
                "page_id": 300,
                "event_name": f"meeting_{next(names)}",
                "goal": "meet",
                "summary": "anna was met.",
                "ranges": "0-1",
            }
        ]
        answer["reasoning"] = REASONING
        return json.dumps(answer)

    stand = sessions(Door(extraction=extraction), kind=EventsStand)
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] * ATTEMPTS
    events = [uri for uri in placed(stand.storage) if "/memories/events/" in uri]
    assert len(events) == 1 and events[0].endswith("/meeting_delta.md"), events
    assert ANNA in placed(stand.storage)
    assert len(everything_laid(stand.storage)) == 1
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED


def peer_message(i: int, text: str) -> Message:
    return Message(id=f"u{i}", role="user", parts=[TextPart(text)], peer_id="main")


ANNA_ITEM = json.loads(entities("anna"))["entities"][0]
# Of the peer, with a key the schema does not have.
NOTED_ANNA_OF_THE_PEER = dict(ANNA_ITEM, peer_id="main", note="anna is main's sister")
# Of the peer, with no `page_id`: not a valid item.
BORIS_OF_THE_PEER = {"category": "person", "name": "boris", "content": "# boris", "peer_id": "main"}

# kind -> (answer, what lies in the peer's memory, the piece laid aside)
PEER_LOSS = {
    "item_foreign_key": (
        {"entities": [NOTED_ANNA_OF_THE_PEER]},
        [PEER_ANNA],
        NOTED_ANNA_OF_THE_PEER,
    ),
    "invalid_item": ({"entities": [ANNA_ITEM, BORIS_OF_THE_PEER]}, [], BORIS_OF_THE_PEER),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(PEER_LOSS))
async def test_a_loss_of_an_item_of_the_peer_lies_in_the_peer_s_memory(sessions, case):
    answer, in_peers_memory, piece = PEER_LOSS[case]
    stand = sessions(Door(extraction=lambda request: json.dumps(answer)))
    await stand.run(1, [peer_message(1, "remember anna"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] * ATTEMPTS
    assert [uri for uri in placed(stand.storage) if uri.startswith(PEER_ROOT)] == in_peers_memory
    assert laid_in(stand.storage, USER_ROOT) == {}
    [(uri, file)] = laid_in(stand.storage, PEER_ROOT).items()
    assert file.content.split("\n\n", 1)[1] == as_laid(piece)
    details = file.extra_fields["unclassified"]["details"]
    assert (details["loss"], details["peer_id"]) == (case, "main")
    assert "place" not in details
    assert (uri, "unclassified") in diff_adds(stand.storage, archive(1))
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_a_loss_naming_a_peer_with_no_place_lies_in_the_user_s_memory_marked(sessions):
    # Fork Г: the model names a peer the session has no place for. The item is written to the
    # user's own memory without it; the loss lies there too, and its mark says whom the model
    # named and that the place was not found.
    item = dict(ANNA_ITEM, peer_id="stranger")
    stand = sessions(Door(extraction=lambda request: json.dumps({"entities": [item]})))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] * ATTEMPTS
    assert placed(stand.storage) == [ANNA]
    [(uri, file)] = laid_in(stand.storage).items()
    assert everything_laid(stand.storage) == [uri]
    why = (
        "разбор ответа модели выбросил ключ вне схемы в элементе entities[0]: peer_id; место в "
        "памяти не определилось: модель указала собеседника «stranger»; попыток: 4"
    )
    mark = file.extra_fields["unclassified"]
    assert mark["why"] == why
    assert file.content.split("\n\n", 1)[1] == as_laid(item)
    details = mark["details"]
    assert (details["place"], details["named_peer"], details["peer_id"]) == (
        "not determined",
        "stranger",
        None,
    )
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_the_manual_extraction_asks_again_and_lays_the_loss_aside_too(
    stands, no_waiting, journal
):
    # `POST /sessions/{id}/extract`: no step around, `strict_extract_errors` off. The same place.
    stand = stands(Door(extraction=lossy))
    where = f"{archive(1)}/manual_extract"
    outcome = await stand.compressor.extract_long_term_memories(
        messages=[remember(1, "anna"), assistant(1)],
        ctx=stand.ctx,
        session_id="s1",
        archive_uri=where,
        allowed_memory_types={"entities"},
        agent_evolution_enabled=False,
    )
    await stand.close()

    assert kinds(stand) == [EXTRACTION] * ATTEMPTS
    assert placed(stand.storage) == [ANNA]
    [uri] = everything_laid(stand.storage)
    assert uri.startswith(f"{USER_ROOT}/unclassified/")
    assert sorted(context.uri for context in outcome) == sorted([ANNA, uri])
    assert diff_adds(stand.storage, where) == [(ANNA, "entities"), (uri, "unclassified")]
    assert shape_lines(journal) == [attempt_line(n) for n in range(1, ATTEMPTS + 1)] + [
        laid_line([uri])
    ]


@pytest.mark.asyncio
async def test_a_loss_then_an_answer_that_cannot_be_read_goes_the_way_of_stage_8(sessions, journal):
    # The first answer loses a part; the second cannot be read at all. The last attempt decides
    # (fork Б): the extraction gives up at once with `UnusableAnswer`, the step repeats it, and
    # the repeat's clean answer is all that is written. The lossy answer is not kept anywhere.
    stand = sessions(Door(extraction=by_script(lossy, *[garbage] * ASKS_OF_A_LOOP)))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.close()

    # One request for the lossy answer, the loop's four for the one that cannot be read, one
    # for the step's repeat.
    assert len(stand.door.requests) == 1 + ASKS_OF_A_LOOP + 1
    assert placed(stand.storage) == [ANNA]
    assert everything_laid(stand.storage) == []
    assert done_ids(stand) == ["a1", "u1"]
    assert refused(stand) == []
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
    assert shape_lines(journal) == [attempt_line(1)]


# kind -> the answer in a session with a peer; the piece lost names no peer of its own
NO_PEER_OF_ITS_OWN = {
    "string_item": {"entities": [ANNA_ITEM, "boris is main's brother"]},
    "foreign_key": {
        "entities": [ANNA_ITEM],
        "facts": {"peer_id": "main", "text": "boris is main's brother"},
    },
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(NO_PEER_OF_ITS_OWN))
async def test_a_loss_that_is_no_item_lies_where_an_item_naming_no_peer_would(sessions, case):
    # A piece that is not an item -- a string in the list, the value of a key the schema does
    # not have -- names no peer, whatever it holds: it lies where an item that names none would,
    # in the user's own memory.
    answer = NO_PEER_OF_ITS_OWN[case]
    stand = sessions(Door(extraction=lambda request: json.dumps(answer)))
    await stand.run(1, [peer_message(1, "remember anna"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] * ATTEMPTS
    assert placed(stand.storage) == [ANNA]
    assert laid_in(stand.storage, PEER_ROOT) == {}
    [(uri, file)] = laid_in(stand.storage).items()
    details = file.extra_fields["unclassified"]["details"]
    assert details["peer_id"] is None and "place" not in details
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_two_equal_losses_make_one_file_told_once(sessions, journal):
    # Two pieces after the answer, equal: one file (its name goes by what it holds), and the
    # archive is told of it once. Ш9: words, not objects (objects would be merged in).
    extra = "boris is anna's brother"
    answer = [json.loads(entities("anna")), extra, extra]
    stand = sessions(Door(extraction=lambda request: json.dumps(answer)))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] * ATTEMPTS
    [uri] = everything_laid(stand.storage)
    assert diff_adds(stand.storage, archive(1)) == [(ANNA, "entities"), (uri, "unclassified")]
    assert shape_lines(journal) == [
        attempt_line(n, "list_extra", 2) for n in range(1, ATTEMPTS + 1)
    ] + [laid_line([uri], 2)]


@pytest.mark.asyncio
async def test_laying_aside_fails_before_anything_of_the_memory_is_written(
    stands, no_waiting, monkeypatch
):
    # The losses are laid before `submit`: if laying fails, nothing of the memory is written yet,
    # and the step's repeat of the extraction starts clean (no event written twice).
    async def broken(self, items, *, ctx):
        raise RuntimeError("the storage is gone")

    monkeypatch.setattr(StreamingMemoryUpdater, "lay_unclassified", broken)
    stand = stands(Door(extraction=lossy))
    with pytest.raises(RuntimeError, match="the storage is gone"):
        await stand.extract([remember(1, "anna"), assistant(1)])
    await stand.close()

    assert kinds(stand) == [EXTRACTION] * ATTEMPTS
    assert stand.storage.memories() == []


@pytest.mark.asyncio
async def test_a_loop_that_holds_no_list_of_losses_is_taken_for_losing_nothing(stands, monkeypatch):
    # A loop made elsewhere may hold something else under that name (a Mock, say): no loss.
    run = ExtractLoop.run

    async def holding_no_list(self):
        returned = await run(self)
        self.dropped_of_final_answer = Mock()
        return returned

    monkeypatch.setattr(ExtractLoop, "run", holding_no_list)
    stand = stands(Door())
    await stand.extract([remember(1, "anna"), assistant(1)])
    await stand.close()

    assert kinds(stand) == [EXTRACTION]
    assert placed(stand.storage) == [ANNA]
    assert everything_laid(stand.storage) == []


@pytest.mark.asyncio
async def test_each_attempt_starts_with_a_loop_of_its_own(sessions):
    # A run leaves state in its loop: an answer it could not read takes the tools away for the
    # rest of the run (`_disable_tools_for_iteration`, which `run` does not reset). The next
    # attempt is a new loop: its first request carries the tools again.
    # Tools are given when the files are not read for the model ahead.
    stand = sessions(Door(extraction=by_script(garbage, lossy)), eager_prefetch=False)
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.close()

    first, second, third = stand.door.requests
    assert first.tools and not second.tools
    assert third.tools == first.tools
    assert placed(stand.storage) == [ANNA]
    assert everything_laid(stand.storage) == []


# ---- step Ш5: the merge asked again for a loss; what its last answer loses is laid aside ----

MERGE_LINE = "[streaming_memory_updater] memory merge of entities"
# The line `retry_async` writes for a repeat of a merge answer that cannot be used (stage 9).
REPEAT_LINE = "memory merge of entities failed with retryable error"
EMPTY_MERGE = (
    "memory merge: the model's answer laid none of the patches, and they change the memory"
)
MERGE_ANSWER_FILE = re.compile(r"^memory_merge_answer_[0-9a-f]{16}\.md$")
# The file of a patch the merge that gave up laid aside whole (stage 9).
GIVEN_UP_FILE = re.compile(r"^memory_merge_[0-9a-f]{16}\.md$")
PEER_VERA = f"{PEER_ROOT}/entities/person/vera.md"
PEER_GLEB = f"{PEER_ROOT}/entities/person/gleb.md"


def merge_attempt_line(
    number: int, kinds: str = "foreign_key", peer: str = "self", count: int = 1
) -> tuple:
    return (
        "WARNING",
        f"{MERGE_LINE} (peer={peer}), attempt {number} of {ATTEMPTS}: the parse left {count} "
        f"part(s) of the model's answer out ({kinds})",
    )


def merge_laid_line(uris: List[str], peer: str = "self", count: int = 1) -> tuple:
    return (
        "WARNING",
        f"{MERGE_LINE} (peer={peer}): after {ATTEMPTS} attempts the parse still left {count} "
        f"part(s) of the answer out; laid in unclassified: {uris}",
    )


@pytest.fixture
def merge_journal(monkeypatch):
    """The warnings the updater writes to its log, as written (wrapped as `journal` is)."""
    lines: list = []
    real = streaming_module.logger

    class Written:
        def __getattr__(self, name):
            return getattr(real, name)

        def warning(self, message, *args, **kwargs):
            lines.append(("WARNING", message % args))
            return real.warning(message, *args, **kwargs)

    monkeypatch.setattr(streaming_module, "logger", Written())
    return lines


def merge_shape_lines(journal: list) -> list:
    return [line for line in journal if line[1].startswith(MERGE_LINE) and "the parse" in line[1]]


def repeat_lines(journal: list) -> list:
    """The repeat lines of `retry_async`, without the pause (it is drawn at random)."""
    return [
        line[1].rsplit("; retrying in ", 1)[0]
        for line in journal
        if line[1].startswith(REPEAT_LINE)
    ]


def merge_lossy_as_a_list(request) -> str:
    return with_words_after(honest(request))  # Ш9: an object after it would be merged in


def merge_with_a_repeated_key(request) -> str:
    return with_a_repeated_key(honest(request))


# kind -> (the merge's answer, what the parse threw away in the words of the mark, the piece)
MERGE_LOSS_OF = {
    "foreign_key": (lossy, "ключ «reasoning» вне схемы", {"reasoning": REASONING}),
    "list_extra": (merge_lossy_as_a_list, "лишний объект списка №2", WORDS_AFTER),
    "duplicate_key": (  # Ш9
        merge_with_a_repeated_key,
        "иное значение повторённого ключа «entities[0].content»",
        OTHER_WORDS,
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", list(MERGE_LOSS_OF))
async def test_a_merge_answer_that_always_loses_is_asked_four_times_and_the_loss_is_laid_aside(
    sessions, merge_journal, monkeypatch, kind
):
    answer, what, piece = MERGE_LOSS_OF[kind]
    # The merge's answer comes in the batch's own trace: the loss names that one.
    monkeypatch.setattr(streaming_module, "get_trace_id", lambda: "trace-of-the-batch")
    stand = sessions(Door(merge=answer))
    await stand.run(1, [remember(1, "anna", "bob"), assistant(1)], "t1")
    await stand.close()

    # One extraction, never repeated; the merge alone is asked again, its last answer decides:
    # what it read goes to the memory, what it lost to the folder «unclassified».
    assert kinds(stand) == [EXTRACTION] + [MERGE] * ATTEMPTS
    assert placed(stand.storage) == [ANNA, BOB]
    [(uri, file)] = laid_in(stand.storage).items()
    assert everything_laid(stand.storage) == [uri]
    # The loss of an answer, not a patch of a merge that gave up.
    assert MERGE_ANSWER_FILE.match(uri.rsplit("/", 1)[-1])
    why = f"разбор ответа модели выбросил {what}; попыток: 4"
    assert file.content == (
        f"Неразобранное. Шаг: слияние памяти. Что не удалось: {why}.\n{FROM_WHERE}\n\n"
        f"{as_laid(piece)}"
    )
    mark = file.extra_fields["unclassified"]
    assert (mark["kind"], mark["step"], mark["why"]) == (
        "memory_merge_answer",
        "слияние памяти",
        why,
    )
    assert (mark["archive_uri"], mark["session_id"], mark["message_ids"]) == (
        archive(1),
        "s1",
        ["u1", "a1"],
    )
    assert mark["intended"] == {"memory_type": None, "uri": None, "action": "write", "fields": {}}
    details = mark["details"]
    assert (details["loss"], details["attempts"], details["peer_id"]) == (kind, ATTEMPTS, None)
    assert EXTRACTION_ID.match(details["extraction_id"])
    assert details["trace_id"] == "trace-of-the-batch"
    # The archive is told of the file as of anything written.
    assert diff_adds(stand.storage, archive(1)) == [
        (ANNA, "entities"),
        (BOB, "entities"),
        (uri, "unclassified"),
    ]
    assert done_ids(stand) == ["a1", "u1"]
    assert refused(stand) == []
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
    # A line an attempt and one after the laying; not a second line for the same attempt.
    assert merge_shape_lines(merge_journal) == [
        merge_attempt_line(n, kind) for n in range(1, ATTEMPTS + 1)
    ] + [merge_laid_line([uri])]
    assert repeat_lines(merge_journal) == []


@pytest.mark.asyncio
async def test_a_merge_answer_that_loses_once_is_asked_again_and_nothing_is_laid_aside(
    sessions, merge_journal
):
    stand = sessions(Door(merge=by_script(lossy)))
    await stand.run(1, [remember(1, "anna", "bob"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] + [MERGE] * 2
    assert placed(stand.storage) == [ANNA, BOB]
    assert everything_laid(stand.storage) == []
    assert diff_adds(stand.storage, archive(1)) == [(ANNA, "entities"), (BOB, "entities")]
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
    assert merge_shape_lines(merge_journal) == [merge_attempt_line(1)]
    assert repeat_lines(merge_journal) == []


@pytest.mark.asyncio
async def test_a_clean_merge_answer_is_asked_once(sessions, merge_journal):
    stand = sessions(Door())
    await stand.run(1, [remember(1, "anna", "bob"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, MERGE]
    assert placed(stand.storage) == [ANNA, BOB]
    assert everything_laid(stand.storage) == []
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
    assert merge_shape_lines(merge_journal) == []
    assert repeat_lines(merge_journal) == []


@pytest.mark.asyncio
async def test_a_merge_answer_repeating_the_bookkeeping_of_its_list_is_asked_once(
    sessions, merge_journal
):
    # The merge is shown `memory_type` and `version` in the field diffs of the patches.
    stand = sessions(Door(merge=served))
    await stand.run(1, [remember(1, "anna", "bob"), assistant(1)], "t1")
    await stand.close()

    shown_to_the_merge = stand.door.of(MERGE)[0].text
    assert "\n  memory_type:\n" in shown_to_the_merge and "\n  version:\n" in shown_to_the_merge
    assert kinds(stand) == [EXTRACTION, MERGE]
    assert placed(stand.storage) == [ANNA, BOB]
    assert everything_laid(stand.storage) == []
    assert diff_adds(stand.storage, archive(1)) == [(ANNA, "entities"), (BOB, "entities")]
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
    assert merge_shape_lines(merge_journal) == []
    assert repeat_lines(merge_journal) == []


@pytest.mark.asyncio
async def test_a_merge_answer_naming_another_kind_in_an_item_is_asked_again(
    sessions, merge_journal
):
    stand = sessions(Door(merge=by_script(served_wrong)))
    await stand.run(1, [remember(1, "anna", "bob"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] + [MERGE] * 2
    assert placed(stand.storage) == [ANNA, BOB]
    assert everything_laid(stand.storage) == []
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
    # Both items, anna's and bob's, name another kind: two losses.
    assert merge_shape_lines(merge_journal) == [merge_attempt_line(1, "item_foreign_key", count=2)]
    assert repeat_lines(merge_journal) == []


@pytest.mark.asyncio
async def test_an_empty_merge_answer_with_a_loss_goes_the_way_of_stage_9(sessions, merge_journal):
    # An answer that lays none of the patches that change the memory cannot be used, a loss in
    # it or not: the patches are laid aside whole after the repeats (stage 9), the loss is not.
    empty_with_a_loss = json.dumps({"entities": [], "delete_ids": [], "reasoning": REASONING})
    stand = sessions(Door(merge=lambda request: empty_with_a_loss))
    await stand.run(1, [remember(1, "anna", "bob"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] + [MERGE] * ATTEMPTS
    assert placed(stand.storage) == []
    laid = laid_in(stand.storage)
    assert all(GIVEN_UP_FILE.match(uri.rsplit("/", 1)[-1]) for uri in laid), list(laid)
    assert sorted(
        file.extra_fields["unclassified"]["intended"]["uri"] for file in laid.values()
    ) == [
        ANNA,
        BOB,
    ]
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
    assert merge_shape_lines(merge_journal) == []
    # The repeats of an answer that cannot be used are written down as they always were.
    assert repeat_lines(merge_journal) == [
        f"{REPEAT_LINE} (retry {n}/3): {EMPTY_MERGE}" for n in range(1, ATTEMPTS)
    ]


@pytest.mark.asyncio
async def test_every_commit_of_a_batch_is_told_of_the_loss_of_its_merge(
    stands, no_waiting, merge_journal
):
    stand = stands(Door(merge=lossy))
    stand.compressor.streaming_memory_updater_config = StreamingMemoryUpdaterConfig(
        max_wait_seconds=0.3, timer_check_interval_seconds=0.01
    )
    outcomes = await asyncio.gather(
        stand.extract([remember(1, "anna"), assistant(1)], archive_index=1, session_id="s1"),
        stand.extract([remember(2, "bob"), assistant(2)], archive_index=2, session_id="s2"),
        return_exceptions=True,
    )
    await stand.close()

    assert not any(isinstance(outcome, BaseException) for outcome in outcomes), outcomes
    # Both commits' patches in one batch, one group, one merge asked four times.
    assert kinds(stand).count(EXTRACTION) == 2
    merges = stand.door.of(MERGE)
    assert len(merges) == ATTEMPTS and sorted(merges[0].names) == ["anna", "bob"]
    assert placed(stand.storage) == [ANNA, BOB]
    [(uri, file)] = laid_in(stand.storage).items()
    # The answer of the merge speaks for both commits: the messages of both, and no archive or
    # session of one of them.
    mark = file.extra_fields["unclassified"]
    assert (mark["archive_uri"], mark["session_id"]) == (None, None)
    assert sorted(mark["message_ids"]) == ["a1", "a2", "u1", "u2"]
    assert mark["details"]["extraction_id"] is None
    assert file.content.split("\n")[1].startswith("Откуда: сообщения ")
    # Each commit is told of the file, as of anything written.
    for index, outcome in ((1, outcomes[0]), (2, outcomes[1])):
        assert [
            add for add in diff_adds(stand.storage, archive(index)) if add[1] == "unclassified"
        ] == [(uri, "unclassified")]
        assert uri in [context.uri for context in outcome]
    assert merge_shape_lines(merge_journal)[-1] == merge_laid_line([uri])


def _self_and_peer(request) -> str:
    """Two entities of the user's own memory and two of the memory about the peer `main`."""
    answer = json.loads(entities("anna", "bob", "vera", "gleb"))
    for item in answer["entities"][2:]:
        item["peer_id"] = "main"
    return json.dumps(answer)


@pytest.mark.asyncio
async def test_the_loss_of_a_peer_s_merge_lies_in_the_peer_s_memory(
    stands, no_waiting, merge_journal
):
    stand = stands(Door(extraction=_self_and_peer, merge=lossy))
    outcome = await stand.compressor.extract_long_term_memories(
        messages=[remember(1, "anna", "bob", "vera", "gleb"), assistant(1)],
        ctx=stand.ctx,
        session_id="s1",
        strict_extract_errors=True,
        archive_uri=archive(1),
        allowed_memory_types={"entities"},
        agent_evolution_enabled=False,
        allowed_peer_ids={"main"},
    )
    await stand.close()

    # Two groups, the user's and the peer's, each asked again on its own.
    assert kinds(stand) == [EXTRACTION] + [MERGE] * (2 * ATTEMPTS)
    assert sorted(placed(stand.storage)) == sorted([ANNA, BOB, PEER_GLEB, PEER_VERA])
    [(mine, my_file)] = laid_in(stand.storage, USER_ROOT).items()
    [(peers, peers_file)] = laid_in(stand.storage, PEER_ROOT).items()
    assert my_file.extra_fields["unclassified"]["details"]["peer_id"] is None
    assert peers_file.extra_fields["unclassified"]["details"]["peer_id"] == "main"
    assert my_file.content.split("\n\n", 1)[1] == as_laid({"reasoning": REASONING})
    assert peers_file.content.split("\n\n", 1)[1] == as_laid({"reasoning": REASONING})
    assert {mine, peers} <= {context.uri for context in outcome}
    adds = diff_adds(stand.storage, archive(1))
    assert (mine, "unclassified") in adds and (peers, "unclassified") in adds
    assert sorted(
        line for line in merge_shape_lines(merge_journal) if "laid in" in line[1]
    ) == sorted([merge_laid_line([mine]), merge_laid_line([peers], peer="main")])


@pytest.mark.asyncio
async def test_a_merge_loop_that_holds_no_list_of_losses_is_taken_for_losing_nothing(
    stands, monkeypatch
):
    # A wrapper of the loop's run (a test's) reaches the merge's loop too, and may leave
    # something else under that name (a Mock, say): no loss.
    run = ExtractLoop.run

    async def holding_no_list(self):
        returned = await run(self)
        self.dropped_of_final_answer = Mock()
        return returned

    monkeypatch.setattr(ExtractLoop, "run", holding_no_list)
    stand = stands(Door())
    await stand.extract([remember(1, "anna", "bob"), assistant(1)])
    await stand.close()

    assert kinds(stand) == [EXTRACTION, MERGE]
    assert placed(stand.storage) == [ANNA, BOB]
    assert everything_laid(stand.storage) == []


@pytest.mark.asyncio
async def test_two_equal_losses_of_a_merge_make_one_file_told_once(sessions, merge_journal):
    # Two pieces after the merge's answer, equal: one file (its name goes by what it holds), and
    # the archive and the log are told of it once. Ш9: words, not objects (they would be merged).
    extra = "bob is anna's brother"
    stand = sessions(
        Door(merge=lambda request: json.dumps([json.loads(honest(request)), extra, extra]))
    )
    await stand.run(1, [remember(1, "anna", "bob"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] + [MERGE] * ATTEMPTS
    assert placed(stand.storage) == [ANNA, BOB]
    [uri] = everything_laid(stand.storage)
    assert diff_adds(stand.storage, archive(1)) == [
        (ANNA, "entities"),
        (BOB, "entities"),
        (uri, "unclassified"),
    ]
    assert merge_shape_lines(merge_journal) == [
        merge_attempt_line(n, "list_extra", count=2) for n in range(1, ATTEMPTS + 1)
    ] + [merge_laid_line([uri], count=2)]


# ---- step Ш8: the end of the hidden fields is where the writer puts it ----
#
# The writer of a memory file puts its hidden fields last, as JSON in a comment that ends on a line
# of its own: `\n\n<!-- MEMORY_FIELDS\n{json}\n-->` (`memory_file_utils.py`). The JSON cannot hold a
# line break (it is escaped), so `\n-->` cannot come from inside it, while `-->` can: the model's
# words in a field, pydantic's text of a loss. The reader took the comment up to the FIRST `-->`:
# a field was cut there and the rest of the JSON went into the text everybody reads. Now the reader
# looks first for the comment as the writer writes it; a comment of another shape (on one line, as
# the reader of upstream takes it on purpose) is read by the old rule, as before.

OLD_FIELDS = r"<!--\s*MEMORY_FIELDS\s*([\s\S]*?)\s*-->"


def read_the_old_way(content: str) -> dict:
    """`parse_memory_file_with_fields` as it was before step Ш8 (its warning on bad JSON left out)."""
    import json_repair

    if not content:
        return {"content": ""}
    match = re.search(OLD_FIELDS, content)
    result = {}
    if match:
        fields_json_str = match.group(1).strip()
        if fields_json_str:
            try:
                fields = json_repair.loads(fields_json_str)
                if isinstance(fields, list) and len(fields) > 0:
                    fields = fields[0]
                if isinstance(fields, dict):
                    result.update(fields)
            except Exception:
                pass
    result["content"] = re.sub(OLD_FIELDS, "", content).strip()
    return result


def read_now(content: str) -> dict:
    from openviking.session.memory.utils.messages import parse_memory_file_with_fields

    return parse_memory_file_with_fields(content)


EVENT = "viking://user/default/memories/events/2026/12/05/build.md"
ARROWS = {
    "an arrow in the words": "сборка --> выкат",
    "the end of a comment alone": "-->",
    "a line break before the arrow": "строка\n-->\nещё",
    "pydantic's text": "Field required [type=missing, input_value={'name': 'a --> b'}, input_type=dict]",
}


def written(content: str, fields: dict, **more) -> str:
    from openviking.session.memory.dataclass import MemoryFile

    return MemoryFileUtils.write(
        MemoryFile(uri=EVENT, content=content, memory_type="events", extra_fields=fields, **more)
    )


@pytest.mark.parametrize("value", list(ARROWS.values()), ids=list(ARROWS))
@pytest.mark.parametrize("body", ["Событие.\n\nвторая строка", ""], ids=["body", "no body"])
def test_an_arrow_in_a_field_leaves_the_fields_whole_and_the_text_clean(value, body):
    fields = {"event_name": value, "nested": {"list": [value, {"deeper": value}]}, "version": 3}
    raw = written(body, fields)
    assert raw.endswith("\n-->") and raw.count("\n-->") == 1

    file = MemoryFileUtils.read(raw, uri=EVENT)

    assert file.content == body
    assert file.memory_type == "events"
    assert file.extra_fields == fields


def test_an_arrow_in_the_name_of_a_field_leaves_the_fields_whole():
    fields = {"note -->": "x", "version": 2}
    file = MemoryFileUtils.read(written("Тело.", fields), uri=EVENT)

    assert (file.content, file.memory_type, file.extra_fields) == ("Тело.", "events", fields)


ARROW_LOSSES = {
    # pydantic's text of an item without its page_id holds the item as the model sent it
    "invalid_item": d({"entities": [ENT, dict(NO_PAGE, content="сборка --> выкат")]}),
    # the name of a key the schema does not have goes into the mark's words and keys
    "item_foreign_key": d({"entities": [dict(ENT2, **{"note -->": "важное"})]}),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(ARROW_LOSSES))
async def test_a_loss_with_an_arrow_in_the_models_words_is_read_back_whole(laying, case):
    part = the_only_loss(ARROW_LOSSES[case])
    assert "-->" in (part.error or "") + "".join(part.keys)
    uri, file = await lay(laying, part)

    mark = file.extra_fields["unclassified"]
    assert mark["details"] == the_details(part)
    assert "-->" in mark["why"] or "-->" in (mark["details"]["error"] or "")
    assert file.content.endswith(as_laid(part.raw))
    assert "MEMORY_FIELDS" not in file.content and '"version"' not in file.content
    assert file.extra_fields["version"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(ARROW_LOSSES))
async def test_reading_the_content_of_such_a_file_gives_its_text_alone(laying, monkeypatch, case):
    from openviking.server.identity import RequestContext, Role
    from openviking.server.routers import content as content_router
    from openviking_cli.session.user_id import UserIdentifier

    part = the_only_loss(ARROW_LOSSES[case])
    uri, file = await lay(laying, part)
    asked = []

    class Files:
        async def read(self, uri, ctx=None, offset=0, limit=-1):
            asked.append((uri, offset, limit))
            return laying.storage.files[uri]

    monkeypatch.setattr(content_router, "get_service", lambda: SimpleNamespace(fs=Files()))
    ctx = RequestContext(
        user=UserIdentifier(account_id="default", user_id="default"), role=Role.ROOT
    )

    response = await content_router.read(uri=uri, offset=0, limit=-1, raw=False, _ctx=ctx)

    assert asked == [(uri, 0, -1)]
    assert response.result == file.content
    assert response.result.startswith("Неразобранное.")
    assert response.result.endswith(as_laid(part.raw))
    assert "MEMORY_FIELDS" not in response.result and '"version"' not in response.result


def test_a_mention_on_one_line_in_the_text_leaves_the_text_and_takes_the_writers_fields():
    body = 'Формат: <!-- MEMORY_FIELDS {"x": 1} --> вот так.'
    fields = {"event_name": "сборка", "version": 3}
    file = MemoryFileUtils.read(written(body, fields), uri=EVENT)

    assert (file.content, file.memory_type, file.extra_fields) == (body, "events", fields)


SAME_AS_BEFORE = {
    "fields and text": written("Событие.\n\nвторая", {"event_name": "сборка", "version": 1}),
    "fields alone": written("", {"event_name": "сборка", "version": 1}),
    "an arrow in the text above": written("a --> b\n-->\nc", {"event_name": "x", "version": 1}),
    "links, a date, nesting": written(
        "Событие.",
        {"created_at": "2026-12-05T01:02:03", "deep": {"a": [1, -2, 3.5, None, True]}},
        links=[{"to_uri": EVENT, "link_type": "related_to"}],
    ),
    "no fields": "Просто текст\nбез полей",
    "empty": "",
    "fields first, text after": '<!-- MEMORY_FIELDS\n{\n  "tool_name": "web_search"\n}\n-->\nТекст.',
    "fields first, an arrow line below": '<!-- MEMORY_FIELDS\n{"a": 1}\n-->\nтекст\n-->\nещё',
    "one line": '<!-- MEMORY_FIELDS {"tool_name": "test", "value": 42} -->\nContent',
    "one line in the middle": 'Before\n<!-- MEMORY_FIELDS {"test": "value"} -->\nAfter',
    "one line at the end of the text": 'Watermelon. <!-- MEMORY_FIELDS { "user": "user" } -->',
    "one line with an arrow inside": 'Тело. <!-- MEMORY_FIELDS {"e": "a --> b", "version": 1} -->',
    "an indented end": '<!-- MEMORY_FIELDS\n{"a": 1}\n -->',
    "line ends of windows": 'Тело\r\n\r\n<!-- MEMORY_FIELDS\r\n{"a": 1}\r\n-->',
    "no end at all": 'Тело\n\n<!-- MEMORY_FIELDS\n{\n  "version": 3\n}',
    "not json": "<!-- MEMORY_FIELDS\nnot json at all\n-->\nFile content",
}


@pytest.mark.parametrize("raw", list(SAME_AS_BEFORE.values()), ids=list(SAME_AS_BEFORE))
def test_a_file_without_an_arrow_in_its_fields_is_read_as_before(raw):
    assert read_now(raw) == read_the_old_way(raw)


# ---- step Ш9: a key given more than once, an answer sent as a list of objects ----
#
# Vit 05.12: a key may come again, as often as the model writes it, on any level. Lists under it are
# put together, in order: nothing is lost, nothing is asked again. Values of another kind that differ
# are a loss of a kind of its own, `duplicate_key` (asked again, then laid aside); equal values are no
# loss. The objects of an answer sent as a list are merged by the same rule. Every pair is seen only in
# an answer `json.loads` reads: one that needs `json_repair` goes as it went (the repair keeps the last
# value without a word). What carries nothing does not push out what carries something: it is no loss
# (the rule of Ш1). A repeat keeps the last of the values, as `json.loads` kept it; the merge of a list
# keeps the first, as the parse kept the first object. Paths go by the answer as merged.

ENT3 = dict(ENT, page_id=103, name="Анна", content="сестра")
BLOCK = {"search": "чай", "replace": "кофе"}
BLOCK2 = {"search": "зелёный", "replace": "чёрный"}


def told(dropped) -> list:
    return [(p.kind, p.field, p.index, tuple(p.keys)) for p in dropped]


def with_contents(*contents) -> Repeated:
    """ENT, its `content` given once for every value, in order."""
    return Repeated(
        [*((k, v) for k, v in ENT.items() if k != "content"), *(("content", c) for c in contents)]
    )


@pytest.mark.parametrize("times", [2, 3])
def test_a_list_given_again_is_one_list_in_order(times):
    lists = [[ENT], [ENT2], [ENT3]][:times]
    pairs = [("entities", lists[0]), ("delete_ids", [])] + [("entities", x) for x in lists[1:]]
    result, dropped = parse(jtext(Repeated(pairs)))
    assert kept(result, "entities") == [ENT, ENT2, ENT3][:times]
    assert dropped == []


def test_lists_given_again_keep_their_order_with_empty_ones_between():
    first_delete = dict(DELETE, delete_page_id=3)
    answer = Repeated(
        [
            ("entities", [ENT]),
            ("delete_ids", [first_delete]),
            ("entities", [ENT2]),
            ("entities", []),
            ("delete_ids", [DELETE]),
            ("entities", [ENT3]),
        ]
    )
    result, dropped = parse(jtext(answer))
    assert kept(result, "entities") == [ENT, ENT2, ENT3]
    assert kept(result, "delete_ids") == [first_delete, DELETE]
    assert dropped == []


def test_a_list_given_again_inside_an_item_is_one_list():
    item = dict(ENT, content=Repeated([("blocks", [BLOCK]), ("blocks", [BLOCK2])]))
    result, dropped = parse(jtext({"entities": [item]}))
    assert kept(result, "entities")[0]["content"] == {"blocks": [BLOCK, BLOCK2]}
    assert dropped == []


# case -> (answer, the entities kept, what is told, the values lost)
DIFFER = {
    "objects at the top": (
        Repeated([("entities", ENT), ("entities", ENT2)]),
        [ENT2],
        [("duplicate_key", "entities", None, ("entities",))],
        [ENT],
    ),
    "in an item": (
        {"entities": [with_contents("любит чай", "любит кофе")]},
        [dict(ENT, content="любит кофе")],
        [("duplicate_key", "entities", None, ("entities[0].content",))],
        ["любит чай"],
    ),
    "in the second item of a list given again": (
        Repeated([("entities", [ENT]), ("entities", [Repeated([*ENT2.items(), ("name", "Ева")])])]),
        [ENT, dict(ENT2, name="Ева")],
        [("duplicate_key", "entities", None, ("entities[1].name",))],
        ["Эва"],
    ),
    "in a block of a patch": (
        {
            "entities": [
                dict(ENT, content={"blocks": [Repeated([("search", "мёд"), *BLOCK.items()])]})
            ]
        },
        [dict(ENT, content={"blocks": [BLOCK]})],
        [("duplicate_key", "entities", None, ("entities[0].content.blocks[0].search",))],
        ["мёд"],
    ),
    "a list, then an object": (
        Repeated([("entities", [ENT]), ("entities", ENT2)]),
        [ENT2],
        [("duplicate_key", "entities", None, ("entities",))],
        [[ENT]],
    ),
}


@pytest.mark.parametrize("case", list(DIFFER))
def test_values_of_a_key_given_again_that_differ_are_a_loss(case):
    answer, entities_kept, what, lost = DIFFER[case]
    result, dropped = parse(jtext(answer))
    assert kept(result, "entities") == entities_kept
    assert told(dropped) == what
    assert [p.raw for p in dropped] == lost
    errors_are_pydantics(dropped)


def test_a_key_out_of_the_schema_given_again_is_told_as_both():
    result, dropped = parse(
        jtext(Repeated([("entities", [ENT]), ("reasoning", "a"), ("reasoning", "b")]))
    )
    assert kept(result, "entities") == [ENT]
    assert brief(dropped) == [
        ("duplicate_key", "reasoning", None, ("reasoning",), "a"),
        ("foreign_key", "reasoning", None, (), "b"),
    ]


# case -> (answer, the entities kept, what is told)
EQUAL = {
    "the same words": ({"entities": [with_contents("любит чай", "любит чай")]}, [ENT], []),
    "the same object, its keys in another order": (
        Repeated([("entities", ENT), ("entities", dict(reversed(list(ENT.items()))))]),
        [ENT],
        [],
    ),
    "the same words out of the schema": (
        Repeated([("entities", [ENT]), ("reasoning", "a"), ("reasoning", "a")]),
        [ENT],
        [("foreign_key", "reasoning", None, ())],
    ),
}


@pytest.mark.parametrize("case", list(EQUAL))
def test_equal_values_of_a_key_given_again_are_no_loss(case):
    answer, entities_kept, what = EQUAL[case]
    result, dropped = parse(jtext(answer))
    assert kept(result, "entities") == entities_kept
    assert told(dropped) == what


def test_values_equal_to_python_but_not_in_json_are_a_loss():
    # `1 == 1.0 == True` to Python; the model wrote different things.
    item = Repeated([*ENT.items(), ("page_id", 100.0)])
    result, dropped = parse(jtext(Repeated([("entities", [item]), ("flag", 1), ("flag", True)])))
    assert kept(result, "entities") == [ENT]
    assert told(dropped) == [
        ("duplicate_key", "flag", None, ("flag",)),
        ("duplicate_key", "entities", None, ("entities[0].page_id",)),
        ("foreign_key", "flag", None, ()),
    ]
    assert [type(p.raw) for p in dropped] == [int, int, bool]


# case -> (answer, the entities kept)
EMPTY_DOES_NOT_PUSH_OUT = {
    "a list, then null": (Repeated([("entities", [ENT]), ("entities", None)]), [ENT]),
    "null, then a list": (Repeated([("entities", None), ("entities", [ENT])]), [ENT]),
    "a list, null, a list": (
        Repeated([("entities", [ENT]), ("entities", None), ("entities", [ENT2])]),
        [ENT, ENT2],
    ),
    "an object, then an empty one": (Repeated([("entities", ENT), ("entities", {})]), [ENT]),
    "words, then none": ({"entities": [with_contents("любит чай", "")]}, [ENT]),
    "none, then words": ({"entities": [with_contents("  ", "любит чай")]}, [ENT]),
}


@pytest.mark.parametrize("case", list(EMPTY_DOES_NOT_PUSH_OUT))
def test_a_value_that_carries_nothing_does_not_push_out_one_that_does(case):
    answer, entities_kept = EMPTY_DOES_NOT_PUSH_OUT[case]
    result, dropped = parse(jtext(answer))
    assert kept(result, "entities") == entities_kept
    assert dropped == []


@pytest.mark.parametrize(
    "contents, last, lost",
    [
        (("а", "б", "а"), "а", ["б"]),
        (("а", "а", "б"), "б", ["а"]),
        (("а", "б", "в"), "в", ["а", "б"]),
        (("а", "б", "в", "б", "а"), "а", ["б", "в"]),
    ],
)
def test_a_key_given_many_times_tells_each_other_value_once(contents, last, lost):
    result, dropped = parse(jtext({"entities": [with_contents(*contents)]}))
    assert kept(result, "entities") == [dict(ENT, content=last)]
    assert told(dropped) == [("duplicate_key", "entities", None, ("entities[0].content",))] * len(
        lost
    )
    assert [p.raw for p in dropped] == lost


def test_a_key_given_again_inside_a_value_not_kept_is_told_too():
    # The object is pushed out by the list after it; the name it gave twice is told as well.
    first = Repeated([*ENT.items(), ("name", "Витя")])
    result, dropped = parse(jtext(Repeated([("entities", first), ("entities", [ENT2])])))
    assert kept(result, "entities") == [ENT2]
    assert brief(dropped) == [
        ("duplicate_key", "entities", None, ("entities",), dict(ENT, name="Витя")),
        ("duplicate_key", "entities", None, ("entities.name",), "Вит"),
    ]


def test_a_key_given_again_inside_an_equal_value_not_kept_is_told_too():
    answer = Repeated(
        [
            ("entities", [ENT]),
            ("reasoning", Repeated([("a", "x"), ("a", "y")])),
            ("reasoning", {"a": "y"}),
        ]
    )
    result, dropped = parse(jtext(answer))
    assert brief(dropped) == [
        ("duplicate_key", "reasoning", None, ("reasoning.a",), "x"),
        ("foreign_key", "reasoning", None, (), {"a": "y"}),
    ]


# case -> (answer, the entities kept, what is told, the values lost)
LIST_MERGED = {
    "three objects": (
        [{"entities": [ENT]}, {"entities": [ENT2], "delete_ids": []}, {"entities": [ENT3]}],
        [ENT, ENT2, ENT3],
        [],
        [],
    ),
    "two empty objects": ([{}, {}], [], [], []),
    "null, then a list": ([{"entities": None}, {"entities": [ENT]}], [ENT], [], []),
    "a list, then null": ([{"entities": [ENT]}, {"entities": None}], [ENT], [], []),
    "the same words out of the schema": (
        [{"reasoning": "a", "entities": [ENT]}, {"reasoning": "a"}],
        [ENT],
        [("foreign_key", "reasoning", None, ())],
        ["a"],
    ),
    "a key given again in an object": (
        [Repeated([("entities", [ENT]), ("entities", [ENT2])]), {"entities": [ENT3]}],
        [ENT, ENT2, ENT3],
        [],
        [],
    ),
    "objects that differ": (
        [{"entities": ENT}, {"entities": ENT2}],
        [ENT],
        [("duplicate_key", "entities", 1, ("entities",))],
        [ENT2],
    ),
    "words that differ in several objects": (
        [
            {"entities": [ENT], "reasoning": "a"},
            {"reasoning": "b"},
            {"reasoning": "c"},
            {"reasoning": "b"},
        ],
        [ENT],
        [
            ("duplicate_key", "reasoning", 1, ("reasoning",)),
            ("duplicate_key", "reasoning", 2, ("reasoning",)),
            ("foreign_key", "reasoning", None, ()),
        ],
        ["b", "c", "a"],
    ),
    "words given twice in the second object": (
        [{"entities": [ENT]}, Repeated([("reasoning", "a"), ("reasoning", "b")])],
        [ENT],
        [
            ("duplicate_key", "reasoning", None, ("reasoning",)),
            ("foreign_key", "reasoning", None, ()),
        ],
        ["a", "b"],
    ),
}


@pytest.mark.parametrize("case", list(LIST_MERGED))
def test_the_objects_of_a_list_are_one_object_by_the_same_rule(case):
    answer, entities_kept, what, lost = LIST_MERGED[case]
    result, dropped = parse(jtext(answer))
    assert kept(result, "entities") == entities_kept
    assert told(dropped) == what
    assert [p.raw for p in dropped] == lost


def test_a_key_given_again_inside_an_element_that_is_no_object_is_told():
    answer = [{"entities": [ENT]}, [Repeated([("a", "x"), ("a", "y")])]]
    result, dropped = parse(jtext(answer))
    assert kept(result, "entities") == [ENT]
    assert brief(dropped) == [
        ("list_extra", None, 1, (), [{"a": "y"}]),
        ("duplicate_key", None, 1, ("[0].a",), "x"),
    ]


def test_a_list_whose_first_element_is_no_object_fails_as_before():
    result, dropped = parse(d(["Вит любит чай", {"entities": [ENT]}]))
    assert result[0] is None and result[1].startswith("Expected dict")
    assert dropped == []


def test_the_parse_without_a_model_merges_a_list_too():
    dropped: list = []
    data, error = parse_json_with_stability(
        d([{"entities": [ENT], "facts": ["x"]}, {"b": 1, "entities": [ENT2]}]),
        expected_fields=["entities"],
        dropped=dropped,
    )
    assert error is None and data == {"entities": [ENT, ENT2]}
    assert brief(dropped) == [
        ("foreign_key", "facts", None, (), ["x"]),
        ("foreign_key", "b", None, (), 1),
    ]


# A crooked answer (no closing brace or bracket) is read by `json_repair`: as it was before Ш9.
CROOKED = {
    "a key given again": (
        jtext(Repeated([("entities", [ENT]), ("entities", [ENT2])]))[:-1],
        [ENT2],
        [],
    ),
    "a list of two objects": (
        d([{"entities": [ENT]}, {"preferences": [PREF]}])[:-1],
        [ENT],
        [("list_extra", None, 1, (), {"preferences": [PREF]})],
    ),
}


@pytest.mark.parametrize("case", list(CROOKED))
def test_a_crooked_answer_goes_the_way_of_the_repair_as_before(case):
    import json_repair

    answer, entities_kept, what = CROOKED[case]
    with pytest.raises(json.JSONDecodeError):
        json.loads(answer)
    result, dropped = parse(answer)
    assert kept(result, "entities") == entities_kept
    assert brief(dropped) == what
    # The very thing the repair gives: what the parse made of it before Ш9.
    repaired = json_repair.loads(answer)
    if isinstance(repaired, dict):
        assert shown(result) == shown(parse(d(repaired))[0])


@pytest.mark.parametrize("depth", DEPTHS)
def test_deep_repeat_is_told(depth):
    deep = "[" * depth + '{"a": "x", "a": "y"}' + "]" * depth
    result, dropped = parse('{"entities": [' + d(ENT) + '], "facts": ' + deep + "}")
    assert kept(result, "entities") == [ENT]
    assert told(dropped) == [
        ("duplicate_key", "facts", None, ("facts" + "[0]" * depth + ".a",)),
        ("foreign_key", "facts", None, ()),
    ]
    assert dropped[0].raw == "x"
    assert unnested(dropped[1].raw) == (depth, {"a": "y"})


def deep_object(depth: int) -> str:
    return '{"a": ' * depth + '"x"' + "}" * depth


def undicted(value) -> tuple:
    """How many objects of one key `a`, one in another, a piece is, and what lies at the bottom."""
    depth = 0
    while isinstance(value, dict) and list(value) == ["a"]:
        value = value["a"]
        depth += 1
    return depth, value


@pytest.mark.parametrize("depth", DEPTHS)
def test_deep_equal_values_are_no_loss(depth):
    deep = deep_object(depth)
    answer = '{"entities": [' + d(ENT) + '], "facts": ' + deep + ', "facts": ' + deep + "}"
    result, dropped = parse(answer)
    assert told(dropped) == [("foreign_key", "facts", None, ())]
    assert undicted(dropped[0].raw) == (depth, "x")


@pytest.mark.parametrize("depth", DEPTHS)
def test_deep_values_that_differ_at_the_bottom_are_a_loss(depth):
    other = '{"a": ' * depth + '"z"' + "}" * depth
    answer = '{"entities": [' + d(ENT) + '], "facts": ' + deep_object(depth) + ', "facts": '
    result, dropped = parse(answer + other + "}")
    assert told(dropped) == [
        ("duplicate_key", "facts", None, ("facts",)),
        ("foreign_key", "facts", None, ()),
    ]
    assert undicted(dropped[0].raw) == (depth, "x")
    assert undicted(dropped[1].raw) == (depth, "z")


@pytest.mark.parametrize("depth", DEPTHS)
def test_deep_repeat_inside_a_value_not_kept_is_told(depth):
    deep = "[" * depth + '{"a": "x", "a": "y"}' + "]" * depth
    answer = '{"entities": [' + d(ENT) + '], "facts": ' + deep + ', "facts": "z"}'
    result, dropped = parse(answer)
    assert told(dropped) == [
        ("duplicate_key", "facts", None, ("facts",)),
        ("duplicate_key", "facts", None, ("facts" + "[0]" * depth + ".a",)),
        ("foreign_key", "facts", None, ()),
    ]
    assert unnested(dropped[0].raw) == (depth, {"a": "y"})
    assert (dropped[1].raw, dropped[2].raw) == ("x", "z")


# ---- Ш9 on the extraction and the merge ----


def as_repeats(answer: str) -> str:
    """The same answer, every item under a key of its own, the key given again for each."""
    body = json.loads(answer)
    pairs = [("entities", [item]) for item in body["entities"]]
    return jtext(Repeated([*pairs, ("delete_ids", body["delete_ids"])]))


def as_objects(answer: str) -> str:
    """The same answer as a list of objects, an item in each."""
    body = json.loads(answer)
    objects = [{"entities": [item]} for item in body["entities"]]
    return json.dumps([*objects, {"delete_ids": body["delete_ids"]}])


SPLIT = {"a key given again": as_repeats, "a list of objects": as_objects}


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", list(SPLIT))
async def test_an_extraction_answer_split_is_read_whole_and_asked_once(sessions, journal, shape):
    stand = sessions(Door(extraction=lambda request: SPLIT[shape](honest(request))))
    await stand.run(1, [remember(1, "anna", "bob"), assistant(1)], "t1")
    await stand.close()

    assert len(stand.door.of(EXTRACTION)[0].names) == 2
    assert kinds(stand) == [EXTRACTION, MERGE]
    assert placed(stand.storage) == [ANNA, BOB]
    assert everything_laid(stand.storage) == []
    assert diff_adds(stand.storage, archive(1)) == [(ANNA, "entities"), (BOB, "entities")]
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
    assert shape_lines(journal) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", list(SPLIT))
async def test_a_merge_answer_split_is_read_whole_and_asked_once(sessions, merge_journal, shape):
    stand = sessions(Door(merge=lambda request: SPLIT[shape](honest(request))))
    await stand.run(1, [remember(1, "anna", "bob"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION, MERGE]
    assert placed(stand.storage) == [ANNA, BOB]
    assert everything_laid(stand.storage) == []
    assert diff_adds(stand.storage, archive(1)) == [(ANNA, "entities"), (BOB, "entities")]
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
    assert merge_shape_lines(merge_journal) == []
    assert repeat_lines(merge_journal) == []


BORIS_ITEM = {"category": "person", "name": "boris", "content": "# boris", "page_id": 101}


def with_a_second_object_that_differs(answer: str) -> str:
    """The same answer as a list: its item alone, then another object with another item."""
    body = json.loads(answer)
    return json.dumps(
        [{"entities": body["entities"][0], "delete_ids": []}, {"entities": BORIS_ITEM}]
    )


# case -> (the extraction's answer, the words of the mark, the piece, the index, the path)
EXTRACTION_DIFFERS = {
    "a key given again": (
        with_a_repeated_key,
        "иное значение повторённого ключа «entities[0].content»",
        OTHER_WORDS,
        None,
        "entities[0].content",
    ),
    "the objects of a list": (
        with_a_second_object_that_differs,
        "иное значение повторённого ключа «entities» из объекта списка №2",
        BORIS_ITEM,
        1,
        "entities",
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(EXTRACTION_DIFFERS))
async def test_an_extraction_answer_whose_key_differs_is_asked_four_times_and_laid_aside(
    sessions, journal, case
):
    spoil, what, piece, index, path = EXTRACTION_DIFFERS[case]
    stand = sessions(Door(extraction=lambda request: spoil(honest(request))))
    await stand.run(1, [remember(1, "anna"), assistant(1)], "t1")
    await stand.close()

    assert kinds(stand) == [EXTRACTION] * ATTEMPTS
    assert placed(stand.storage) == [ANNA]
    [(uri, file)] = laid_in(stand.storage).items()
    assert everything_laid(stand.storage) == [uri]
    why = f"разбор ответа модели выбросил {what}; попыток: 4"
    assert file.content == (
        f"Неразобранное. Шаг: вытаскивание памяти. Что не удалось: {why}.\n{FROM_WHERE}\n\n"
        f"{as_laid(piece)}"
    )
    details = file.extra_fields["unclassified"]["details"]
    assert (details["loss"], details["field"], details["index"], details["keys"]) == (
        "duplicate_key",
        "entities",
        index,
        [path],
    )
    assert diff_adds(stand.storage, archive(1)) == [(ANNA, "entities"), (uri, "unclassified")]
    assert (await stand.task("t1")).status == TaskStatus.COMPLETED
    assert shape_lines(journal) == [
        attempt_line(n, "duplicate_key") for n in range(1, ATTEMPTS + 1)
    ] + [laid_line([uri])]


def crooked(answer: str) -> str:
    """The answer with its keys given again, its closing brace lost: `json_repair` reads it."""
    return as_repeats(answer)[:-1]


def repaired(answer: str) -> str:
    """What the repair makes of the crooked answer, as JSON with no key given again."""
    import json_repair

    return json.dumps(json_repair.loads(crooked(answer)))


@pytest.mark.asyncio
@pytest.mark.parametrize("way", ["extraction", "merge"])
async def test_a_crooked_answer_with_keys_given_again_goes_as_before(stands, no_waiting, way):
    def door(answer) -> Door:
        return Door(**{way: lambda request: answer(honest(request))})

    seen = {}
    for name, answer in (("crooked", crooked), ("repaired", repaired)):
        stand = stands(door(answer), name)
        await stand.extract([remember(1, "anna", "bob"), assistant(1)])
        await stand.close()
        seen[name] = (
            [request.kind for request in stand.door.requests],
            {
                uri: MemoryFileUtils.read(stand.storage.files[uri], uri=uri).content
                for uri in placed(stand.storage)
            },
            everything_laid(stand.storage),
        )
    assert seen["crooked"] == seen["repaired"]
    # The repair keeps the last of the values: bob alone, without a word -- as before Ш9.
    assert list(seen["crooked"][1]) != [ANNA, BOB]
