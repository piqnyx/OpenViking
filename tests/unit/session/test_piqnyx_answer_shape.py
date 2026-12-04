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
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, List, Optional
from unittest.mock import patch

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError

# `openviking.session` as the first import of the package fails on a circular import (PIQNYX.md).
from openviking import AsyncOpenViking  # noqa: F401
from openviking.session.memory.memory_type_registry import create_default_registry
from openviking.session.memory.schema_model_generator import SchemaModelGenerator
from openviking.session.memory.utils.json_parser import (
    parse_json_with_stability,
    parse_value_with_tolerance,
)
from openviking_cli.utils.config.memory_config import MemoryConfig

ENT = {"page_id": 100, "category": "people", "name": "Вит", "content": "любит чай"}
ENT2 = {"page_id": 101, "category": "people", "name": "Эва", "content": "помощница"}
PREF = {"page_id": 102, "user": "vit", "topic": "чай", "content": "зелёный"}


def d(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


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


def test_list_of_two_objects_tells_the_second():
    result, dropped = parse(d([{"entities": [ENT]}, {"preferences": [PREF]}]))
    assert kept(result, "entities") == [ENT]
    assert brief(dropped) == [("list_extra", None, 1, (), {"preferences": [PREF]})]
    errors_are_pydantics(dropped)


def test_two_json_objects_in_a_row_tell_the_second():
    result, dropped = parse(d({"entities": [ENT]}) + "\n" + d({"preferences": [PREF]}))
    assert kept(result, "entities") == [ENT]
    assert brief(dropped) == [("list_extra", None, 1, (), {"preferences": [PREF]})]


def test_list_whose_first_object_is_empty_tells_the_second():
    result, dropped = parse(d([{}, {"entities": [ENT]}]))
    assert kept(result, "entities") == []
    assert brief(dropped) == [("list_extra", None, 1, (), {"entities": [ENT]})]


def test_merge_answer_of_two_objects_tells_the_second():
    second = {"entities": [dict(ENT, page_id=101, name="Эва")]}
    result, dropped = parse(d([{"entities": [ENT]}, second]), MERGE_ENTITIES)
    assert kept(result, "entities") == [ENT]
    assert brief(dropped) == [("list_extra", None, 1, (), second)]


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
    dropped: list = []
    data, error = parse_json_with_stability(
        d([{"entities": [ENT], "facts": ["x"]}, {"b": 1}]),
        expected_fields=["entities"],
        dropped=dropped,
    )
    assert error is None and data == {"entities": [ENT]}
    assert brief(dropped) == [
        ("list_extra", None, 1, (), {"b": 1}),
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
