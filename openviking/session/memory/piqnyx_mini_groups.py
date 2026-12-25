# piqnyx: the kinds of memory by groups and the shape of the path of every kind (TZ-mini 3.1.1).
# SPDX-License-Identifier: AGPL-3.0
"""The kinds of memory by groups, and the shape of the path of every kind.

A mini extraction is one request for one group of kinds. The group of a kind is the top folder of
its template's `directory`, as it is -- the code does not know what a folder means, and a new
template in a new folder is a new group by itself; a kind whose one file lies in the root of
memory is a group of its own.

The shape of a kind's path -- which part the model picks from the list, which it may invent, which
the code writes from the date -- is read from the template of the file's name once, here, and given
as the normalizer's `Kind`: the request shows the model that shape, and the normalizer checks the
answer against it.

Pure functions of what Viking's loader gives; no storage and no model. Which kinds go to an
extraction at all (enabled, of the user's stage, allowed to the session) is the caller's to say.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Tuple

from openviking.session.memory.dataclass import MemoryTypeSchema
from openviking.session.memory.piqnyx_mini_normalizer import (
    DAY,
    FREE,
    LISTED,
    MONTH,
    NAME,
    YEAR,
    Kind,
)

# How the description of a field says that its folder is picked from the list, never invented.
ONE_OF_THE_LIST = "Выбери РОВНО ОДНО значение"

# The root of a user's memory in the words of a template; what follows it is the kind's folder.
_ROOT = re.compile(r"viking://user/\{\{\s*user_space\s*\}\}/memories(?=/|$)")
_VARIABLE = re.compile(r"\{\{\s*([^{}]*?)\s*\}\}")
# Every part of the path is one variable and nothing beside it; the last is the file, in «.md».
_PARTS = re.compile(r"\{\{[^{}]*\}\}(?:/\{\{[^{}]*\}\})*\.md")
_OF_THE_DATE = re.compile(r"extract_context\.get_(year|month|day)\(ranges\)")
_DATE = {"year": YEAR, "month": MONTH, "day": DAY}
# The numbers of the messages are a key of a record, not a field to fill, though the templates of
# the kinds with a date have such a field.
_NOT_A_FIELD_TO_FILL = "ranges"


def place_of(schema: MemoryTypeSchema) -> Kind:
    """Where the files of a kind lie and what their path is made of.

    Raises `ValueError` with the name of the kind when its template gives a path of a shape the
    normalizer has no rules for: a wrong address without a word is worse than no extraction.
    """
    name = schema.memory_type
    root = _ROOT.match(schema.directory)
    if root is None:
        raise ValueError(f"the kind {name!r} lies outside a user's memory: {schema.directory!r}")
    base = schema.directory[root.end() :].strip("/")
    template = schema.filename_template
    fields = tuple(field for field, _ in fields_of(schema))
    if not base and not _VARIABLE.search(template):
        return Kind(name, file=template, fields=fields)
    if not _PARTS.fullmatch(template):
        raise ValueError(f"the kind {name!r} has a path the rules do not know: {template!r}")
    listed = {field.name for field in schema.fields if ONE_OF_THE_LIST in field.description}
    variables = variables_of(template)
    parts = []
    for number, variable in enumerate(variables):
        of_the_date = _OF_THE_DATE.fullmatch(variable)
        if of_the_date:
            parts.append(_DATE[of_the_date.group(1)])
        elif number == len(variables) - 1:
            parts.append(NAME)
        else:
            parts.append(LISTED if variable in listed else FREE)
    return Kind(name, base=base, parts=tuple(parts), fields=fields)


def fields_of(schema: MemoryTypeSchema) -> List[Tuple[str, str]]:
    """The fields a new record of a kind is to fill, each with what its template says, in one line.

    Not the fields the path of the file is made of -- those the model gives in `path` -- and not
    the numbers of the messages. In the order of the template.
    """
    of_the_path = set(variables_of(schema.filename_template))
    return [
        (field.name, " ".join(field.description.split()))
        for field in schema.fields
        if field.name not in of_the_path and field.name != _NOT_A_FIELD_TO_FILL
    ]


def variables_of(template: str) -> List[str]:
    """The variables of the template of a file's name, in their order, each without its braces."""
    return _VARIABLE.findall(template)


def group_of(kind: Kind) -> str:
    """The group a kind is extracted with: the top folder of its place; of one file -- its name."""
    return kind.base.split("/", 1)[0] if kind.base else kind.name


def groups_of(schemas: Iterable[MemoryTypeSchema]) -> Dict[str, Dict[str, Kind]]:
    """The kinds by groups: the groups in the order of their names, and so the kinds of a group.

    The loader gives the kinds as the disk lists their files; a request made from them must read
    the same on every machine.
    """
    groups: Dict[str, Dict[str, Kind]] = {}
    for schema in sorted(schemas, key=lambda schema: schema.memory_type):
        kind = place_of(schema)
        groups.setdefault(group_of(kind), {})[kind.name] = kind
    return dict(sorted(groups.items()))
