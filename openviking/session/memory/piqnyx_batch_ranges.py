# piqnyx: the numbers of messages a patch names are counted in the messages they were taken
# from, in a batch of several extractions too (PLAN-forma, «Дата шапки дневника», В1).
# SPDX-License-Identifier: AGPL-3.0
"""`ranges` are the places of messages in the list of ONE extraction (`ExtractContext` of its
messages: long text messages cut into pieces, the places counted in pieces). The merge of a
batch of several requests, and its write, count them in the messages of all the batch's
requests glued one after another (`_combined_request_messages`): the second request's "0-1"
pointed at the first request's messages -- the merge was shown the wrong day, and the address
counted from the numbers put a day into another day's file.

Vit's decision of 06.12 (В1): before such a merge the numbers of every patch of a request are
moved by the place of the request in the glued list -- the count of the pieces of the requests
before it. A batch of one request is left as it is. The requests themselves are not changed:
the merge gets copies.
"""

from __future__ import annotations

from typing import Any, List

from openviking.session.memory.dataclass import ResolvedOperations
from openviking.session.memory.piqnyx_patch_ranges import (
    kept_own_ranges,
    own_ranges,
    set_own_ranges,
)


def _moved_part(part: str, by: int) -> str:
    """One piece of `ranges` ("a-b" or "a") moved; ValueError where the extraction itself
    could not read it (`ExtractContext.read_message_ranges`)."""
    if "-" in part:
        start, end = part.split("-")
        return f"{int(start) + by}-{int(end) + by}"
    return str(int(part) + by)


def moved_ranges(value: Any, by: int) -> Any:
    """`ranges` moved by `by` places. Not text, nothing to move, or text the extraction cannot
    read -- as it is."""
    if not by or not isinstance(value, str) or not value.strip():
        return value
    try:
        return ",".join(_moved_part(part.strip(), by) for part in value.split(",") if part.strip())
    except ValueError:
        return value


def operations_in_one_list(requests: List[Any]) -> List[ResolvedOperations]:
    """The operations of each request, their patches' `ranges` counted in the glued messages of
    the requests, in the order given."""
    from openviking.session.memory.memory_updater import ExtractContext

    moved: List[ResolvedOperations] = []
    by = 0
    for request in requests:
        operations = request.operations
        upserts = []
        for op in list(operations.upsert_operations or []):
            fields = dict(getattr(op, "memory_fields", {}) or {})
            if "ranges" in fields:
                fields["ranges"] = moved_ranges(fields["ranges"], by)
                op = op.model_copy(update={"memory_fields": fields})
            if kept_own_ranges(op):
                # В2: the patch's own numbers, kept before the file's were copied over them.
                op = op.model_copy()
                set_own_ranges(op, moved_ranges(own_ranges(op), by))
            upserts.append(op)
        moved.append(operations.model_copy(update={"upsert_operations": upserts}))
        by += len(ExtractContext(list(request.messages or [])).messages)
    return moved
