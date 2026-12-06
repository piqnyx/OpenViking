# piqnyx: the head of a memory file written again is drawn by the numbers of messages of the
# patch, not by the file's old ones (PLAN-forma, «Дата шапки дневника», В2).
# SPDX-License-Identifier: AGPL-3.0
"""`ranges` are the places of messages in the list of ONE extraction. A file keeps the numbers
of the extraction that made it (`merge_op: immutable`), and the template of a file written
again counted them in the messages of the extraction under way: a diary of 04.12 patched from a
later extraction whose messages 0-1 are of 03.12 got the head of 03.12, or `# None` when there
were no such places.

Vit's decision of 06.12 (В2, variant (а)): the head of a file that is there is drawn by the
numbers of the patch itself -- the places in the messages under way, by which the extraction
counted the file's address. The field in the file stays as it was.
- A patch by the file's page gets the file's fields copied over its own (`extract_loop.py`,
  upstream, not changed): its own numbers are kept before, in an attribute of the patch
  (`keep_own_ranges`), not written anywhere.
- Through the merge, the model answers by the file's page with the numbers it read in the file
  (it does not see the conversation, and the preview shows no change of an immutable field):
  the merge's patch gets the numbers of the extraction's patches of the same address, joined
  (`ranges_of_the_extraction`, as upstream matches provenance by the address). An address no
  extraction patch had -- as it was.
- The write and its preview draw with a copy of the context that reads the patch's numbers for
  the file's old ones (`context_for_drawing`); every date and excerpt a template takes from
  `ranges` goes through `read_message_ranges`.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List

_OWN = "_piqnyx_own_ranges"
# The fields of a file the model of the extraction loop is not shown when it reads the file (по
# проверяющему, 06.12; `compressor_v3.py` sets them on its provider alone): shown a file's
# `ranges`, a model answering by its page could give them back as its own -- the places of
# another extraction's messages. The merge's model is shown them: where the extraction's patches
# of the address carry numbers, the merge's patch gets theirs (`ranges_of_the_extraction`).
FIELDS_HIDDEN_FROM_THE_MODEL = ("ranges",)
_NOT_KEPT = object()


def keep_own_ranges(op: Any) -> None:
    """Keep the patch's own numbers before the file's fields are copied over them."""
    fields = getattr(op, "memory_fields", None) or {}
    if "ranges" in fields:
        setattr(op, _OWN, fields["ranges"])


def own_ranges(op: Any) -> Any:
    """The patch's own numbers: kept, else those it carries."""
    kept = getattr(op, _OWN, _NOT_KEPT)
    if kept is not _NOT_KEPT:
        return kept
    return (getattr(op, "memory_fields", None) or {}).get("ranges")


def kept_own_ranges(op: Any) -> bool:
    """Whether the patch's own numbers were kept apart from those it carries."""
    return _OWN in (getattr(op, "__dict__", None) or {})


def set_own_ranges(op: Any, value: Any) -> None:
    setattr(op, _OWN, value)


def ranges_of_the_extraction(input_operations: List[Any], merged_operations: List[Any]) -> None:
    """Give each patch of the merge the numbers of the extraction's patches of its address,
    joined (distinct, in order); one of an address none of them had keeps the numbers it
    carries."""
    by_uri: Dict[str, List[str]] = {}
    for op in input_operations or []:
        value = own_ranges(op)
        if not isinstance(value, str) or not value.strip():
            continue
        for uri in list(getattr(op, "uris", []) or []):
            if uri and value not in by_uri.setdefault(uri, []):
                by_uri[uri].append(value)
    for merged in merged_operations or []:
        found: List[str] = []
        for uri in list(getattr(merged, "uris", []) or []):
            for value in by_uri.get(uri, []):
                if value not in found:
                    found.append(value)
        if found:
            set_own_ranges(merged, ",".join(found))
        elif kept_own_ranges(merged):
            delattr(merged, _OWN)


def context_for_drawing(extract_context: Any, *, stored: Any, own: Any) -> Any:
    """The context a template of a file that is there is drawn with: a copy that reads the
    patch's numbers `own` for the file's `stored`. Nothing to read instead, numbers the
    context cannot read, or no context -- the context as it is."""
    read = getattr(extract_context, "read_message_ranges", None)
    if read is None:
        return extract_context
    if not isinstance(stored, str) or not stored.strip():
        return extract_context
    if not isinstance(own, str) or not own.strip() or own == stored:
        return extract_context
    try:
        read(own)
    except Exception:
        return extract_context
    drawing = copy.copy(extract_context)
    drawing.read_message_ranges = lambda ranges_str: read(
        own if ranges_str == stored else ranges_str
    )
    return drawing


def drawing_context_of(
    op: Any, extract_context: Any, *, old_file: Any, fields: Dict[str, Any]
) -> Any:
    """The context to draw the template of `op`'s write with: of a file that is there, by the
    patch's numbers; of a new file, as it is."""
    if old_file is None:
        return extract_context
    return context_for_drawing(extract_context, stored=fields.get("ranges"), own=own_ranges(op))
