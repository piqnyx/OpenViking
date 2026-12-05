# piqnyx: an answer of the model the parse read with losses (PLAN-forma, step Ш3).
# SPDX-License-Identifier: AGPL-3.0
"""What the parse of an answer of the extraction or the merge threw away, laid aside.

The parse keeps what it can of an answer and tells what it dropped (`DroppedPart`,
`json_parser.py`). Such an answer is asked again by the ready repeats, the main run and three
more; `LossyAnswer` is the mark they repeat on: the answer was read, with losses. What the last
attempt still loses goes to the folder «unclassified» (`piqnyx_unclassified.py`), a file a
loss: the piece as the model sent it, without a retelling, under a mark of what the parse threw
away and after how many attempts. A loss the rule of isolation found no place for lies in the
user's own memory, and its mark says whom the model named and that the place was not found.
The files are laid through the updater (`StreamingMemoryUpdater.lay_unclassified`), in one
queue with its writes of memory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, NamedTuple, Optional, Sequence

from openviking.session.memory.piqnyx_unclassified import Unclassified
from openviking.session.memory.utils.json_parser import (
    DUPLICATE_KEY,
    FOREIGN_KEY,
    INVALID_FIELD,
    INVALID_ITEM,
    ITEM_FOREIGN_KEY,
    LIST_EXTRA,
    DroppedPart,
)

EXTRACTION = "extraction"
MERGE = "merge"


class _Way(NamedTuple):
    kind: str  # the start of the file's name
    step: str  # the step, in the words of the mark
    words: str  # the step, in the words of an error: the same as `UnusableAnswer` has


_WAYS = {
    EXTRACTION: _Way("memory_extraction_answer", "вытаскивание памяти", "memory extraction"),
    MERGE: _Way("memory_merge_answer", "слияние памяти", "memory merge"),
}

# A loss here is a delete that was proposed: no fact in it, kept out of the index.
_DELETES = "delete_ids"
# The kinds whose piece is a value: laid with its key, `{field: value}`.
_UNDER_ITS_KEY = (FOREIGN_KEY, INVALID_FIELD)


class LossyAnswer(Exception):
    """The model's answer was read, and the parse left parts of it out.

    A mark for the ready repeats; carries the result of the attempt (`result`) and what the
    parse threw away of it (`dropped`). Not an answer that cannot be used (`UnusableAnswer`):
    what was read is good. The words are ours alone, with no figure in them: the step tells
    the door's trouble from a refusal by the words of an error (`classify_api_error`: «429»,
    «timeout» and the like), and the model's words or a count of the losses must not pass
    for it.
    """

    def __init__(self, way: str, result: Any, dropped: Sequence[DroppedPart]):
        kinds = ", ".join(sorted({part.kind for part in dropped}))
        super().__init__(
            f"{_WAYS[way].words}: the model's answer was read, and the parse left parts of it "
            f"out ({kinds})"
        )
        self.way = way
        self.result = result
        self.dropped: List[DroppedPart] = list(dropped)

    def __reduce__(self):
        # The arguments are not the words alone: a copy is made of what the error carries.
        return (type(self), (self.way, self.result, self.dropped))


@dataclass(frozen=True)
class NoPlace:
    """The rule of isolation found no place for the loss (fork Г): `named_peer` is the peer
    the model named, as it named it; None or an empty string -- it named none."""

    named_peer: Any = None


def _what_was_thrown_away(part: DroppedPart) -> str:
    where = part.field if part.index is None else f"{part.field}[{part.index}]"
    if part.kind == LIST_EXTRA:
        return f"лишний объект списка №{part.index + 1}"
    if part.kind == FOREIGN_KEY:
        return f"ключ «{part.field}» вне схемы"
    if part.kind == INVALID_ITEM:
        return f"негодный элемент {where}"
    if part.kind == INVALID_FIELD:
        return f"негодное поле {part.field}"
    if part.kind == ITEM_FOREIGN_KEY:
        keys = "ключ" if len(part.keys) == 1 else "ключи"
        return f"{keys} вне схемы в элементе {where}: {', '.join(part.keys)}"
    if part.kind == DUPLICATE_KEY:  # Ш9
        of_a_list = "" if part.index is None else f" из объекта списка №{part.index + 1}"
        return f"иное значение повторённого ключа «{', '.join(part.keys)}»{of_a_list}"
    raise ValueError(f"[answer shape] a loss of a kind not known: {part.kind!r}")


def loss_words(part: DroppedPart, *, attempts: int, no_place: Optional[NoPlace] = None) -> str:
    """What failed, in the words of the mark: what the parse threw away, where the loss could
    not be placed (fork Г), after how many attempts."""
    words = [f"разбор ответа модели выбросил {_what_was_thrown_away(part)}"]
    if no_place is not None:
        if no_place.named_peer in (None, ""):
            named = "модель собеседника не указала"
        else:
            named = f"модель указала собеседника «{no_place.named_peer}»"
        words.append(f"место в памяти не определилось: {named}")
    words.append(f"попыток: {attempts}")
    return "; ".join(words)


def _piece(part: DroppedPart) -> Any:
    """The piece as the model sent it: a value with its key, anything else as it is."""
    if part.kind in _UNDER_ITS_KEY:
        return {part.field: part.raw}
    return part.raw


def unclassified_of_loss(
    part: DroppedPart,
    *,
    way: str,
    attempts: int,
    memory_root: str,
    archive_uri: Optional[str] = None,
    session_id: Optional[str] = None,
    message_ids: Sequence[str] = (),
    extraction_id: Optional[str] = None,
    trace_id: Optional[str] = None,
    peer_id: Optional[str] = None,
    no_place: Optional[NoPlace] = None,
) -> Unclassified:
    """One loss as a thing for the folder «unclassified» of `memory_root`.

    Where it was going is not known, and the mark says nothing of it; a loss in `delete_ids`
    is a record of a delete, kept out of the index.
    """
    step = _WAYS[way]
    details: Dict[str, Any] = {
        "loss": part.kind,
        "field": part.field,
        "index": part.index,
        "keys": list(part.keys),
        "error": part.error,
        "attempts": attempts,
        "extraction_id": extraction_id,
        "trace_id": trace_id,
        "peer_id": peer_id,
    }
    if no_place is not None:
        details["place"] = "not determined"
        details["named_peer"] = no_place.named_peer
    return Unclassified(
        content=json.dumps(_piece(part), ensure_ascii=False, indent=2),
        kind=step.kind,
        step=step.step,
        why=loss_words(part, attempts=attempts, no_place=no_place),
        memory_root=memory_root,
        archive_uri=archive_uri,
        session_id=session_id,
        message_ids=list(message_ids),
        intended_action="delete" if part.field == _DELETES else "write",
        details=details,
    )
