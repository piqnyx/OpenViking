# piqnyx: who the chains of a spill of mini extractions tell of their troubles (TZ-mini 14.3).
# SPDX-License-Identifier: AGPL-3.0
"""Who the chains of a spill of mini extractions tell of their troubles.

A chain lets none of its troubles out (`piqnyx_mini_spill.chain_of`), so the session's step
never hears of a message a group left out or of a group that fell -- yet only the session can
write a record of them into the archive. The step's call of the compressor has the arguments
Viking gave it, and the compressor before the mini extractions would take no others. So the
step leaves who is to be told in the context for the time of the call, the way the merge is
told who still waits for its answer (`piqnyx_persistence.answer_wanted_while`); the compressor
of mini extractions reads it, the one before it never looks.

A leaf: nothing of the session or of the memory is imported here, so both may import it.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
from typing import Any, Awaitable, Callable, Iterator, Optional, Tuple

# `on_refused(group, message, error)`: a message of the group's talk the door would not read.
OnRefused = Callable[[str, Any, BaseException], Awaitable[None]]
# `on_fell(group, error)`: a group whose chain fell altogether.
OnFell = Callable[[str, BaseException], Awaitable[None]]
# `on_stage(group, words)`: what a group says of its work -- a wait for the door, a cut by weight.
OnStage = Callable[[str, str], Awaitable[None]]

_TOLD: ContextVar[Tuple[Optional[OnRefused], Optional[OnFell], Optional[OnStage]]] = ContextVar(
    "piqnyx_mini_told", default=(None, None, None)
)


@contextlib.contextmanager
def chains_tell(
    on_refused: Optional[OnRefused] = None,
    on_fell: Optional[OnFell] = None,
    on_stage: Optional[OnStage] = None,
) -> Iterator[None]:
    """For the code run inside: the chains of a spill tell these of their troubles and work."""
    token = _TOLD.set((on_refused, on_fell, on_stage))
    try:
        yield
    finally:
        _TOLD.reset(token)


def told() -> Tuple[Optional[OnRefused], Optional[OnFell], Optional[OnStage]]:
    """Whom the chains tell now: of a message left out, of a group that fell, of a group's wait
    or cut; none outside."""
    return _TOLD.get()
