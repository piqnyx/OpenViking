# piqnyx: one question of the chain of a group of a mini extraction (TZ-mini 7.1, 7.2).
# SPDX-License-Identifier: AGPL-3.0
"""The chain of a group of a mini extraction: its one question to the model.

A mini extraction asks the model about one group of kinds of memory: the request of the group
(`piqnyx_mini_request`) and the talk (`piqnyx_mini_talk`), two messages, no tools. `ask` sends
them and reads the answer, and stands on what the extraction before it stood on (TZ-mini 7.2):

- the request goes by Viking's own call of the model (`get_completion_async`): the price handle
  of the proxy before it, the quick repeats around it, the level of thinking the settings give,
  the reason the answer ended on the answer;
- a storm at the door is waited out by the question itself, until the door answers, by the judge
  and the pauses of the step (`until_cured`) -- what the other groups have done stays done;
- an answer the door cut at the output limit is not read: the parse would mend the cut JSON, and
  a part of the memory would be written while the rest is lost without a word. It is not asked
  again either -- the same request runs into the same limit -- and goes up as an answer that
  cannot be used, of its own kind (`AnswerCutAtTheLimit`);
- any other answer is read by the normalizer; one it cannot use goes up as it is
  (`UnusableAnswer`), and so does every trouble of the door that waiting cannot cure.

`asking_again` asks the question again while the answer cannot be used: the main time and three
more, with the numbers and the pauses of the step's quick repeats (TZ-mini 6.4). The same request
every time; the last attempt decides and the earlier ones are forgotten. When the last answer
cannot be used either, its error goes up as it is: whoever stands over the chain cuts the talk. An
answer with no records is a good answer and is not asked for again; nor is a cut one, nor
anything the door refuses.

The words of an error raised here are ours alone, with no name of a group and no figure: the
step tells a storm from a refusal by the words of an error. The group is named in the journal.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, List

from openviking.session.memory.piqnyx_mini_normalizer import Note, Record, Shown, normalize
from openviking.session.memory.streaming_memory_updater import _the_steps_quick_repeats
from openviking.telemetry import bind_telemetry_stage
from openviking.utils.model_retry import retry_async
from openviking.utils.piqnyx_persistence import (
    AnswerCutAtTheLimit,
    UnusableAnswer,
    answer_still_wanted,
    until_cured,
)

logger = logging.getLogger(__name__)

# The stage the tokens are counted under: the extraction's own (`ExtractLoop._call_llm`).
_STAGE = "memory_extract"
_CUT = "mini extraction: the model's answer could not be used (length)"


@dataclass(frozen=True)
class Answer:
    """What a group answered: the text as the model sent it, the records that passed the rules
    and the notes of what the rules mended or threw away."""

    text: str
    records: List[Record]
    notes: List[Note]


async def ask(vlm: Any, group: str, request: str, talk: str, shown: Shown) -> Answer:
    """Ask the model the request of a group about the talk, once, and read its answer.

    `vlm` is Viking's model (`config.vlm.get_vlm_instance()`), `group` the name of the group for
    the journal, `request` and `talk` the two messages, `shown` what the request showed -- the
    normalizer checks the answer against it.

    Raises `AnswerCutAtTheLimit` for an answer cut at the output limit, the normalizer's
    `UnusableAnswer` for an answer that is not the form, and whatever the door raises that
    waiting cannot cure -- a request too heavy for it, a refusal -- as it came.
    """
    messages = [{"role": "system", "content": request}, {"role": "user", "content": talk}]

    async def ask_the_door() -> Any:
        # No tools; the switch of thinking as the extraction's loop gives it.
        return await vlm.get_completion_async(messages=messages, thinking=False)

    async def tell_of_the_wait(
        failed_attempts: int, kind: str, wait: float, error: BaseException
    ) -> None:
        logger.warning(
            "mini extraction of %s: the request failed (%s), attempt %d; asked again in %.0f s: %s",
            group,
            kind,
            failed_attempts,
            wait,
            error,
        )

    with bind_telemetry_stage(_STAGE):
        answer = await until_cured(
            ask_the_door,
            operation="mini extraction request",
            on_wait=tell_of_the_wait,
            wanted=answer_still_wanted,
        )
    # The mark comes on the text of a request with no tools (`LengthCutText`) and on a
    # `VLMResponse` alike.
    if getattr(answer, "finish_reason", None) == "length":
        logger.warning(
            "mini extraction of %s: the answer was cut at the output limit, not read", group
        )
        raise AnswerCutAtTheLimit(_CUT)
    text = answer if isinstance(answer, str) else (getattr(answer, "content", None) or "")
    records, notes = normalize(text, shown)
    return Answer(text=text, records=records, notes=notes)


async def asking_again(vlm: Any, group: str, request: str, talk: str, shown: Shown) -> Answer:
    """`ask`, and again while the answer cannot be used: the main time and as many more as the
    step's quick repeats have, with their pauses. Gives the answer of the first attempt that can
    be used; raises the `UnusableAnswer` of the last one when none can. Whatever else `ask`
    raises goes up at once and is not asked for again.
    """
    retries, base_delay, max_delay = _the_steps_quick_repeats()

    async def one_attempt() -> Answer:
        return await ask(vlm, group, request, talk, shown)

    return await retry_async(
        one_attempt,
        max_retries=retries,
        base_delay=base_delay,
        max_delay=max_delay,
        is_retryable=_to_be_asked_again,
        logger=logger,
        operation_name=f"mini extraction of {group}",
    )


def _to_be_asked_again(error: BaseException) -> bool:
    """An answer that cannot be used, but not one the door cut at the output limit: the same
    request runs into the same limit."""
    return isinstance(error, UnusableAnswer) and not isinstance(error, AnswerCutAtTheLimit)
