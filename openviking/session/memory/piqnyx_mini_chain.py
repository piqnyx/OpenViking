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

`asked_about` is the question of a group made of the messages of a session -- what a part of a
session is asked about: the talk as Viking cuts and numbers it (`ExtractContext`, `talk_of`),
the request of the group as it was accepted (the numbers of the messages with every record, the
days of the talk, the names of the sides) and what that request showed, for the normalizer
(`shown_of`). What memory holds for the group, the kinds and the names of the sides are handed in
by the caller: nothing is read from the storage here. A request too heavy for the door whose
list of memory is longer than its talk is asked again with the list narrowed
(`piqnyx_mini_narrowing`, TZ-mini 5.4.20): of the two the longer gives way, and the talk is cut
only when it is the talk. Leaving out the old days comes first; when that is not enough, a group
of several kinds is not narrowed further but is to be asked in parts of its kinds
(`GroupInParts`) -- while nothing of its chain has reached the model.

`asked_in_parts` stands that question in the cutting of the step (`run_in_parts`, TZ-mini 7.1):
the trouble of a group is lived through by its own chain and neither cuts nor repeats the other
groups. A talk too heavy for the door is cut in halves by turns, a turn by messages, a message by
its text; a part the door refuses for its content -- or answers unusably the main time and three
more, or answers with a cut answer -- is cut down to the one message that earns it, and that
message is left out with a word to the caller, the others go on. Every part is a talk of its own,
so its messages come back with its answer (`Part`).

The words of an error raised here are ours alone, with no name of a group and no figure: the
step tells a storm from a refusal by the words of an error. The group is named in the journal.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from typing import (
    Any,
    Awaitable,
    Callable,
    Collection,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

from openviking.message import Message
from openviking.models.vlm.backends.openai_vlm import answered_by, forget_who_answered
from openviking.session.memory.dataclass import MemoryTypeSchema
from openviking.session.memory.memory_updater import ExtractContext
from openviking.session.memory.piqnyx_mini_narrowing import (
    Narrowed,
    in_two,
    name_of_the_part,
    narrowed,
    of_the_kinds,
)
from openviking.session.memory.piqnyx_mini_normalizer import (
    YEAR,
    Kind,
    Note,
    Record,
    Shown,
    normalize,
)
from openviking.session.memory.piqnyx_mini_request import (
    Held,
    asked_kinds,
    request,
    shown_of_memory,
)
from openviking.session.memory.piqnyx_mini_talk import Talk, talk_of
from openviking.session.memory.streaming_memory_updater import _the_steps_quick_repeats
from openviking.session.piqnyx_parts import (
    OnCutInside,
    OnPartDone,
    OnRefused,
    OnSplit,
    run_in_parts,
)
from openviking.telemetry import bind_telemetry_stage
from openviking.utils.model_retry import retry_async
from openviking.utils.piqnyx_persistence import (
    AnswerCutAtTheLimit,
    UnusableAnswer,
    answer_still_wanted,
    refused_for_its_content,
    until_cured,
)
from openviking.utils.piqnyx_price import (
    TooHeavyForTheDoor,
    door_refused_as_too_heavy,
    too_heavy_from_the_door,
)

logger = logging.getLogger(__name__)

# Whoever watches the work of a chain is told in words -- of a wait and of its end. The words
# name no group: who carries them on knows whose they are.
Tell = Callable[[str], Awaitable[None]]

# The stage the tokens are counted under: the extraction's own (`ExtractLoop._call_llm`).
_STAGE = "memory_extract"
_CUT = "mini extraction: the model's answer could not be used (length)"
_STOPPED = "mini extraction: the model's answer could not be used (stopped before its end)"
# How much of an answer that is not taken the journal keeps, as the extraction before this one
# kept it (`extract_loop._preview_text`); whoever keeps the answers gets them whole.
_SEEN = 240
# How many times in a row the list of one request is narrowed before the verdict goes up and the
# talk is cut. Not a setting: a door whose numbers come true needs one or two, and one whose
# numbers never do must not be asked without end.
_NARROWINGS = 6
_IN_PARTS = "mini extraction: the group is to be asked about in parts of its kinds"


class GroupInParts(Exception):
    """The list of memory of a group does not fit its request, and narrowing it would hide files
    of a kind without a date: the group is to be asked in parts of its kinds (TZ-mini 5.4.20).

    Not a trouble of the question but a sign to whoever stands over the chain. `parts` are the
    two parts, the names of their kinds; `memory` is what memory holds for the group, laid in by
    the chain that read it. The words are ours alone, with no figure and no word of the door,
    and the error is raised outside any `except`: the cutting tells a weight from a refusal by
    the words of an error and of what it came of, and lets this one up as it is.
    """

    def __init__(self, parts: Tuple[List[str], List[str]]) -> None:
        super().__init__(_IN_PARTS)
        self.parts = parts
        self.memory: Optional[Held] = None


@dataclass(frozen=True)
class Answer:
    """What a group answered: the text as the model sent it, the records that passed the rules
    and the notes of what the rules mended or threw away. `asked` and `talk` are the two messages
    the answer is to, as they went -- for whoever tells of the spill afterwards; «» when no one
    was asked. `model` is the model the answer says it came from -- the proxy may let a request
    fall to another than the one asked for; «» when the answer named none. `not_shown` is how many
    files of the group the request did not show because its list would not fit (TZ-mini 5.4.20)."""

    text: str
    records: List[Record]
    notes: List[Note]
    asked: str = ""
    talk: str = ""
    model: str = ""
    not_shown: int = 0


@dataclass(frozen=True)
class Unread:
    """An answer of a group that was not taken: cut at the output limit, or not the form. `text`
    is the answer as the model sent it, `why` the words of the error it was left with, `messages`
    the ids of the messages of the part it was asked about -- none where no one knew them, `model`
    the model the answer says it came from («» -- it named none)."""

    text: str
    why: str
    messages: Tuple[str, ...] = ()
    model: str = ""


@dataclass(frozen=True)
class Part:
    """A part of a session a group was asked about, and what it answered. The numbers of the
    messages in the answer are those of this part: its messages numbered anew, a long one cut
    as Viking cuts it."""

    messages: List[Message]
    answer: Answer


async def ask(
    vlm: Any,
    group: str,
    request: str,
    talk: str,
    shown: Shown,
    *,
    unread: Optional[List[Unread]] = None,
    tell: Optional[Tell] = None,
) -> Answer:
    """Ask the model the request of a group about the talk, once, and read its answer.

    `vlm` is Viking's model (`config.vlm.get_vlm_instance()`), `group` the name of the group for
    the journal, `request` and `talk` the two messages, `shown` what the request showed -- the
    normalizer checks the answer against it.

    Raises `AnswerCutAtTheLimit` for an answer cut at the output limit, `UnusableAnswer` for an
    answer the door stopped before its end and -- the normalizer's own -- for one that is not the
    form, and whatever the door raises that waiting cannot cure -- a request too heavy for it, a
    refusal -- as it came. An answer of the first three kinds is not lost with the error: the
    journal gets its beginning, `unread` -- when given -- the whole of it. `tell`, when given, is
    told of every wait for the door and of the answer that came after one, in the words the
    session's step has for its own waits; a telling that fails is written down and loses nothing.
    """
    messages = [{"role": "system", "content": request}, {"role": "user", "content": talk}]

    async def ask_the_door() -> Any:
        # No tools; the switch of thinking as the extraction's loop gives it.
        return await vlm.get_completion_async(messages=messages, thinking=False)

    waited = False

    async def tell_of_the_wait(
        failed_attempts: int, kind: str, wait: float, error: BaseException
    ) -> None:
        nonlocal waited
        waited = True
        logger.warning(
            "mini extraction of %s: the request failed (%s), attempt %d; asked again in %.0f s: %s",
            group,
            kind,
            failed_attempts,
            wait,
            error,
        )
        if tell is not None:
            # A telling that fails here is written down by `until_cured`, and the wait goes on.
            await tell(
                f"repeating: attempt {failed_attempts} failed ({kind}), next in {wait:.0f} s"
            )

    # Who answers is asked beside the answer (`openai_vlm.answered_by`): the proxy may let the
    # request fall to another model than the settings name. Forgotten first -- an answer that
    # names no model is not the work of the one that answered the question before.
    forget_who_answered()
    with bind_telemetry_stage(_STAGE):
        answer = await until_cured(
            ask_the_door,
            operation="mini extraction request",
            on_wait=tell_of_the_wait,
            wanted=answer_still_wanted,
        )
    model = answered_by()
    if waited and tell is not None:
        try:
            await tell("passed after repeats")
        except Exception as trouble:
            logger.warning(
                "mini extraction of %s: could not tell that the request passed after repeats: %s",
                group,
                trouble,
            )
    # The mark comes on the text of a request with no tools (`LengthCutText`) and on a
    # `VLMResponse` alike.
    text = answer if isinstance(answer, str) else (getattr(answer, "content", None) or "")
    if getattr(answer, "finish_reason", None) == "length":
        logger.warning(
            "mini extraction of %s: the answer was cut at the output limit, not read: %s",
            group,
            _beginning(text),
        )
        if unread is not None:
            unread.append(Unread(text=str(text), why=_CUT, model=model))
        raise AnswerCutAtTheLimit(_CUT)
    finish = getattr(answer, "finish_reason", None)
    if finish not in (None, "", "stop"):
        # The door stopped the answer before its end -- for its content, after it had begun: the
        # proxy hands such an answer on as it is. The parse would mend what there is of it into
        # some of its records without a word, so it is not read: an answer that cannot be used,
        # asked for again and then cut down to the message that earns it. The words of the error
        # are ours alone; the door's reason goes to the journal.
        logger.warning(
            "mini extraction of %s: the answer was stopped before its end (%s), not read: %s",
            group,
            finish,
            _beginning(text),
        )
        if unread is not None:
            unread.append(Unread(text=str(text), why=_STOPPED, model=model))
        raise UnusableAnswer(_STOPPED)
    try:
        records, notes = normalize(text, shown)
    except UnusableAnswer as error:
        # The words of the error are the normalizer's own and stay so -- the step tells a storm
        # from a refusal by the words of an error and of what it came of. So the same error
        # goes on, by a bare `raise`: a new one raised here would carry this one as its cause.
        logger.warning(
            "mini extraction of %s: the answer could not be read (%s): %s",
            group,
            error,
            _beginning(text),
        )
        if unread is not None:
            unread.append(Unread(text=str(text), why=str(error), model=model))
        raise
    _tell_of_the_thrown(group, notes)
    return Answer(text=text, records=records, notes=notes, asked=request, talk=talk, model=model)


def _beginning(text: str) -> str:
    """The beginning of an answer for the journal: its blanks made one, `_SEEN` signs at most."""
    seen = " ".join(str(text or "").split())
    return seen if len(seen) <= _SEEN else seen[: _SEEN - 3] + "..."


def _tell_of_the_thrown(group: str, notes: Iterable[Note]) -> None:
    """A line of the journal for every record the rules threw away (TZ-mini 6.1, 9.1): the group,
    the number the record has in the answer -- the one its note carries -- the rule, and what the
    model sent where the rule kept it. The text of the record is not written.
    """
    for note in notes:
        if not note.dropped:
            continue
        logger.warning(
            "mini extraction of %s: record %d of the answer was thrown away (%s)%s",
            group,
            note.index,
            note.rule,
            f": {note.was}" if note.was else "",
        )


async def asking_again(
    vlm: Any,
    group: str,
    request: str,
    talk: str,
    shown: Shown,
    *,
    unread: Optional[List[Unread]] = None,
    tell: Optional[Tell] = None,
) -> Answer:
    """`ask`, and again while the answer cannot be used: the main time and as many more as the
    step's quick repeats have, with their pauses. Gives the answer of the first attempt that can
    be used; raises the `UnusableAnswer` of the last one when none can. Whatever else `ask`
    raises goes up at once and is not asked for again. `unread`, when given, gets the answer of
    every attempt that was not taken; `tell` is told of the waits of every attempt.
    """
    retries, base_delay, max_delay = _the_steps_quick_repeats()

    async def one_attempt() -> Answer:
        return await ask(vlm, group, request, talk, shown, unread=unread, tell=tell)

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


def shown_of(
    kinds: Mapping[str, Kind],
    held: Held,
    all_kinds: Iterable[str],
    talk: Talk,
    memory: Optional[Held] = None,
) -> Shown:
    """What the request of a group showed the model, as the normalizer needs it.

    The folders and the files are those the request lists (`piqnyx_mini_request._listing`): under
    the folder of a kind of the group -- the folders memory holds and the folder of every file,
    never the folder of the kind itself; the one file of a kind when it is there. The days are
    those of the talk the request went with.

    `held` is what the request showed. When its list did not fit and it showed a part of the
    files (TZ-mini 5.4.20), `memory` is all that memory holds for the group: its files are there
    though the model did not see them (`Shown.live`). Not given -- all that is there was shown.
    Raises `ValueError` when a file shown is not of `memory`.
    """
    folders, files = _listed_of(kinds, held)
    live = None if memory is None else frozenset(_listed_of(kinds, memory)[1])
    return Shown(
        kinds=dict(kinds),
        folders=frozenset(folders),
        files=frozenset(files),
        all_kinds=frozenset(all_kinds),
        days=talk.days,
        first_day=talk.first_day,
        live=live,
    )


def _listed_of(kinds: Mapping[str, Kind], held: Held) -> Tuple[set, set]:
    """The folders and the files of the kinds of a group that a picture of memory holds."""
    under = tuple(f"{kind.base}/" for kind in kinds.values() if kind.base)
    files = {path for path in held.files if path.startswith(under)}
    folders = {path for path in held.folders if path.startswith(under)}
    folders |= {path.rsplit("/", 1)[0] for path in files}
    folders -= {kind.base for kind in kinds.values()}
    files |= {kind.file for kind in kinds.values() if kind.file and kind.name in held.whole}
    return folders, files


async def asked_about(
    vlm: Any,
    group: str,
    every: Iterable[MemoryTypeSchema],
    held: Held,
    messages: Sequence[Message],
    user: str = "",
    assistant: str = "",
    unnamed: bool = False,
    *,
    unread: Optional[List[Unread]] = None,
    tell: Optional[Tell] = None,
    only: Optional[Collection[str]] = None,
    may_part: bool = False,
) -> Answer:
    """Ask a group about the messages of a session -- a whole one or a part of it -- and read the
    answer (`asking_again`); `unread`, when given, gets the answers that were not taken, `tell`
    is told of the waits.

    `every` are all the kinds of the extraction, `held` what memory holds for the group
    (`held_of`), `user` and `assistant` the names of the sides («» -- the side is called by its
    role), `unnamed` says that the one file of the group holds no name yet. The numbers of the
    messages in the answer are those of this talk: a part of a session has numbers of its own.
    No messages -- no question, and an answer with nothing in it. Raises `ValueError` for a group
    no kind stands in.

    When the door says the request is too heavy, the longer of the two gives way, by its
    characters (TZ-mini 5.4.20). The talk is not shorter than the list -- the verdict goes up
    (`TooHeavyForTheDoor`), and whoever stands over the question cuts the talk. The list is
    longer -- it is narrowed (`narrowed`) and the question is asked again, with the line of what
    is left out; the answer says how many files that is (`Answer.not_shown`), the journal and
    `tell` are told of every narrowing. The verdict goes up all the same when a narrowing makes
    the list no shorter and after `_NARROWINGS` of them in a row.

    `only` are the names of the kinds of the group that are asked about, when the group is asked
    in parts of its kinds (TZ-mini 5.4.20). All goes by the part then: its request, its list of
    memory and the narrowing of it, and the rules of the answer -- a record laid under another
    kind of the group lies under no kind that was asked about and is thrown away; the part of
    that kind brings it. Raises `ValueError` when `only` is not a part of the kinds of the group.

    `may_part` says that whoever asks can ask the group in parts of its kinds instead. Then,
    when more than one kind is asked about and the narrowing would hide a file of a kind without
    a date -- leaving out the old days was not enough -- the list is not narrowed: `GroupInParts`
    is raised, with the kinds cut in two (`in_two`). Not when the model has answered in this very
    question -- an answer that was not taken came, and the same request asked again was found
    too heavy: the group has reached the model and is narrowed. The question knows of such an
    answer by `unread`; asked without it, it cannot tell.
    """
    if not messages:
        return Answer(text="", records=[], notes=[])
    every = list(every)
    if only is not None:
        held = of_the_kinds(group, every, held, only)
    kinds = {kind.name: kind for kind in asked_kinds(group, every, only)}
    # What the journal calls the one that is asked: the group, or the part of it by its kinds.
    called = group if only is None else name_of_the_part(group, every, only)
    talk = talk_of(ExtractContext(list(messages)).messages)
    view = Narrowed(held=held)
    kept = len(unread) if unread is not None else 0  # the answers not taken before this question
    before: Optional[Tuple[int, int]] = None  # the length of the list and the weight, last time
    narrowings = 0
    while True:
        left_out = sum(len(paths) for paths in view.hidden.values())
        asked = request(
            group,
            every,
            view.held,
            user,
            assistant,
            ranges=True,
            days=talk.table,
            unnamed=unnamed,
            not_shown=left_out,
            only=only,
        )
        shown = shown_of(
            kinds, view.held, (schema.memory_type for schema in every), talk, memory=held
        )
        # The verdict is taken inside the `except` and acted on after it is left: an error
        # raised while an `except` is open carries the one it handles, and the judges of the
        # step read the whole chain (`run_in_parts.go`).
        heavy: Optional[TooHeavyForTheDoor] = None
        try:
            answer = await asking_again(
                vlm, called, asked, talk.text, shown, unread=unread, tell=tell
            )
        except TooHeavyForTheDoor as verdict:
            heavy = verdict
        except Exception as error:
            if not door_refused_as_too_heavy(error):
                raise
            heavy = too_heavy_from_the_door(error)
        else:
            return replace(answer, not_shown=left_out) if left_out else answer
        listed = len("\n".join(shown_of_memory(group, every, view.held, left_out)))
        narrower: Optional[Narrowed] = None
        if narrowings < _NARROWINGS and listed > len(talk.text):
            room = _room_for_the_list(heavy, listed, len(asked) + len(talk.text), before)
            narrower = narrowed(group, every, held, room, talk.days)
            still_out = sum(len(paths) for paths in narrower.hidden.values())
            if len("\n".join(shown_of_memory(group, every, narrower.held, still_out))) >= listed:
                narrower = None  # nothing more to take off the list
        if narrower is None:
            raise heavy
        answered = unread is not None and len(unread) > kept
        if (
            may_part
            and not answered
            and len(kinds) > 1
            and _hides_a_file_without_a_date(narrower, kinds)
        ):
            raise GroupInParts(in_two(group, every, held, only))
        logger.warning(
            "mini extraction of %s: the request is too heavy for the door (%s) and its list of "
            "memory is longer than the talk (%d characters against %d); the list is narrowed: "
            "%d of %d files shown",
            called,
            heavy,
            listed,
            len(talk.text),
            len(narrower.held.files),
            len(held.files),
        )
        if tell is not None:
            try:
                await tell(
                    f"narrowing the list of memory: {len(narrower.held.files)} of "
                    f"{len(held.files)} files shown; too heavy for the door ({heavy})"
                )
            except Exception as trouble:
                logger.warning(
                    "mini extraction of %s: could not tell of the narrowing of the list: %s",
                    called,
                    trouble,
                )
        if heavy.charge is not None:
            before = (listed, heavy.charge)
        narrowings += 1
        view = narrower


def _hides_a_file_without_a_date(narrower: Narrowed, kinds: Mapping[str, Kind]) -> bool:
    """Whether a narrowed list leaves out a file of a kind that has no date in its path: the
    old days of a kind with a date are the first to go, and nothing is lost with them."""
    return any(name in kinds and YEAR not in kinds[name].parts for name in narrower.hidden)


def _room_for_the_list(
    heavy: TooHeavyForTheDoor, listed: int, body: int, before: Optional[Tuple[int, int]]
) -> int:
    """How many characters the list of a request may take at the next try.

    `heavy` is the verdict of the door, `listed` the length of the list now, `body` that of the
    whole request with its talk, `before` the length of the list and the weight at the verdict
    before this one. The door names the weight and the ceiling in tokens: what is over is taken
    off the list by what a character weighs -- the first time by the whole body, afterwards by
    what the last narrowing bought (the paths of a list weigh less than the words around them).
    A verdict without numbers halves the list. Always less than the list is now; under nought
    when the list is not what is too heavy. The number is only the size of the step: the door
    weighs every request anew.
    """
    charge, ceiling = heavy.charge, heavy.ceiling
    if charge is None or ceiling is None or charge <= ceiling or body <= 0:
        return listed // 2
    a_character = charge / body
    if before is not None:
        shed, lighter = before[0] - listed, before[1] - charge
        if shed > 0 and lighter > 0:
            a_character = lighter / shed
    return min(listed - math.ceil((charge - ceiling) / a_character), listed - 1)


async def asked_in_parts(
    vlm: Any,
    group: str,
    every: Iterable[MemoryTypeSchema],
    held: Held,
    messages: Sequence[Message],
    user: str = "",
    assistant: str = "",
    unnamed: bool = False,
    *,
    on_part_done: Optional[OnPartDone] = None,
    on_split: Optional[OnSplit] = None,
    on_cut_inside: Optional[OnCutInside] = None,
    on_refused: Optional[OnRefused] = None,
    unread: Optional[List[Unread]] = None,
    tell: Optional[Tell] = None,
    only: Optional[Collection[str]] = None,
    may_part: bool = False,
) -> List[Part]:
    """Ask a group about the messages of a session in the parts the door takes (`run_in_parts`);
    the parts that passed, in the order of the talk.

    What is asked of a part is `asked_about`, with the same memory, names and hint for every
    part, and of the same kinds of the group (`only`). The four calls are those of
    `run_in_parts` and are told what it tells: a part done, a cut by weight, a cut inside one
    turn, a message left out. Raises what `run_in_parts` raises when the content or the ceiling
    cannot explain the trouble (`RefusedBeyondMeasure`, `TurnTooHeavy`), and any error that is
    neither a weight nor a refusal of the content, as it came. No messages -- no parts.

    `may_part` says that the caller can ask the group in parts of its kinds (`GroupInParts`):
    the sign may come while nothing of this asking has reached the model -- no answer, no
    refusal of the content, no answer that could not be used. After that what was done is not
    thrown away for a parting, and a list that does not fit is narrowed.
    """
    if not messages:
        return []
    every = list(every)
    called = group if only is None else name_of_the_part(group, every, only)
    reached = False  # whether a question of these has got past the weighing of the door

    async def one_part(part: List[Message]) -> Part:
        nonlocal reached
        seen: List[Unread] = []
        try:
            answer = await asked_about(
                vlm,
                group,
                every,
                held,
                part,
                user,
                assistant,
                unnamed,
                unread=seen,
                tell=tell,
                only=only,
                may_part=may_part and not reached,
            )
        except (TooHeavyForTheDoor, GroupInParts):
            raise  # the weighing of the door, or our own sign: the model was not asked
        except BaseException:
            reached = True
            raise
        finally:
            # Whether the part passed or not: the answers it did not take, with its messages.
            if unread is not None:
                ids = tuple(message.id for message in part)
                unread.extend(replace(item, messages=ids) for item in seen)
        reached = True
        return Part(messages=list(part), answer=answer)

    return await run_in_parts(
        list(messages),
        one_part,
        on_part_done=on_part_done,
        on_split=on_split,
        on_cut_inside=on_cut_inside,
        refused=refused_for_its_content,
        on_refused=on_refused,
        operation=f"mini extraction of {called}",
    )
