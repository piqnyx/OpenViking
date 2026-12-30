# piqnyx: a spill of mini extractions -- every group of kinds asked about one talk (TZ-mini 3).
# SPDX-License-Identifier: AGPL-3.0
"""A spill of mini extractions: what it is made of.

A spill asks every group of kinds of memory about the talk of a session, a chain a group
(`piqnyx_mini_chain`). Before it asks, it must know which kinds it can ask about and how to call
the two sides of the talk.

The kinds. A group is made by the shape of a kind's path (`piqnyx_mini_groups.place_of`), and a
kind whose path has a shape the groups do not know -- Viking's own `tools` and `skills` have one
-- cannot stand in a group. Such a kind is left out of the spill, with the reason, and the rest
goes on (TZ-mini 3.1.1): one kind does not bring down the extraction of all the others. The price
is that a template of ours with a slip in its path is left out the same way, so whoever runs the
spill tells of every kind left out.

The names. The request of a group calls the human and the assistant by their names (TZ-mini 3.3).
The name of the human stands in the field `name` of the profile, that of the assistant in the
field `name` of its card (`identity`); the fields are kept in the hidden block of the file. No
file, no such field -- the profile as it was kept before the field -- or an empty field: no name,
and the side is called by its role. A reading that failed in any other way goes up to the caller:
taken for «no name», it would send the spill the way of the first time without a word.

The chain of a group. `chain_of` reads what memory holds for the group and asks the group about
the talk in the parts the door takes (`piqnyx_mini_chain.asked_in_parts`). The trouble of a group
is its own (TZ-mini 7.1): a message the door will not read is left out and told of; a chain that
fell altogether -- more messages refused than the content can explain, a piece nothing is left to
cut of, a storage that failed, a fault of ours -- raises nothing: it comes back as a chain that
fell, with the words of its error and nothing of what it had asked before, and the other groups
go on (TZ-mini 14.3). Only a cancel and «no one waits for the answer» go up.

A group in parts. The list of what memory holds for a group grows, and one day the request of a
group of several kinds does not fit the door even with the old days left out. The chain then
gives a sign (`piqnyx_mini_chain.GroupInParts`) and `chains_of` asks the group in two parts of
its kinds, a chain a part, one after another -- a part that does not fit either is parted the
same way, and one kind alone is narrowed (TZ-mini 5.4.20). A part is called by the group and its
kinds («life[activities,diary]») wherever a group is called: in the journal, in what the caller
is told, in what the spill brings. The memory of the group is read once.

The spill. `spill` puts these together in the order of TZ-mini 3.3. With both names in memory
every group is asked at once, the names in its request. With a name missing the two groups whose
files hold the names are asked first, at once -- the one without a name with the hint about it;
then the names are read again, and the other groups are asked at once, with the names if they are
there by then and by the roles if not. A wave waits for all its chains. When every chain fell,
the spill raises (`EveryChainFell`), in words of its own and with no cause inside: the step over
it judges an error by the words of it and of its causes, and a foreign «400» or «timeout» there
would have it cut every chain or wait without an end; what each chain fell with is in the journal
and was told to the caller. A message that carries a peer is asked about as any other: a mini
extraction keeps the user's own memory only (TZ-mini 5.1).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Collection,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from openviking.message import Message
from openviking.session.memory.dataclass import MemoryTypeSchema
from openviking.session.memory.piqnyx_mini_chain import (
    GroupInParts,
    Part,
    Unread,
    asked_in_parts,
)
from openviking.session.memory.piqnyx_mini_groups import groups_of, place_of
from openviking.session.memory.piqnyx_mini_held import held_of
from openviking.session.memory.piqnyx_mini_narrowing import name_of_the_part, of_the_kinds
from openviking.session.memory.piqnyx_mini_normalizer import Kind
from openviking.session.memory.piqnyx_mini_request import Held, shown_of_memory
from openviking.session.memory.utils.memory_file_utils import MemoryFileUtils
from openviking.utils.piqnyx_persistence import AnswerNoLongerWanted
from openviking_cli.exceptions import NotFoundError

if TYPE_CHECKING:
    from openviking.server.identity import RequestContext
    from openviking.storage.viking_fs import VikingFS

logger = logging.getLogger(__name__)

# A message of a group's talk the door would not read, and the error it was refused with.
OnRefused = Callable[[str, Message, BaseException], Awaitable[None]]
# A group whose chain fell altogether, and the error it fell with.
OnFell = Callable[[str, BaseException], Awaitable[None]]
# What a group says of its work to whoever watches it -- a wait for the door, a cut by weight --
# in the words the session's step has for its own; the group is named beside them.
OnStage = Callable[[str, str], Awaitable[None]]

# The kinds whose one file holds the name of a side of the talk (TZ-mini 3.3).
USER_KIND = "profile"
ASSISTANT_KIND = "identity"
_NAME = "name"


def known_to_the_groups(
    schemas: Iterable[MemoryTypeSchema],
) -> Tuple[List[MemoryTypeSchema], Dict[str, str]]:
    """The kinds a spill can ask about, in the order given, and the kinds it leaves out.

    A kind is left out when the groups cannot place it (`place_of` raises): its name and what
    was said of it. Whoever runs the spill tells of them.
    """
    taken: List[MemoryTypeSchema] = []
    left_out: Dict[str, str] = {}
    for schema in schemas:
        try:
            place_of(schema)
        except ValueError as reason:
            left_out[schema.memory_type] = str(reason)
        else:
            taken.append(schema)
    return taken, left_out


async def names_of(
    kinds: Mapping[str, Kind], root: str, viking_fs: "VikingFS", ctx: "RequestContext"
) -> Tuple[str, str]:
    """The names of the human and of the assistant, each «» when memory holds none.

    `kinds` are the kinds of the spill by their names, `root` the address of the user's memory
    («viking://user/<space>/memories»). A side whose kind is not among the kinds has no name, and
    no file is read for it.
    """
    return (
        await _name_in(kinds.get(USER_KIND), root, viking_fs, ctx),
        await _name_in(kinds.get(ASSISTANT_KIND), root, viking_fs, ctx),
    )


async def _name_in(
    kind: Kind | None, root: str, viking_fs: "VikingFS", ctx: "RequestContext"
) -> str:
    """The name the one file of a kind holds in its field `name`, without the blanks at its edges."""
    if kind is None or not kind.file:
        return ""
    try:
        raw = await viking_fs.read_file(f"{root.rstrip('/')}/{kind.file}", ctx=ctx)
    except NotFoundError:
        return ""
    name = MemoryFileUtils.read(raw).extra_fields.get(_NAME)
    return name.strip() if isinstance(name, str) else ""


@dataclass(frozen=True)
class Chain:
    """What the chain of a group brought of a talk.

    `parts` are the parts of the talk it asked about, each with its answer; `refused` the messages
    it left out, each with the words of the refusal. `fell` are the words of the error the chain
    fell with altogether -- «» when it did not; a chain that fell brings no parts. `unread` are
    the answers the chain did not take -- cut at the limit, or not the form -- whether it stands
    or fell. `kinds` are the names of the kinds it was asked about: all the kinds of the group,
    or a part of them when the group is asked in parts (TZ-mini 5.4.20).
    """

    group: str
    parts: List[Part] = field(default_factory=list)
    refused: List[Tuple[str, str]] = field(default_factory=list)
    fell: str = ""
    unread: List[Unread] = field(default_factory=list)
    kinds: Tuple[str, ...] = ()


async def chain_of(
    vlm: Any,
    group: str,
    every: Iterable[MemoryTypeSchema],
    messages: Sequence[Message],
    root: str,
    viking_fs: "VikingFS",
    ctx: "RequestContext",
    user: str = "",
    assistant: str = "",
    unnamed: bool = False,
    *,
    on_refused: Optional[OnRefused] = None,
    on_fell: Optional[OnFell] = None,
    on_stage: Optional[OnStage] = None,
    only: Optional[Collection[str]] = None,
    name: Optional[str] = None,
    memory: Optional[Held] = None,
) -> Chain:
    """The chain of a group in a spill: what memory holds for the group is read, the group is
    asked about the messages in the parts the door takes, and what came of it is given back.

    `every` are all the kinds of the spill, `root` the address of the user's memory, `user` and
    `assistant` the names of the sides, `unnamed` says that the one file of the group holds no
    name yet. `on_refused` is told of every message left out, `on_fell` of the chain's fall; a
    fall that could not be told of is a fall all the same. `on_stage` is told of the chain's
    waits for the door and of its cuts by weight, as the step tells of its own (`session.py`); a
    telling that fails is written down and stops nothing. Raises only a cancel,
    `AnswerNoLongerWanted` and the sign that the group is to be asked in parts of its kinds.

    A group asked in parts (`chains_of`): `only` are the kinds this chain asks about, `name` what
    it is called -- in the journal, to the three calls and in what it brings -- and `memory` what
    memory holds for the group, read by the chain before it. `GroupInParts` is not a fall: it
    goes up with the memory this chain read.
    """
    every = list(every)
    of_the_group = groups_of(every).get(group, {})
    kinds = tuple(sorted(of_the_group if only is None else only))
    called = name or group
    refused: List[Tuple[str, str]] = []
    unread: List[Unread] = []

    async def left_out(message: Message, error: BaseException) -> None:
        refused.append((message.id, str(error)))
        if on_refused is not None:
            await on_refused(called, message, error)

    async def say(words: str) -> None:
        if on_stage is None:
            return
        try:
            await on_stage(called, words)
        except Exception as trouble:
            logger.warning("mini extraction of %s: could not tell of its work: %s", called, trouble)

    async def cut(part: List[Message], heavy: Any) -> None:
        await say(
            f"cutting: {len(part)} messages are too heavy for the door ({heavy}); halves by turns"
        )

    async def cut_inside(part: List[Message], how: str, heavy: Any) -> None:
        first = part[0].id if part else "?"
        words = {
            "lighter": "tool outputs as previews",
            "messages": "halves by messages",
            "text": f"message {first} in two pieces by its text",
        }.get(how, how)
        await say(
            f"cutting inside one turn ({len(part)} messages, first {first}): {words}; "
            f"too heavy for the door ({heavy})"
        )

    held = memory
    try:
        if held is None:
            held = await held_of(of_the_group, root, viking_fs, ctx)
        # How much of memory the group is shown (TZ-mini 5.4.20): the list grows with memory, and
        # its growth is to be seen here long before a request stops fitting the door. A chain
        # that asks about a part of the kinds tells of the part.
        asked = held if only is None else of_the_kinds(group, every, held, only)
        shown = "\n".join(shown_of_memory(group, every, asked))
        logger.info(
            "mini extraction of %s: memory holds %d folders, %d files and %d whole files for the "
            "group; the request shows them in %d lines, %d characters",
            called,
            len(asked.folders),
            len(asked.files),
            len(asked.whole),
            shown.count("\n") + 1 if shown else 0,
            len(shown),
        )
        parts = await asked_in_parts(
            vlm,
            group,
            every,
            held,
            messages,
            user,
            assistant,
            unnamed,
            on_split=cut,
            on_cut_inside=cut_inside,
            on_refused=left_out,
            unread=unread,
            tell=say,
            only=only,
            may_part=True,
        )
    except AnswerNoLongerWanted:
        raise
    except GroupInParts as sign:
        sign.memory = held
        raise
    except Exception as error:
        logger.exception(
            "mini extraction of %s fell; the group is left out of this spill: %s", called, error
        )
        if on_fell is not None:
            try:
                await on_fell(called, error)
            except Exception as trouble:
                logger.warning(
                    "mini extraction of %s: its fall could not be told of: %s", called, trouble
                )
        # An error that says nothing is told by its kind: «» would read as a chain that stands.
        return Chain(
            group=called,
            refused=refused,
            fell=str(error) or type(error).__name__,
            unread=unread,
            kinds=kinds,
        )
    return Chain(group=called, parts=parts, refused=refused, unread=unread, kinds=kinds)


async def chains_of(
    vlm: Any,
    group: str,
    every: Iterable[MemoryTypeSchema],
    messages: Sequence[Message],
    root: str,
    viking_fs: "VikingFS",
    ctx: "RequestContext",
    user: str = "",
    assistant: str = "",
    unnamed: bool = False,
    *,
    on_refused: Optional[OnRefused] = None,
    on_fell: Optional[OnFell] = None,
    on_stage: Optional[OnStage] = None,
    only: Optional[Collection[str]] = None,
    memory: Optional[Held] = None,
) -> List[Chain]:
    """The chains of a group in a spill: the one chain of the group, or -- when its list of
    memory does not fit the door and the chain gives the sign (`GroupInParts`) -- the chains of
    the two parts of its kinds, one after another, each got the same way (TZ-mini 5.4.20).

    The words are those of `chain_of`; `only` and `memory` are for the parts. A parting is
    written into the journal and told to `on_stage` by the name of what was parted. Raises what
    `chain_of` raises but the sign.
    """
    every = list(every)
    name = group if only is None else name_of_the_part(group, every, only)
    sign: Optional[GroupInParts] = None
    try:
        return [
            await chain_of(
                vlm,
                group,
                every,
                messages,
                root,
                viking_fs,
                ctx,
                user,
                assistant,
                unnamed,
                on_refused=on_refused,
                on_fell=on_fell,
                on_stage=on_stage,
                only=only,
                name=name,
                memory=memory,
            )
        ]
    except GroupInParts as given:
        sign = given
    kinds = " | ".join(", ".join(sorted(part)) for part in sign.parts)
    logger.warning(
        "mini extraction of %s: its list of memory does not fit the door with the talk; the "
        "group is asked in parts of its kinds: %s",
        name,
        kinds,
    )
    if on_stage is not None:
        try:
            await on_stage(name, f"asking in parts of the kinds: {kinds}")
        except Exception as trouble:
            logger.warning("mini extraction of %s: could not tell of its work: %s", name, trouble)
    chains: List[Chain] = []
    for part in sign.parts:
        chains += await chains_of(
            vlm,
            group,
            every,
            messages,
            root,
            viking_fs,
            ctx,
            user,
            assistant,
            unnamed,
            on_refused=on_refused,
            on_fell=on_fell,
            on_stage=on_stage,
            only=part,
            memory=sign.memory,
        )
    return chains


@dataclass(frozen=True)
class Spill:
    """What a spill brought: the chains by their groups, in the order of the groups' names. A
    group that was asked in parts of its kinds stands there as its parts, each by its own name
    (`chains_of`).

    `left_out` are the kinds the spill could not ask about, each with the reason. `first` are the
    groups asked first because a name was missing -- none when both names were there; `user` and
    `assistant` are the names the other groups were asked with («» -- by the role).
    """

    chains: Dict[str, Chain] = field(default_factory=dict)
    left_out: Dict[str, str] = field(default_factory=dict)
    user: str = ""
    assistant: str = ""
    first: Tuple[str, ...] = ()


class EveryChainFell(Exception):
    """Every chain of a spill fell: not the trouble of a group. The words are ours alone and the
    error holds no cause -- the step judges an error by the words of it and of its causes."""

    def __init__(self) -> None:
        super().__init__("every group of the mini extraction fell")


async def spill(
    vlm: Any,
    schemas: Iterable[MemoryTypeSchema],
    messages: Sequence[Message],
    root: str,
    viking_fs: "VikingFS",
    ctx: "RequestContext",
    *,
    on_refused: Optional[OnRefused] = None,
    on_fell: Optional[OnFell] = None,
    on_stage: Optional[OnStage] = None,
) -> Spill:
    """Ask every group of kinds about the messages of a session; what came of it.

    `schemas` are the kinds of the extraction, `root` the address of the user's memory.
    `on_refused`, `on_fell` and `on_stage` are told what the chains tell (`chain_of`). No messages
    or no kind the groups know -- nothing is read and no one is asked. Raises `EveryChainFell`
    when every chain fell, whatever the reading of the names raises, a cancel and
    `AnswerNoLongerWanted`.
    """
    if not messages:
        return Spill()
    taken, left_out = known_to_the_groups(schemas)
    for name, reason in left_out.items():
        logger.warning("mini extraction: the kind %s is left out of the spill: %s", name, reason)
    groups = groups_of(taken)
    if not groups:
        return Spill(left_out=left_out)
    with_a_peer = sum(1 for message in messages if getattr(message, "peer_id", None))
    if with_a_peer:
        logger.warning(
            "mini extraction: %d message(s) carry a peer; they are asked about as the user's own",
            with_a_peer,
        )
    kinds = {name: kind for of_a_group in groups.values() for name, kind in of_a_group.items()}
    done: Dict[str, List[Chain]] = {}

    async def wave(asked: Sequence[str], user: str, assistant: str, unnamed: Set[str]) -> None:
        """The chains of these groups, all at once; the wave waits for every one of them."""
        chains = await asyncio.gather(
            *(
                chains_of(
                    vlm,
                    group,
                    taken,
                    messages,
                    root,
                    viking_fs,
                    ctx,
                    user,
                    assistant,
                    group in unnamed,
                    on_refused=on_refused,
                    on_fell=on_fell,
                    on_stage=on_stage,
                )
                for group in asked
            ),
            return_exceptions=True,
        )
        for group, of_the_group in zip(asked, chains, strict=True):
            if isinstance(of_the_group, BaseException):  # a cancel, or no one waits for the answer
                raise of_the_group
            done[group] = of_the_group

    user, assistant = await names_of(kinds, root, viking_fs, ctx)
    first: Tuple[str, ...] = ()
    if not (user and assistant):
        # The first time (TZ-mini 3.3): the two whose files hold the names, then the names anew.
        first = tuple(group for group in groups if group in (USER_KIND, ASSISTANT_KIND))
    if first:
        unnamed = {
            kind for kind, name in ((USER_KIND, user), (ASSISTANT_KIND, assistant)) if not name
        }
        await wave(first, user, assistant, unnamed)
        user, assistant = await names_of(kinds, root, viking_fs, ctx)
    await wave([group for group in groups if group not in first], user, assistant, set())

    # A group asked in parts of its kinds stands as its parts, by their names, where it stood.
    chains = {chain.group: chain for group in groups for chain in done[group]}
    fell = [group for group, chain in chains.items() if chain.fell]
    logger.info(
        "mini extraction: %d groups asked, %d records, %d thrown away, %d messages left out, "
        "%d groups fell",
        len(chains),
        sum(len(part.answer.records) for chain in chains.values() for part in chain.parts),
        sum(
            note.dropped
            for chain in chains.values()
            for part in chain.parts
            for note in part.answer.notes
        ),
        sum(len(chain.refused) for chain in chains.values()),
        len(fell),
    )
    if len(fell) == len(chains):
        raise EveryChainFell()
    return Spill(chains=chains, left_out=left_out, user=user, assistant=assistant, first=first)
