# piqnyx: what could not be laid where it was going goes to the folder «unclassified» (PLAN-neraz).
# SPDX-License-Identifier: AGPL-3.0
"""The folder «unclassified»: the sink for whatever could not be put in its place, or was
saved from a failure, so that it is not lost (PLAN-neraz).

It lies at the top of a memory tree, `<memory root>/unclassified`, beside the folders of the
kinds: `viking://user/<user>/memories/unclassified` for the user's own memory,
`viking://user/<user>/peers/<peer>/memories/unclassified` for the memory about a peer, so a
peer sees its own and never another's. The code makes it, no template of a kind: no kind of
memory names it, so the extraction and the merge never write into it, and the memory tools
never show it to the models that write memory (`tools.optimize_search_result`).

Eva finds it by the search, as any memory: each file is indexed the way any memory file is
(`MemoryUpdater._vectorize_memories`, a leaf of the kind `memory`), by its content alone -- the
mark is for whoever reads the file, not for what the search goes by; a record of a delete holds
no fact and is not indexed, the file it speaks of stays and is found as always. The folder
carries the two descriptions a search goes down by -- the records of levels 0 and 1, as
upstream gives its preset folders (`DirectoryInitializer`). Without them a server with a
reranker, which goes down folder by folder, would never reach the files.

A file holds the thing as it was, without a retelling, under a mark of why it is here and
where from. The mark stands twice: as the first lines of the body, since the read and the
recall show the body only (`/content/read` cuts the hidden fields away), and for the code as
the field `unclassified` of the file's hidden fields. Any path puts down its own through
`put_unclassified`; the merge of memory is the first.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from openviking.session.memory.dataclass import MemoryFile
from openviking.session.memory.utils.memory_file_utils import MemoryFileUtils
from openviking_cli.utils import get_logger

logger = get_logger(__name__)

UNCLASSIFIED = "unclassified"
_MEMORIES = "memories"
# What was intended, in the words of the mark.
_ACTION_WORDS = {"write": "новый файл", "edit": "правка файла", "delete": "удаление файла"}

FOLDER_ABSTRACT = (
    "Неразобранное: то, что не удалось разложить по видам памяти, и то, что было спасено при "
    "сбое. Каждый файл говорит, почему он здесь и откуда."
)
FOLDER_OVERVIEW = (
    "Сюда код кладёт то, что иначе потерялось бы: правки памяти, которые не удалось слить с "
    "памятью, и другое, что не удалось разобрать. Содержимое каждого файла лежит как есть, без "
    "пересказа. Первые строки файла -- пометка: что не удалось и на каком шаге, из какого "
    "архива и каких сообщений, куда шло. Ищется поиском, как обычная память."
)


@dataclass
class Unclassified:
    """One thing to lay aside, with the mark of why and from where.

    `content` is the thing as it is; `kind` names the path that lays it, in Latin letters, and
    starts the file's name; `step` and `why` are the path's own words for what was being done
    and what failed. The source, the intended place and `details` are whatever the path knows;
    what it does not know it leaves empty. `intended_action` says what was intended, and the
    mark says it in words: `write` -- a new file (and anything to be written), `edit` -- an
    edit of a file that is there, `delete` -- a delete of a file that is there.
    """

    content: str
    kind: str
    step: str
    why: str
    memory_root: str
    archive_uri: Optional[str] = None
    session_id: Optional[str] = None
    message_ids: List[str] = field(default_factory=list)
    intended_memory_type: Optional[str] = None
    intended_uri: Optional[str] = None
    intended_action: str = "write"
    intended_fields: Dict[str, Any] = field(default_factory=dict)
    details: Dict[str, Any] = field(default_factory=dict)
    # (Вит 06.12, находка Д) the other sources of the very same thing: archive, session,
    # extraction each; their messages are in `message_ids` with the first one's.
    also_from: List[Dict[str, Optional[str]]] = field(default_factory=list)


def memory_root_of(uri: Optional[str]) -> Optional[str]:
    """`viking://user/<space>/memories` of an address inside a memory tree, or None."""
    marker = f"/{_MEMORIES}/"
    text = str(uri or "")
    at = text.find(marker)
    if at < 0:
        return None
    return text[: at + len(marker) - 1]


def is_unclassified_uri(uri: Optional[str]) -> bool:
    """Whether an address lies in a folder «unclassified» at the top of a memory tree."""
    text = str(uri or "").rstrip("/")
    return f"/{_MEMORIES}/{UNCLASSIFIED}/" in text or text.endswith(f"/{_MEMORIES}/{UNCLASSIFIED}")


def unclassified_folder(memory_root: str) -> str:
    return f"{memory_root.rstrip('/')}/{UNCLASSIFIED}"


def _file_name(item: Unclassified) -> str:
    # The same thing for the same place is one file: a path that lays it aside twice does not
    # make two copies of it.
    digest = hashlib.sha256(
        f"{item.intended_uri or ''}\n{item.content}".encode("utf-8")
    ).hexdigest()[:16]
    kind = re.sub(r"[^a-z0-9_]+", "_", item.kind.lower()).strip("_") or "item"
    return f"{kind}_{digest}.md"


def _messages_words(message_ids: List[str]) -> str:
    if len(message_ids) == 1:
        return f"сообщение {message_ids[0]}"
    return f"сообщения {message_ids[0]}…{message_ids[-1]} ({len(message_ids)})"


def _mark_words(item: Unclassified) -> str:
    """The mark as the first lines of the body, for Eva and for whoever reads the file."""
    lines = [f"Неразобранное. Шаг: {item.step}. Что не удалось: {item.why}."]
    origin = []
    if item.archive_uri:
        origin.append(f"архив {item.archive_uri}")
    if item.session_id:
        origin.append(f"сессия {item.session_id}")
    if item.message_ids:
        origin.append(_messages_words(item.message_ids))
    named = {(item.archive_uri, item.session_id)}
    for other in item.also_from:
        source = (other.get("archive_uri"), other.get("session_id"))
        if source in named:
            # A source already named is not named again.
            continue
        named.add(source)
        also = [
            words
            for words in (
                f"архив {other['archive_uri']}" if other.get("archive_uri") else "",
                f"сессия {other['session_id']}" if other.get("session_id") else "",
            )
            if words
        ]
        if also:
            origin.append("также " + ", ".join(also))
    if origin:
        lines.append("Откуда: " + "; ".join(origin) + ".")
    intended = ", ".join(part for part in (item.intended_memory_type, item.intended_uri) if part)
    if intended:
        lines.append(f"Задумано: {_ACTION_WORDS[item.intended_action]} {intended}.")
    return "\n".join(lines)


def _mark(item: Unclassified, at: str) -> Dict[str, Any]:
    """The same mark for the code: the file's hidden field `unclassified`."""
    return {
        "kind": item.kind,
        "step": item.step,
        "why": item.why,
        "at": at,
        "archive_uri": item.archive_uri,
        "session_id": item.session_id,
        "message_ids": list(item.message_ids),
        "also_from": [dict(other) for other in item.also_from],
        "intended": {
            "memory_type": item.intended_memory_type,
            "uri": item.intended_uri,
            "action": item.intended_action,
            "fields": dict(item.intended_fields),
        },
        "details": dict(item.details),
    }


async def _ensure_folder(memory_root: str, *, ctx: Any, viking_fs: Any, vikingdb: Any) -> None:
    """The folder with its two descriptions, made once; and, where there is an index, its
    records of levels 0 and 1, the way upstream seeds its preset folders -- at every write into
    the folder, so a record lost after the folder was made comes back with the next thing laid
    there (upstream's function sets only a record that is not there)."""
    folder = unclassified_folder(memory_root)
    if not await viking_fs.exists(f"{folder}/.abstract.md", ctx=ctx):
        await viking_fs.write_context(
            uri=folder,
            abstract=FOLDER_ABSTRACT,
            overview=FOLDER_OVERVIEW,
            is_leaf=False,
            ctx=ctx,
        )
    if not vikingdb:
        return
    from openviking.core.directories import DirectoryDefinition, DirectoryInitializer
    from openviking.core.namespace import user_space_fragment

    try:
        await DirectoryInitializer(vikingdb, viking_fs)._ensure_directory_l0_l1_vectors(
            uri=folder,
            parent_uri=memory_root,
            defn=DirectoryDefinition(
                path=UNCLASSIFIED, abstract=FOLDER_ABSTRACT, overview=FOLDER_OVERVIEW
            ),
            owner_space=user_space_fragment(ctx),
            ctx=ctx,
        )
    except Exception as error:
        # As upstream with the index of a memory file: the file stands, the index is told of.
        logger.warning(
            "[unclassified] the folder %s is written, its records for the search are not: %s",
            folder,
            error,
        )


async def put_unclassified(
    items: List[Unclassified],
    *,
    ctx: Any,
    viking_fs: Any,
    vikingdb: Any = None,
    registry: Any = None,
) -> List[str]:
    """Lay every item into the folder «unclassified» of its memory root, index each file by its
    content alone (a record of a delete not at all), and give back the address of each item's
    file, in the order of the items.

    A failure to write is raised as it came: nothing is passed off as laid aside. A failure to
    index is written to the log and the file stays, as upstream does for a memory file.
    """
    if not items:
        return []
    unknown = sorted({item.intended_action for item in items} - set(_ACTION_WORDS))
    if unknown:
        # Before anything is written: the mark would not say what was intended.
        raise ValueError(f"[unclassified] intended actions not known: {unknown}")
    if viking_fs is None:
        raise RuntimeError("[unclassified] VikingFS is not available: nothing can be laid aside")
    at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    for memory_root in dict.fromkeys(item.memory_root for item in items):
        await _ensure_folder(memory_root, ctx=ctx, viking_fs=viking_fs, vikingdb=vikingdb)
    uris: List[str] = []
    for item in items:
        uri = f"{unclassified_folder(item.memory_root)}/{_file_name(item)}"
        body = f"{_mark_words(item)}\n\n{item.content}"
        await viking_fs.write_file(
            uri,
            MemoryFileUtils.write(
                MemoryFile(uri=uri, content=body, extra_fields={UNCLASSIFIED: _mark(item, at)})
            ),
            ctx=ctx,
        )
        uris.append(uri)
    indexed = {
        uri: item.content
        for item, uri in zip(items, uris, strict=True)
        if item.intended_action != "delete"
    }
    if vikingdb and indexed:
        from openviking.session.memory.memory_updater import MemoryUpdater, MemoryUpdateResult

        result = MemoryUpdateResult()
        for uri in indexed:
            result.add_written(uri)
        updater = MemoryUpdater(registry=registry, vikingdb=vikingdb)
        # Upstream's way of indexing a memory file, which reads the file it indexes: here it
        # reads the content alone, so the mark stays out of the index. No kind of memory: the
        # text of the index is the content as it is.
        updater._viking_fs = _ContentAlone(indexed)
        await updater._vectorize_memories(result, ctx)
    return uris


class _ContentAlone:
    """What `MemoryUpdater._vectorize_memories` reads for the files it indexes here: each
    file's content alone, without the mark. The function reads the storage through
    `read_file` and nothing else."""

    def __init__(self, texts: Dict[str, str]):
        self._texts = texts

    async def read_file(self, uri: str, ctx: Any = None, **_kwargs: Any) -> str:
        return self._texts[uri]
