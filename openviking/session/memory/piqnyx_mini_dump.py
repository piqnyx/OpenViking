# piqnyx: what a spill of mini extractions brought, laid as a file to read (TZ-mini 3.2).
# SPDX-License-Identifier: AGPL-3.0
"""What a spill of mini extractions brought, laid as one file in the folder of the archive.

Temporary: until the records of a spill are written into memory, this file is all an extraction
leaves, and it goes when the writing comes (TZ-mini 3.2). It is there to be read after a run on
the server: for every group what was asked as it went, what the model answered as it came, the
records that passed the normalizer and its notes, the messages left out, the answers that were not
taken -- whole, each with the words of why -- and the words a chain fell with; the kinds left out
of the spill, the names of the sides and the groups asked first.

The talk is the same for the groups of a spill, so it lies in the file once, among `talks`, and a
part names it by its number there. `text_of` is a plain function of what the spill brought: one
spill, one text. A file that could not be written is an error, not a line in the journal -- for as
long as the file is the only thing an extraction leaves.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Dict

from openviking.session.memory.piqnyx_mini_spill import Spill

if TYPE_CHECKING:
    from openviking.server.identity import RequestContext
    from openviking.storage.viking_fs import VikingFS

NAME = "mini_extraction.json"


def text_of(spilt: Spill) -> str:
    """What a spill brought, as the text of the file: JSON a human can read."""
    talks: Dict[str, int] = {}
    groups: Dict[str, Any] = {}
    for group, chain in spilt.chains.items():
        groups[group] = {
            "kinds": list(chain.kinds),
            "fell": chain.fell,
            "refused": [
                {"message": message, "reason": reason} for message, reason in chain.refused
            ],
            "unread": [
                {
                    "messages": list(item.messages),
                    "why": item.why,
                    "model": item.model,
                    "answer": item.text,
                }
                for item in chain.unread
            ],
            "parts": [
                {
                    "messages": [message.id for message in part.messages],
                    "talk": talks.setdefault(part.answer.talk, len(talks)),
                    "model": part.answer.model,
                    "not_shown": part.answer.not_shown,
                    "asked": part.answer.asked,
                    "answer": part.answer.text,
                    "records": [asdict(record) for record in part.answer.records],
                    "notes": [asdict(note) for note in part.answer.notes],
                }
                for part in chain.parts
            ],
        }
    whole = {
        "names": {"user": spilt.user, "assistant": spilt.assistant},
        "first": list(spilt.first),
        "left_out": dict(spilt.left_out),
        "talks": list(talks),
        "groups": groups,
    }
    return json.dumps(whole, ensure_ascii=False, indent=1)


async def lay(spilt: Spill, folder: str, viking_fs: "VikingFS", ctx: "RequestContext") -> str:
    """Write what a spill brought into the folder -- that of the archive -- and give the address
    of the file. Whatever the storage raises goes up."""
    uri = f"{folder.rstrip('/')}/{NAME}"
    await viking_fs.write_file(uri=uri, content=text_of(spilt), ctx=ctx)
    return uri
