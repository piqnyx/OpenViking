# piqnyx: the small templates and memory the tests of mini extractions share.
# SPDX-License-Identifier: AGPL-3.0
"""The small templates and the small memory of the tests of mini extractions, and what that memory
holds in the words of a request.

The files lie in `fixtures/piqnyx_mini_request`: `templates` -- kinds of every shape a path may
have; `memory` -- a memory of a user as the storage keeps it (`full`), an empty one (`none`) and one
with an empty profile (`blank`); `expected` -- the texts of requests the measured builder made of
them.

Not a test file: pytest does not collect it, the tests beside it import it by its name.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

# `openviking.session` as the first import of the package fails on a circular import (PIQNYX.md).
from openviking import AsyncOpenViking  # noqa: F401
from openviking.session.memory.dataclass import MemoryTypeSchema
from openviking.session.memory.memory_type_registry import MemoryTypeRegistry
from openviking.session.memory.piqnyx_mini_request import Held

SAMPLES = Path(__file__).parent / "fixtures" / "piqnyx_mini_request"


def templates() -> Dict[str, MemoryTypeSchema]:
    """The small templates, as Viking's loader gives them."""
    registry = MemoryTypeRegistry(load_schemas=False)
    assert registry.load_from_directory(str(SAMPLES / "templates")) == 12
    return {schema.memory_type: schema for schema in registry.list_all(include_disabled=True)}


# What the memory of the samples (`memory/full`) holds for every group, in the words a request
# shows: the notes of the folders, the titles of the files, the text of a kind's one file. Written
# out by hand: the tests of the request take it as given, the tests of the reading must read it so.
HELD = {
    "person": Held(
        note="всё о самом человеке.",
        folders={
            "person/body/health/other": "Прочее о здоровье",
            "person/character/values/home": "",
            "person/character/values/other": "",
            "person/character/values/work": "ценности в работе.",
        },
        files={
            "person/body/health/other/spina.md": "Спина",
            "person/character/values/zametka.md": "Прямо в папке вида",
            "person/character/values/home/uyut.md": "",
            "person/character/values/work/chestnost.md": "Честность в делах",
            "person/character/values/work/svoboda.md": "Свобода выбора",
        },
    ),
    "life": Held(
        folders={
            "life/days/diary/2026": "",
            "life/days/diary/2026/09": "",
            "life/work/project_notes/viking": "Заметки по Викингу",
        },
        files={
            "life/days/diary/2026/09/20.md": "20 сентября",
            "life/work/project_notes/viking/razliv.md": "Разлив",
        },
    ),
    # The note of the folder says what the kind's description says: the request does not repeat it.
    "events": Held(
        note="Событие (diary, goals) с датой.",
        folders={"events/2026": "", "events/2026/09": "", "events/2026/09/20": ""},
        files={"events/2026/09/20/vstrecha.md": "Встреча у моря"},
    ),
    "motto": Held(whole={"motto": "Делай хорошо."}),
    "notes": Held(
        note="Всякая всячина.",
        folders={"notes/misc/other": ""},
        files={"notes/misc/other/klyuchi.md": "Ключи"},
    ),
}
