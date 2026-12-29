# piqnyx: the session compressor whose extraction is a spill of mini extractions (TZ-mini 3.2).
# SPDX-License-Identifier: AGPL-3.0
"""Viking's session compressor with the extraction of the user's memory put in another place.

Viking extracts the memory of a commit with one request about every kind at once, and writes
what it answered. Here that one thing is replaced: every group of kinds is asked about the talk
by a chain of its own (`piqnyx_mini_spill.spill`), and what came of it is laid as a file in the
folder of the archive (`piqnyx_mini_dump.lay`). Nothing is written into memory and no merge is
called -- the writing is the next stage, and until it is there the step gets an empty result.

Everything else is Viking's and is inherited as it is: the fast path of a training case, the
training, the skills of a session, the journal of the archive. Which kinds a commit may write is
decided as Viking decides it -- the enabled kinds of the user's stage, of those the commit allows
-- and the model is the one of the settings. A mini extraction keeps the user's own memory only
(TZ-mini 5.1): a commit with that memory off asks no one. The troubles of the chains are told to
whoever the caller left in the context (`piqnyx_mini_told`). The files Viking makes beforehand for
kinds with a first value (`initialize_memory_files`) are not made here: making a file is the
writing's business.
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional

from openviking.core.namespace import user_space_fragment
from openviking.message import Message
from openviking.server.identity import RequestContext
from openviking.session.compressor_v3 import SessionCompressorV3, _V3ExtractionResult
from openviking.session.memory.memory_type_registry import create_default_registry
from openviking.session.memory.piqnyx_mini_dump import lay
from openviking.session.memory.piqnyx_mini_spill import spill
from openviking.session.piqnyx_mini_told import told
from openviking.storage.viking_fs import get_viking_fs
from openviking_cli.utils.config import get_openviking_config

logger = logging.getLogger(__name__)


class MiniCompressor(SessionCompressorV3):
    """`SessionCompressorV3` whose extraction of the user's memory is a spill of mini extractions."""

    async def _extract_user_memories(
        self,
        messages: List[Message],
        user: Optional[Any] = None,
        session_id: Optional[str] = None,
        ctx: Optional[RequestContext] = None,
        strict_extract_errors: bool = False,
        latest_archive_overview: str = "",
        archive_uri: Optional[str] = None,
        allowed_memory_types: Optional[set[str]] = None,
        allow_self_memory: bool = True,
        allowed_peer_ids: Optional[set[str]] = None,
    ) -> _V3ExtractionResult:
        """Ask every group of the kinds the commit may write about the messages and lay what came
        of it in the folder of the archive. Gives an empty result: nothing is written yet.

        Raises what the spill raises -- every chain fell, the names could not be read, a cancel --
        and what the laying of the file raises.
        """
        del user, session_id, strict_extract_errors, latest_archive_overview, allowed_peer_ids
        if not messages:
            return _V3ExtractionResult()
        if not ctx:
            logger.warning("No RequestContext provided, skipping the mini extraction")
            return _V3ExtractionResult()
        try:
            viking_fs = get_viking_fs()
        except Exception:
            logger.warning("VikingFS unavailable, skipping the mini extraction", exc_info=True)
            return _V3ExtractionResult()
        if not allow_self_memory:
            logger.info(
                "mini extraction: the user's own memory is off for this commit; no one asked"
            )
            return _V3ExtractionResult()

        schemas = [
            schema
            for schema in create_default_registry().list_all(include_disabled=False)
            if getattr(schema, "stage", "user") == "user"
            and (allowed_memory_types is None or schema.memory_type in allowed_memory_types)
        ]
        vlm = get_openviking_config().vlm.get_vlm_instance()
        root = f"viking://user/{user_space_fragment(ctx)}/memories"
        # Whoever called -- the session's step -- may have left in the context whom the chains
        # tell of a message left out, of a group that fell and of a group's waits and cuts; no
        # one, outside a step.
        on_refused, on_fell, on_stage = told()
        spilt = await spill(
            vlm,
            schemas,
            messages,
            root,
            viking_fs,
            ctx,
            on_refused=on_refused,
            on_fell=on_fell,
            on_stage=on_stage,
        )
        if archive_uri:
            await lay(spilt, archive_uri, viking_fs, ctx)
        else:
            logger.warning(
                "mini extraction: no folder of an archive to lay the file of the spill in"
            )
        return _V3ExtractionResult()
