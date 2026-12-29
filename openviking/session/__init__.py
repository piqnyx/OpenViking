# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Session management module."""

from typing import TYPE_CHECKING, Optional

from openviking.session.session import Session, SessionCompression, SessionMeta, SessionStats
from openviking.storage.vikingdb_manager import VikingDBManager
from openviking_cli.utils import get_logger

logger = get_logger(__name__)

if TYPE_CHECKING:
    from openviking.session.compressor_v3 import SessionCompressorV3


def create_session_compressor(
    vikingdb: VikingDBManager,
    memory_version: Optional[str] = None,
    skill_processor=None,
) -> "SessionCompressorV3":
    """
    Create the session compressor.

    Args:
        vikingdb: VikingDBManager instance
        memory_version: Deprecated and ignored; one compressor is always used. Existing
            configs that still set memory.version continue to load, but no
            longer select the implementation.

    Returns:
        the session compressor of mini extractions, a v3 one
    """
    if memory_version is not None:
        logger.warning("memory.version is deprecated and ignored; using the one memory compressor")

    # piqnyx (TZ-mini 3.2): the one place the running code takes its compressor at gives the one
    # of mini extractions -- v3 with the extraction of the user's memory replaced. There is no
    # switch back: the compressor before it is made by its tests alone, till the cleaning.
    logger.info("Using the memory compressor of mini extractions (v3, the extraction replaced)")
    from openviking.session.piqnyx_mini_compressor import MiniCompressor

    return MiniCompressor(vikingdb=vikingdb, skill_processor=skill_processor)


__all__ = [
    # Session
    "Session",
    "SessionCompression",
    "SessionMeta",
    "SessionStats",
    # Compressor
    "create_session_compressor",
]
