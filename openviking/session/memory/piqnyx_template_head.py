# piqnyx: what a memory template draws around the text is not copied into the text
# (PLAN-forma, «Заголовки шаблона»).
# SPDX-License-Identifier: AGPL-3.0
"""A kind's `content_template` may draw text above `{{ content }}` (the diary's date, a
complaint's title and frequency) and below it. The read gives the whole body as `content`,
the frame included (`MemoryFileUtils.read`); a patch is laid on that body (as the model sees
it and as the loop checks the patch), and the write drew the template over it once more --
one more copy of the frame on every write; the model writing the date into the text made one
more still.

Vit's decision of 06.12 (variant 2): once the patch is laid, the write and its preview take
off the top of the text every block of lines that is exactly the head the template draws now
-- with the fields of the new file or of the old one, in the context of this write -- as many
as stand there one after another, with the blank lines between and after them; at the bottom
the same for the tail. Nothing else is touched: a text with no such block stays as it is, to
the byte. A head drawn otherwise before (the diary's date is taken from the messages of the
extraction under way -- its own step) is not exactly the one drawn now and stays.
"""

from __future__ import annotations

from typing import Any, Iterable, List, Optional, Sequence, Tuple

from jinja2 import Environment, meta

from openviking.session.memory.dataclass import MemoryFile
from openviking.session.memory.utils.memory_file_utils import _template_link_target, _uri_basename
from openviking.session.memory.utils.uri import render_template
from openviking.telemetry import tracer

# Two marks in the place of the text, unlike each other in length and letters: a template
# that does anything with the text but put it in its place draws them differently.
_MARKS = ("\u0001piqnyx-content-one\u0001", "\u0002piqnyx-text-two-marks\u0002")


def _drawn(memory_file: MemoryFile, content_template: str, extract_context: Any, mark: str) -> str:
    """The template drawn as the write draws it (`memory_file_utils._serialize_with_metadata`,
    the same variables), `mark` in the place of the text."""
    metadata = memory_file.to_metadata()
    metadata.pop("content", None)
    source_uri = memory_file.uri
    template_vars = metadata.copy()
    template_vars["content"] = mark
    template_vars.setdefault("links", [])
    template_vars.setdefault("backlinks", [])
    template_vars["source_uri"] = source_uri or ""
    template_vars["uri_basename"] = _uri_basename
    template_vars["link_target"] = lambda target_uri: _template_link_target(source_uri, target_uri)
    return render_template(content_template, template_vars, extract_context)


def template_frame(
    memory_file: MemoryFile, content_template: Optional[str], *, extract_context: Any
) -> Optional[Tuple[str, str]]:
    """What the template draws above and below the text for this file in this context:
    (head, tail). None -- no template, the text is not in it exactly once and as it is, or it
    cannot be drawn (the write then lays the bare text)."""
    if not content_template:
        return None
    frames = []
    for mark in _MARKS:
        try:
            drawn = _drawn(memory_file, content_template, extract_context, mark)
        except Exception as error:
            tracer.info(f"[piqnyx_template_head] the template cannot be drawn: {error}")
            return None
        if drawn.count(mark) != 1:
            return None
        head, tail = drawn.split(mark)
        frames.append((head, tail))
    if frames[0] != frames[1]:
        return None
    return frames[0]


def _lines_of(block: str) -> Optional[List[str]]:
    return block.split("\n") if block else None


def _taken_at(lines: Sequence[str], at: int, blocks: Iterable[List[str]], step: int) -> int:
    """How far from `at` (one way, `step` 1 or -1) the blocks reach, one after another, the
    blank lines between them counted; `at` itself -- none."""
    reach = at
    while True:
        place = reach
        while 0 <= place < len(lines) and lines[place] == "":
            place += step
        for block in blocks:
            size = len(block)
            if step == 1:
                found = lines[place : place + size] == block
            else:
                found = place - size + 1 >= 0 and lines[place - size + 1 : place + 1] == block
            if found:
                reach = place + step * size
                break
        else:
            return reach


def without_frames(text: str, frames: Iterable[Optional[Tuple[str, str]]]) -> str:
    """`text` without the exact copies of the frames' heads at its top and tails at its
    bottom, and the blank lines between and after them. No copy -- `text` as it is."""
    frames = [frame for frame in frames if frame]
    heads = [lines for lines in (_lines_of(head.rstrip("\n")) for head, _ in frames) if lines]
    tails = [lines for lines in (_lines_of(tail.lstrip("\n")) for _, tail in frames) if lines]
    lines = text.split("\n")
    start = _taken_at(lines, 0, heads, 1)
    if start:
        while start < len(lines) and lines[start] == "":
            start += 1
    end = _taken_at(lines, len(lines) - 1, tails, -1)
    if end != len(lines) - 1:
        while end >= start and lines[end] == "":
            end -= 1
    if start == 0 and end == len(lines) - 1:
        return text
    return "\n".join(lines[start : end + 1])


def text_without_frames(
    new_file: MemoryFile,
    content_template: Optional[str],
    *,
    extract_context: Any,
    old_file: Optional[MemoryFile] = None,
) -> str:
    """The text of `new_file` the write lays into the template: without the copies of the
    frame the template draws now with the new file's fields and with the old file's."""
    if not content_template or not new_file.content:
        return new_file.content
    frames = [template_frame(new_file, content_template, extract_context=extract_context)]
    if old_file is not None:
        frames.append(template_frame(old_file, content_template, extract_context=extract_context))
        # (по проверяющему, 06.12) A field of no value is not written into the file
        # (`memory_file_utils.py`, `clean_metadata`), though the write drew it as None: the old
        # file's frame is drawn so too, the fields of the template the file does not keep None.
        missing = _names_the_template_takes(content_template) - set(old_file.to_metadata())
        if missing:
            as_written = old_file.model_copy(
                update={"extra_fields": {**old_file.extra_fields, **dict.fromkeys(missing)}}
            )
            frames.append(
                template_frame(as_written, content_template, extract_context=extract_context)
            )
    return without_frames(new_file.content, frames)


# What the write gives a template besides the file's fields (`_drawn`).
_GIVEN = {"content", "links", "backlinks", "source_uri", "uri_basename", "link_target"}


def _names_the_template_takes(content_template: str) -> set:
    """The fields a template takes from the file: the names it takes from outside, but those
    the write gives itself and the context. A template that cannot be read -- none."""
    try:
        names = meta.find_undeclared_variables(Environment().parse(content_template))
    except Exception:
        return set()
    return set(names) - _GIVEN - {"extract_context"}
