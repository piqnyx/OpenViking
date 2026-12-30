# piqnyx: the text of the request of a mini extraction, made from the templates (TZ-mini 5.5).
# SPDX-License-Identifier: AGPL-3.0
"""The text of the request of a mini extraction.

A mini extraction asks the model about one group of kinds of memory. What the request says is made
of the templates of the kinds and of what memory holds -- nothing of it is written for one talk or
one person. Every line here comes from the builder outside Viking that the probes were measured
with; the tests hold this code to that builder's text to the letter, so a word is changed here only
with a measurement. Some turns of the text no template of ours has taken yet (TZ-mini 5.5 names
them): they are kept as that builder has them. One line is not that builder's and was measured
with nothing: the last line of a list that shows a part of the files (`_NOT_SHOWN`, TZ-mini
5.4.20) -- no request has it while the list of the group fits.

Pure functions: the kinds are what Viking's loader gives, and what memory holds is handed in by the
caller. No storage and no model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Collection, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from openviking.session.memory.dataclass import MemoryTypeSchema
from openviking.session.memory.piqnyx_mini_groups import (
    fields_of,
    group_of,
    place_of,
    variables_of,
)
from openviking.session.memory.piqnyx_mini_normalizer import (
    DAY,
    FREE,
    LISTED,
    MONTH,
    NAME,
    YEAR,
    Kind,
)

# What a record holds: one rule for every kind.
CONTENT_RULE = (
    "content — только то, что принесла переписка, по-русски; не пересказывай того, что уже есть в "
    "файле. Не добавляй от себя: ни пояснений, ни догадок, ни своих знаний — только то, что есть в "
    "переписке. Слова человека не смягчай."
)
NO_FILE_YET = "(файла пока нет)"
_RANGES_RULE = (
    "ranges — номера сообщений, откуда взято, например 12-15 или 3,7; ставь их у каждой записи."
)
_RANGES_IN_THE_SAMPLE = ', "ranges": "12-15"'
# What a group that keeps one file a day is told beside the days of the talk.
_ONE_DAY_RULE = "Запись с датой в пути делай из сообщений одного дня."
# A new record holds the fields of its kind, and the code makes the file of them with no request to
# a model (TZ-mini 5.3.2). The second line and the third were added when records came fewer with
# the fields than without: what the templates say of a field is written for a file that grows.
_FIELDS_OF_A_NEW_RECORD = "Поля новой записи (fields): "
# The last line of a list that shows a part of the files of the group (TZ-mini 5.4.20). The words
# were chosen and not measured: a memory whose list does not fit a request is years away.
_NOT_SHOWN = (
    "Список неполный: не показано файлов — {count} (они есть в памяти, но сюда не поместились). "
    "Если нужного файла в списке нет — это new."
)
_FIELDS_RULES = (
    "У new вместо content — fields: каждое поле из «Поля новой записи» своего вида, по его "
    "описанию, по-русски; поле, о котором в переписке ничего нет, — пустая строка.",
    "Сначала найди находки: одна находка — одна запись; потом заполняй поля. Запись заводи и "
    "тогда, когда известно мало: заполни поля тем, что есть в переписке, остальные оставь пустыми. "
    "Из-за пустых полей запись не пропускай, разные предметы в одну запись не собирай.",
    "Слова «накапливается», «обновляй», «при обновлении» в описаниях полей — про будущие "
    "дополнения файла; сейчас пиши только то, что принесла эта переписка.",
)

# What of a kind's description the request does not show: the block of rules common to all kinds
# (the request has lines of its own instead), the line about the language, and the names of kinds
# in brackets -- the descriptions draw their borders through kinds this request may not show.
_COMMON_RULES = "# Общие правила"
_LANGUAGE_LINE = "Содержимое записи пиши по-русски"
_KINDS_IN_BRACKETS = re.compile(r"\s*\((?:[a-z_]+(?:,\s*)?)+\)")
_FIRST_SENTENCE = re.compile(r"(.+?[.!?])(\s|$)")
# The parts of the path of a kind's file, in the words of the request.
_PART = {
    LISTED: "<папка из списка>",
    FREE: "<папка из списка или новая>",
    NAME: "<имя файла>",
    YEAR: "<год>",
    MONTH: "<месяц>",
    DAY: "<день>",
}
# The rule of the names of files that every template repeats: the request says it once for all.
_RULE_OF_NAMES = re.compile(r"Имя файла — только латиница[\s\S]*?не придумывай новое\.")


@dataclass(frozen=True)
class Held:
    """What memory holds for a group, in the words a request shows.

    `note` is what the folder of the group says of itself. `folders` and `files` are paths under
    the root of memory, each with the note of the folder or the title of the file («» when it has
    none); every folder is there, an empty one too. `whole` is what is seen of the one file of a
    kind, by the name of the kind: no entry -- no file. `changed` is when each of `files` was
    written last, by its path -- the storage's own time, in whole seconds; no request shows it: by
    it the files written last are shown first when the list does not fit (TZ-mini 5.4.20).
    """

    note: str = ""
    folders: Mapping[str, str] = field(default_factory=dict)
    files: Mapping[str, str] = field(default_factory=dict)
    whole: Mapping[str, str] = field(default_factory=dict)
    changed: Mapping[str, datetime] = field(default_factory=dict)


def request(
    group: str,
    every: Iterable[MemoryTypeSchema],
    held: Held,
    user: str = "",
    assistant: str = "",
    ranges: bool = False,
    days: str = "",
    unnamed: bool = False,
    not_shown: int = 0,
    only: Optional[Collection[str]] = None,
) -> str:
    """The request of a group: what the model is asked about the talk for the kinds of the group.

    `every` are all the kinds of the extraction; `held` is what memory holds for the group; `user`
    and `assistant` are the names of the two sides of the talk («» -- the side is called by its
    role); `ranges` asks for the numbers of the messages with every record; `days` is the table
    of the days of the talk (`Talk.table`), shown to a group that keeps one file a day; `unnamed`
    says that the one file of the group holds no name yet -- a request of the kind's own then asks
    for the name, if its template has the words for that; `not_shown` is how many files of the
    group `held` leaves out because the list would not fit (`piqnyx_mini_narrowing`): the list
    then ends with a line that says so. A request of a kind's own has no such line.

    `only` are the names of the kinds of the group that are asked about, when the group is asked
    in parts (TZ-mini 5.4.20): the request says of these kinds alone and lists their folders and
    files alone, and the other kinds of the group stand among the other kinds at its end,
    whatever the templates say of neighbours -- in the request of the group the model chose
    between them. Not given, or all the kinds of the group: the request of the group. Raises
    `ValueError` when `only` is not a part of the kinds of the group.

    A group of one kind whose template has a request of its own gets that request. In the common
    request a new record is asked for with the fields of its kind in place of a text: the code
    makes the file of them (TZ-mini 5.3.2). Raises `ValueError` for a group no kind stands in.
    """
    every, of_the_group, own = _of_the_group(group, every, only)
    if len(of_the_group) == 1 and own[0].piqnyx_extract_prompt:
        return own_request(own[0], every, held.whole.get(own[0].memory_type), ranges, unnamed)
    return _common_request(group, own, every, held, user, assistant, ranges, days, not_shown)


def shown_of_memory(
    group: str,
    every: Iterable[MemoryTypeSchema],
    held: Held,
    not_shown: int = 0,
    only: Optional[Collection[str]] = None,
) -> List[str]:
    """The lines the request of a group shows memory with (TZ-mini 5.4.20).

    In the common request -- the folders and the files of the group that are there, and the line
    of what is left out when `not_shown` files are; in a request of a kind's own -- the file of
    the kind. Nothing held -- no lines: what a request says in place of them is not of memory.
    `every`, `held`, `not_shown` and `only` are those of `request`; raises `ValueError` as it
    does.
    """
    _every, of_the_group, own = _of_the_group(group, every, only)
    if len(of_the_group) == 1 and own[0].piqnyx_extract_prompt:
        whole = held.whole.get(own[0].memory_type)
        return [] if whole is None else [whole]
    return _listed([place_of(schema) for schema in own], held, not_shown)


def asked_kinds(
    group: str, every: Iterable[MemoryTypeSchema], only: Optional[Collection[str]] = None
) -> List[Kind]:
    """The kinds of the group a request asks about, by their names: all of them, or those of
    `only`. Raises `ValueError` as `request` does."""
    return [place_of(schema) for schema in _of_the_group(group, every, only)[2]]


def _of_the_group(
    group: str, every: Iterable[MemoryTypeSchema], only: Optional[Collection[str]] = None
) -> Tuple[List[MemoryTypeSchema], List[MemoryTypeSchema], List[MemoryTypeSchema]]:
    """All the kinds by their names, those of them that stand in the group, and those of the
    group that are asked about -- all of it, or the part `only` names."""
    every = sorted(every, key=lambda schema: schema.memory_type)
    of_the_group = [schema for schema in every if group_of(place_of(schema)) == group]
    if not of_the_group:
        raise ValueError(f"no kind of memory stands in the group {group!r}")
    if only is None:
        return every, of_the_group, of_the_group
    names = set(only)
    asked = [schema for schema in of_the_group if schema.memory_type in names]
    if not asked or len(asked) != len(names):
        raise ValueError(
            f"the kinds asked about {sorted(names)!r} are not a part of the kinds of the group "
            f"{group!r}"
        )
    return every, of_the_group, asked


def own_request(
    schema: MemoryTypeSchema,
    every: Iterable[MemoryTypeSchema],
    whole: Optional[str],
    ranges: bool = False,
    unnamed: bool = False,
) -> str:
    """The request of a kind of one file whose template has a text of its own (`extract_prompt`).

    The template's text stands in place of the common request, with the kind's file put in where
    the text says `{file}`: `whole` is what is seen of that file, None when there is no file yet.
    `every` are all the kinds of the extraction, this one among them. `ranges` asks for the numbers
    of the messages with every record. `unnamed` says that the file holds no name yet (no file --
    no name either): the template's hint about the name (`name_hint`) then stands right after the
    file, an empty line between; a template without the hint is asked as ever.

    Raises `ValueError` for a kind that has no such text or is not of one file: nothing else was
    measured with a request of its own.
    """
    kind = place_of(schema)
    if not kind.file or not schema.piqnyx_extract_prompt:
        raise ValueError(
            f"the kind {kind.name!r} is not a kind of one file with a request of its own"
        )
    file = NO_FILE_YET if whole is None else whole
    if unnamed and schema.piqnyx_name_hint:
        file += "\n\n" + schema.piqnyx_name_hint
    lines = [schema.piqnyx_extract_prompt.replace("{file}", file), ""]
    if ranges:
        lines.append(_RANGES_RULE)
    lines += [
        CONTENT_RULE,
        "",
        "Ответ — только JSON, без текста до и после:",
        '{"records": [',
        f' {{"kind": "{kind.name}", "intent": "add", "target": "{kind.file}"'
        f'{_RANGES_IN_THE_SAMPLE if ranges else ""}, "content": "…"}}',
        "]}",
    ]
    others = _others([schema], every)
    if others:
        lines += ["", "Другие виды памяти:"]
        lines += [
            f"- {other.memory_type} — {_first_sentence(other.description)}" for other in others
        ]
    return "\n".join(lines)


def _others(
    own: Sequence[MemoryTypeSchema], every: Iterable[MemoryTypeSchema]
) -> List[MemoryTypeSchema]:
    """The kinds of other groups a request names at its end, as the templates of its group say.

    `neighbours` of a template: «all» -- every kind of the other groups, by name; a list -- those
    of it that are kinds of other groups, once each, in its order; «none» -- nobody. One «all» in
    the group is enough for all.

    `own` may be a part of the kinds of its group (`request`, `only`). The kinds of the group
    that are left out of the part are named too, whatever the templates say: with «all» -- in
    their places by name, otherwise -- after the kinds the templates name, by name.
    """
    by_name = {schema.memory_type: schema for schema in every}
    groups = {name: group_of(place_of(schema)) for name, schema in by_name.items()}
    group = groups[own[0].memory_type]
    asked = {schema.memory_type for schema in own}
    left_out = [name for name in sorted(by_name) if groups[name] == group and name not in asked]
    modes = [schema.piqnyx_neighbours for schema in own]
    if any(mode == "all" for mode in modes):
        return [by_name[name] for name in sorted(by_name) if name not in asked]
    names = list(dict.fromkeys(name for mode in modes if isinstance(mode, list) for name in mode))
    named = [name for name in names if name in by_name and groups[name] != group]
    return [by_name[name] for name in named + left_out]


def _description(text: str) -> str:
    """What the request shows of a kind's description."""
    lines = text.split(_COMMON_RULES)[0].strip().splitlines()
    shown = "\n".join(line for line in lines if not line.startswith(_LANGUAGE_LINE)).strip()
    return _KINDS_IN_BRACKETS.sub("", shown)


def _first_sentence(text: str) -> str:
    """The first sentence of what the request shows of a description, in one line."""
    shown = " ".join(_description(text).split())
    found = _FIRST_SENTENCE.match(shown)
    return found.group(1) if found else shown


def _common_request(
    group: str,
    own: Sequence[MemoryTypeSchema],
    every: Sequence[MemoryTypeSchema],
    held: Held,
    user: str,
    assistant: str,
    ranges: bool,
    days: str,
    not_shown: int = 0,
) -> str:
    """The request of a group whose kinds have no request of their own."""
    kinds = [place_of(schema) for schema in own]
    dated = [kind for kind in kinds if YEAR in kind.parts]
    others = _others(own, every)
    marking = [kind for schema, kind in zip(own, kinds, strict=True) if schema.piqnyx_doubt]
    marked = bool(others and marking)
    # The note of the group's folder, unless it only repeats the description of a kind.
    note = held.note if any(kind.base for kind in kinds) else ""
    if note and any(_one_line(note)[:60] in _one_line(schema.description) for schema in own):
        note = ""
    lines = [
        "Тебе дана переписка человека с его ассистентом — она в следующем сообщении.",
        "Твоя задача — разобрать её для долговременной памяти.",
        "",
        "Память хранится в файлах. Переписка может:",
        "- принести новое, для чего файла ещё нет;",
        "- дополнить файл, который уже есть;",
        "- поправить в файле неверное;",
        "- попросить удалить из файла часть или весь файл.",
        "Найди всё это в переписке и скажи, что сделать с каждым.",
        "",
        "В переписке две стороны: человек (роль user) и ассистент (роль assistant). Каждое "
        "сообщение начинается с [номер][роль][роль]:. Не приписывай одному сказанное другим. "
        + _sides(user, assistant),
        "",
        "Файлы памяти лежат в дереве папок, дерево поделено на группы. Ты отвечаешь только за "
        f"группу {group}" + (f" — {note.rstrip('.')}" if note else "") + ". В группе могут быть "
        "вложенные папки; файлы лежат только в самых нижних папках.",
        "",
        "Что относится к твоей группе:",
    ]
    for schema, kind in zip(own, kinds, strict=True):
        lines += ["", f"### {kind.name}", _description(schema.description)]
        lines.append(f"Путь файла: {_path(kind)}")
        name_note = _name_note(schema, kind)
        if name_note:
            lines.append(f"Имя файла: {name_note}")
        if schema.piqnyx_extract_notes:
            lines.append(f"Особенности: {schema.piqnyx_extract_notes}")
        fields = fields_of(schema)
        if fields:
            said = "; ".join(f"{name} — {described}" for name, described in fields)
            lines.append(_FIELDS_OF_A_NEW_RECORD + said)
    if marked:
        lines += [
            "",
            "Подходит ТОЛЬКО под виды твоей группы — записывай; если подходит под несколько из "
            "них, выбери самый точный. Подходит и под какой-то из других видов памяти (список в "
            "конце) — тоже записывай, но отдельной записью, не смешивая с остальным, и добавь "
            '"doubt": "<имя того вида>". Такие записи потом сверят с той группой: если она '
            "записала то же — дубль уберут, если нет — запись останется.",
        ]
        quiet = [kind.name for kind in kinds if kind not in marking]
        if quiet:
            lines.append("Для " + ", ".join(quiet) + " пометку doubt не ставь.")
    else:
        lines += [
            "",
            "Подходит под виды твоей группы — записывай; если подходит под несколько из них, "
            "выбери самый точный.",
        ]
    lines += [
        "",
        "Всё, что не подходит под эти описания, пропускай — это разбирают другие группы. Часто "
        "для твоей группы в переписке ничего нет — это нормально: ответь "
        '{"records": []} и ничего не придумывай.',
        "",
        "Папки и файлы твоей группы, которые уже есть:",
    ]
    lines += _listed(kinds, held, not_shown) or ["(пока ничего нет)"]
    lines += [
        "",
        "Как ответить. Одна запись — одно действие с одним файлом; всё, что переписка принесла "
        "про один файл, собери в одну запись. add, correct, remove_part и remove_file — только "
        "если находка про тот же предмет, что и файл (смотри по его названию в списке); иначе — "
        "new. kind — имя вида из заголовков «### …» твоей группы"
        + ("; doubt — имя вида из списка других видов в конце" if marked else "")
        + "; не части пути.",
        "- add — дополнить файл: target — его путь из списка;",
        "- correct — поправить неверное (человек поправил, передумал или отменил): target — путь, "
        "content — что было неверно и как верно;",
        "- remove_part — удалить часть файла: target — путь, content — что и почему;",
        "- remove_file — удалить файл целиком: target — путь, content — почему;",
        '- new — новое, для чего файла нет: target = "new", path — путь по образцу «Путь файла»: '
        "папки — из списка"
        + (" или новые, где образец это разрешает" if any(FREE in k.parts for k in kinds) else "")
        + "; папку из списка копируй буква в букву, без перевода и исправлений — это ОЧЕНЬ ВАЖНО. "
        "Имя файла — латиницей, в нижнем регистре, через подчёркивание, до трёх слов. "
        "Нарицательные слова — русским транслитом (kofe_po_utram, а не morning_coffee). Имена "
        "собственные — родным латинским написанием, если оно есть, даже когда в переписке их "
        "зовут по-русски или по-свойски (мерс → mercedes, телега → telegram); если латинского "
        "нет — транслитом (Барсик → barsik). Транслит: а→a, б→b, в→v, г→g, д→d, е→e, ё→e, ж→zh, "
        "з→z, и→i, й→y, к→k, л→l, м→m, н→n, о→o, п→p, р→r, с→s, т→t, у→u, ф→f, х→kh, ц→ts, ч→ch, "
        "ш→sh, щ→shch, ы→y, э→e, ю→yu, я→ya, ь и ъ — пропускать.",
    ]
    lines += _FIELDS_RULES
    if ranges:
        lines.append(("Дату в путь подставит код по ranges; " if dated else "") + _RANGES_RULE)
    elif dated:
        lines.append(
            "Дату в путь подставит код по ranges; ranges — номера сообщений, откуда взято, "
            "например 12-15 или 3,7."
        )
    if days and any(kind.parts == (YEAR, MONTH, DAY) for kind in kinds):
        # A file of such a kind is a day: the model is told where every day begins and ends, or it
        # cuts the days by the sense of the talk and a day loses its page.
        lines.append(f"{days} {_ONE_DAY_RULE}")
    lines += [
        CONTENT_RULE,
        "",
        "Ответ — только JSON, без текста до и после, только с полями из образца; content и "
        "значения fields — по этому же правилу:",
    ]

    def new(kind: Kind, more: str = "") -> str:
        # The code learns the date from the ranges alone: a kind with a date always shows them.
        numbers = _RANGES_IN_THE_SAMPLE if ranges or kind in dated else ""
        fields = ", ".join(f'"{name}": "…"' for name in kind.fields)
        holds = f'"fields": {{{fields}}}' if fields else '"content": "…"'
        return (
            f' {{"kind": "{kind.name}", "intent": "new", "target": "new", '
            f'"path": "{_path(kind)}"{numbers}, {holds}{more}}}'
        )

    first = kinds[0]
    samples = [
        f' {{"kind": "{first.name}", "intent": "add", "target": "<путь файла из списка>"'
        f'{_RANGES_IN_THE_SAMPLE if ranges else ""}, "content": "…"}}',
        new(first),
    ]
    shown = [first]
    if marked:  # a sample with the mark only where the request has the rule of the mark
        samples.append(
            new(marking[0], ', "doubt": "<имя другого вида, если находка подходит и под него>"')
        )
        shown.append(marking[0])
    if dated and not any(kind in dated for kind in shown):
        samples.append(new(dated[0]))
    lines += ['{"records": [', ",\n".join(samples), "]}"]
    if others:
        lines += ["", "Другие виды памяти — их разбирают другие группы, сюда их не клади:"]
        lines += [
            f"- {other.memory_type} — {_first_sentence(other.description)}" for other in others
        ]
    return "\n".join(lines)


def _sides(user: str, assistant: str) -> str:
    """How to call the two sides of the talk: by their names, or by their roles without them."""
    user = user.strip() or "человек"
    assistant = assistant.strip() or "ассистент"
    return (
        f"Того, кто пишет с ролью user, в записях называй «{user}», того, кто пишет с ролью "
        f"assistant, — «{assistant}». В переписке их могут звать иначе — это всё равно они. Любое "
        "другое имя собственное — людей, фирм, продуктов, мест, животных, чего угодно — пиши так, "
        "как оно названо в переписке, и не заменяй нарицательным словом. **Кто что сделал и "
        "сказал — пиши только так, как в переписке:** «мы» в словах одной стороны не значит «обе "
        "стороны переписки»; не ясно, кто делал, — пиши без исполнителя. **Что о том, кого ты "
        f"называешь «{user}», говорит не он сам и сам он этого не подтверждал, — пиши, что это не "
        "его слова,** и кто сказал, если это видно из переписки."
    )


def _path(kind: Kind) -> str:
    """The path of a kind's file as the request shows it: its folder and the words for the parts."""
    if kind.file:
        return kind.file
    return f"{kind.base}/" + "/".join(_PART[part] for part in kind.parts) + ".md"


def _name_note(schema: MemoryTypeSchema, kind: Kind) -> str:
    """What the template says of the name of the file, without the common rule of such names."""
    if NAME not in kind.parts:
        return ""
    name = variables_of(schema.filename_template)[-1]
    note = ""
    for described in schema.fields:
        if described.name == name:
            note = _RULE_OF_NAMES.sub("", described.description.strip()).strip()
    return note


def _listed(kinds: Sequence[Kind], held: Held, not_shown: int) -> List[str]:
    """The list of the group as a request shows it: the folders and the files, and after them the
    line of what is left out, when something is."""
    lines = _listing(kinds, held)
    if not_shown > 0:
        lines.append(_NOT_SHOWN.format(count=not_shown))
    return lines


def _listing(kinds: Sequence[Kind], held: Held) -> List[str]:
    """The folders and the files of the group that are there: kind after kind, folder after folder.

    A folder stands before its files, with its note; a kind of one file gives the file whole. The
    order is that of the paths, whatever order memory was listed in. The files of a kind are laid
    by their folders once: gone over anew for every folder, a large memory took seconds to draw.
    """
    lines: List[str] = []
    for kind in kinds:
        if kind.file:
            whole = held.whole.get(kind.name)
            if whole is not None:
                lines += [f"{kind.file} — файл целиком:", whole]
            continue
        under = f"{kind.base}/"
        in_folder: Dict[str, List[str]] = {}
        for path in held.files:
            if path.startswith(under):
                in_folder.setdefault(path.rsplit("/", 1)[0], []).append(path)
        folders = {path for path in held.folders if path.startswith(under)} | set(in_folder)
        for folder in sorted(folders | {kind.base}):
            if folder != kind.base:
                note = held.folders.get(folder, "")
                lines.append(f"{folder}/" + (f" — {note}" if note else ""))
            lines += [f"{path} — {held.files[path]}" for path in sorted(in_folder.get(folder, ()))]
    return lines


def _one_line(text: str) -> str:
    return " ".join(text.split())
