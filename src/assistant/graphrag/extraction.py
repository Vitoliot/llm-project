"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import re

from pydantic import BaseModel, ValidationError

from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, canonical_name, code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    ENTITY_TYPES,
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)

_SCHEMA = "\n".join(f"{a} -{kind}-> {b}" for kind, (a, b) in RELATION_SIGNATURES.items())
_PROMPT = """Извлеки факты из документа. Верни JSON. Схема направленных связей:
""" + _SCHEMA + """
REPLACED_BY ведёт от снятой детали к новой. IS_A связывает деталь с видом узла.
В бюллетене укажи вид старой детали и поставщика новой. Учитывай отрицания.
FAILED только в отчёте о выезде. В нём нужны FAILED и INDICATES.
В регламенте нужны FIXED_BY и INDICATES. Для плановых работ без ошибок верни пустые массивы.
В руководстве укажи линейку и %s состава HAS_PART, IS_A, SUPPLIED_BY.
%s кодов ошибок дай INDICATES. Копируй точные имена без кавычек.
В entities пиши только отдельные сущности, концы relations уже будут добавлены автоматически.
Пример для «P-8001 заменена на P-8002»:
{"entities":[],"relations":[{"subject_type":"Part","subject":"P-8001","type":"REPLACED_BY",
"object_type":"Part","object":"P-8002"}]}"""


class _Mention(BaseModel):
    type: str
    name: str


class _Triple(BaseModel):
    subject_type: str
    subject: str
    type: str
    object_type: str
    object: str


class _Extraction(BaseModel):
    entities: list[_Mention]
    relations: list[_Triple]

    def valid_types(self) -> bool:
        return all(e.type in ENTITY_TYPES for e in self.entities) and all(
            r.subject_type in ENTITY_TYPES and r.object_type in ENTITY_TYPES and r.type in RELATION_SIGNATURES
            for r in self.relations
        )


def _structured(text: str, data: _Extraction) -> list[Relation]:
    """Проверяем повторяющиеся строки таблиц и явно размеченные замены без угадывания цифр."""
    facts: list[Relation] = []
    vocab = vocabulary()
    models = [Entity("Model", c) for c in find_codes(text) if code_type(c) == "Model"]
    if len(models) == 1 and (line_name := re.search(r"входит в линейку «([^»]+)»", text, re.I)):
        if product := canonical_name("ProductLine", line_name[1], vocab):
            facts.append(Relation(models[0], "BELONGS_TO", Entity("ProductLine", product)))
    for line in text.splitlines():
        if not line.startswith("- "):
            continue
        codes = find_codes(line)
        if len(codes) != 1:
            continue
        item = Entity(code_type(codes[0]), codes[0])
        names = dict(find_names(line, vocab))
        if "Component" not in names:
            continue
        component = Entity("Component", names["Component"])
        if item.type == "Part" and "деталь" in line and len(models) == 1:
            facts.extend([Relation(models[0], "HAS_PART", item), Relation(item, "IS_A", component)])
            if "Supplier" in names and "поставщик" in line:
                facts.append(Relation(item, "SUPPLIED_BY", Entity("Supplier", names["Supplier"])))
        elif item.type == "ErrorCode" and "отказ узла" in line:
            facts.append(Relation(item, "INDICATES", component))

    # Проверяем роли по явным оборотам, только если модель распознала соответствующее отношение.
    kinds = {row.type for row in data.relations}
    if "FAILED" in kinds and len(models) == 1 and "отчёт о выезде" in text.lower():
        # Номер в FAILED бывает усечён. В отчёте с одной моделью проверяем поле диагностики.
        diagnosis = re.search(r"Диагностика показала отказ узла:\s*([^.]+)", text)
        if diagnosis and (node := canonical_name("Component", diagnosis[1], vocab)):
            facts.append(Relation(models[0], "FAILED", Entity("Component", node)))
    if kinds.intersection({"FIXED_BY", "INDICATES"}):
        for proc, code in re.findall(r"Регламент (SP-\d{3}) применяется при ошибке (E-\d{2})\b", text):
            facts.append(Relation(Entity("ErrorCode", code), "FIXED_BY", Entity("Procedure", proc)))
    if "SUPPLIED_BY" in kinds:
        for name, part_id in re.findall(r"Поставщик «([^»]+)» сообщил о дефекте партии детали (P-\d{4}[A-Z]?)\b", text):
            if supplier := canonical_name("Supplier", name, vocab):
                facts.append(Relation(Entity("Part", part_id), "SUPPLIED_BY", Entity("Supplier", supplier)))

    replacements = [r for r in data.relations if r.type == "REPLACED_BY"]
    if replacements:
        match = re.search(
            r"деталь (P-\d{4}[A-Z]?) \(([^)]+)\) снята с производства\.\s*"
            r"вместо неё устанавливается деталь (P-\d{4}[A-Z]?)\b", text, re.I
        )
        if match:
            old, name, new = match.groups()
            part = Entity("Part", old.upper())
            # Нужны оба конца в ответе модели, включая отдельные упоминания старого артикула.
            mentions = [s for r in replacements for s in (r.subject, r.object)]
            mentions.extend(e.name for e in data.entities if e.type == "Part")
            mentioned = {canonical_name("Part", raw, vocab) for raw in mentions}
            if not {part.name, new.upper()} <= mentioned:
                return facts
            if old.upper() == new.upper():
                return facts
            facts.append(Relation(part, "REPLACED_BY", Entity("Part", new.upper())))
            if component_name := canonical_name("Component", name, vocab):
                facts.append(Relation(part, "IS_A", Entity("Component", component_name)))
    return facts


def _ground(chunk: Chunk, data: _Extraction) -> ExtractionResult:
    result = ExtractionResult(chunk.chunk_id, chunk.doc_id)
    codes = set(find_codes(chunk.text))
    vocab = vocabulary()
    names = set(find_names(chunk.text, vocab))

    def resolve(kind: str, raw: str) -> Entity | None:
        name = canonical_name(kind, raw, vocab)
        if name and (name in codes if kind in CODE_TYPES else (kind, name) in names):
            return Entity(kind, name)
        return None

    for item in data.entities:
        entity = resolve(item.type, item.name)
        if entity is None:
            result.dropped += 1
        elif entity not in result.entities:
            result.entities.append(entity)

    explicit = _structured(chunk.text, data)
    for row in data.relations:
        # Диагностическая таблица описывает возможные ошибки. Это не статистика выездов.
        if row.type == "FAILED" and "отчёт о выезде" not in chunk.text.lower():
            result.dropped += 1
            continue
        # У разнотипных концов направление однозначно задаётся сигнатурой.
        source, target = RELATION_SIGNATURES[row.type]
        left, right = resolve(source, row.subject), resolve(target, row.object)
        if source != target and (not left or not right):
            left, right = resolve(source, row.object), resolve(target, row.subject)
        if not left or not right or left == right:
            result.dropped += 1
            continue
        rel = Relation(left, row.type, right)
        # Состав и поставщик заданы построчно. Два реальных кода из разных строк не образуют факт.
        if not rel.matches_schema() or (any(r.type == rel.type for r in explicit) and rel not in explicit):
            result.dropped += 1
            continue
        if rel not in result.relations:
            result.relations.append(rel)
    for rel in explicit:
        if rel not in result.relations:
            result.relations.append(rel)
    for rel in result.relations:
        for end in (rel.subject, rel.object):
            if end not in result.entities:
                result.entities.append(end)
    return result


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Извлекает подтверждённые факты. Повтор меняет запрос, чтобы обойти кеш ошибочного JSON."""
    codes = ", ".join(find_codes(chunk.text))
    table = chunk.text.count("\n- ") > 1
    scope = "только для первой строки" if table else "для каждой строки"
    prompt = _PROMPT % (scope, scope.capitalize())
    if table:
        prompt += "\nОстальные строки таблицы распознаёт программа. Сохрани факты из вводного абзаца."
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"Коды после нормализации: {codes}\nДокумент:\n{chunk.text}"},
    ]
    for _ in range(2):
        reply = llm.chat(messages, json_schema=EXTRACTION_SCHEMA, max_tokens=2600)
        try:
            data = _Extraction.model_validate_json(reply.content, strict=True)
        except ValidationError:
            data = None
        if data and data.valid_types():
            return _ground(chunk, data)
        messages.append({"role": "user", "content": "Повтори строго по схеме, без пояснений и повторов связей."})
    return ExtractionResult(chunk.chunk_id, chunk.doc_id)
