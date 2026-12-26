"""Извлечение сущностей и связей из чанка. Требование FR-1."""

from pydantic import BaseModel, ValidationError

from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, canonical_name, find_codes, find_names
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
В руководстве укажи линейку и для каждой строки состава HAS_PART, IS_A, SUPPLIED_BY.
Для каждой строки кодов ошибок дай INDICATES. Копируй точные имена без кавычек.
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

    for row in data.relations:
        left = resolve(row.subject_type, row.subject)
        right = resolve(row.object_type, row.object)
        if not left or not right or left == right or not (rel := Relation(left, row.type, right)).matches_schema():
            result.dropped += 1
            continue
        for end in (left, right):
            if end not in result.entities:
                result.entities.append(end)
        if rel not in result.relations:
            result.relations.append(rel)
    return result


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Извлекает подтверждённые факты. Повтор меняет запрос, чтобы обойти кеш ошибочного JSON."""
    codes = ", ".join(find_codes(chunk.text))
    messages = [
        {"role": "system", "content": _PROMPT},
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
