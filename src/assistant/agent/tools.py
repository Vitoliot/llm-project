"""Инструменты агента. Требование FR-6."""

import re
from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]
_FIELDS = {
    "question": {"type": "string", "minLength": 1},
    "part_id": {"type": "string", "pattern": "^P-[0-9]{4}[A-Z]?$"},
    "model": {"type": "string", "pattern": "^(AR|BZ|GS)-[0-9]{3}$"},
    "warehouse": {"type": "string", "enum": WAREHOUSES},
    "qty": {"type": "integer", "minimum": 1},
}
_PARAMS = {
    "search_knowledge": ("question",),
    "summarize_topic": ("question",),
    "check_stock": ("part_id", "warehouse"),
    "get_price": ("part_id",),
    "create_service_order": ("part_id", "warehouse", "qty", "model"),
}
_DESCRIPTIONS = {
    "search_knowledge": "Найти по документам код актуальной детали, модель, узел, замену, поставщика или регламент.",
    "summarize_topic": "Сравнить модели или узлы по частоте отказов, дать обзор по линейке.",
    "check_stock": "Проверить остаток конкретной детали на складе в ERP.",
    "get_price": "Узнать цену конкретной детали в рублях в ERP.",
    "create_service_order": "Запросить оформление заказа, только если пользователь явно заказал указанное количество.",
}
TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": _DESCRIPTIONS[name],
            "parameters": {
                "type": "object",
                "properties": {key: _FIELDS[key] for key in fields},
                "required": list(fields),
                "additionalProperties": False,
            },
        },
    }
    for name, fields in _PARAMS.items()
]


def argument_error(name: str, args: dict) -> str | None:
    """Общая проверка для прямых вызовов и для остановки перед подтверждением."""
    if name not in _PARAMS:
        return "Неизвестный инструмент."
    if set(args) != set(_PARAMS[name]):
        return f"Нужны только поля {', '.join(_PARAMS[name])}."
    for key, value in args.items():
        field = _FIELDS[key]
        if key == "qty":
            if type(value) is not int or value < 1:
                return "Количество должно быть целым положительным числом."
        elif not isinstance(value, str) or not value.strip():
            return f"Ожидалась непустая строка в {key}."
        elif "pattern" in field and not re.fullmatch(field["pattern"], value):
            return f"Недопустимый формат {key}."
        elif "enum" in field and value not in field["enum"]:
            return f"Неизвестный склад. Допустимы {', '.join(WAREHOUSES)}."
    return None


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Ошибки данных возвращаются модели, временный сбой ERP обрабатывает агент."""
    def search_knowledge(question: str) -> dict:
        # Отделяем статическую часть составного запроса. За цену и наличие отвечает только ERP.
        if re.search(r"цен[ауые]|стои[тм]|склад|наличи|остат", question, re.I):
            question += "\nОпредели только артикул нужной детали с учётом замен. Данные ERP проверю отдельно."
        answer = local_search(question, kb, llm)
        return {"answer": answer.text, "facts": answer.facts, "sources": answer.sources, "refused": answer.refused}

    def summarize_topic(question: str) -> dict:
        answer = global_search(question, kb, llm)
        return {"answer": answer.text, "sources": answer.sources, "refused": answer.refused}

    def checked(name: str, function: Callable[..., dict]) -> Callable[..., dict]:
        def invoke(**kwargs: object) -> dict:
            if error := argument_error(name, kwargs):
                return {"error": error}
            try:
                return function(**kwargs)
            except ErpNotFound as exc:
                return {"error": f"В ERP нет данных. {exc}"}
            except ErpRejected as exc:
                return {"error": f"ERP отклонила запрос. {exc}"}

        return invoke

    functions = {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": erp.get_stock,
        "get_price": erp.get_price,
        "create_service_order": erp.create_order,
    }
    return {name: checked(name, function) for name, function in functions.items()}
