"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import json
import re
from collections.abc import Callable

from assistant.agent.tools import TOOL_SCHEMAS, argument_error
from assistant.graphrag.search import REFUSAL
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import find_codes, normalize_code
from assistant.infra.llm import LLMClient, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

_SYSTEM = """Ты диспетчер. Всегда используй инструменты, факты из памяти запрещены.
Для обзора линейки вызови summarize_topic. Для вопроса по документам вызови search_knowledge,
передай исходный вопрос с моделью и ошибкой или названием узла. Не придумывай part_id.
Для заказа выбери последнюю замену из ответа поиска. Если номер детали уже дан, запроси ERP сразу.
Для наличия вызови check_stock, для цены get_price. Если спрашивают оба, вызови оба.
«Какую деталь заказать» — только консультация. Если просят оформить заказ, вызови create_service_order
с указанным количеством, подтверждение проверит программа. Не сообщай о создании заказа сам.
Ответь кратко по-русски с точными кодами, ценой в руб. и остатком в шт., если запрошены.
Если сведений нет, ответь «В базе знаний не найдено»."""
_ORDER = "create_service_order"
_UNAVAILABLE = "Данные ERP получить не удалось."
_NUMBER = re.compile(r"(?<![\w-])(\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?![\d-])")
_CODE = re.compile(r"(?<!\w)[a-zа-я]{1,2}[- ]?\d{2,6}[a-zа-я]?(?!\w)", re.I)


def _without_codes(text: str) -> str:
    return _CODE.sub(lambda match: " " if normalize_code(match[0]) else match[0], text)


def _codes(question: str, steps: list[ToolStep]) -> set[str]:
    codes = set(find_codes(question))
    for step in steps:
        if step.result and not step.error and not step.result.get("refused"):
            codes.update(find_codes(json.dumps(step.result, ensure_ascii=False)))
    return codes


def _grounded(text: str, question: str, steps: list[ToolStep]) -> bool:
    """Числа из артикулов, идентификаторов и цен не подтверждают складской остаток."""
    if not set(find_codes(text)) <= _codes(question, steps):
        return False
    if re.search(r"\bSO-\d+|заказ\s+(?:создан|оформлен)", text, re.I):
        return False  # успешный заказ возвращается сразу из ERP
    prices, stock, other = set(), set(), set()
    for step in steps:
        data = step.result or {}
        if step.tool == "get_price" and "price_rub" in data:
            prices.add(str(data["price_rub"]))
        if step.tool == "check_stock" and "qty" in data:
            stock.add(str(data["qty"]))
        if "answer" in data:
            other.update(_NUMBER.findall(_without_codes(data["answer"])))
    plain = _without_codes(text.lower().replace("*", ""))
    for number in _NUMBER.finditer(plain):
        value = "".join(number[1].split())
        tail = plain[number.end():].lstrip()
        head = plain[:number.start()].rstrip(" :—–-")
        if tail.startswith(("руб", "₽", "р.", "rub")):
            allowed = prices
        elif tail.startswith(("шт", "ед.")):
            allowed = stock
        elif head.endswith(("цена", "стоит", "стоимость")):
            allowed = prices
        elif head.endswith(("остаток", "наличии", "складе")):
            allowed = stock
        else:
            allowed = prices | stock | other
        if value not in allowed:
            return False
    return True


def _invoke(function: Callable[..., dict], args: dict) -> dict:
    for _ in range(3):
        try:
            return function(**args)
        except ErpUnavailable:
            continue
    return {"error": _UNAVAILABLE}


def _observations(steps: list[ToolStep]) -> str:
    """Вывод только наблюдений при достижении лимита."""
    lines = []
    for step in steps:
        data = step.result or {}
        if "answer" in data and not data.get("refused"):
            lines.append(data["answer"])
        if "price_rub" in data:
            lines.append(f"{data['part_id']} — {data['price_rub']} руб.")
        if "qty" in data:
            lines.append(f"{data['part_id']}, {data['warehouse']} — {data['qty']} шт.")
        if data.get("discontinued"):
            lines.append(f"{data['part_id']} снята с производства.")
    return " ".join(dict.fromkeys(lines))


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Считает вызовы инструментов, включая отклонённые и повторные, а не сообщения модели."""
    messages = [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": question}]
    steps: list[ToolStep] = []
    sources: set[str] = set()
    cache: dict[str, dict] = {}
    correcting = False

    def finish(text: str, refused: bool = False) -> AgentResult:
        return AgentResult(text, steps, sorted(sources), refused=refused)

    while len(steps) < max_steps:
        reply = llm.chat(messages, tools=TOOL_SCHEMAS, max_tokens=300)
        messages.append(reply.as_message())
        if not reply.tool_calls:
            text = reply.content.strip()
            if not _grounded(text, question, steps):
                if correcting:
                    return finish(REFUSAL, True)
                correcting = True
                messages.append({"role": "user", "content": (
                    "Исправь ответ. Коды бери только из вопроса и инструментов, цену из price_rub, остаток из qty."
                )})
                continue
            if not text or "не найдено" in text.lower() or not steps:
                return finish(REFUSAL, True)
            if not any(step.result for step in steps):
                return finish(text, True)
            # При пересказе иногда пропадает суффикс замены. Сохраняем проверенный ответ поиска.
            for step in steps:
                data = step.result or {}
                if step.tool != "search_knowledge" or len(steps) != 1:
                    continue
                for fact in data.get("facts", []):
                    pair = find_codes(fact)
                    if "REPLACED_BY" in fact and len(pair) == 2 and pair[0] in find_codes(text):
                        if pair[1] not in find_codes(text) and pair[1] in find_codes(data["answer"]):
                            return finish(data["answer"])
            return finish(text)

        for call in reply.tool_calls:
            if len(steps) >= max_steps:
                break
            name, args = call.name, call.arguments
            error = argument_error(name, args) if name in tools else "Неизвестный инструмент."
            if not error and "part_id" in args and args["part_id"] not in _codes(question, steps):
                error = "Номер детали не подтверждён. Вызови search_knowledge."
            if not error and name == _ORDER:
                qty = args["qty"]
                if not re.search(rf"(?<![\w.,-]){qty}(?!\d|[.,]\d)", _without_codes(question)):
                    return finish("Сколько штук заказать? Уточните количество.")
                if args["model"] not in find_codes(question):
                    return finish("Уточните модель оборудования для заказа.")
                requested = re.search(r"\b(?:закажи|оформ|созда|подготов|размест|заказать\s+\d)", question, re.I)
                prohibited = re.search(r"\bне\s+(?:надо\s+)?(?:заказ|закаж|оформ|созда|размест)", question, re.I)
                if not requested or prohibited:
                    return finish("Уточните, нужно ли оформить заказ.")
                city = args["warehouse"].lower().rstrip("аь")
                if city not in question.lower():
                    return finish("Уточните склад для заказа.")
                if not confirm:
                    pending = {"tool": name, "args": args}
                    text = (
                        f"Подтвердите заказ {args['part_id']} для {args['model']}, "
                        f"склад {args['warehouse']}, количество {qty}."
                    )
                    return AgentResult(text, steps, sorted(sources), needs_confirmation=True, pending_action=pending)

            key = json.dumps([name, args], sort_keys=True, ensure_ascii=False)
            if error:
                data = {"error": error}
            else:
                if key not in cache:
                    cache[key] = _invoke(tools[name], args)
                data = cache[key]
            error = data.get("error")
            steps.append(ToolStep(name, args, None if error else data, error))
            messages.append(tool_message(call, data))
            if error == _UNAVAILABLE:
                return finish(f"{_observations(steps)} {_UNAVAILABLE}".strip(), True)
            if error and error.startswith("В ERP нет данных"):
                return finish(f"{REFUSAL} В ERP нет данных об этой детали.", True)
            if error and error.startswith("ERP отклонила"):
                return finish(error, True)
            if data.get("refused"):
                return finish(REFUSAL, True)
            sources.update(data.get("sources", []))
            if not error and name == _ORDER:
                return finish(f"Заказ {data['order_id']} создан.")

    partial = _observations(steps)
    return finish(f"{partial or REFUSAL} Работа прервана, исчерпан лимит шагов.", not partial)
