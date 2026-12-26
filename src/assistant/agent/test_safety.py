"""Проверка побочных действий и подмен чисел. Запуск через pytest src/assistant/agent."""

from unittest.mock import Mock

import pytest

from assistant.agent.agent import run_agent
from assistant.agent.tools import build_tools
from assistant.infra.erp_client import ErpNotFound, ErpUnavailable
from assistant.infra.llm import LLMResponse, ToolCall
from assistant.infra.testing import FakeLLM

PART = "P-8012"
STOCK = {"part_id": PART, "warehouse": "Москва"}
ORDER = {**STOCK, "qty": 2, "model": "GS-110"}


def test_mixed_tool_batch_and_fabricated_stock() -> None:
    price = Mock(return_value={"part_id": PART, "price_rub": 1500})
    stock = Mock(return_value={**STOCK, "qty": 0})
    calls = [
        ToolCall("1", "get_price", {"part_id": PART}),
        ToolCall("2", "check_stock", STOCK),
        ToolCall("3", "check_stock", STOCK),
    ]
    llm = FakeLLM([LLMResponse("", calls), "В наличии 1 500 шт.", "Остаток 8012"])
    result = run_agent("Цена и остаток P-8012 в Москве?", llm, {"get_price": price, "check_stock": stock})
    assert result.refused and len(result.steps) == 3 and stock.call_count == price.call_count == 1
    assert "1500" not in result.answer


@pytest.mark.parametrize("qty", [False, 1.5, "2", [], -1, None])
def test_bad_quantity_never_reaches_erp(qty: object) -> None:
    erp = Mock()
    tool = build_tools(Mock(), FakeLLM([]), erp)["create_service_order"]
    assert "error" in tool(**{**ORDER, "qty": qty})
    erp.create_order.assert_not_called()


def test_zero_missing_and_offline_are_distinct() -> None:
    erp = Mock()
    call = LLMResponse("", [ToolCall("1", "check_stock", STOCK)])
    question = "Сколько P-8012 в Москве?"
    tools = build_tools(Mock(), FakeLLM([]), erp)
    erp.get_stock.return_value = {**STOCK, "qty": 0}
    zero = run_agent(question, FakeLLM([call, "Остаток 0 шт."]), tools)
    assert not zero.refused and "0 шт" in zero.answer
    erp.get_stock.side_effect = ErpNotFound()
    missing = run_agent(question, FakeLLM([call]), tools)
    assert missing.refused and "нет данных" in missing.answer
    erp.get_stock.side_effect = ErpUnavailable()
    offline = run_agent(question, FakeLLM([call]), tools)
    assert offline.refused and "не удалось" in offline.answer
    assert erp.get_stock.call_count == 5


def test_order_requires_quantity_outside_codes_and_explicit_confirmation() -> None:
    order = Mock()
    tools = {"create_service_order": order}
    call = LLMResponse("", [ToolCall("1", "create_service_order", ORDER)])
    pending = run_agent("Закажи 2 шт. P-8012 для GS-110, склад Москва", FakeLLM([call]), tools)
    assert pending.needs_confirmation and pending.pending_action["args"] == ORDER
    guessed = LLMResponse("", [ToolCall("2", "create_service_order", {**ORDER, "qty": 110})])
    result = run_agent("Закажи P-8012 для GS 110, склад Москва", FakeLLM([guessed]), tools, confirm=True)
    assert "количество" in result.answer
    order.assert_not_called()


def test_zero_budget() -> None:
    result = run_agent("Проверить склад", FakeLLM([]), {}, max_steps=0)
    assert result.refused and "лимит" in result.answer and not result.steps
