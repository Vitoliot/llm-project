"""Дополнительные проверки границ графа. Запуск через pytest src/assistant/graphrag."""

import networkx as nx

from assistant.graphrag.communities import detect_communities
from assistant.graphrag.extraction import extract_chunk
from assistant.graphrag.graph_builder import build_graph
from assistant.graphrag.search import global_search, local_search
from assistant.infra.schemas import Chunk, Community, Entity, ExtractionResult, KnowledgeBase, Relation
from assistant.infra.testing import FakeLLM


def test_empty_graph_and_isolated_node() -> None:
    graph = build_graph([])
    kb = KnowledgeBase(graph, [], {})
    assert detect_communities(graph) == []
    assert global_search("Обзор", kb, FakeLLM([])).refused
    assert local_search("BZ-888", kb, FakeLLM([])).refused
    graph.add_node("Model:BZ-888")
    assert detect_communities(graph) == [Community(0, ["Model:BZ-888"])]
    assert local_search("BZ-888", kb, FakeLLM([])).refused


def test_invalid_fields_and_retry_do_not_reuse_the_same_cache_key() -> None:
    llm = FakeLLM(['{"entities":[{"name":1,"type":"Part"}],"relations":[]}', "[]"])
    chunk = Chunk("a#0", "a", "текст")
    assert extract_chunk(chunk, llm) == ExtractionResult("a#0", "a")
    assert llm.requests[0]["messages"] != llm.requests[1]["messages"]


def test_long_replacement_chain_is_bounded_and_cycles_refuse() -> None:
    parts = [Entity("Part", f"P-{i:04d}") for i in range(1200)]
    changes = [Relation(a, "REPLACED_BY", b) for a, b in zip(parts[:-1], parts[1:], strict=True)]
    graph = build_graph([ExtractionResult("a#0", "a", parts, changes)])
    kb = KnowledgeBase(graph, [], {})
    llm = FakeLLM(["Нужна P-0001."])
    answer = local_search("Чем заменена P-0000?", kb, llm)
    assert parts[-1].name in answer.text
    assert len(llm.requests[0]["messages"][1]["content"].split("\nВопрос:")[0]) <= 8000
    graph.add_edge(parts[-1].node_id, parts[0].node_id, type="REPLACED_BY", weight=1, sources=[])
    assert local_search("Чем заменена P-0000?", kb, FakeLLM([])).refused


def test_bad_map_score_never_reaches_reduce() -> None:
    kb = KnowledgeBase(nx.DiGraph(), [Community(0, [], "текст")], {})
    for score in ("true", "11", '"8"'):
        llm = FakeLLM(['{"answer":"ответ","score":' + score + "}"])
        assert global_search("Вопрос", kb, llm).refused
