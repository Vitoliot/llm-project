"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

from collections import defaultdict

import networkx as nx

from assistant.infra.schemas import Entity, ExtractionResult, Relation


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Вес факта равен числу разных чанков. Конфликты решаем после полного подсчёта."""
    nodes: dict[Entity, set[str]] = defaultdict(set)
    edges: dict[Relation, set[str]] = defaultdict(set)
    for result in results:
        for entity in result.entities:
            nodes[entity].add(result.chunk_id)
        for rel in result.relations:
            if rel.matches_schema() and rel.subject != rel.object:
                nodes[rel.subject].add(result.chunk_id)
                nodes[rel.object].add(result.chunk_id)
                edges[rel].add(result.chunk_id)

    graph = nx.DiGraph(conflicts=0)
    for entity, chunks in nodes.items():
        graph.add_node(entity.node_id, type=entity.type, name=entity.name, sources=sorted(chunks))
    for rel, chunks in edges.items():
        a, b = rel.subject.node_id, rel.object.node_id
        if rel.type == "REPLACED_BY":
            reverse = edges.get(Relation(rel.object, rel.type, rel.subject))
            if reverse:
                if a < b:  # один конфликт на неупорядоченную пару
                    graph.graph["conflicts"] += 1
                if len(chunks) <= len(reverse):
                    continue
        graph.add_edge(a, b, type=rel.type, weight=len(chunks), sources=sorted(chunks))
    return graph
