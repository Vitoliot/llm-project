"""Сообщества графа и их сводки. Требование FR-3."""

from collections import Counter

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Возвращает устойчивую нумерацию и учитывает также изолированные узлы."""
    if not graph.number_of_edges():
        return [Community(i, [node]) for i, node in enumerate(sorted(graph))]
    groups = nx.community.louvain_communities(graph.to_undirected(), weight="weight", seed=7, resolution=0.7)
    return [Community(i, sorted(group)) for i, group in enumerate(sorted(groups, key=min))]


def _rank(counts: Counter[str]) -> str:
    return ", ".join(f"{name} ({count})" for name, count in counts.most_common())


def line_stats(community: Community, graph: nx.DiGraph) -> tuple[list[str], set[str]]:
    """Учитываем всю линейку один раз, в сообществе её ProductLine, включая внешние рёбра."""
    rows: list[str] = []
    sources: set[str] = set()
    for line in community.nodes:
        if graph.nodes[line]["type"] != "ProductLine":
            continue
        failures: Counter[str] = Counter()
        models: Counter[str] = Counter()
        retired: set[str] = set()
        for model, _, link in graph.in_edges(line, data=True):
            if link["type"] != "BELONGS_TO":
                continue
            sources.update(link["sources"])
            for _, target, edge in graph.out_edges(model, data=True):
                if edge["type"] == "FAILED":
                    failures[graph.nodes[target]["name"]] += edge["weight"]
                    models[graph.nodes[model]["name"]] += edge["weight"]
                    sources.update(edge["sources"])
                elif edge["type"] == "HAS_PART":
                    for _, _, change in graph.out_edges(target, data=True):
                        if change["type"] == "REPLACED_BY":
                            retired.add(graph.nodes[target]["name"])
                            sources.update(edge["sources"])
                            sources.update(change["sources"])
        name = graph.nodes[line]["name"]
        if failures:
            rows.append(f"{name}, отказы по убыванию. Узлы — {_rank(failures)}. Модели — {_rank(models)}.")
        if retired:
            rows.append(f"{name}, сняты из исходной комплектации — {', '.join(sorted(retired))}.")
    return rows, sources


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сохраняет точные итоги рядом с кратким описанием модели в пределах 150 слов."""
    stats, _ = line_stats(community, graph)
    facts = [
        f"{graph.nodes[a]['name']} -{edge['type']}-> {graph.nodes[b]['name']} (вес {edge['weight']})"
        for a, b, edge in graph.subgraph(community.nodes).edges(data=True)
    ]
    content = "\n".join([", ".join(community.nodes), *stats, *facts])
    reply = llm.chat(
        [
            {"role": "system", "content": (
                "Кратко опиши связи сообщества по фактам, до 65 слов. Выдели типичные отказы FAILED "
                "и замены REPLACED_BY (старая → новая). Не вычисляй числа, не повторяй готовые рейтинги."
            )},
            {"role": "user", "content": content},
        ],
        max_tokens=220,
    )
    text = " ".join([*stats, reply.content.strip()])
    return " ".join(text.split()[:150])
