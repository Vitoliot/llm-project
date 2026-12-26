"""Сообщества графа и их сводки. Требование FR-3."""

import re
from collections import Counter

import networkx as nx

from assistant.infra.grounding import find_codes
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Возвращает устойчивую нумерацию и учитывает также изолированные узлы."""
    if not graph.number_of_edges():
        return [Community(i, [node]) for i, node in enumerate(sorted(graph))]
    groups = nx.community.louvain_communities(graph.to_undirected(), weight="weight", seed=7, resolution=0.7)
    return [Community(i, sorted(group)) for i, group in enumerate(sorted(groups, key=min))]


def _rank(counts: Counter[str]) -> str:
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return ", ".join(f"{name} ({count})" for name, count in ranked)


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
    facts = []
    # Представление subgraph может обходить множество в разном порядке в разных процессах.
    for a, b, edge in sorted(graph.subgraph(community.nodes).edges(data=True)):
        source, target = graph.nodes[a]["name"], graph.nodes[b]["name"]
        kind = edge["type"]
        facts.append(f"{source} -{kind}-> {target} (вес {edge['weight']})")
        # Номера вместе с направлением переносим дословно. В пересказе модель смешивала разные пары.
        if kind == "REPLACED_BY":
            stats.append(f"Замена {source} → {target}.")
        elif kind == "FIXED_BY":
            stats.append(f"Регламент для {source} — {target}.")
    content = "\n".join([", ".join(community.nodes), *stats, *facts])
    reply = llm.chat(
        [
            {"role": "system", "content": (
                "Опиши главную тему и связи сообщества в двух коротких предложениях по-русски. "
                "Назови типы узлов и поставщиков, если известны. Без артикулов, кодов, чисел, замен "
                "и рейтингов, эти сведения уже есть в таблице. Не делай выводов сверх фактов."
            )},
            {"role": "user", "content": content},
        ],
        max_tokens=220,
    )
    prose = [
        sentence for sentence in re.split(r"(?<=[.!?])\s+", reply.content.strip())
        if not find_codes(sentence)
        and not re.search(r"\d|замен|REPLACED_BY|\b(?:все|всех|всем|кажд\w*)\b", sentence, re.I)
    ]
    text = " ".join([*stats, *prose]) or " ".join(facts or community.nodes)
    return " ".join(text.split()[:150])
