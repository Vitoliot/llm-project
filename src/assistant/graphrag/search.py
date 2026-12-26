"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import re
from itertools import combinations, pairwise

import networkx as nx
from pydantic import BaseModel, Field, ValidationError

from assistant.graphrag.communities import line_stats
from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, Community, KnowledgeBase

REFUSAL = "В базе знаний не найдено."
Edge = tuple[str, str]


def _documents(chunks: set[str]) -> list[str]:
    return sorted({chunk.split("#")[0] for chunk in chunks})


def _paths(graph: nx.DiGraph, anchors: list[str]) -> set[Edge]:
    view = graph.to_undirected(as_view=True)
    if len(anchors) == 1:
        nearby = nx.single_source_shortest_path_length(view, anchors[0], cutoff=2)
        return set(graph.subgraph(nearby).edges)
    edges = set()
    for start, end in combinations(anchors, 2):
        for path in nx.all_simple_paths(view, start, end, cutoff=3):
            for a, b in pairwise(path):
                edges.add((a, b) if graph.has_edge(a, b) else (b, a))
    return edges


def _latest(graph: nx.DiGraph, start: str, edges: set[Edge]) -> str | None:
    """Добавляет всю цепь. При цикле или нескольких преемниках однозначной замены нет."""
    visited = set()
    node = start
    while node not in visited:
        visited.add(node)
        following = [b for b, attrs in graph[node].items() if attrs["type"] == "REPLACED_BY"]
        if not following:
            return node
        if len(following) != 1:
            return None
        edges.add((node, following[0]))
        node = following[0]
    return None


def _context(graph: nx.DiGraph, edges: set[Edge], focus: set[str]) -> tuple[list[str], list[str]]:
    facts, chunks = [], set()
    length = 0

    def priority(edge: Edge) -> tuple:
        kind = graph.edges[edge]["type"]
        return (not focus.intersection(edge), kind != "REPLACED_BY", edge)

    for a, b in sorted(edges, key=priority):
        attrs = graph.edges[a, b]
        fact = f"{graph.nodes[a]['name']} -{attrs['type']}-> {graph.nodes[b]['name']}"
        if attrs["type"] == "FAILED":
            fact += f" (число отказов — {attrs['weight']})"
        length += len(f"{len(facts) + 1}. {fact}\n")
        if length > 8000:
            break
        facts.append(fact)
        chunks.update(attrs["sources"])
    return facts, _documents(chunks)


def _unsupported(text: str, evidence: str) -> bool:
    return (
        not text.strip()
        or "не найдено" in text.lower()
        or bool(re.search(r"заказ\s+(?:оформлен|создан)|(?:оформил|создал)\w* заказ", text, re.I))
        or not set(find_codes(text)).issubset(find_codes(evidence))
        or bool(re.search(r"\d\s*(?:руб|₽|шт)|есть на складе|на складе.{0,30}\bесть\b", text, re.I))
    )


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отбирает факты по опорным сущностям, сохраняя исходные направления и источники."""
    graph = kb.graph
    anchors = [f"{code_type(code)}:{code}" for code in find_codes(question)]
    if any(node not in graph for node in anchors):
        return Answer(REFUSAL, refused=True)
    anchors.extend(f"{t}:{n}" for t, n in find_names(question, kb.vocabulary) if f"{t}:{n}" in graph)
    edges = _paths(graph, anchors)
    if not edges:
        return Answer(REFUSAL, refused=True)

    candidates = anchors if len(anchors) == 1 else {node for pair in edges for node in pair}
    parts = {node for node in candidates if graph.nodes[node]["type"] == "Part"}
    terminals = set()
    for part in sorted(parts):
        last = _latest(graph, part, edges)
        if last is None:
            return Answer(REFUSAL, refused=True)
        if last != part:
            terminals.add(last)
        if re.search("постав|производител", question, re.I):
            edges.update((last, b) for b, attrs in graph[last].items() if attrs["type"] == "SUPPLIED_BY")

    facts, sources = _context(graph, edges, set(anchors) | terminals)
    numbered = "\n".join(f"{i}. {fact}" for i, fact in enumerate(facts, 1))
    prompt = (
        "Дай только ответ в одном предложении без рассуждений, разметки и перечисления связей. "
        "Копируй точные коды из списка, укажи название узла и нужную модель. "
        "HAS_PART — исходная деталь модели, IS_A — её вид. FAILED — случай отказа, не состав модели. "
        "По REPLACED_BY иди от старой детали к новой до конца, для заказа укажи последнюю. "
        "SUPPLIED_BY задаёт поставщика, FIXED_BY задаёт регламент. Цены и остатки доступны отдельно через ERP. "
        "Ответь на известную часть. Если нет ответа, напиши «В базе знаний не найдено»."
    )
    latest = graph.nodes[next(iter(terminals))]["name"] if len(terminals) == 1 else None
    if len(anchors) == 1 and graph.nodes[anchors[0]]["type"] == "ErrorCode":
        prompt += (
            " Для кода ошибки бери вид узла строго с правой стороны INDICATES, "
            "а регламент с правой стороны FIXED_BY. Модели оборудования не являются узлами."
        )
    stats = []
    if len(anchors) == 1 and graph.nodes[anchors[0]]["type"] == "ProductLine":
        stats, _ = line_stats(Community(0, anchors), graph.edge_subgraph(edges))
        prompt += " Используй готовые итоги по этим фактам. " + " ".join(stats)
    if not any(graph.edges[edge]["type"] == "REPLACED_BY" for edge in edges):
        prompt += " Замены не установлены. Не называй установку детали заменой оборудования."
    if latest and latest in find_codes(numbered):
        prompt += f" Конечная замена по графу — {latest}. Укажи её, если речь о заказе."
    text = llm.chat(
        [{"role": "system", "content": prompt}, {"role": "user", "content": f"{numbered}\nВопрос: {question}"}],
        max_tokens=180,
    ).content.strip()
    if _unsupported(text, numbered):
        return Answer(REFUSAL, sources, facts, refused=True)
    if stats and re.search(r"отказ|частот|чаще", question, re.I) and re.search(r"\d", text):
        # Вместо повторного сложения малой моделью оставляем точную ранжированную таблицу.
        text = " ".join(stats)
    if len(anchors) == 1 and re.search(r"уз[ле]|указывает", question, re.I):
        direct = [b for a, b in edges if a == anchors[0] and graph.edges[a, b]["type"] == "INDICATES"]
        if len(direct) == 1 and any(code_type(c) == "Model" for c in find_codes(text)):
            text = f"{graph.nodes[anchors[0]]['name']} указывает на отказ узла «{graph.nodes[direct[0]]['name']}»."
    if latest and latest not in find_codes(text) and latest in find_codes(numbered):
        if re.search("заказ|чем замен", question, re.I):
            text = f"Актуальная замена — {latest}."
        else:
            text += f" Актуальная замена — {latest}."
    return Answer(text, sources, facts)


class _Partial(BaseModel):
    answer: str
    score: int = Field(ge=0, le=10)


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Выполняет map по каждой сводке и reduce только по полезным ответам."""
    partials: list[tuple[int, str]] = []
    chunks: set[str] = set()
    for community in kb.communities:
        reply = llm.chat(
            [
                {"role": "system", "content": (
                    "Дай короткий ответ только из сводки и оцени полезность от 0 до 10. "
                    "Если нет данных именно о запрошенной линейке или коде, верни пустой ответ и score 0. "
                    "В рейтингах первым указан максимум. Сохрани имена и коды."
                )},
                {"role": "user", "content": f"{community.summary}\nВопрос: {question}"},
            ],
            json_schema=MAP_SCHEMA,
            max_tokens=120,
        )
        try:
            item = _Partial.model_validate_json(reply.content, strict=True)
        except ValidationError:
            continue
        if not item.score or _unsupported(item.answer, community.summary):
            continue
        # Короткий ответ map («узел, число») часто теряет название линейки.
        lines = [n for kind, n in find_names(community.summary, kb.vocabulary) if kind == "ProductLine"]
        label = f"Линейка {', '.join(lines)}. " if lines else ""
        stats, support = line_stats(community, kb.graph)
        # Сохраняем исходную строку рейтинга для сверки: map иногда выбирает второе место.
        evidence = " ".join(row for row in stats if row in community.summary and not find_codes(question))
        partials.append((item.score, f"{label}{item.answer}\n{evidence}".strip()))
        chunks.update(support)
        for _, _, attrs in kb.graph.subgraph(community.nodes).edges(data=True):
            chunks.update(attrs["sources"])
    if not partials:
        return Answer(REFUSAL, refused=True)
    context = "\n".join(answer for _, answer in sorted(partials, reverse=True))
    text = llm.chat(
        [
            {"role": "system", "content": (
                "Ответь на вопрос по частичным ответам. Готовые рейтинги надёжнее пересказа, "
                "первое место имеет максимум. Назови конкретный узел, модель или артикулы в зависимости от вопроса. "
                "Сохрани точные названия. Не придумывай цены и остатки."
            )},
            {"role": "user", "content": f"Вопрос: {question}\nРезультаты поиска:\n{context}\nКраткий ответ:"},
        ],
        max_tokens=180,
    ).content.strip()
    if _unsupported(text, context + "\n" + question) or any(
        f"{code_type(code)}:{code}" not in kb.graph for code in find_codes(question)
    ):
        return Answer(REFUSAL, refused=True)
    return Answer(text, sources=_documents(chunks))
