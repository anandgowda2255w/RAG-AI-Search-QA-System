"""Transparent, local search alternatives. No benchmark answers used."""

import re, unicodedata, math
from collections import Counter, defaultdict
from functools import lru_cache
from ..ingestion.splitter import split
from .keyword import bm25, tokens
from .hybrid import fuse


def chunk(text, mode="original"):
    if mode == "original":
        return split(text)
    if mode == "fixed":
        return [text[i : i + 240] for i in range(0, len(text), 200)]
    if mode == "section":
        return [s for block in re.split(r"(?m)(?=^## )", text) for s in split(block)]
    if mode == "sentence":
        return [
            s.strip() for s in re.split(r"\n|(?<=[。！？.!?])\s+", text) if s.strip()
        ]
    if mode == "semantic":
        from ..models.local import encode

        sentences = chunk(text, "sentence")
        if not sentences:
            return []
        vectors = encode(sentences)
        groups = [sentences[0]]
        for i, s in enumerate(sentences[1:], 1):
            if vectors[i] @ vectors[i - 1] < 0.8 or len(groups[-1]) + len(s) > 850:
                groups.append(s)
            else:
                groups[-1] += "\n" + s
        return groups
    raise ValueError("Unknown chunker")


def rewrite(q):
    text = unicodedata.normalize("NFKC", q).lower()
    pairs = [
        ("deadline", "submit within days"),
        ("期限", "提出 申請"),
        ("approves", "approver"),
        ("窓口", "申請"),
        ("how much", "amount"),
        ("出張費", "旅費"),
        ("annual vacation", "annual leave"),
    ]
    return text + " " + " ".join(v for k, v in pairs if k in text)


def edges(chunks):
    refs = defaultdict(set)
    for c in chunks:
        for ref in re.findall(r"\b[A-Z]{2,10}-\d{2,8}\b", c.text):
            refs[ref].add(c.document)
    return {ref: sorted(names) for ref, names in refs.items() if 1 < len(names) <= 10}


def expand(ranked, chunks):
    links = edges(chunks)
    result = []
    for c in ranked:
        if c not in result:
            result.append(c)
        neighbors = {
            n
            for names in links.values()
            if c.document in names
            for n in names
            if n != c.document
        }
        for n in sorted(neighbors):
            target = next(
                (
                    x
                    for x in [*ranked, *chunks]
                    if x.document == n
                    and any(
                        ref in x.text and c.document in names
                        for ref, names in links.items()
                    )
                ),
                None,
            )
            if target and target not in result:
                result.append(target)
    return result


def lexical(q, chunks, k=12, mode="bm25"):
    by_id = {c.id: c for c in chunks}
    if mode == "sudachi":
        from .morph import search

        return search(q, chunks, k)
    ranks = [bm25(q, chunks, k)]
    if mode in ("rewrite", "graph", "fusion"):
        ranks.append(bm25(rewrite(q), chunks, k))
    if mode == "fusion":
        from .morph import search

        ranks.append([c.id for c in search(q, chunks, k)])
    ranked = [by_id[i] for i in fuse(ranks)]
    return (expand(ranked, chunks) if mode == "graph" else ranked)[:k]
