"""Evaluate lexical document retrieval on the existing sports-science corpus."""

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean


def tokens(text):
    return re.findall(r"[^\W_]+", text.casefold())


def rank(query_terms, documents, score):
    candidates = [
        (score(query_terms, counts), doc_id)
        for doc_id, counts in documents
    ]
    return [doc_id for score, doc_id in sorted(candidates, key=lambda x: (-x[0], x[1]))
            if score > 0][:3]


def evaluate(corpus, queries):
    by_source = defaultdict(Counter)
    for row in corpus:
        by_source[row["id"]].update(tokens(row["text"]))
    documents = list(by_source.items())
    if not documents or not queries:
        raise ValueError("The corpus and relevance set must both be nonempty")
    known_ids = {doc_id for doc_id, _ in documents}
    frequencies = Counter(term for _, counts in documents for term in counts)
    avg_length = mean(sum(counts.values()) for _, counts in documents)
    weights = {term: math.log1p((len(documents) - count + .5) / (count + .5))
               for term, count in frequencies.items()}

    def overlap(terms, counts):
        return len(terms & counts.keys())

    def bm25(terms, counts):
        length_factor = 1.2 * (.25 + .75 * sum(counts.values()) / avg_length)
        return sum(weights[t] * counts[t] * 2.2 / (counts[t] + length_factor)
                   for t in sorted(terms & counts.keys()))

    output = {}
    for method, score in (("token_overlap", overlap), ("bm25", bm25)):
        rows = []
        for item in queries:
            relevant = set(item["relevant_ids"])
            if not relevant or relevant - known_ids:
                raise ValueError(f"Invalid relevance labels for {item['id']}")
            retrieved = rank(set(tokens(item["query"])), documents, score)
            hits = [position for position, doc_id in enumerate(retrieved, 1)
                    if doc_id in relevant]
            rows.append(dict(id=item["id"], retrieved=retrieved,
                             precision_at_3=len(hits) / 3,
                             recall_at_3=len(hits) / len(relevant),
                             rr_at_3=1 / hits[0] if hits else 0))
        output[method] = dict(
            precision_at_3=mean(row["precision_at_3"] for row in rows),
            recall_at_3=mean(row["recall_at_3"] for row in rows),
            mrr_at_3=mean(row["rr_at_3"] for row in rows),
            queries=rows,
        )
    return dict(corpus_records=len(corpus), source_ids=len(documents),
                queries=len(queries), methods=output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/sports_science_corpus.json"))
    parser.add_argument("--labels", type=Path, default=Path(__file__).with_name("relevance.json"))
    args = parser.parse_args()
    corpus_bytes = args.corpus.read_bytes()
    corpus = json.loads(corpus_bytes)
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    report = dict(corpus_sha256=sha256(corpus_bytes).hexdigest(), **evaluate(corpus, labels))
    print(json.dumps(report, indent=2))
