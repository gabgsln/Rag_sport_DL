# Offline retrieval evaluation for Rag_sport_DL

Run from the repository root with Python 3.10+.

```bash
python3 eval/offline_retrieval.py
```

The evaluator uses only the standard library. It reads the repository's existing `data/sports_science_corpus.json`, with an optional `--corpus` override. The JSON report includes a corpus fingerprint and the ranked source IDs for each query.

## Results

The corpus contains 114 records across 63 source IDs. Records with a shared ID are pooled before ranking so a study and its evidence excerpt can occupy only one position. Ten queries have explicit, manually selected relevant source IDs in `eval/relevance.json`.

| Baseline | Precision@3 | Recall@3 | MRR@3 |
|---|---:|---:|---:|
| Unique token overlap | 0.500 | 0.867 | 0.850 |
| BM25, k1=1.2 and b=0.75 | 0.567 | 0.967 | 0.950 |

All metrics are macro-averaged over queries. Precision@3 uses a denominator of three. Recall@3 uses the number of labeled sources for each query. MRR@3 is the reciprocal rank of the first labeled source within the top three, or zero.

This is a small, corpus-informed diagnostic. The labels identify selected sources and may omit other relevant ones. The results measure lexical source retrieval on this query set. The original dense retriever ranks chunks and its README reports keyword-based precision, so the metrics have different units and labeling rules. A comparable follow-up would carry source IDs through chunking, collapse hits by source ID and score both retrievers on the same set of held-out queries.
