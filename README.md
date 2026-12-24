# Sports Science RAG

A retrieval-augmented question answering project from Centrale Lyon. Given a question, the system retrieves evidence from a curated sports-science corpus and uses those passages to generate an answer.

**Try the offline retrieval evaluation first.** It uses the existing corpus, runs with the Python standard library and requires no API key or model download.

## Run the retrieval evaluation

```bash
python3 eval/offline_retrieval.py
```

The script compares two lexical baselines on 10 curated queries. The 114 corpus records are pooled into 63 source IDs before ranking so that evidence excerpts from the same source count once.

| Retriever | Precision@3 | Recall@3 | MRR@3 |
| --- | ---: | ---: | ---: |
| Unique token overlap | 0.500 | 0.867 | 0.850 |
| BM25 | 0.567 | 0.967 | 0.950 |

[Method and limitations](eval/README.md) · [Relevance labels](eval/relevance.json) · [Results per query](eval/results.json)

The labels were selected with access to the corpus, so these numbers describe this small diagnostic set. A comparable dense-retrieval experiment would retain source IDs through chunking and use the same relevance judgments.

## Run the full RAG pipeline

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 rag_pipeline.py
python3 demo_interactive.py
```

The full pipeline downloads model weights on its first run. FLAN-T5 Base is the default generator. The interactive demo also accepts `--model flan-t5-large` and `--model mistral`. The Mistral option uses a hosted Hugging Face endpoint and requires `HF_TOKEN`.

## How the pipeline works

1. Load 114 corpus records, including study summaries and evidence excerpts, and split them into 500-character chunks with 50-character overlap.
2. Embed chunks with Sentence Transformers and index them in ChromaDB using cosine similarity.
3. Retrieve the most relevant passages and pass them to the generator. The project compares two embedding models and three prompt layouts.

| File | Purpose |
| --- | --- |
| [rag_pipeline.py](rag_pipeline.py) | Build the index, retrieve passages, generate answers and run the original demo evaluation. |
| [demo_interactive.py](demo_interactive.py) | Ask questions from the terminal. |
| [rag_notebook.ipynb](rag_notebook.ipynb) | Walk through the components of the original course project. |
| [eval/](eval/) | Reproduce the source-level lexical retrieval comparison. |

The original script uses a keyword heuristic on eight queries. That diagnostic and the source-level labels above measure different things. Neither measures the factual accuracy of generated answers.
