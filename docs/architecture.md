# Architecture

```mermaid
flowchart LR
    C[corpus/mcp] --> K[chunking]
    K --> E[embedding server]
    E --> DB[(Postgres: pgvector and full-text)]
    Q[eval/questions.yaml] --> W[rewriter server]
    Q --> R[retrieval steps]
    W --> R
    DB --> R
    R --> X[reranker server]
    R --> M[metrics against gold spans]
    M --> J[(results/ID.json)]
    J --> P[report]
```

| Module | Responsibility |
|---|---|
| `corpus.py` | Markdown to text, keeping code blocks |
| `chunking.py` | Fixed windows and heading-based chunks, with source offsets |
| `questions.py` | Questions and the unique location of each gold quote |
| `database.py` | Schema, dense and full-text search, row-level security |
| `retrieval.py` | The ablation steps and rank fusion |
| `models.py` | Embedding, reranking and rewriting clients |
| `metrics.py` | Recall, reciprocal rank, character budget, bootstrap |
| `evaluate.py`, `report.py` | Runs the steps; writes tables and the chart |

The rewriter runs first and is stopped before the embedding and reranking servers start.
Search is exact: the corpus is small enough that an approximate index would only add error.

The results file stores every question's retrieved spans, so the report can be rebuilt, and
its scores checked, without a database or models.
