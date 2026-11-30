# RAG with Real Evaluation

**Status:** In progress. The measurement run is pending.

Retrieval over the Model Context Protocol documentation, measured one change at a time:
better chunking, hybrid search, reranking and query rewriting, each scored on the same 50
questions so that it is clear what actually helped.

## Results

<!-- results:start -->
No results yet.
<!-- results:end -->

## Try it

Requires [uv](https://docs.astral.sh/uv/) and Docker.

```bash
make reproduce      # rebuild the tables and chart from results/main.json
make test           # lint and tests against a real Postgres with pgvector
```

To measure again you need an NVIDIA GPU, [llama.cpp](https://github.com/ggml-org/llama.cpp)
and the three models in [`config/models.toml`](config/models.toml):

```bash
cp config/paths.example.toml config/paths.local.toml    # point at your files
make measure RUN=mine
uv run rag-eval search "how do I cancel a request?"     # query the index
```

## Corpus and questions

- **Corpus.** The MCP specification and guides, version 2025-11-25: 37 documents, copied at
  a fixed commit with [attribution](corpus/NOTICE.md).
- **Questions.** [50 questions](eval/questions.yaml), each tied to a quoted passage. A
  retrieved chunk counts if it contains at least half of that passage, so different ways
  of chunking are judged against the same target.

## Pipeline

| Step | Change |
|---|---|
| `baseline` | 1,200-character windows with overlap, embedding search |
| `structure` | One chunk per heading section, prefixed with its heading trail |
| `hybrid` | Adds Postgres full-text search, merged by reciprocal rank fusion |
| `rerank` | Reorders the top 30 with a cross-encoder |
| `rewrite` | Also searches with an LLM's rewording of the question |

Longer chunks cover more text per result, which flatters recall at a fixed number of
results. The report therefore also gives recall within a fixed budget of 6,000 characters.

## Tenant isolation

Rows carry a tenant, and Postgres row-level security limits a restricted role to public rows
plus its own tenant's, for both search paths and for writes. [The tests](tests/test_database.py)
show that a session with no tenant sees only public rows, that one tenant cannot read, write,
move or delete another's, and that the restricted role cannot switch the protection off.

This protects against application queries that forget a filter. It does not protect against
a client that can choose its own tenant setting: the application must set it from an
authenticated identity.

## Limitations

- One small corpus (about 577,000 characters) on one subject. Rankings may differ elsewhere.
- The questions and gold passages were written by the same author as the pipeline, with the
  documents open, and have not been reviewed by anyone else. Wording close to the source
  favours full-text search.
- Fifty questions detect only fairly large differences; the report gives intervals.
- Each question has one gold passage, although other passages may also answer it.
- Retrieval only: no generated answers are evaluated.
- Chunk sizes and fusion settings are common defaults, not tuned.

[Architecture](docs/architecture.md) · [Threat model](docs/threat-model.md) · MIT licence.
Corpus under its own [licence](corpus/LICENSE).
