# RAG with Real Evaluation

*Which improvements to document search actually earn their shelf space?*

---

## If you have never heard of RAG

An AI model only knows what it was trained on. To answer questions about *your* documents, it first has to **find the right pages** and read them. That finding step is called retrieval, and the whole recipe is nicknamed RAG (retrieval-augmented generation). If the wrong page is fetched, the answer cannot be trusted, however clever the model.

Think of a librarian. First the documents are sorted into passages. A quick sweep pulls out a pile that looks promising, then a slower, careful read puts the best ones on top. This project adds those improvements one at a time and checks, on the same fifty questions, whether the page holding the answer actually turns up.

![Documents cut into passages, a quick sweep, a careful second read, and the five best passages kept](docs/assets/retrieval-explainer.svg)

## What earned its place

Retrieval over the Model Context Protocol documentation, measured one change at a time:
better chunking, hybrid search, reranking and query rewriting, each scored on the same 50
questions so that it is clear what actually helped.

From [`results/main.json`](results/main.json). Every figure here is recalculated from that
file by [`tests/test_findings.py`](tests/test_findings.py).

- **Reranking made the difference.** Adding a cross-encoder took recall@5 from 0.68 to 0.88
  and MRR@10 from 0.527 to 0.739, with both intervals clear of zero. The median query went
  from 7 ms to 107 ms.
- **Adding full-text search made results worse on its own.** Merging it with embedding
  search lowered recall within 6,000 characters from 0.80 to 0.68. Full-text search alone
  reached only 0.60 at recall@10.
- **Under reranking, the full-text candidates may help a little, but this is not
  established.** Without them recall@5 was 0.84 rather than 0.88; the interval includes zero.
- **Chunking by headings helped within a fixed context budget** (0.64 to 0.80). At recall@5
  the gain (0.64 to 0.76) is borderline: its interval reaches zero.
- **Query rewriting improved ranking** (MRR@10 0.739 to 0.799) at 280 ms per query instead of
  107 ms. Its recall@5 gain, 0.88 to 0.92, is within noise.
- **These scores are a floor.** The final pipeline "failed" three questions, and for all
  three a passage near the top does answer the question; it just is not the single passage
  marked as correct. The scores are left as measured.
- **The retrieval repeats.** A second complete run ([`results/repeat.json`](results/repeat.json))
  retrieved the same passages in the same order, for every question and step. Timings differ
  slightly between runs.

With about fifteen comparisons and no correction for multiple testing, treat any single
borderline result with caution.

## The shelf and the questions

- **Corpus.** The MCP specification and guides, version 2025-11-25: 37 documents, copied at
  a fixed commit with [attribution](corpus/NOTICE.md).
- **Questions.** [50 questions](eval/questions.yaml), each tied to a quoted passage. A
  retrieved chunk counts if it contains at least half of that passage, so different ways
  of chunking are judged against the same target.

## One improvement at a time

| Step | Change |
|---|---|
| `baseline` | 1,200-character windows with overlap, embedding search |
| `structure` | One chunk per heading section, prefixed with its heading trail |
| `hybrid` | Adds Postgres full-text search, merged by reciprocal rank fusion |
| `rerank` | Reorders the top 30 with a cross-encoder |
| `rewrite` | Also searches with an LLM's rewording of the question |

Two reference rows stand outside the sequence: full-text search alone, and reranking without
full-text candidates (added after the first results).

Longer chunks cover more text per result, which flatters recall at a fixed number of
results. The report therefore also gives recall within a fixed budget of 6,000 characters.

## The ledger

<!-- results:start -->
Run `main`: 50 questions over 37 documents (577,183 characters) on NVIDIA GeForce RTX 5090. fixed: 592 chunks of 1,162 characters on average, structure: 758 chunks of 819 characters on average. Raw per-question results: `results/main.json`.

### Ablation

| Step | Change | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Recall in 6,000 characters | Median ms |
|---|---|---|---|---|---|---|---|
| baseline | Fixed 1,200-character windows, embedding search | 0.420 | 0.640 | 0.800 | 0.524 | 0.640 | 3 |
| structure | Chunk by headings and prefix the heading trail | 0.420 | 0.760 | 0.820 | 0.553 | 0.800 | 4 |
| hybrid | Add full-text search, merged by reciprocal rank fusion | 0.380 | 0.680 | 0.820 | 0.527 | 0.680 | 7 |
| rerank | Rerank the merged candidates with a cross-encoder | 0.620 | 0.880 | 0.900 | 0.739 | 0.900 | 107 |
| rewrite | Also search with an LLM rewrite of the question | 0.700 | 0.920 | 0.940 | 0.799 | 0.940 | 280 |

![Retrieval quality by step](results/plots/ablation.png)

For reference:

| Step | Change | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Recall in 6,000 characters | Median ms |
|---|---|---|---|---|---|---|---|
| lexical-only | Full-text search alone | 0.220 | 0.520 | 0.600 | 0.346 | 0.520 | 3 |
| rerank-dense | Rerank embedding candidates only (added after the first results) | 0.600 | 0.840 | 0.860 | 0.709 | 0.860 | 94 |

### What each change did

Mean per-question difference with a 95% paired bootstrap interval. `**` marks intervals that exclude zero.

| Change | Recall@5 | MRR@10 | Recall in 6,000 characters |
|---|---|---|---|
| baseline → structure | +0.120 (+0.000 to +0.240) | +0.029 (-0.071 to +0.132) | +0.160 (+0.040 to +0.280) ** |
| structure → hybrid | -0.080 (-0.200 to +0.020) | -0.026 (-0.128 to +0.074) | -0.120 (-0.220 to -0.020) ** |
| hybrid → rerank | +0.200 (+0.080 to +0.320) ** | +0.212 (+0.098 to +0.330) ** | +0.220 (+0.120 to +0.340) ** |
| rerank → rewrite | +0.040 (+0.000 to +0.100) | +0.060 (+0.010 to +0.130) ** | +0.040 (+0.000 to +0.100) |

### Failures of the final pipeline (`rewrite`)

| Id | Question | Found in top 10 | Answer is in | Top 3 results came from |
|---|---|---|---|---|
| q36 | Should a server using standard input and output follow the OAuth flow? | 0% | spec/basic/authorization.md | docs/learn/architecture.md, docs/tutorials/security/authorization.md, spec/basic/index.md |
| q39 | May a server accept a token that was issued for some other service? | 0% | docs/tutorials/security/security_best_practices.md | spec/basic/authorization.md, docs/tutorials/security/security_best_practices.md |
| q50 | How can I try out a server interactively without installing a testing tool? | 0% | docs/tools/inspector.md | docs/develop/build-with-agent-skills.md, docs/tools/inspector.md, docs/develop/build-server.md |
<!-- results:end -->

## Visit the reading room

![The demo: how often the right passage turned up after each improvement, then a live search showing the five best passages](docs/assets/rag-eval-demo.gif)

*Recorded from real commands; the charts and tables are drawn from what they produced. The search runs the embedding and reranking models locally.*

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

## Private shelves

Rows carry a tenant, and Postgres row-level security limits a restricted role to public rows
plus its own tenant's, for both search paths and for writes. [The tests](tests/test_database.py)
show that a session with no tenant sees only public rows, that one tenant cannot read, write,
move or delete another's, and that the restricted role cannot switch the protection off.

This protects against application queries that forget a filter. It does not protect against
a client that can choose its own tenant setting: the application must set it from an
authenticated identity.

## The small print

- One small corpus (about 577,000 characters) on one subject. Rankings may differ elsewhere.
- The questions and gold passages were written by the AI coding agent that built the
  pipeline, with the documents open, and have not been independently reviewed. Wording close
  to the source favours full-text search.
- Fifty questions detect only fairly large differences; the report gives intervals.
- Each question has one gold passage, although other passages may also answer it.
- Retrieval only: no generated answers are evaluated.
- Chunk sizes and fusion settings are common defaults, not tuned.

---

[Write-up](docs/blog/RagEvaluation-Post.html) · [Results](docs/results.md) ·
[Architecture](docs/architecture.md) · [Threat model](docs/threat-model.md) · MIT licence.
Corpus under its own [licence](corpus/LICENSE).
