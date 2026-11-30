RUN ?= main

db:
	docker compose up -d --wait

# Rebuild the results tables and chart from the committed results file (no GPU or database).
reproduce:
	uv run rag-eval report --run-id $(RUN)

# Index the corpus and measure again (needs the database, a GPU and the model files).
measure: db
	uv run rag-eval run --run-id $(RUN)
	uv run rag-eval report --run-id $(RUN)

test: db
	uv run --extra dev ruff check .
	RAG_REQUIRE_DATABASE=1 uv run --extra dev pytest -q

.PHONY: db reproduce measure test
