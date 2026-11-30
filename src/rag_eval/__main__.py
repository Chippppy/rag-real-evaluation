"""Command line: rag-eval {run,report,search}."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import time
from pathlib import Path

from .config import Paths, load_config, server_command
from .corpus import load_corpus
from .database import Database
from .evaluate import environment, evaluate, index, save
from .models import QUERY_PREFIX, Embedder, Reranker, Rewriter
from .questions import load_questions
from .retrieval import STEPS, retrieve
from .server import (
    gpu_memory_mib,
    new_alias,
    nvidia_smi,
    port_is_free,
    start_server,
    stop_cleanly_on_signals,
    stop_server,
    wait_healthy,
)

DEFAULT_DATABASE = "postgresql://postgres:postgres@127.0.0.1:55432/rag"
CLIENTS = {"embedder": Embedder, "reranker": Reranker, "rewriter": Rewriter}


class Servers:
    """Starts local model servers on demand and always stops the ones it started."""

    def __init__(self, config, paths: Paths, work: Path):
        self.config, self.paths, self.work = config, paths, work
        self.running: list = []
        self.info: dict[str, dict] = {}

    def __enter__(self):
        used, limit = gpu_memory_mib(), self.config.settings.gpu_idle_limit_mib
        if used > limit:
            raise SystemExit(f"GPU memory in use is {used} MiB (limit {limit}). Free the GPU and try again.")
        return self

    def start(self, role: str):
        model = self.config.by_role(role)
        command = server_command(model, self.paths.expand)
        if not Path(self.paths.expand(model.file)).is_file():
            raise SystemExit(f"model file for the {role} not found; see config/models.toml for the download source")
        if not port_is_free(model.port):
            raise SystemExit(f"Something is already listening on port {model.port}.")
        alias = new_alias()
        self.work.mkdir(parents=True, exist_ok=True)
        process = start_server([*command, "--alias", alias], self.work / f"{role}.server.log")
        self.running.append(process)
        url = f"http://127.0.0.1:{model.port}"
        wait_healthy(process, url, alias)
        output = subprocess.run([command[0], "--version"], capture_output=True, text=True)
        version = re.search(r"^version:.*$", output.stdout + output.stderr, re.MULTILINE)
        with open(self.paths.expand(model.file), "rb") as handle:
            import hashlib

            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        self.info[role] = {"label": model.label, "file": Path(model.file).name, "sha256": digest,
                           "llama_server": version.group(0) if version else "unknown",
                           "command": server_command(model)}
        return CLIENTS[role](url)

    def __exit__(self, *exc) -> None:
        for process in self.running:
            stop_server(process)


def run(args, root: Path) -> None:
    config = load_config(root / "config/models.toml")
    paths = Paths(root / "config/paths.local.toml")
    documents = load_corpus(root / "corpus/mcp")
    questions = load_questions(root / "eval/questions.yaml", documents)
    work = root / "results/work" / args.run_id
    db = Database(args.database)
    with Servers(config, paths, work) as servers:
        rewriter = servers.start("rewriter")
        rewrites = {}
        for question, _ in questions:
            start = time.perf_counter()
            text = rewriter.rewrite(question.question)
            rewrites[question.id] = {"text": text, "seconds": round(time.perf_counter() - start, 3)}
        rewriter.close()
        stop_server(servers.running.pop())
        embedder, reranker = servers.start("embedder"), servers.start("reranker")
        chunking = index(db, documents, embedder)
        steps = evaluate(db, questions, embedder, reranker, rewrites)
        gpu = nvidia_smi("name")[0]
        info = servers.info
    db.close()
    save(root / f"results/{args.run_id}.json", {
        "environment": {**environment(root), "gpu": gpu},
        "models": info,
        "corpus": {"documents": len(documents), "characters": sum(len(d.text) for d in documents),
                   "chunking": chunking},
        "questions": [q.model_dump() for q, _ in questions],
        "rewrites": rewrites,
        "steps": steps,
    })
    print(f"Results: results/{args.run_id}.json")


def search(args, root: Path) -> None:
    """Query the index built by the last run, using the best pipeline without a rewrite."""
    config = load_config(root / "config/models.toml")
    paths = Paths(root / "config/paths.local.toml")
    step = next(s for s in STEPS if s.name == "rerank")
    db = Database(args.database)
    with Servers(config, paths, root / "results/work/search") as servers:
        embedder, reranker = servers.start("embedder"), servers.start("reranker")
        vector = embedder.embed([args.query], QUERY_PREFIX)[0]
        for position, chunk in enumerate(retrieve(step, db, args.query, {args.query: vector}, reranker)[:5], 1):
            preview = " ".join(chunk.text.split())[:220]
            print(f"\n{position}. {chunk.document}  [{chunk.heading}]\n   {preview}...")
    db.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag-eval")
    parser.add_argument("action", choices=["run", "report", "search"])
    parser.add_argument("query", nargs="?", help="with search: the question")
    parser.add_argument("--run-id", default="main")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--database", default=os.environ.get("RAG_DATABASE_URL", DEFAULT_DATABASE))
    args = parser.parse_args()
    stop_cleanly_on_signals()
    root = args.root.resolve()
    if args.action == "report":
        from .report import write_report  # imported late: needs matplotlib

        write_report(root / f"results/{args.run_id}.json", root)
    elif args.action == "search":
        if not args.query:
            parser.error("search needs a question")
        search(args, root)
    else:
        run(args, root)


if __name__ == "__main__":
    main()
