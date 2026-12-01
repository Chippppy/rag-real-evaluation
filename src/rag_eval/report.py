"""Rebuilds the ablation table, failure list and chart from a results file."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .metrics import BUDGET, paired_interval  # noqa: E402
from .retrieval import REFERENCES, STEPS  # noqa: E402

INK, MUTED, GRID = "#ece4cb", "#a3b8ab", "#2c4a3f"
SERIES = ["#c4901f", "#2f9e8f", "#d9654c"]
# Reading-room look: deep green and brass.
plt.rcParams.update({"figure.facecolor": "#13261f", "axes.facecolor": "#13261f",
                     "savefig.facecolor": "#13261f", "text.color": "#ece4cb", "font.family": "DejaVu Serif"})
START, END = "<!-- results:start -->", "<!-- results:end -->"
METRICS = ["recall@1", "recall@5", "recall@10", "mrr@10", "recall@budget"]
HEADINGS = ["Recall@1", "Recall@5", "Recall@10", "MRR@10", f"Recall in {BUDGET:,} characters"]


def table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def column(step: dict, metric: str) -> list[float]:
    return [row[metric] for row in step["questions"]]


def ablation(steps: dict, order) -> str:
    rows = []
    for step in order:
        data = steps[step.name]
        rows.append([step.name, data["change"], *(f"{mean(column(data, m)):.3f}" for m in METRICS),
                     f"{1000 * median(column(data, 'seconds')):.0f}"])
    return table(["Step", "Change", *HEADINGS, "Median ms"], rows)


def changes(steps: dict) -> str:
    rows = []
    for before, after in zip(STEPS, STEPS[1:], strict=False):
        cells = [f"{before.name} → {after.name}"]
        for metric in ("recall@5", "mrr@10", "recall@budget"):
            difference, low, high = paired_interval(column(steps[before.name], metric),
                                                    column(steps[after.name], metric))
            verdict = "" if low <= 0 <= high else " **"
            cells.append(f"{difference:+.3f} ({low:+.3f} to {high:+.3f}){verdict}")
        rows.append(cells)
    return table(["Change", "Recall@5", "MRR@10", f"Recall in {BUDGET:,} characters"], rows)


def failures(steps: dict, questions: dict, step: str) -> str:
    rows = []
    for row in steps[step]["questions"]:
        if row["recall@10"] < 1:
            question = questions[row["question"]]
            wanted = ", ".join(sorted({g["document"] for g in question["gold"]}))
            got = ", ".join(dict.fromkeys(r["document"] for r in row["retrieved"][:3]))
            rows.append([row["question"], question["question"], f"{row['recall@10']:.0%}", wanted, got])
    if not rows:
        return "Every gold passage was in the top 10."
    return table(["Id", "Question", "Found in top 10", "Answer is in", "Top 3 results came from"], rows)


def chart(steps: dict, path: Path, narrow: bool = False) -> None:
    """narrow draws the chart tall and thin, so its text stays readable on a phone."""
    names = [s.name for s in STEPS]
    figure, axes = plt.subplots(figsize=(4.4, 5.2) if narrow else (8, 4.4), dpi=200 if narrow else 160)
    title = "Retrieval quality as changes are added"
    axes.set_title(textwrap.fill(title, 30) if narrow else title, loc="left", color=INK,
                   fontsize=12 if narrow else 14, pad=34)
    for colour, metric, label in zip(SERIES, ("recall@1", "recall@5", "mrr@10"),
                                     ("Recall@1", "Recall@5", "MRR@10"), strict=True):
        values = [mean(column(steps[n], metric)) for n in names]
        axes.plot(names, values, marker="o", markersize=7, linewidth=2, color=colour, label=label)
        axes.annotate(f"{values[-1]:.2f}", (len(names) - 1, values[-1]), xytext=(8, 0),
                      textcoords="offset points", va="center", fontsize=11, color=INK)
    axes.set_ylim(0, 1.05)
    axes.margins(x=0.1 if narrow else 0.08)
    axes.tick_params(colors=MUTED, labelsize=11, length=0)
    if narrow:
        axes.tick_params(axis="x", labelrotation=35)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(GRID)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=11, labelcolor=MUTED,
                columnspacing=1.0, handlelength=1.4)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def write_report(results: Path, root: Path) -> None:
    if not results.exists():
        raise SystemExit(f"no results at {results}")
    data = json.loads(results.read_text())
    steps, questions = data["steps"], {q["id"]: q for q in data["questions"]}
    expected = sorted(questions)
    for name, step in steps.items():
        if sorted(r["question"] for r in step["questions"]) != expected:
            raise SystemExit(f"step {name!r} does not cover every question")
    plots = root / "results/plots"
    plots.mkdir(parents=True, exist_ok=True)
    chart(steps, plots / "ablation.png")
    chart(steps, plots / "ablation-phone.png", narrow=True)

    corpus = data["corpus"]
    sizes = ", ".join(f"{name}: {s['chunks']} chunks of {s['mean_characters']:,} characters on average"
                      for name, s in corpus["chunking"].items())
    environment = data["environment"]

    def body(prefix: str) -> str:
        return "\n\n".join([
            f"Run `{results.stem}`: {len(questions)} questions over {corpus['documents']} documents "
            f"({corpus['characters']:,} characters) on {environment['gpu']}. {sizes}. "
            f"Raw per-question results: `results/{results.name}`.",
            "### Ablation", ablation(steps, STEPS),
            f"![Retrieval quality by step]({prefix}results/plots/ablation.png)",
            "For reference:", ablation(steps, REFERENCES),
            "### What each change did",
            "Mean per-question difference with a 95% paired bootstrap interval. "
            "`**` marks intervals that exclude zero.",
            changes(steps),
            f"### Failures of the final pipeline (`{STEPS[-1].name}`)",
            failures(steps, questions, STEPS[-1].name),
        ])

    (root / "docs/results.md").write_text(
        "# Results\n\nGenerated by `rag-eval report`. Do not edit by hand.\n\n" + body("../") + "\n")
    readme = (root / "README.md").read_text()
    if START in readme and END in readme:
        head, rest = readme.split(START, 1)
        (root / "README.md").write_text(f"{head}{START}\n{body('')}\n{END}{rest.split(END, 1)[1]}")
