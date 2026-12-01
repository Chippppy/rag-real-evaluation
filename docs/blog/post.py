"""Source of the write-up. Build: python3 ../docs/build_post.py docs/blog/post.py docs/blog/RagEvaluation-Post.html"""

TITLE = "What actually improved retrieval? An ablation on real documentation"
SUMMARY = "Chunking, hybrid search, reranking and query rewriting, added one at a time and scored on 50 questions."
META = "Nov 2026 · Python · Postgres · Retrieval"
REPO = "rag-real-evaluation"
BODY = """
<h2>What is RAG?</h2>
<p>Before an AI model can answer questions about your documents, the relevant parts have to be found and given to it. This project improves that search one step at a time and checks whether the section with the answer is found.</p>
<figure class="post-figure">
    <picture>
        <source media="(max-width: 600px)" srcset="../assets/retrieval-explainer-phone.svg">
        <img src="../assets/retrieval-explainer.svg" alt="Documents split into sections, a first search, a reranker, and the top five sections" loading="lazy">
    </picture>
    <figcaption>How the search works.</figcaption>
</figure>

<h2>The question</h2>
<p>There are many suggested ways to improve retrieval-augmented generation (RAG), and it is easy to add all of them without finding out which ones helped. I wanted to add them one at a time to the same corpus and the same questions, and measure each.</p>

<h2>How it works</h2>
<p>The corpus is the <a href="https://modelcontextprotocol.io">Model Context Protocol</a> documentation: 37 documents. The evaluation set is 50 questions, each with the passage that answers it marked. A retrieved chunk counts if it holds at least half of that passage, so different ways of chunking can be compared fairly. Storage is Postgres with pgvector for embeddings and its built-in full-text search. All models run locally.</p>

<h2>Results</h2>
<figure class="post-figure">
    <picture>
        <source media="(max-width: 600px)" srcset="../assets/rag-ablation-phone.png">
        <img src="../assets/rag-ablation.png" alt="Line chart of recall and mean reciprocal rank as each change is added" loading="lazy">
    </picture>
    <figcaption>Each point adds one change to the one before. 50 questions.</figcaption>
</figure>
<div class="post-table"><table>
    <tr><th>Step</th><th>Recall@5</th><th>MRR@10</th><th>Median query</th></tr>
    <tr><td>Fixed windows, embeddings</td><td>0.640</td><td>0.524</td><td>3 ms</td></tr>
    <tr><td>+ chunk by headings</td><td>0.760</td><td>0.553</td><td>4 ms</td></tr>
    <tr><td>+ full-text search</td><td>0.680</td><td>0.527</td><td>7 ms</td></tr>
    <tr><td>+ reranker</td><td>0.880</td><td>0.739</td><td>107 ms</td></tr>
    <tr><td>+ query rewriting</td><td>0.920</td><td>0.799</td><td>280 ms</td></tr>
</table></div>
<p>The reranker helped the most. Adding full-text search made things worse: merged with embedding search it lowered recall within a 6,000-character budget from 0.80 to 0.68. Under the reranker those extra candidates may recover a little (recall@5 0.84 without them, 0.88 with), but 50 questions cannot establish that.</p>

<h2>What I learned</h2>
<p>"Hybrid search" is often presented as a free improvement. Here, simply merging a weaker set of results with a stronger one made the results worse. It may be different on other documents, so it is worth measuring.</p>
<p>The test itself also matters. The final pipeline failed three questions, and for each one a passage near the top did answer it, just not the one passage marked as correct. A single "correct" passage per question undercounts, which only showed up on reading the failures. The scores are reported as measured.</p>
<p><em>Disclosure:</em> this project was written with AI coding agents, including the 50 questions and their marked passages. Nobody has independently reviewed them.</p>

<h2>What's next</h2>
<p>Several acceptable passages per question, questions written by someone who has not read the documents, a larger corpus, tuned fusion weights, and scoring generated answers as well as retrieval.</p>
"""
