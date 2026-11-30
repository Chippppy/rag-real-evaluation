"""Against a real Postgres with pgvector."""

import psycopg
import pytest
from fakes import OverlapReranker, WordEmbedder

from rag_eval.chunking import Chunk
from rag_eval.database import Database
from rag_eval.retrieval import STEPS, retrieve

embedder = WordEmbedder()


def passage(text, document="d", start=0):
    return Chunk(document, start, start + len(text), "", text)


TEXTS = ["Tools are listed with tools/list", "Resources are read by URI", "The ping request checks liveness"]


@pytest.fixture
def db(database_url):
    database = Database(database_url)
    database.reset()
    chunks = [passage(t, start=i * 100) for i, t in enumerate(TEXTS)]
    database.insert("v", chunks, embedder.embed(TEXTS, ""))
    yield database
    database.close()


def test_dense_search_returns_nearest_first(db):
    [vector] = embedder.embed(["ping liveness"], "")
    found = db.dense("v", vector, 2)
    assert found[0].text == TEXTS[2] and len(found) == 2
    assert db.dense("other-variant", vector, 5) == []


def test_lexical_search_matches_any_word_with_stemming(db):
    assert sorted(c.text for c in db.lexical("v", "listing resource", 5)) == sorted(TEXTS[:2])
    assert db.lexical("v", "the of and", 5) == []
    assert db.lexical("v", "", 5) == []


@pytest.mark.parametrize("query", [
    "ping' ) OR 1=1; DROP TABLE chunks; --", "a & | ! ( ) : * <-> 'unterminated", "back\\slash \\' quote",
    "\"quoted phrase\" -negated", "%s %(x)s {0}", "ping" * 500,
])
def test_hostile_query_text_is_only_ever_data(db, query):
    db.lexical("v", query, 5)
    assert db.connection.execute("SELECT count(*) FROM chunks").fetchone()[0] == 3


def test_pipeline_steps_run_and_rerank_reorders(db):
    question = "how is ping used to check liveness"
    queries = dict(zip([question, "tools list"], embedder.embed([question, "tools list"], ""), strict=True))
    db.insert("fixed", [passage(t, start=i * 100) for i, t in enumerate(TEXTS)], embedder.embed(TEXTS, ""))
    db.insert("structure", [passage(t, start=i * 100) for i, t in enumerate(TEXTS)], embedder.embed(TEXTS, ""))
    for step in STEPS:
        found = retrieve(step, db, question, queries, OverlapReranker())
        assert found[0].text == TEXTS[2], step.name
        assert len(found) == len(set(found))


# ---- tenant isolation ----

ROLE, PASSWORD = "rag_tenant_test", "not-a-secret-test-only"


@pytest.fixture
def tenants(db, database_url):
    for tenant in ("acme", "globex"):
        db.insert("v", [passage(f"{tenant} private ping notes", f"{tenant}.md")],
                  embedder.embed([f"{tenant} private ping notes"], ""), tenant=tenant)
    db.enable_isolation(ROLE, PASSWORD)
    host = database_url.split("@", 1)[1]
    restricted = Database(f"postgresql://{ROLE}:{PASSWORD}@{host}")
    yield restricted
    restricted.close()
    db.connection.execute("DROP TABLE chunks")
    db.connection.execute(f"DROP ROLE {ROLE}")


def visible(database):
    [vector] = embedder.embed(["private ping notes"], "")
    dense = {c.document for c in database.dense("v", vector, 50)}
    lexical = {c.document for c in database.lexical("v", "private ping notes", 50)}
    assert dense >= lexical
    return dense


def test_a_session_without_a_tenant_sees_only_public_rows(tenants):
    assert visible(tenants) == {"d"}


def test_each_tenant_sees_public_and_its_own_rows_through_both_searches(tenants):
    tenants.set_tenant("acme")
    assert visible(tenants) == {"d", "acme.md"}
    tenants.set_tenant("globex")
    assert visible(tenants) == {"d", "globex.md"}
    tenants.set_tenant("acme' OR '1'='1")
    assert visible(tenants) == {"d"}


def test_a_tenant_cannot_write_or_destroy_other_rows(tenants, db):
    tenants.set_tenant("acme")
    [vector] = embedder.embed(["x"], "")
    for other in ("globex", "public"):
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            tenants.insert("v", [passage("planted", "planted.md")], [vector], tenant=other)
    tenants.connection.execute("DELETE FROM chunks")
    remaining = {r[0] for r in db.connection.execute("SELECT DISTINCT tenant FROM chunks").fetchall()}
    assert remaining == {"public", "globex"}
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        tenants.connection.execute("ALTER TABLE chunks DISABLE ROW LEVEL SECURITY")


def test_a_tenant_cannot_move_a_row_to_another_tenant(tenants):
    tenants.set_tenant("acme")
    tenants.insert("v", [passage("mine", "mine.md")], embedder.embed(["mine"], ""), tenant="acme")
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        tenants.connection.execute("UPDATE chunks SET tenant = 'globex' WHERE document = 'mine.md'")
