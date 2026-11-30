"""Postgres with pgvector: dense and full-text search, with tenant isolation by row-level security."""

from __future__ import annotations

import psycopg
from psycopg import sql

from .chunking import Chunk

DIMENSIONS = 768

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
DROP TABLE IF EXISTS chunks;
CREATE TABLE chunks (
    id        bigserial PRIMARY KEY,
    variant   text NOT NULL,
    tenant    text NOT NULL DEFAULT 'public',
    document  text NOT NULL,
    start_at  integer NOT NULL,
    end_at    integer NOT NULL,
    heading   text NOT NULL,
    content   text NOT NULL,
    embedding vector({DIMENSIONS}) NOT NULL,
    search    tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);
CREATE INDEX chunks_search ON chunks USING gin (search);
CREATE INDEX chunks_variant ON chunks (variant);
"""

COLUMNS = "document, start_at, end_at, heading, content"


def vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{v:.8f}" for v in vector) + "]"


class Database:
    def __init__(self, url: str):
        self.connection = psycopg.connect(url, autocommit=True)

    def reset(self) -> None:
        self.connection.execute(SCHEMA)

    def insert(self, variant: str, chunks: list[Chunk], vectors: list[list[float]], tenant: str = "public") -> None:
        with self.connection.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO chunks (variant, tenant, document, start_at, end_at, heading, content, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                [(variant, tenant, c.document, c.start, c.end, c.heading, c.text, vector_literal(v))
                 for c, v in zip(chunks, vectors, strict=True)],
            )

    def _chunks(self, query: str, parameters: tuple) -> list[Chunk]:
        return [Chunk(*row) for row in self.connection.execute(query, parameters).fetchall()]

    def dense(self, variant: str, vector: list[float], limit: int) -> list[Chunk]:
        """Exact cosine search. The corpus is small enough not to need an approximate index."""
        return self._chunks(
            f"SELECT {COLUMNS} FROM chunks WHERE variant = %s ORDER BY embedding <=> %s::vector, id LIMIT %s",
            (variant, vector_literal(vector), limit),
        )

    def lexical(self, variant: str, text: str, limit: int) -> list[Chunk]:
        """Full-text search matching any word of the query, ranked by cover density."""
        terms = [row[0] for row in self.connection.execute(
            "SELECT lexeme FROM unnest(to_tsvector('english', %s))", (text,)).fetchall()]
        if not terms:
            return []
        # Lexemes are quoted as data, so query text cannot be read as tsquery syntax.
        query = " | ".join("'" + t.replace("\\", "\\\\").replace("'", "''") + "'" for t in terms)
        return self._chunks(
            f"SELECT {COLUMNS} FROM chunks, to_tsquery('simple', %s) q WHERE variant = %s AND search @@ q "
            "ORDER BY ts_rank_cd(search, q, 1) DESC, id LIMIT %s",
            (query, variant, limit),
        )

    # ---- tenant isolation ----

    def enable_isolation(self, role: str, password: str) -> None:
        """A restricted role that sees public rows and those of the tenant set for its session."""
        name = sql.Identifier(role)
        with self.connection.transaction():
            if not self.connection.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone():
                self.connection.execute(sql.SQL("CREATE ROLE {} LOGIN").format(name))
            self.connection.execute(sql.SQL("ALTER ROLE {} PASSWORD {} NOSUPERUSER NOBYPASSRLS").format(
                name, sql.Literal(password)))
            self.connection.execute(sql.SQL("GRANT SELECT, INSERT, UPDATE, DELETE ON chunks TO {}").format(name))
            self.connection.execute(sql.SQL("GRANT USAGE ON SEQUENCE chunks_id_seq TO {}").format(name))
            self.connection.execute("ALTER TABLE chunks ENABLE ROW LEVEL SECURITY")
            self.connection.execute("DROP POLICY IF EXISTS tenant_read ON chunks")
            self.connection.execute("DROP POLICY IF EXISTS tenant_write ON chunks")
            self.connection.execute(
                "CREATE POLICY tenant_read ON chunks FOR SELECT "
                "USING (tenant = 'public' OR tenant = current_setting('app.tenant', true))")
            self.connection.execute(
                "CREATE POLICY tenant_write ON chunks FOR ALL "
                "USING (tenant = current_setting('app.tenant', true)) "
                "WITH CHECK (tenant = current_setting('app.tenant', true))")

    def set_tenant(self, tenant: str) -> None:
        self.connection.execute("SELECT set_config('app.tenant', %s, false)", (tenant,))

    def close(self) -> None:
        self.connection.close()
