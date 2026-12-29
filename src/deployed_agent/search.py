"""Help-center search with pgvector.

Articles are split by section, embedded locally (no API calls) and stored in Postgres. A query returns the articles
that own the closest sections, so the agent always reads a whole article rather than a fragment.
"""

from __future__ import annotations

import asyncio
import hashlib
import re

import psycopg
from fastembed import TextEmbedding
from pgvector import Vector
from pgvector.psycopg import register_vector

from .kb import Article, load_articles

MODEL = "BAAI/bge-small-en-v1.5"
DIM = 384


def chunks(article: Article, size: int = 900) -> list[str]:
    """Paragraphs packed into chunks of about `size` characters, each starting with the article title."""
    out, current = [], ""
    for para in re.split(r"\n\s*\n", article.body):
        if current and len(current) + len(para) > size:
            out.append(current)
            current = ""
        current = f"{current}\n\n{para}".strip()
    if current:
        out.append(current)
    return [f"{article.title}\n\n{c}" for c in out]


class HelpCenterSearch:
    def __init__(self, dsn: str, articles: list[Article] | None = None):
        self.dsn = dsn
        self.articles = articles if articles is not None else load_articles()
        self.by_id = {a.id: a for a in self.articles}
        self.embedder = TextEmbedding(MODEL)

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self.dsn, autocommit=True)

    def index(self) -> int:
        """Create the table and load it. Skipped when the stored content is already current."""
        rows = [(a.id, i, c) for a in self.articles for i, c in enumerate(chunks(a))]
        digest = hashlib.sha256(repr((MODEL, rows)).encode()).hexdigest()
        with self._connect() as conn:
            conn.execute("SELECT pg_advisory_lock(7001)")
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            register_vector(conn)
            conn.execute(
                f"CREATE TABLE IF NOT EXISTS kb_chunks (article_id text, chunk int, content text, "
                f"embedding vector({DIM}), PRIMARY KEY (article_id, chunk))"
            )
            conn.execute("CREATE TABLE IF NOT EXISTS kb_index (id int PRIMARY KEY, digest text)")
            if conn.execute("SELECT digest FROM kb_index WHERE id = 1").fetchone() == (digest,):
                return 0
            vectors = list(self.embedder.embed([c for _, _, c in rows]))
            with conn.transaction():
                conn.execute("DELETE FROM kb_chunks")
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO kb_chunks VALUES (%s, %s, %s, %s)",
                        [(*row, Vector(v)) for row, v in zip(rows, vectors)],
                    )
                conn.execute(
                    "INSERT INTO kb_index VALUES (1, %s) ON CONFLICT (id) DO UPDATE SET digest = excluded.digest",
                    (digest,),
                )
        return len(rows)

    def search_ids(self, query: str, k: int = 3) -> list[str]:
        if not query.strip():
            return []
        vector = Vector(next(iter(self.embedder.query_embed(query))))
        with self._connect() as conn:
            register_vector(conn)
            rows = conn.execute(
                "SELECT article_id FROM kb_chunks GROUP BY article_id ORDER BY MIN(embedding <=> %s) LIMIT %s",
                (vector, k),
            ).fetchall()
        return [r[0] for r in rows]

    async def search(self, query: str) -> list[dict]:
        ids = await asyncio.to_thread(self.search_ids, query)
        return [self.by_id[i].as_dict() for i in ids]
