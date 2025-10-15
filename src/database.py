import aiosqlite
import json
import logging
from typing import List, Optional, Dict, Any
from datetime import datetime
from pathlib import Path
import uuid

logger = logging.getLogger(__name__)


class MemoryDatabase:
    """SQLite database for storing memories with optional embeddings."""

    def __init__(self, db_path: Path, embedding_dimension: int = 0):
        self.db_path = db_path
        self.embedding_dimension = embedding_dimension
        self._db: Optional[aiosqlite.Connection] = None

    async def initialize(self) -> None:
        """Initialize database and create tables."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._db = await aiosqlite.connect(str(self.db_path))
        self._db.row_factory = aiosqlite.Row

        await self._db.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                tags TEXT,
                context TEXT,
                embedding BLOB,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        await self._db.execute("""
            CREATE INDEX IF NOT EXISTS idx_created_at ON memories(created_at DESC)
        """)

        await self._db.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
            USING fts5(id, content, tags, content=memories, content_rowid=id)
        """)

        await self._db.commit()

        count = await self.count()
        logger.info(f"Database initialized at {self.db_path} ({count} memories)")

    async def store(
        self,
        content: str,
        tags: Optional[List[str]] = None,
        context: Optional[Dict[str, Any]] = None,
        embedding: Optional[List[float]] = None
    ) -> str:
        """Store a new memory."""
        memory_id = str(uuid.uuid4())
        now = datetime.utcnow().isoformat()

        tags_json = json.dumps(tags) if tags else None
        context_json = json.dumps(context) if context else None
        embedding_blob = json.dumps(embedding).encode() if embedding else None

        await self._db.execute("""
            INSERT INTO memories (id, content, tags, context, embedding, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (memory_id, content, tags_json, context_json, embedding_blob, now, now))

        await self._db.execute("""
            INSERT INTO memories_fts (rowid, id, content, tags)
            VALUES ((SELECT rowid FROM memories WHERE id = ?), ?, ?, ?)
        """, (memory_id, memory_id, content, tags_json or ""))

        await self._db.commit()

        logger.info(f"Stored memory {memory_id}")
        return memory_id

    async def search_text(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Search memories using full-text search."""
        cursor = await self._db.execute("""
            SELECT m.*
            FROM memories m
            JOIN memories_fts fts ON m.id = fts.id
            WHERE memories_fts MATCH ?
            ORDER BY rank
            LIMIT ?
        """, (query, limit))

        rows = await cursor.fetchall()
        return [self._row_to_dict(row) for row in rows]

    async def search_semantic(
        self,
        query_embedding: List[float],
        limit: int = 10,
        threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """Search memories using semantic similarity (cosine)."""
        cursor = await self._db.execute("""
            SELECT * FROM memories WHERE embedding IS NOT NULL
        """)

        rows = await cursor.fetchall()
        results = []

        for row in rows:
            embedding = json.loads(row["embedding"])
            similarity = self._cosine_similarity(query_embedding, embedding)

            if similarity >= threshold:
                memory = self._row_to_dict(row)
                memory["similarity"] = similarity
                results.append(memory)

        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:limit]

    async def get_recent(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get most recent memories."""
        cursor = await self._db.execute("""
            SELECT * FROM memories
            ORDER BY created_at DESC
            LIMIT ?
        """, (limit,))

        rows = await cursor.fetchall()
        return [self._row_to_dict(row) for row in rows]

    async def get_by_id(self, memory_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific memory by ID."""
        cursor = await self._db.execute("""
            SELECT * FROM memories WHERE id = ?
        """, (memory_id,))

        row = await cursor.fetchone()
        return self._row_to_dict(row) if row else None

    async def delete(self, memory_id: str) -> bool:
        """Delete a memory."""
        await self._db.execute("DELETE FROM memories_fts WHERE id = ?", (memory_id,))
        cursor = await self._db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        await self._db.commit()

        deleted = cursor.rowcount > 0
        if deleted:
            logger.info(f"Deleted memory {memory_id}")
        return deleted

    async def count(self) -> int:
        """Count total memories."""
        cursor = await self._db.execute("SELECT COUNT(*) FROM memories")
        row = await cursor.fetchone()
        return row[0]

    async def close(self) -> None:
        """Close database connection."""
        if self._db:
            await self._db.close()
            logger.info("Database connection closed")

    def _row_to_dict(self, row: aiosqlite.Row) -> Dict[str, Any]:
        """Convert SQLite row to dictionary."""
        return {
            "id": row["id"],
            "content": row["content"],
            "tags": json.loads(row["tags"]) if row["tags"] else [],
            "context": json.loads(row["context"]) if row["context"] else {},
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        import math

        dot_product = sum(x * y for x, y in zip(a, b))
        magnitude_a = math.sqrt(sum(x * x for x in a))
        magnitude_b = math.sqrt(sum(x * x for x in b))

        if magnitude_a == 0 or magnitude_b == 0:
            return 0.0

        return dot_product / (magnitude_a * magnitude_b)
