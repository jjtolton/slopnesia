import aiosqlite
import json
import logging
import hashlib
import asyncio
from typing import List, Optional, Dict, Any
from datetime import datetime
from pathlib import Path
from collections import deque
import uuid

logger = logging.getLogger(__name__)


class ConflictError(Exception):
    """Raised when a write operation conflicts with existing version."""
    def __init__(self, message: str, current_version: int, current_hash: str):
        super().__init__(message)
        self.current_version = current_version
        self.current_hash = current_hash


class MemoryDatabase:
    """SQLite database for storing memories with optimistic concurrency control."""

    def __init__(self, db_path: Path, embedding_dimension: int = 0):
        self.db_path = db_path
        self.embedding_dimension = embedding_dimension
        self._db: Optional[aiosqlite.Connection] = None
        self._write_queue: asyncio.Queue = asyncio.Queue()
        self._writer_task: Optional[asyncio.Task] = None
        self._write_lock = asyncio.Lock()

    async def initialize(self) -> None:
        """Initialize database and create tables."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._db = await aiosqlite.connect(str(self.db_path))
        self._db.row_factory = aiosqlite.Row

        await self._db.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 1,
                tags TEXT,
                context TEXT,
                embedding BLOB,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        # Migrate existing rows if needed
        try:
            await self._db.execute("ALTER TABLE memories ADD COLUMN content_hash TEXT")
            await self._db.execute("ALTER TABLE memories ADD COLUMN version INTEGER DEFAULT 1")
            logger.info("Migrated database schema to include version control")
        except aiosqlite.OperationalError:
            pass  # Columns already exist

        await self._db.execute("""
            CREATE INDEX IF NOT EXISTS idx_created_at ON memories(created_at DESC)
        """)

        await self._db.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
            USING fts5(id, content, tags, content=memories, content_rowid=id)
        """)

        await self._db.commit()

        # Start single-writer task
        self._writer_task = asyncio.create_task(self._write_processor())

        count = await self.count()
        logger.info(f"Database initialized at {self.db_path} ({count} memories, version control enabled)")

    @staticmethod
    def _compute_hash(content: str) -> str:
        """Compute MD5 hash of content."""
        return hashlib.md5(content.encode('utf-8')).hexdigest()

    async def _write_processor(self) -> None:
        """Single-writer task that processes all writes sequentially."""
        logger.info("Write processor started")
        try:
            while True:
                operation = await self._write_queue.get()

                try:
                    if operation['type'] == 'store':
                        result = await self._do_store(**operation['data'])
                        operation['future'].set_result(result)
                    elif operation['type'] == 'update':
                        result = await self._do_update(**operation['data'])
                        operation['future'].set_result(result)
                    elif operation['type'] == 'delete':
                        result = await self._do_delete(**operation['data'])
                        operation['future'].set_result(result)
                    elif operation['type'] == 'shutdown':
                        break
                except Exception as e:
                    operation['future'].set_exception(e)
                finally:
                    self._write_queue.task_done()

        except Exception as e:
            logger.error(f"Write processor error: {e}", exc_info=True)
        finally:
            logger.info("Write processor stopped")

    async def store(
        self,
        content: str,
        tags: Optional[List[str]] = None,
        context: Optional[Dict[str, Any]] = None,
        embedding: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """Store a new memory (queued for single-writer)."""
        future = asyncio.Future()
        await self._write_queue.put({
            'type': 'store',
            'data': {
                'content': content,
                'tags': tags,
                'context': context,
                'embedding': embedding
            },
            'future': future
        })
        return await future

    async def _do_store(
        self,
        content: str,
        tags: Optional[List[str]] = None,
        context: Optional[Dict[str, Any]] = None,
        embedding: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """Internal: Actually store a new memory."""
        memory_id = str(uuid.uuid4())
        now = datetime.utcnow().isoformat()
        content_hash = self._compute_hash(content)
        version = 1

        tags_json = json.dumps(tags) if tags else None
        context_json = json.dumps(context) if context else None
        embedding_blob = json.dumps(embedding).encode() if embedding else None

        await self._db.execute("""
            INSERT INTO memories (id, content, content_hash, version, tags, context, embedding, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (memory_id, content, content_hash, version, tags_json, context_json, embedding_blob, now, now))

        await self._db.execute("""
            INSERT INTO memories_fts (rowid, id, content, tags)
            VALUES ((SELECT rowid FROM memories WHERE id = ?), ?, ?, ?)
        """, (memory_id, memory_id, content, tags_json or ""))

        await self._db.commit()

        logger.info(f"Stored memory {memory_id} v{version} hash={content_hash[:8]}")

        return {
            "id": memory_id,
            "version": version,
            "content_hash": content_hash,
            "timestamp": now
        }

    async def update(
        self,
        memory_id: str,
        content: str,
        expected_version: int,
        expected_hash: Optional[str] = None,
        tags: Optional[List[str]] = None,
        context: Optional[Dict[str, Any]] = None,
        embedding: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """Update an existing memory with optimistic concurrency control (queued)."""
        future = asyncio.Future()
        await self._write_queue.put({
            'type': 'update',
            'data': {
                'memory_id': memory_id,
                'content': content,
                'expected_version': expected_version,
                'expected_hash': expected_hash,
                'tags': tags,
                'context': context,
                'embedding': embedding
            },
            'future': future
        })
        return await future

    async def _do_update(
        self,
        memory_id: str,
        content: str,
        expected_version: int,
        expected_hash: Optional[str] = None,
        tags: Optional[List[str]] = None,
        context: Optional[Dict[str, Any]] = None,
        embedding: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """Internal: Actually update a memory with conflict detection."""
        # Get current version
        cursor = await self._db.execute("""
            SELECT version, content_hash FROM memories WHERE id = ?
        """, (memory_id,))
        row = await cursor.fetchone()

        if not row:
            raise ValueError(f"Memory not found: {memory_id}")

        current_version = row[0]
        current_hash = row[1]

        # Check version conflict
        if current_version != expected_version:
            raise ConflictError(
                f"Version conflict: expected {expected_version}, current is {current_version}",
                current_version,
                current_hash
            )

        # Check hash conflict if provided
        if expected_hash and current_hash != expected_hash:
            raise ConflictError(
                f"Hash conflict: expected {expected_hash}, current is {current_hash}",
                current_version,
                current_hash
            )

        # Compute new hash and increment version
        new_hash = self._compute_hash(content)
        new_version = current_version + 1
        now = datetime.utcnow().isoformat()

        tags_json = json.dumps(tags) if tags else None
        context_json = json.dumps(context) if context else None
        embedding_blob = json.dumps(embedding).encode() if embedding else None

        # Update memory
        await self._db.execute("""
            UPDATE memories
            SET content = ?, content_hash = ?, version = ?, tags = ?, context = ?,
                embedding = ?, updated_at = ?
            WHERE id = ?
        """, (content, new_hash, new_version, tags_json, context_json, embedding_blob, now, memory_id))

        # Update FTS index
        await self._db.execute("""
            UPDATE memories_fts
            SET content = ?, tags = ?
            WHERE id = ?
        """, (content, tags_json or "", memory_id))

        await self._db.commit()

        logger.info(f"Updated memory {memory_id} v{current_version}→v{new_version} hash={new_hash[:8]}")

        return {
            "id": memory_id,
            "version": new_version,
            "content_hash": new_hash,
            "timestamp": now
        }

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
        """Delete a memory (queued for single-writer)."""
        future = asyncio.Future()
        await self._write_queue.put({
            'type': 'delete',
            'data': {'memory_id': memory_id},
            'future': future
        })
        return await future

    async def _do_delete(self, memory_id: str) -> bool:
        """Internal: Actually delete a memory."""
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
        """Close database connection and shutdown write processor."""
        # Shutdown write processor
        if self._writer_task:
            shutdown_future = asyncio.Future()
            await self._write_queue.put({
                'type': 'shutdown',
                'future': shutdown_future
            })
            await self._writer_task

        if self._db:
            await self._db.close()
            logger.info("Database connection closed")

    def _row_to_dict(self, row: aiosqlite.Row) -> Dict[str, Any]:
        """Convert SQLite row to dictionary."""
        return {
            "id": row["id"],
            "content": row["content"],
            "version": row["version"],
            "content_hash": row["content_hash"],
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
