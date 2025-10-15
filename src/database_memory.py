"""In-memory database implementation for testing."""

import asyncio
import hashlib
import uuid
from typing import List, Optional, Dict, Any
from datetime import datetime
from collections import OrderedDict

from .database_interface import DatabaseProvider, ConflictError


class InMemoryDatabase:
    """In-memory database for testing purposes."""

    def __init__(self, embedding_dimension: int = 0):
        self.embedding_dimension = embedding_dimension
        self._memories: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._write_queue: asyncio.Queue = asyncio.Queue()
        self._writer_task: Optional[asyncio.Task] = None

    @property
    def name(self) -> str:
        """Database backend name."""
        return "memory"

    @staticmethod
    def _compute_hash(content: str) -> str:
        """Compute MD5 hash of content."""
        return hashlib.md5(content.encode('utf-8')).hexdigest()

    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        import math

        dot_product = sum(x * y for x, y in zip(a, b))
        magnitude_a = math.sqrt(sum(x * x for x in a))
        magnitude_b = math.sqrt(sum(x * x for x in b))

        if magnitude_a == 0 or magnitude_b == 0:
            return 0.0

        return dot_product / (magnitude_a * magnitude_b)

    async def _write_processor(self) -> None:
        """Single-writer task that processes all writes sequentially."""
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

    async def initialize(self) -> None:
        """Initialize database (start write processor)."""
        self._writer_task = asyncio.create_task(self._write_processor())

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

        memory = {
            'id': memory_id,
            'content': content,
            'content_hash': content_hash,
            'version': version,
            'tags': tags or [],
            'context': context or {},
            'embedding': embedding,
            'created_at': now,
            'updated_at': now
        }

        self._memories[memory_id] = memory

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
        if memory_id not in self._memories:
            raise ValueError(f"Memory not found: {memory_id}")

        memory = self._memories[memory_id]
        current_version = memory['version']
        current_hash = memory['content_hash']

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

        # Update memory
        memory['content'] = content
        memory['content_hash'] = new_hash
        memory['version'] = new_version
        memory['updated_at'] = now

        if tags is not None:
            memory['tags'] = tags
        if context is not None:
            memory['context'] = context
        if embedding is not None:
            memory['embedding'] = embedding

        return {
            "id": memory_id,
            "version": new_version,
            "content_hash": new_hash,
            "timestamp": now
        }

    async def get_by_id(self, memory_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific memory by ID."""
        memory = self._memories.get(memory_id)
        if memory:
            # Return a copy to prevent external modification
            return {
                'id': memory['id'],
                'content': memory['content'],
                'version': memory['version'],
                'content_hash': memory['content_hash'],
                'tags': memory['tags'].copy(),
                'context': memory['context'].copy(),
                'created_at': memory['created_at'],
                'updated_at': memory['updated_at'],
            }
        return None

    async def search_text(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Search memories using simple text matching.
        In-memory implementation uses case-insensitive substring search.
        """
        query_lower = query.lower()
        results = []

        for memory in self._memories.values():
            content_lower = memory['content'].lower()
            tags_lower = ' '.join(memory['tags']).lower()

            if query_lower in content_lower or query_lower in tags_lower:
                results.append({
                    'id': memory['id'],
                    'content': memory['content'],
                    'version': memory['version'],
                    'content_hash': memory['content_hash'],
                    'tags': memory['tags'].copy(),
                    'context': memory['context'].copy(),
                    'created_at': memory['created_at'],
                    'updated_at': memory['updated_at'],
                })

        return results[:limit]

    async def search_semantic(
        self,
        query_embedding: List[float],
        limit: int = 10,
        threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """Search memories using semantic similarity (cosine)."""
        results = []

        for memory in self._memories.values():
            if memory['embedding']:
                similarity = self._cosine_similarity(query_embedding, memory['embedding'])

                if similarity >= threshold:
                    result = {
                        'id': memory['id'],
                        'content': memory['content'],
                        'version': memory['version'],
                        'content_hash': memory['content_hash'],
                        'tags': memory['tags'].copy(),
                        'context': memory['context'].copy(),
                        'created_at': memory['created_at'],
                        'updated_at': memory['updated_at'],
                        'similarity': similarity
                    }
                    results.append(result)

        # Sort by similarity (highest first)
        results.sort(key=lambda x: x['similarity'], reverse=True)
        return results[:limit]

    async def get_recent(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get most recent memories."""
        # OrderedDict maintains insertion order, so iterate in reverse
        recent = []
        for memory in reversed(list(self._memories.values())):
            recent.append({
                'id': memory['id'],
                'content': memory['content'],
                'version': memory['version'],
                'content_hash': memory['content_hash'],
                'tags': memory['tags'].copy(),
                'context': memory['context'].copy(),
                'created_at': memory['created_at'],
                'updated_at': memory['updated_at'],
            })
            if len(recent) >= limit:
                break

        return recent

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
        if memory_id in self._memories:
            del self._memories[memory_id]
            return True
        return False

    async def count(self) -> int:
        """Get total number of memories."""
        return len(self._memories)

    async def close(self) -> None:
        """Close database connection and shutdown write processor."""
        if self._writer_task:
            shutdown_future = asyncio.Future()
            await self._write_queue.put({
                'type': 'shutdown',
                'future': shutdown_future
            })
            await self._writer_task

        self._memories.clear()
