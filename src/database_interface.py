"""Database provider interface for pluggable backends."""

from typing import Protocol, List, Optional, Dict, Any
from pathlib import Path


class ConflictError(Exception):
    """Raised when a write operation conflicts with existing version."""
    def __init__(self, message: str, current_version: int, current_hash: str):
        super().__init__(message)
        self.current_version = current_version
        self.current_hash = current_hash


class DatabaseProvider(Protocol):
    """Interface for database backends."""

    @property
    def name(self) -> str:
        """Database backend name (e.g., 'sqlite', 'postgresql')."""
        ...

    async def initialize(self) -> None:
        """Initialize database connection and schema."""
        ...

    async def store(
        self,
        content: str,
        tags: Optional[List[str]] = None,
        context: Optional[Dict[str, Any]] = None,
        embedding: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        """
        Store a new memory.

        Returns:
            Dict with 'id', 'version', 'content_hash', 'timestamp'
        """
        ...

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
        """
        Update an existing memory with optimistic concurrency control.

        Raises:
            ConflictError: If version or hash doesn't match current state
            ValueError: If memory not found

        Returns:
            Dict with 'id', 'version', 'content_hash', 'timestamp'
        """
        ...

    async def get_by_id(self, memory_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a specific memory by ID.

        Returns:
            Dict with all memory fields including 'version' and 'content_hash', or None
        """
        ...

    async def search_text(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Search memories using full-text search.

        Returns:
            List of memory dicts ordered by relevance
        """
        ...

    async def search_semantic(
        self,
        query_embedding: List[float],
        limit: int = 10,
        threshold: float = 0.7
    ) -> List[Dict[str, Any]]:
        """
        Search memories using semantic similarity (cosine).

        Returns:
            List of memory dicts with 'similarity' field, ordered by similarity
        """
        ...

    async def get_recent(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Get most recent memories.

        Returns:
            List of memory dicts ordered by creation time (newest first)
        """
        ...

    async def delete(self, memory_id: str) -> bool:
        """
        Delete a memory.

        Returns:
            True if deleted, False if not found
        """
        ...

    async def count(self) -> int:
        """Get total number of memories."""
        ...

    async def close(self) -> None:
        """Close database connection and cleanup resources."""
        ...
