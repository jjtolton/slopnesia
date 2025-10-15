"""Unit tests for database implementations."""

import pytest
import asyncio
from pathlib import Path
from typing import Any

from src.database_interface import ConflictError
from src.database import SQLiteDatabase
from src.database_memory import InMemoryDatabase


@pytest.fixture
async def memory_db():
    """Create an in-memory database for testing."""
    db = InMemoryDatabase(embedding_dimension=384)
    await db.initialize()
    yield db
    await db.close()


@pytest.fixture
async def sqlite_db(tmp_path):
    """Create a SQLite database in a temporary directory."""
    db_path = tmp_path / "test.db"
    db = SQLiteDatabase(db_path=db_path, embedding_dimension=384)
    await db.initialize()
    yield db
    await db.close()


# Parametrize tests to run against all database implementations
@pytest.fixture(params=["memory", "sqlite"])
async def db(request, tmp_path):
    """Parametrized fixture that provides each database implementation."""
    if request.param == "memory":
        db = InMemoryDatabase(embedding_dimension=384)
    else:  # sqlite
        db_path = tmp_path / "test.db"
        db = SQLiteDatabase(db_path=db_path, embedding_dimension=384)

    await db.initialize()
    yield db
    await db.close()


class TestDatabaseInterface:
    """Test the database interface contract."""

    @pytest.mark.asyncio
    async def test_store_and_retrieve(self, db):
        """Test basic store and retrieve operations."""
        result = await db.store(
            content="Test content",
            tags=["test", "basic"],
            context={"key": "value"}
        )

        assert "id" in result
        assert result["version"] == 1
        assert "content_hash" in result

        memory = await db.get_by_id(result["id"])
        assert memory is not None
        assert memory["content"] == "Test content"
        assert memory["version"] == 1
        assert memory["tags"] == ["test", "basic"]
        assert memory["context"] == {"key": "value"}

    @pytest.mark.asyncio
    async def test_update_with_correct_version(self, db):
        """Test successful update with correct version."""
        result = await db.store(content="Initial content")
        memory_id = result["id"]

        update_result = await db.update(
            memory_id=memory_id,
            content="Updated content",
            expected_version=1,
            tags=["updated"]
        )

        assert update_result["version"] == 2
        assert update_result["id"] == memory_id

        memory = await db.get_by_id(memory_id)
        assert memory["content"] == "Updated content"
        assert memory["version"] == 2
        assert memory["tags"] == ["updated"]

    @pytest.mark.asyncio
    async def test_update_with_wrong_version(self, db):
        """Test conflict detection on version mismatch."""
        result = await db.store(content="Initial content")
        memory_id = result["id"]

        # First update (v1 -> v2)
        await db.update(memory_id=memory_id, content="Updated once", expected_version=1)

        # Try to update with old version
        with pytest.raises(ConflictError) as exc_info:
            await db.update(memory_id=memory_id, content="Update twice", expected_version=1)

        assert exc_info.value.current_version == 2

    @pytest.mark.asyncio
    async def test_update_with_wrong_hash(self, db):
        """Test conflict detection on hash mismatch."""
        result = await db.store(content="Initial content")
        memory_id = result["id"]
        content_hash = result["content_hash"]

        # Update to change the hash
        await db.update(memory_id=memory_id, content="Updated content", expected_version=1)

        # Try to update with old hash
        with pytest.raises(ConflictError) as exc_info:
            await db.update(
                memory_id=memory_id,
                content="Another update",
                expected_version=2,
                expected_hash=content_hash  # Old hash
            )

        assert exc_info.value.current_hash != content_hash

    @pytest.mark.asyncio
    async def test_delete(self, db):
        """Test memory deletion."""
        result = await db.store(content="To be deleted")
        memory_id = result["id"]

        # Verify it exists
        memory = await db.get_by_id(memory_id)
        assert memory is not None

        # Delete it
        deleted = await db.delete(memory_id)
        assert deleted is True

        # Verify it's gone
        memory = await db.get_by_id(memory_id)
        assert memory is None

        # Try to delete again
        deleted = await db.delete(memory_id)
        assert deleted is False

    @pytest.mark.asyncio
    async def test_count(self, db):
        """Test memory counting."""
        initial_count = await db.count()

        await db.store(content="Memory 1")
        await db.store(content="Memory 2")
        await db.store(content="Memory 3")

        count = await db.count()
        assert count == initial_count + 3

    @pytest.mark.asyncio
    async def test_get_recent(self, db):
        """Test retrieving recent memories."""
        # Store memories with slight delay to ensure ordering
        ids = []
        for i in range(5):
            result = await db.store(content=f"Memory {i}")
            ids.append(result["id"])
            await asyncio.sleep(0.01)  # Small delay to ensure time ordering

        recent = await db.get_recent(limit=3)
        assert len(recent) == 3

        # Should be in reverse chronological order
        assert recent[0]["content"] == "Memory 4"
        assert recent[1]["content"] == "Memory 3"
        assert recent[2]["content"] == "Memory 2"

    @pytest.mark.asyncio
    async def test_text_search(self, db):
        """Test text search functionality."""
        await db.store(content="Python programming is fun", tags=["python", "programming"])
        await db.store(content="JavaScript is also fun", tags=["javascript"])
        await db.store(content="Rust is fast", tags=["rust"])

        # Search for "python"
        results = await db.search_text("python")
        assert len(results) == 1
        assert "Python" in results[0]["content"]

        # Search for "fun"
        results = await db.search_text("fun")
        assert len(results) == 2

    @pytest.mark.asyncio
    async def test_semantic_search(self, db):
        """Test semantic search with embeddings."""
        embedding1 = [0.1, 0.2, 0.3]
        embedding2 = [0.1, 0.2, 0.31]  # Very similar to embedding1
        embedding3 = [0.9, 0.8, 0.7]  # Very different

        await db.store(content="Memory 1", embedding=embedding1)
        await db.store(content="Memory 2", embedding=embedding2)
        await db.store(content="Memory 3", embedding=embedding3)

        # Search with query similar to embedding1/2
        results = await db.search_semantic(
            query_embedding=[0.1, 0.2, 0.32],
            threshold=0.9,
            limit=10
        )

        assert len(results) >= 1
        assert all(result["similarity"] >= 0.9 for result in results)
        assert results[0]["similarity"] > results[-1]["similarity"]  # Sorted by similarity

    @pytest.mark.asyncio
    async def test_concurrent_writes(self, db):
        """Test that concurrent writes are serialized correctly."""
        async def store_memory(n):
            result = await db.store(content=f"Concurrent write {n}")
            return result["id"]

        # Fire off 10 concurrent writes
        results = await asyncio.gather(*[store_memory(i) for i in range(10)])

        # All IDs should be unique
        assert len(results) == len(set(results))

        # All memories should be stored
        count = await db.count()
        assert count >= 10

    @pytest.mark.asyncio
    async def test_version_increment(self, db):
        """Test that versions increment correctly."""
        result = await db.store(content="Initial")
        memory_id = result["id"]

        # Perform 5 updates
        for i in range(1, 6):
            result = await db.update(
                memory_id=memory_id,
                content=f"Update {i}",
                expected_version=i
            )
            assert result["version"] == i + 1

        # Verify final state
        memory = await db.get_by_id(memory_id)
        assert memory["version"] == 6
        assert memory["content"] == "Update 5"

    @pytest.mark.asyncio
    async def test_update_not_found(self, db):
        """Test updating non-existent memory."""
        with pytest.raises(ValueError, match="Memory not found"):
            await db.update(
                memory_id="non-existent-id",
                content="Update",
                expected_version=1
            )


class TestSQLiteSpecific:
    """Tests specific to SQLite implementation."""

    @pytest.mark.asyncio
    async def test_persistence(self, tmp_path):
        """Test that SQLite persists data across connections."""
        db_path = tmp_path / "persist_test.db"

        # Create database and store memory
        db1 = SQLiteDatabase(db_path=db_path, embedding_dimension=384)
        await db1.initialize()

        result = await db1.store(content="Persistent memory")
        memory_id = result["id"]

        await db1.close()

        # Reopen database
        db2 = SQLiteDatabase(db_path=db_path, embedding_dimension=384)
        await db2.initialize()

        # Memory should still exist
        memory = await db2.get_by_id(memory_id)
        assert memory is not None
        assert memory["content"] == "Persistent memory"

        await db2.close()

    @pytest.mark.asyncio
    async def test_fts5_search(self, sqlite_db):
        """Test that SQLite uses FTS5 for text search."""
        await sqlite_db.store(content="The quick brown fox jumps")
        await sqlite_db.store(content="The lazy dog sleeps")

        # FTS5 should find partial words
        results = await sqlite_db.search_text("fox")
        assert len(results) == 1
        assert "fox" in results[0]["content"]


class TestInMemorySpecific:
    """Tests specific to in-memory implementation."""

    @pytest.mark.asyncio
    async def test_no_persistence(self):
        """Test that in-memory database doesn't persist."""
        db = InMemoryDatabase(embedding_dimension=384)
        await db.initialize()

        await db.store(content="Temporary memory")
        count1 = await db.count()
        assert count1 == 1

        await db.close()

        # Create new instance - should be empty
        db2 = InMemoryDatabase(embedding_dimension=384)
        await db2.initialize()

        count2 = await db2.count()
        assert count2 == 0

        await db2.close()

    @pytest.mark.asyncio
    async def test_fast_operations(self, memory_db):
        """Test that in-memory operations are fast."""
        import time

        start = time.time()

        # Store 100 memories
        for i in range(100):
            await memory_db.store(content=f"Memory {i}")

        elapsed = time.time() - start

        # Should be very fast (< 1 second for 100 operations)
        assert elapsed < 1.0
