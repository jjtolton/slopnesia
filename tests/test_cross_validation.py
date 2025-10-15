"""Cross-validation tests comparing SQLite and in-memory backends.

This test suite ensures that SQLite and in-memory implementations
produce identical results for the same operations.
"""

import pytest
import asyncio
from pathlib import Path
from typing import List, Dict, Any

from src.database import SQLiteDatabase
from src.database_memory import InMemoryDatabase
from src.database_interface import ConflictError


@pytest.fixture
async def backend_pair(tmp_path):
    """Create both SQLite and in-memory databases for comparison."""
    db_path = tmp_path / "cross_validation.db"
    sqlite_db = SQLiteDatabase(db_path=db_path, embedding_dimension=384)
    memory_db = InMemoryDatabase(embedding_dimension=384)

    await sqlite_db.initialize()
    await memory_db.initialize()

    yield sqlite_db, memory_db

    await sqlite_db.close()
    await memory_db.close()


def assert_memories_equal(mem1: Dict[str, Any], mem2: Dict[str, Any]):
    """Assert that two memory dictionaries are equal (ignoring timestamps)."""
    # Compare all fields except timestamps which may vary slightly
    assert mem1["id"] == mem2["id"]
    assert mem1["content"] == mem2["content"]
    assert mem1["version"] == mem2["version"]
    assert mem1["content_hash"] == mem2["content_hash"]
    assert mem1["tags"] == mem2["tags"]
    assert mem1["context"] == mem2["context"]
    # Timestamps may differ slightly, just check they exist
    assert "created_at" in mem1 and "created_at" in mem2
    assert "updated_at" in mem1 and "updated_at" in mem2


def assert_memory_lists_equal(list1: List[Dict[str, Any]], list2: List[Dict[str, Any]]):
    """Assert that two lists of memories are equal."""
    assert len(list1) == len(list2), f"Different list lengths: {len(list1)} vs {len(list2)}"

    for mem1, mem2 in zip(list1, list2):
        assert_memories_equal(mem1, mem2)


class TestCrossValidation:
    """Cross-validation tests comparing SQLite and in-memory backends."""

    @pytest.mark.asyncio
    async def test_store_returns_identical_structure(self, backend_pair):
        """Test that store() returns identical structures."""
        sqlite_db, memory_db = backend_pair

        # Store same content in both
        result_sqlite = await sqlite_db.store(
            content="Test content",
            tags=["test"],
            context={"key": "value"}
        )

        result_memory = await memory_db.store(
            content="Test content",
            tags=["test"],
            context={"key": "value"}
        )

        # IDs will differ (UUIDs), but structure should be identical
        assert set(result_sqlite.keys()) == set(result_memory.keys())
        assert result_sqlite["version"] == result_memory["version"] == 1
        assert result_sqlite["content_hash"] == result_memory["content_hash"]

    @pytest.mark.asyncio
    async def test_update_version_increments_identically(self, backend_pair):
        """Test that updates increment versions identically."""
        sqlite_db, memory_db = backend_pair

        # Store and update in SQLite
        result_sql = await sqlite_db.store(content="Initial")
        await sqlite_db.update(result_sql["id"], "Updated", expected_version=1)
        mem_sql = await sqlite_db.get_by_id(result_sql["id"])

        # Store and update in memory
        result_mem = await memory_db.store(content="Initial")
        await memory_db.update(result_mem["id"], "Updated", expected_version=1)
        mem_mem = await memory_db.get_by_id(result_mem["id"])

        # Versions should match
        assert mem_sql["version"] == mem_mem["version"] == 2
        assert mem_sql["content"] == mem_mem["content"] == "Updated"

    @pytest.mark.asyncio
    async def test_conflict_error_identical_behavior(self, backend_pair):
        """Test that both backends raise identical ConflictError."""
        sqlite_db, memory_db = backend_pair

        # Setup: store and update once in both
        result_sql = await sqlite_db.store(content="Initial")
        await sqlite_db.update(result_sql["id"], "Updated", expected_version=1)

        result_mem = await memory_db.store(content="Initial")
        await memory_db.update(result_mem["id"], "Updated", expected_version=1)

        # Try to update with wrong version in both
        sql_error = None
        mem_error = None

        try:
            await sqlite_db.update(result_sql["id"], "Bad update", expected_version=1)
        except ConflictError as e:
            sql_error = e

        try:
            await memory_db.update(result_mem["id"], "Bad update", expected_version=1)
        except ConflictError as e:
            mem_error = e

        # Both should have raised ConflictError
        assert sql_error is not None
        assert mem_error is not None
        assert sql_error.current_version == mem_error.current_version == 2
        assert sql_error.current_hash == mem_error.current_hash

    @pytest.mark.asyncio
    async def test_delete_behavior_identical(self, backend_pair):
        """Test that delete operations behave identically."""
        sqlite_db, memory_db = backend_pair

        # Store in both
        result_sql = await sqlite_db.store(content="To delete")
        result_mem = await memory_db.store(content="To delete")

        # Count before delete
        count_sql_before = await sqlite_db.count()
        count_mem_before = await memory_db.count()
        assert count_sql_before == count_mem_before

        # Delete from both
        deleted_sql = await sqlite_db.delete(result_sql["id"])
        deleted_mem = await memory_db.delete(result_mem["id"])

        assert deleted_sql == deleted_mem == True

        # Verify not found
        mem_sql = await sqlite_db.get_by_id(result_sql["id"])
        mem_mem = await memory_db.get_by_id(result_mem["id"])

        assert mem_sql is None and mem_mem is None

        # Delete again should return False in both
        deleted_sql2 = await sqlite_db.delete(result_sql["id"])
        deleted_mem2 = await memory_db.delete(result_mem["id"])

        assert deleted_sql2 == deleted_mem2 == False

    @pytest.mark.asyncio
    async def test_get_recent_ordering_identical(self, backend_pair):
        """Test that get_recent returns items in same order."""
        sqlite_db, memory_db = backend_pair

        # Store same items in both (with slight delay for ordering)
        items = ["First", "Second", "Third", "Fourth", "Fifth"]

        for content in items:
            await sqlite_db.store(content=content)
            await memory_db.store(content=content)
            await asyncio.sleep(0.01)  # Ensure ordering

        # Get recent from both
        recent_sql = await sqlite_db.get_recent(limit=3)
        recent_mem = await memory_db.get_recent(limit=3)

        # Should have same length
        assert len(recent_sql) == len(recent_mem) == 3

        # Should be in reverse order (newest first)
        assert recent_sql[0]["content"] == recent_mem[0]["content"] == "Fifth"
        assert recent_sql[1]["content"] == recent_mem[1]["content"] == "Fourth"
        assert recent_sql[2]["content"] == recent_mem[2]["content"] == "Third"

    @pytest.mark.asyncio
    async def test_text_search_results_comparable(self, backend_pair):
        """Test that text search finds same content in both."""
        sqlite_db, memory_db = backend_pair

        # Store same content in both
        test_items = [
            ("Python programming is fun", ["python"]),
            ("JavaScript is also fun", ["javascript"]),
            ("Rust is very fast", ["rust"]),
            ("Python is versatile", ["python"])
        ]

        for content, tags in test_items:
            await sqlite_db.store(content=content, tags=tags)
            await memory_db.store(content=content, tags=tags)

        # Search for "python"
        results_sql = await sqlite_db.search_text("python")
        results_mem = await memory_db.search_text("python")

        # Both should find 2 results
        assert len(results_sql) == len(results_mem) == 2

        # All results should contain "python" (case insensitive)
        for result in results_sql:
            assert "python" in result["content"].lower()

        for result in results_mem:
            assert "python" in result["content"].lower()

    @pytest.mark.asyncio
    async def test_semantic_search_results_identical(self, backend_pair):
        """Test that semantic search produces identical results."""
        sqlite_db, memory_db = backend_pair

        # Create test embeddings
        embedding1 = [0.1, 0.2, 0.3]
        embedding2 = [0.1, 0.2, 0.31]  # Very similar
        embedding3 = [0.9, 0.8, 0.7]  # Very different

        # Store same items in both
        await sqlite_db.store(content="Memory 1", embedding=embedding1)
        await sqlite_db.store(content="Memory 2", embedding=embedding2)
        await sqlite_db.store(content="Memory 3", embedding=embedding3)

        await memory_db.store(content="Memory 1", embedding=embedding1)
        await memory_db.store(content="Memory 2", embedding=embedding2)
        await memory_db.store(content="Memory 3", embedding=embedding3)

        # Search with similar query
        query = [0.1, 0.2, 0.32]

        results_sql = await sqlite_db.search_semantic(query, threshold=0.9)
        results_mem = await memory_db.search_semantic(query, threshold=0.9)

        # Should find same number of results
        assert len(results_sql) == len(results_mem)

        # Similarities should be nearly identical (within floating point tolerance)
        for i in range(len(results_sql)):
            assert abs(results_sql[i]["similarity"] - results_mem[i]["similarity"]) < 0.0001

    @pytest.mark.asyncio
    async def test_concurrent_writes_produce_same_count(self, backend_pair):
        """Test that concurrent writes result in same final count."""
        sqlite_db, memory_db = backend_pair

        async def store_batch(db, prefix):
            tasks = [db.store(content=f"{prefix} {i}") for i in range(10)]
            return await asyncio.gather(*tasks)

        # Fire concurrent writes at both
        await asyncio.gather(
            store_batch(sqlite_db, "sql"),
            store_batch(memory_db, "mem")
        )

        # Both should have 10 items
        count_sql = await sqlite_db.count()
        count_mem = await memory_db.count()

        assert count_sql == count_mem == 10

    @pytest.mark.asyncio
    async def test_hash_computation_identical(self, backend_pair):
        """Test that both backends compute identical content hashes."""
        sqlite_db, memory_db = backend_pair

        test_content = "The quick brown fox jumps over the lazy dog"

        result_sql = await sqlite_db.store(content=test_content)
        result_mem = await memory_db.store(content=test_content)

        # Content hashes should be identical
        assert result_sql["content_hash"] == result_mem["content_hash"]

    @pytest.mark.asyncio
    async def test_full_workflow_identical(self, backend_pair):
        """Test complete CRUD workflow produces identical results."""
        sqlite_db, memory_db = backend_pair

        # 1. Store
        result_sql = await sqlite_db.store(
            content="Original",
            tags=["tag1"],
            context={"meta": "data"}
        )
        result_mem = await memory_db.store(
            content="Original",
            tags=["tag1"],
            context={"meta": "data"}
        )

        # 2. Read
        mem_sql_1 = await sqlite_db.get_by_id(result_sql["id"])
        mem_mem_1 = await memory_db.get_by_id(result_mem["id"])

        assert mem_sql_1["version"] == mem_mem_1["version"] == 1
        assert mem_sql_1["content"] == mem_mem_1["content"] == "Original"

        # 3. Update
        update_sql = await sqlite_db.update(
            result_sql["id"],
            "Updated",
            expected_version=1,
            tags=["tag1", "tag2"]
        )
        update_mem = await memory_db.update(
            result_mem["id"],
            "Updated",
            expected_version=1,
            tags=["tag1", "tag2"]
        )

        assert update_sql["version"] == update_mem["version"] == 2

        # 4. Read again
        mem_sql_2 = await sqlite_db.get_by_id(result_sql["id"])
        mem_mem_2 = await memory_db.get_by_id(result_mem["id"])

        assert mem_sql_2["content"] == mem_mem_2["content"] == "Updated"
        assert mem_sql_2["tags"] == mem_mem_2["tags"] == ["tag1", "tag2"]
        assert mem_sql_2["version"] == mem_mem_2["version"] == 2

        # 5. Delete
        deleted_sql = await sqlite_db.delete(result_sql["id"])
        deleted_mem = await memory_db.delete(result_mem["id"])

        assert deleted_sql == deleted_mem == True

        # 6. Verify deletion
        mem_sql_3 = await sqlite_db.get_by_id(result_sql["id"])
        mem_mem_3 = await memory_db.get_by_id(result_mem["id"])

        assert mem_sql_3 is None and mem_mem_3 is None

    @pytest.mark.asyncio
    async def test_backend_names(self, backend_pair):
        """Test that backend names are correctly reported."""
        sqlite_db, memory_db = backend_pair

        assert sqlite_db.name == "sqlite"
        assert memory_db.name == "memory"
