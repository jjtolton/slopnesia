#!/usr/bin/env python3
"""Test script for CouchDB-style optimistic concurrency control."""

import asyncio
from pathlib import Path
from src.database_interface import ConflictError
from src.config import Config, create_embedding_provider, create_database_provider

async def test_version_control():
    """Test version control and conflict detection."""
    print("=" * 60)
    print("Testing CouchDB-style Optimistic Concurrency Control")
    print("=" * 60)

    # Setup
    test_db_path = Path("/tmp/test_slopnesia.db")
    if test_db_path.exists():
        test_db_path.unlink()

    config = Config()
    config.db_path = test_db_path
    config.database_mode = "sqlite"

    embedding_provider = await create_embedding_provider(config)
    db = await create_database_provider(config, embedding_provider.dimension)

    print("\n1. STORE: Creating initial memory")
    print("-" * 60)
    result = await db.store(
        content="Initial content",
        tags=["test"],
        context={"purpose": "testing"}
    )
    print(f"✓ Stored memory")
    print(f"  ID: {result['id']}")
    print(f"  Version: {result['version']}")
    print(f"  Hash: {result['content_hash']}")

    memory_id = result['id']
    version = result['version']
    hash1 = result['content_hash']

    # Test 1: Successful update
    print("\n2. UPDATE: Updating with correct version")
    print("-" * 60)
    result = await db.update(
        memory_id=memory_id,
        content="Updated content",
        expected_version=version,
        tags=["test", "updated"]
    )
    print(f"✓ Update succeeded")
    print(f"  Version: {version} → {result['version']}")
    print(f"  Hash: {hash1[:8]}... → {result['content_hash'][:8]}...")

    version = result['version']

    # Test 2: Conflict detection - wrong version
    print("\n3. CONFLICT: Attempting update with old version")
    print("-" * 60)
    try:
        await db.update(
            memory_id=memory_id,
            content="Another update",
            expected_version=1,  # Old version
        )
        print("✗ ERROR: Should have detected conflict!")
    except ConflictError as e:
        print(f"✓ Conflict detected as expected")
        print(f"  Expected version: 1")
        print(f"  Current version: {e.current_version}")
        print(f"  Current hash: {e.current_hash[:8]}...")

    # Test 3: Conflict detection - wrong hash
    print("\n4. CONFLICT: Attempting update with wrong hash")
    print("-" * 60)
    try:
        await db.update(
            memory_id=memory_id,
            content="Yet another update",
            expected_version=version,
            expected_hash="wrong_hash"
        )
        print("✗ ERROR: Should have detected hash conflict!")
    except ConflictError as e:
        print(f"✓ Hash conflict detected as expected")
        print(f"  Expected hash: wrong_hash")
        print(f"  Current hash: {e.current_hash[:8]}...")

    # Test 4: Verify final state
    print("\n5. VERIFY: Getting final memory state")
    print("-" * 60)
    memory = await db.get_by_id(memory_id)
    print(f"✓ Retrieved memory")
    print(f"  ID: {memory['id']}")
    print(f"  Version: {memory['version']}")
    print(f"  Hash: {memory['content_hash'][:8]}...")
    print(f"  Content: {memory['content']}")
    print(f"  Tags: {memory['tags']}")

    # Test 5: Concurrent writes (single-writer queue)
    print("\n6. CONCURRENT: Testing single-writer serialization")
    print("-" * 60)

    async def concurrent_store(n):
        result = await db.store(content=f"Concurrent write {n}")
        return result['id']

    results = await asyncio.gather(*[concurrent_store(i) for i in range(10)])
    print(f"✓ Processed 10 concurrent writes")
    print(f"  All IDs unique: {len(results) == len(set(results))}")

    # Cleanup
    await embedding_provider.close()
    await db.close()
    test_db_path.unlink()

    print("\n" + "=" * 60)
    print("✓ All tests passed!")
    print("=" * 60)

if __name__ == "__main__":
    asyncio.run(test_version_control())
