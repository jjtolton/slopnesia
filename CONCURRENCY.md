# Multi-Agent Concurrency Control

## Overview

Slopnesia implements **CouchDB-style optimistic concurrency control** to handle concurrent writes from multiple agents safely.

## Architecture

### 1. Version Vectors

Each memory has:
- **`version`**: Integer that increments on each update (starts at 1)
- **`content_hash`**: MD5 hash of content for additional verification

### 2. Single-Writer Queue

All write operations (store, update, delete) go through an `asyncio.Queue` processed by a single writer task:

```python
_write_queue: asyncio.Queue
_writer_task: asyncio.Task
```

This ensures:
- No race conditions between concurrent writes
- Sequential processing of all mutations
- ACID properties at the SQLite level

### 3. Optimistic Locking

Updates require:
- `expected_version`: The version you think the memory is at
- `expected_hash` (optional): Additional content verification

If either doesn't match the current state, a `ConflictError` is raised.

## Usage Pattern

### Storing a Memory

```python
result = await db.store(
    content="My content",
    tags=["tag1"],
    context={"key": "value"}
)

# Returns:
{
    "id": "uuid-here",
    "version": 1,
    "content_hash": "md5-hash-here",
    "timestamp": "2025-10-15T..."
}
```

### Updating a Memory

```python
# First, get current state
memory = await db.get_by_id(memory_id)

try:
    result = await db.update(
        memory_id=memory_id,
        content="Updated content",
        expected_version=memory['version'],
        expected_hash=memory['content_hash']  # optional
    )
    # Success!
except ConflictError as e:
    # Someone else updated it first
    print(f"Current version: {e.current_version}")
    print(f"Current hash: {e.current_hash}")
    # Retry: fetch latest, merge changes, update again
```

## MCP Tools

### `store_memory`
- Stores new memory
- Returns: `id`, `version`, `content_hash`, embedding status

### `get_memory`
- Retrieves memory with version info
- Returns: All fields including `version` and `content_hash`

### `update_memory`
- Updates with conflict detection
- Requires: `id`, `content`, `expected_version`
- Optional: `expected_hash`, `tags`, `context`
- On conflict: Returns clear error with current state

### `search_memory` / `list_recent`
- Now show version numbers in results: `(v2)`

## Conflict Resolution Workflow

When an agent wants to update a memory:

1. **Fetch latest version**:
   ```
   memory = get_memory(id)
   ```

2. **Make your changes**:
   ```
   new_content = merge(memory.content, your_changes)
   ```

3. **Try to update**:
   ```
   try:
       update_memory(
           id=memory.id,
           content=new_content,
           expected_version=memory.version
       )
   except ConflictError:
       # Go back to step 1 - someone else updated it
       goto step 1
   ```

## Testing

Run the test suite:

```bash
cd /home/jay/programs/slopnesia
uv run python test_concurrency.py
```

Tests verify:
- ✓ Version tracking on store/update
- ✓ Conflict detection (version mismatch)
- ✓ Conflict detection (hash mismatch)
- ✓ Concurrent write serialization
- ✓ Memory state consistency

## Implementation Details

### Database Schema

```sql
CREATE TABLE memories (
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
```

### Write Processor

```python
async def _write_processor(self):
    """Single-writer task that processes all writes sequentially."""
    while True:
        operation = await self._write_queue.get()

        if operation['type'] == 'store':
            result = await self._do_store(**operation['data'])
        elif operation['type'] == 'update':
            result = await self._do_update(**operation['data'])
        elif operation['type'] == 'delete':
            result = await self._do_delete(**operation['data'])
        elif operation['type'] == 'shutdown':
            break

        operation['future'].set_result(result)
```

### ConflictError

```python
class ConflictError(Exception):
    def __init__(self, message: str, current_version: int, current_hash: str):
        super().__init__(message)
        self.current_version = current_version
        self.current_hash = current_hash
```

## Migration

Existing databases are automatically migrated on startup:

```python
# Adds columns if missing (defaults: version=1, hash computed from content)
await db.execute("ALTER TABLE memories ADD COLUMN content_hash TEXT")
await db.execute("ALTER TABLE memories ADD COLUMN version INTEGER DEFAULT 1")
```

## Performance

- **Queue overhead**: Negligible (<1ms per operation)
- **Hash computation**: MD5 is fast (~1μs per KB)
- **Version check**: Single SELECT query
- **Concurrent throughput**: Limited by SQLite write lock (but safe!)

## Comparison with CouchDB

| Feature | Slopnesia | CouchDB |
|---------|-----------|---------|
| Version tracking | Integer | Revision hash |
| Conflict detection | Version + Hash | Revision ID |
| Single writer | asyncio.Queue | MVCC |
| Retry semantics | Manual | Manual |
| Storage | SQLite | Custom B-tree |

## Future Enhancements

Possible improvements:
- [ ] Vector clocks for distributed scenarios
- [ ] Automatic conflict resolution strategies
- [ ] Revision history tracking
- [ ] Batch update transactions
