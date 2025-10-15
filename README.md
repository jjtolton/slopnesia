# Simple Memory MCP Server

Minimal MCP memory server with optional embeddings - **under 300MB total** (vs 900MB+ for PyTorch-based alternatives).

## Features

- **Interface-based design** - swap embedding providers easily
- **Auto-fallback** - tries ONNX/GPU → ONNX/CPU → OpenAI API → text search
- **SQLite storage** - single file database at `~/.claude/memories.db`
- **Minimal dependencies** - 28 packages for base, 48 total with ONNX

## Installation

### Base Install (Text Search Only)
```bash
cd ~/programs/simple-memory-mcp
uv pip install -e .
```
Size: ~10MB

### ONNX Embeddings (Local, GPU-accelerated)
```bash
uv pip install -e '.[onnx]'
```
Size: ~300MB total (ONNX Runtime GPU + model)

### OpenAI Embeddings (API-based)
```bash
uv pip install -e '.[api]'
```
Size: ~15MB

## Configuration

Set environment variables:

```bash
# Embedding mode (auto, onnx, openai, none)
MEMORY_EMBEDDING_MODE=auto

# ONNX settings
MEMORY_ONNX_MODEL=all-MiniLM-L6-v2
MEMORY_ONNX_USE_GPU=true

# OpenAI settings
MEMORY_OPENAI_API_KEY=sk-...
MEMORY_OPENAI_MODEL=text-embedding-3-small

# Database location
MEMORY_DB_PATH=~/.claude/memories.db
```

## MCP Tools

The server exposes these tools to Claude:

- `store_memory(content, tags?, context?)` - Store a new memory
- `search_memory(query, limit?, threshold?)` - Search using text or semantic similarity
- `list_recent(limit?)` - Get recent memories
- `get_memory(id)` - Get specific memory by ID
- `delete_memory(id)` - Delete a memory
- `get_stats()` - Get database statistics

## Architecture

```
┌─────────────────────────────────┐
│   EmbeddingProvider Interface   │
└────────────┬────────────────────┘
             │
     ┌───────┴───────┬────────────┬──────────┐
     │               │            │          │
┌────▼────┐   ┌─────▼─────┐  ┌──▼────┐  ┌──▼─────┐
│ NoOp    │   │ ONNX      │  │OpenAI │  │ Future │
│(text)   │   │(local GPU)│  │(API)  │  │providers│
└─────────┘   └───────────┘  └───────┘  └────────┘
```

## Current Status

✓ **Installed and connected to Claude Code**

**Embedding Provider:** Auto-detecting (ONNX with GPU fallback)
**Database:** `~/.claude/memories.db`
**Total Size:** ~300MB (ONNX) vs 900MB+ (PyTorch alternatives)

## Comparison

| Feature | simple-memory-mcp | Claude-CursorMemoryMCP |
|---------|-------------------|------------------------|
| Size | 300MB (ONNX) | 900MB+ (PyTorch) |
| Dependencies | 48 packages | 339 packages |
| Storage | SQLite (single file) | PostgreSQL + Redis (Docker) |
| GPU Support | Yes (ONNX Runtime) | Yes (PyTorch CUDA) |
| Embeddings | ONNX, OpenAI, or none | PyTorch local only |
| Setup | Simple pip install | Docker compose + Python env |

## Development

See implementation files:
- `src/embeddings.py` - Embedding interface and implementations
- `src/database.py` - SQLite storage with FTS5
- `src/config.py` - Configuration and auto-detection
- `src/server.py` - MCP server implementation
