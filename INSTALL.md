# Installation Guide

This guide will help you install and configure slopnesia to enable Claude to use persistent memory storage with embeddings.

## Prerequisites

- **Python 3.11+** - [Download here](https://www.python.org/downloads/)
- **uv package manager** - [Install here](https://github.com/astral-sh/uv)
- **Git** (for cloning the repository)

### Optional: GPU Support for ONNX

**Linux:**
- NVIDIA GPU with CUDA support
- CUDA 12.x and cuDNN 9.x installed

**Windows:**
- NVIDIA GPU with CUDA support
- CUDA 12.x and cuDNN 9.x installed

**macOS:**
ONNX GPU support is not available on macOS. Use CPU mode or OpenAI embeddings.

## Installation Steps

### 1. Clone the Repository

```bash
cd ~/programs  # or wherever you want to install it
git clone https://github.com/jjtolton/slopnesia
cd slopnesia
```

Or if you already have the code, navigate to the directory:
```bash
cd /path/to/slopnesia
```

### 2. Choose Your Installation Type

#### Option A: Text Search Only (Smallest, ~10MB)

No embeddings, uses SQLite FTS5 for text search only:

```bash
uv pip install -e .
```

#### Option B: ONNX Embeddings (Local, GPU-accelerated, ~300MB)

Local embeddings with GPU acceleration:

```bash
uv pip install -e '.[onnx]'
```

**Note:** Requires CUDA 12.x and cuDNN 9.x. Falls back to CPU if GPU is unavailable.

#### Option C: OpenAI Embeddings (API-based, ~15MB)

Uses OpenAI's embedding API:

```bash
uv pip install -e '.[api]'
```

**Note:** Requires `MEMORY_OPENAI_API_KEY` environment variable.

### 3. Configure Environment (Optional)

Create a `.env` file in the slopnesia directory:

```bash
# Embedding mode (auto, onnx, openai, none)
MEMORY_EMBEDDING_MODE=auto

# ONNX settings
MEMORY_ONNX_MODEL=all-MiniLM-L6-v2
MEMORY_ONNX_USE_GPU=true

# OpenAI settings (if using OpenAI mode)
MEMORY_OPENAI_API_KEY=sk-...
MEMORY_OPENAI_MODEL=text-embedding-3-small

# Database settings
MEMORY_DATABASE_MODE=sqlite
MEMORY_DB_PATH=~/.claude/memories.db
```

### 4. Test the Installation

```bash
# Test that the server starts
uv run python -m src.server
```

Press `Ctrl+C` to stop. If you see "Server initialized successfully", it's working!

## Configure Claude to Use Slopnesia

### For Claude Code CLI

Use the `claude mcp` command to install globally for all Claude Code sessions:

```bash
claude mcp add --scope user simple-memory uv --directory /absolute/path/to/slopnesia run python -m src.server
```

**Note:** Replace `/absolute/path/to/slopnesia` with the actual installation path (e.g., `/home/username/programs/slopnesia`)

Verify the installation:

```bash
claude mcp list
```

You should see:
```
simple-memory: uv --directory /path/to/slopnesia run python -m src.server - ✓ Connected
```

#### Alternative: Manual Configuration

If the `claude mcp` command is not available, you can manually edit the configuration file:

```bash
nano ~/.claude/mcp.json
```

Add the slopnesia MCP server:

```json
{
  "mcpServers": {
    "simple-memory": {
      "command": "uv",
      "args": [
        "--directory",
        "/absolute/path/to/slopnesia",
        "run",
        "python",
        "-m",
        "src.server"
      ],
      "env": {
        "MEMORY_EMBEDDING_MODE": "auto",
        "MEMORY_ONNX_USE_GPU": "true"
      }
    }
  }
}
```

After manual configuration, restart Claude Code.

### For Claude Desktop App

1. Locate your Claude Desktop config file:

   **macOS:**
   ```bash
   nano ~/Library/Application\ Support/Claude/claude_desktop_config.json
   ```

   **Linux:**
   ```bash
   nano ~/.config/Claude/claude_desktop_config.json
   ```

   **Windows:**
   ```
   %APPDATA%\Claude\claude_desktop_config.json
   ```

2. Add the same MCP server configuration as above

3. Save and restart the Claude Desktop app

## Verify MCP Integration

After restarting Claude, you can verify the integration worked:

1. Ask Claude: "Do you have access to a memory storage tool?"
2. Claude should confirm it has the `store_memory`, `search_memory`, and related tools available
3. Ask Claude to store a test memory: "Store a memory that I like Python"
4. Ask Claude to search: "Search my memories for Python"

## Using Slopnesia

### Automatic Usage by Claude

Once configured, Claude will automatically use the memory system when:
- You ask it to remember something
- You ask it to recall information
- You're working on long-term projects
- Information would be useful across conversations

You don't need to manually invoke tools - Claude will use them automatically.

### Available Tools

Claude has access to:
- `store_memory(content, tags?, context?)` - Store new memories
- `search_memory(query, limit?, threshold?)` - Search memories
- `list_recent(limit?)` - Get recent memories
- `get_memory(id)` - Get specific memory
- `update_memory(id, content, expected_version, ...)` - Update with conflict detection
- `delete_memory(id)` - Delete a memory
- `get_stats()` - Get database statistics

## Embedding Modes Explained

### Auto Mode (Recommended)

```bash
MEMORY_EMBEDDING_MODE=auto
```

Tries in order:
1. ONNX with GPU
2. ONNX with CPU
3. OpenAI API (if key provided)
4. Text search only

### ONNX Mode (Local)

```bash
MEMORY_EMBEDDING_MODE=onnx
```

- **Pros**: Private, no API costs, GPU-accelerated
- **Cons**: Requires ~300MB disk space, needs CUDA for GPU
- **Speed**: ~50ms per embedding on GPU, ~200ms on CPU

### OpenAI Mode (API)

```bash
MEMORY_EMBEDDING_MODE=openai
MEMORY_OPENAI_API_KEY=sk-...
```

- **Pros**: High quality embeddings, minimal disk space
- **Cons**: API costs (~$0.13 per 1M tokens), requires API key
- **Speed**: ~100-300ms per embedding (network dependent)

### None Mode (Text Only)

```bash
MEMORY_EMBEDDING_MODE=none
```

- **Pros**: Zero disk space, instant
- **Cons**: No semantic search, only keyword matching
- **Speed**: <1ms per search

## Uninstallation

### Remove MCP Integration

Edit your Claude config file and remove the `simple-memory` entry, then restart Claude.

### Remove Files

```bash
rm -rf /path/to/slopnesia
```

### Remove Database

```bash
rm ~/.claude/memories.db
```

## Troubleshooting

### MCP Server Not Connecting

1. **Verify the path** in your MCP config is correct:
   ```bash
   ls -l /path/to/slopnesia/src/server.py
   ```

2. **Check Python and uv** are working:
   ```bash
   python3 --version
   uv --version
   ```

3. **Test the MCP server** manually:
   ```bash
   cd /path/to/slopnesia
   uv run python -m src.server
   ```
   (Press Ctrl+C to exit)

4. **Restart Claude** after any config changes

5. **Check logs** (if available in Claude's debug output)

### ONNX GPU Not Working

**Check CUDA installation:**
```bash
nvidia-smi
nvcc --version
```

**Fallback to CPU:**
```bash
MEMORY_ONNX_USE_GPU=false
```

Or edit your MCP config to set `MEMORY_ONNX_USE_GPU` to `"false"`.

### OpenAI Embeddings Failing

**Check API key:**
```bash
echo $MEMORY_OPENAI_API_KEY
```

**Test API access:**
```bash
curl https://api.openai.com/v1/models \
  -H "Authorization: Bearer $MEMORY_OPENAI_API_KEY"
```

### Database Errors

**Check database location:**
```bash
ls -l ~/.claude/memories.db
```

**Reset database** (WARNING: deletes all memories):
```bash
rm ~/.claude/memories.db
```

**Change database location:**
```bash
MEMORY_DB_PATH=/path/to/custom/location/memories.db
```

## Running Tests

Slopnesia includes comprehensive test suites:

### Unit Tests

```bash
cd /path/to/slopnesia
uv run pytest tests/
```

### Concurrency Tests

```bash
uv run python test_concurrency.py
```

### Cross-Validation Tests

Verifies SQLite and in-memory backends produce identical results:

```bash
uv run pytest tests/test_cross_validation.py -v
```

## Performance Tips

1. **Use SSD storage** for the database file
2. **Enable GPU** for ONNX embeddings (50x faster than CPU)
3. **Adjust batch sizes** if processing many memories at once
4. **Use in-memory backend** for testing (set `MEMORY_DATABASE_MODE=memory`)

## Security Note

- **Database encryption**: SQLite database is unencrypted by default. Store in a secure location.
- **API keys**: Never commit `.env` files with API keys to version control.
- **Network**: OpenAI mode sends content to OpenAI's API. Use local ONNX for privacy.

## Support

For issues, questions, or contributions:
- GitHub Issues: https://github.com/jjtolton/slopnesia/issues
- Documentation: See README.md and CONCURRENCY.md

## License

MIT
