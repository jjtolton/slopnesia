#!/usr/bin/env python3
"""Minimal MCP memory server with optional embeddings."""

import asyncio
import logging
from typing import Any, Dict, List

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from .config import Config, create_embedding_provider, create_database_provider
from .database_interface import ConflictError

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Server("slopnesia")

config: Config
db: Any  # DatabaseProvider
embedding_provider: Any  # EmbeddingProvider


@app.list_tools()
async def list_tools() -> List[Tool]:
    """List available MCP tools."""
    return [
        Tool(
            name="store_memory",
            description="Store a new memory with content, optional tags and context",
            inputSchema={
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "The memory content to store"
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional tags for categorizing the memory"
                    },
                    "context": {
                        "type": "object",
                        "description": "Optional context metadata"
                    }
                },
                "required": ["content"]
            }
        ),
        Tool(
            name="search_memory",
            description="Search memories by query using text search or semantic search if embeddings available",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query"
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of results",
                        "default": 10
                    },
                    "threshold": {
                        "type": "number",
                        "description": "Minimum similarity score (0-1) for semantic search",
                        "default": 0.7
                    }
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="list_recent",
            description="Get recent memories ordered by creation time",
            inputSchema={
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of results",
                        "default": 10
                    }
                }
            }
        ),
        Tool(
            name="get_memory",
            description="Get a specific memory by ID",
            inputSchema={
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Memory ID"
                    }
                },
                "required": ["id"]
            }
        ),
        Tool(
            name="delete_memory",
            description="Delete a memory by ID",
            inputSchema={
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Memory ID to delete"
                    }
                },
                "required": ["id"]
            }
        ),
        Tool(
            name="update_memory",
            description="Update an existing memory with optimistic concurrency control. Requires version and hash from the current memory state.",
            inputSchema={
                "type": "object",
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Memory ID to update"
                    },
                    "content": {
                        "type": "string",
                        "description": "New content for the memory"
                    },
                    "expected_version": {
                        "type": "integer",
                        "description": "Expected current version number (for conflict detection)"
                    },
                    "expected_hash": {
                        "type": "string",
                        "description": "Expected content hash (optional, for additional verification)"
                    },
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional updated tags"
                    },
                    "context": {
                        "type": "object",
                        "description": "Optional updated context metadata"
                    }
                },
                "required": ["id", "content", "expected_version"]
            }
        ),
        Tool(
            name="get_stats",
            description="Get statistics about the memory database",
            inputSchema={
                "type": "object",
                "properties": {}
            }
        ),
        Tool(
            name="restart_server",
            description="Restart the MCP server (exits process, Claude Code will restart it)",
            inputSchema={
                "type": "object",
                "properties": {}
            }
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: Dict[str, Any]) -> List[TextContent]:
    """Handle tool calls."""
    logger.info(f"Tool called: {name}")

    try:
        if name == "store_memory":
            content = arguments["content"]
            tags = arguments.get("tags", [])
            context = arguments.get("context", {})

            embedding = None
            if embedding_provider.name != "none":
                logger.info(f"Generating embedding with {embedding_provider.name}")
                embedding = await embedding_provider.embed(content)

            result = await db.store(
                content=content,
                tags=tags,
                context=context,
                embedding=embedding
            )

            return [TextContent(
                type="text",
                text=f"✓ Memory stored successfully\n\n"
                     f"ID: {result['id']}\n"
                     f"Version: {result['version']}\n"
                     f"Content Hash: {result['content_hash'][:16]}...\n"
                     f"Embedding: {'Yes' if embedding else 'No (text search only)'}"
            )]

        elif name == "search_memory":
            query = arguments["query"]
            limit = arguments.get("limit", 10)
            threshold = arguments.get("threshold", 0.7)

            if embedding_provider.name != "none":
                logger.info(f"Semantic search with {embedding_provider.name}")
                query_embedding = await embedding_provider.embed(query)
                results = await db.search_semantic(query_embedding, limit, threshold)
                search_type = "semantic"
            else:
                logger.info("Text search (no embeddings)")
                results = await db.search_text(query, limit)
                search_type = "text"

            if not results:
                return [TextContent(
                    type="text",
                    text=f"No memories found matching '{query}' (using {search_type} search)"
                )]

            formatted = []
            for i, memory in enumerate(results, 1):
                similarity = memory.get("similarity", "N/A")
                sim_str = f" (similarity: {similarity:.2f})" if isinstance(similarity, float) else ""
                tags_str = f" [{', '.join(memory['tags'])}]" if memory['tags'] else ""

                formatted.append(
                    f"{i}. {memory['id']} (v{memory['version']}){sim_str}\n"
                    f"   {memory['content'][:200]}{'...' if len(memory['content']) > 200 else ''}\n"
                    f"   Created: {memory['created_at']}{tags_str}"
                )

            return [TextContent(
                type="text",
                text=f"Found {len(results)} memories ({search_type} search):\n\n" + "\n\n".join(formatted)
            )]

        elif name == "list_recent":
            limit = arguments.get("limit", 10)
            results = await db.get_recent(limit)

            if not results:
                return [TextContent(
                    type="text",
                    text="No memories stored yet"
                )]

            formatted = []
            for i, memory in enumerate(results, 1):
                tags_str = f" [{', '.join(memory['tags'])}]" if memory['tags'] else ""
                formatted.append(
                    f"{i}. {memory['id']} (v{memory['version']})\n"
                    f"   {memory['content'][:200]}{'...' if len(memory['content']) > 200 else ''}\n"
                    f"   Created: {memory['created_at']}{tags_str}"
                )

            return [TextContent(
                type="text",
                text=f"Recent {len(results)} memories:\n\n" + "\n\n".join(formatted)
            )]

        elif name == "get_memory":
            memory_id = arguments["id"]
            memory = await db.get_by_id(memory_id)

            if not memory:
                return [TextContent(
                    type="text",
                    text=f"Memory not found: {memory_id}"
                )]

            tags_str = f"\nTags: {', '.join(memory['tags'])}" if memory['tags'] else ""
            context_str = f"\nContext: {memory['context']}" if memory['context'] else ""

            return [TextContent(
                type="text",
                text=f"Memory: {memory['id']}\n"
                     f"Version: {memory['version']}\n"
                     f"Content Hash: {memory['content_hash']}\n\n"
                     f"{memory['content']}{tags_str}{context_str}\n\n"
                     f"Created: {memory['created_at']}\n"
                     f"Updated: {memory['updated_at']}"
            )]

        elif name == "delete_memory":
            memory_id = arguments["id"]
            deleted = await db.delete(memory_id)

            if deleted:
                return [TextContent(
                    type="text",
                    text=f"✓ Memory deleted: {memory_id}"
                )]
            else:
                return [TextContent(
                    type="text",
                    text=f"Memory not found: {memory_id}"
                )]

        elif name == "update_memory":
            memory_id = arguments["id"]
            content = arguments["content"]
            expected_version = arguments["expected_version"]
            expected_hash = arguments.get("expected_hash")
            tags = arguments.get("tags")
            context = arguments.get("context")

            embedding = None
            if embedding_provider.name != "none":
                logger.info(f"Generating embedding with {embedding_provider.name}")
                embedding = await embedding_provider.embed(content)

            try:
                result = await db.update(
                    memory_id=memory_id,
                    content=content,
                    expected_version=expected_version,
                    expected_hash=expected_hash,
                    tags=tags,
                    context=context,
                    embedding=embedding
                )

                return [TextContent(
                    type="text",
                    text=f"✓ Memory updated successfully\n\n"
                         f"ID: {result['id']}\n"
                         f"Version: {result['version']} (was {expected_version})\n"
                         f"Content Hash: {result['content_hash'][:16]}...\n"
                         f"Timestamp: {result['timestamp']}"
                )]
            except ConflictError as e:
                return [TextContent(
                    type="text",
                    text=f"⚠ Conflict detected!\n\n"
                         f"Expected version: {expected_version}\n"
                         f"Current version: {e.current_version}\n"
                         f"Current hash: {e.current_hash}\n\n"
                         f"Use get_memory to retrieve the latest version, merge your changes, and retry."
                )]

        elif name == "get_stats":
            count = await db.count()
            provider_name = embedding_provider.name

            return [TextContent(
                type="text",
                text=f"Memory Database Statistics\n\n"
                     f"Total memories: {count}\n"
                     f"Database: {config.db_path}\n"
                     f"Embedding provider: {provider_name}\n"
                     f"Embedding dimension: {embedding_provider.dimension}"
            )]

        elif name == "restart_server":
            import sys
            logger.info("Restart requested - exiting server")

            # Close resources gracefully
            await embedding_provider.close()
            await db.close()

            # Return success message before exiting
            import asyncio
            asyncio.get_event_loop().call_later(0.1, lambda: sys.exit(0))

            return [TextContent(
                type="text",
                text="✓ Server restarting... (will reconnect automatically)"
            )]

        else:
            return [TextContent(
                type="text",
                text=f"Unknown tool: {name}"
            )]

    except Exception as e:
        logger.error(f"Error in {name}: {e}", exc_info=True)
        return [TextContent(
            type="text",
            text=f"Error: {str(e)}"
        )]


async def main():
    """Main function to run the MCP server."""
    global config, db, embedding_provider

    config = Config()

    logging.getLogger().setLevel(config.log_level)

    logger.info("Starting Slopnesia MCP Server")
    logger.info(f"Database mode: {config.database_mode}")
    logger.info(f"Database path: {config.db_path}")
    logger.info(f"Embedding mode: {config.embedding_mode}")

    embedding_provider = await create_embedding_provider(config)
    db = await create_database_provider(config, embedding_provider.dimension)

    logger.info(f"Server initialized successfully (db: {db.name}, embeddings: {embedding_provider.name})")

    async with stdio_server() as streams:
        await app.run(
            streams[0],
            streams[1],
            app.create_initialization_options()
        )


if __name__ == "__main__":
    asyncio.run(main())
