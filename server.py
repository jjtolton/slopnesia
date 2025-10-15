#!/usr/bin/env python3
"""Entry point for Simple Memory MCP Server."""

if __name__ == "__main__":
    from src.server import main
    import asyncio

    asyncio.run(main())
