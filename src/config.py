from typing import Literal, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

EmbeddingMode = Literal["auto", "onnx", "openai", "none"]
DatabaseMode = Literal["sqlite", "memory", "postgresql", "mysql"]


class Config(BaseSettings):
    """Configuration for the memory MCP server."""

    model_config = SettingsConfigDict(
        env_prefix="MEMORY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Embedding configuration
    embedding_mode: EmbeddingMode = "auto"
    onnx_model: str = "all-MiniLM-L6-v2"
    onnx_use_gpu: bool = True
    openai_api_key: Optional[str] = None
    openai_model: str = "text-embedding-3-small"

    # Database configuration
    database_mode: DatabaseMode = "sqlite"
    db_path: Path = Path.home() / ".claude" / "memories.db"

    # PostgreSQL configuration (for future use)
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_user: str = "postgres"
    postgres_password: Optional[str] = None
    postgres_database: str = "slopnesia"

    # MySQL configuration (for future use)
    mysql_host: str = "localhost"
    mysql_port: int = 3306
    mysql_user: str = "root"
    mysql_password: Optional[str] = None
    mysql_database: str = "slopnesia"

    log_level: str = "INFO"


async def create_embedding_provider(config: Config):
    """Create embedding provider based on config and availability.

    Priority:
    1. If mode is explicit (onnx/openai/none), use that
    2. If mode is "auto":
       a. Try ONNX with GPU
       b. Fall back to ONNX with CPU
       c. Fall back to OpenAI if API key available
       d. Fall back to None (text search only)
    """
    from .embeddings import ONNXEmbedding, OpenAIEmbedding, NoOpEmbedding

    mode = config.embedding_mode

    if mode == "none":
        logger.info("Embedding mode set to 'none', using text search only")
        provider = NoOpEmbedding()
        await provider.initialize()
        return provider

    if mode == "openai" or (mode == "auto" and config.openai_api_key):
        if not config.openai_api_key:
            logger.warning("OpenAI mode selected but no API key provided")
            if mode == "openai":
                raise ValueError("OPENAI_API_KEY required for openai mode")
        else:
            try:
                logger.info(f"Attempting OpenAI embedding: {config.openai_model}")
                provider = OpenAIEmbedding(
                    api_key=config.openai_api_key,
                    model=config.openai_model
                )
                await provider.initialize()
                logger.info(f"✓ Using OpenAI embeddings: {config.openai_model}")
                return provider
            except Exception as e:
                logger.error(f"Failed to initialize OpenAI: {e}")
                if mode == "openai":
                    raise
                logger.info("Falling back to ONNX...")

    if mode == "onnx" or mode == "auto":
        try:
            logger.info(f"Attempting ONNX embedding: {config.onnx_model} (GPU: {config.onnx_use_gpu})")
            provider = ONNXEmbedding(
                model_name=config.onnx_model,
                use_gpu=config.onnx_use_gpu
            )
            await provider.initialize()
            logger.info(f"✓ Using ONNX embeddings: {config.onnx_model}")
            return provider
        except ImportError as e:
            logger.warning(f"ONNX dependencies not available: {e}")
            if mode == "onnx":
                raise
            logger.info("Install with: uv pip install -e '.[onnx]'")
        except Exception as e:
            logger.error(f"Failed to initialize ONNX: {e}")
            if mode == "onnx":
                raise

    logger.warning("No embedding providers available, using text search only")
    provider = NoOpEmbedding()
    await provider.initialize()
    return provider


async def create_database_provider(config: Config, embedding_dimension: int = 0):
    """Create database provider based on config.

    Args:
        config: Configuration object
        embedding_dimension: Dimension of embedding vectors (if using embeddings)

    Returns:
        DatabaseProvider instance
    """
    from .database import SQLiteDatabase
    from .database_memory import InMemoryDatabase

    mode = config.database_mode

    if mode == "sqlite":
        logger.info(f"Using SQLite database: {config.db_path}")
        db = SQLiteDatabase(
            db_path=config.db_path,
            embedding_dimension=embedding_dimension
        )
        await db.initialize()
        return db

    elif mode == "memory":
        logger.info("Using in-memory database (for testing)")
        db = InMemoryDatabase(embedding_dimension=embedding_dimension)
        await db.initialize()
        return db

    elif mode == "postgresql":
        # Future: PostgreSQL implementation
        raise NotImplementedError("PostgreSQL backend not yet implemented")

    elif mode == "mysql":
        # Future: MySQL implementation
        raise NotImplementedError("MySQL backend not yet implemented")

    else:
        raise ValueError(f"Unknown database mode: {mode}")
