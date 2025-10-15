from typing import Literal, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

EmbeddingMode = Literal["auto", "onnx", "openai", "none"]


class Config(BaseSettings):
    """Configuration for the memory MCP server."""

    model_config = SettingsConfigDict(
        env_prefix="MEMORY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    embedding_mode: EmbeddingMode = "auto"

    onnx_model: str = "all-MiniLM-L6-v2"
    onnx_use_gpu: bool = True

    openai_api_key: Optional[str] = None
    openai_model: str = "text-embedding-3-small"

    db_path: Path = Path.home() / ".claude" / "memories.db"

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
