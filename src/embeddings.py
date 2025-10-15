from typing import Protocol, List, Optional
import logging

logger = logging.getLogger(__name__)


class EmbeddingProvider(Protocol):
    """Interface for embedding providers.

    All embedding implementations must implement this protocol.
    """

    async def initialize(self) -> None:
        """Initialize the embedding provider (load models, etc)."""
        ...

    async def embed(self, text: str) -> Optional[List[float]]:
        """Generate embedding vector for text.

        Args:
            text: Text to embed

        Returns:
            List of floats representing the embedding vector, or None if embeddings disabled
        """
        ...

    async def embed_batch(self, texts: List[str]) -> List[Optional[List[float]]]:
        """Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        ...

    @property
    def dimension(self) -> int:
        """Dimension of embedding vectors."""
        ...

    @property
    def name(self) -> str:
        """Name of the embedding provider."""
        ...

    async def close(self) -> None:
        """Cleanup resources."""
        ...


class NoOpEmbedding:
    """No-op embedding provider that returns None (text search only mode)."""

    async def initialize(self) -> None:
        logger.info("NoOp embedding provider initialized (text search only)")

    async def embed(self, text: str) -> None:
        return None

    async def embed_batch(self, texts: List[str]) -> List[None]:
        return [None] * len(texts)

    @property
    def dimension(self) -> int:
        return 0

    @property
    def name(self) -> str:
        return "none"

    async def close(self) -> None:
        pass


class ONNXEmbedding:
    """ONNX Runtime embedding provider with GPU support."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", use_gpu: bool = True):
        self.model_name = model_name
        self.use_gpu = use_gpu
        self._session = None
        self._tokenizer = None
        self._dimension = 384

    async def initialize(self) -> None:
        """Initialize ONNX model and tokenizer."""
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
            import numpy as np

            logger.info(f"Initializing ONNX embedding: {self.model_name}")

            providers = []
            if self.use_gpu:
                if "CUDAExecutionProvider" in ort.get_available_providers():
                    try:
                        providers.append("CUDAExecutionProvider")
                        providers.append("CPUExecutionProvider")
                        logger.info("CUDA detected, attempting GPU acceleration (CPU fallback available)")
                    except:
                        logger.warning("GPU requested but CUDA failed, using CPU")
                        providers = ["CPUExecutionProvider"]
                else:
                    logger.warning("GPU requested but CUDA not available, falling back to CPU")
                    providers.append("CPUExecutionProvider")
            else:
                providers.append("CPUExecutionProvider")

            from huggingface_hub import hf_hub_download

            model_path = hf_hub_download(
                repo_id=f"sentence-transformers/{self.model_name}",
                filename="onnx/model.onnx"
            )

            tokenizer_path = hf_hub_download(
                repo_id=f"sentence-transformers/{self.model_name}",
                filename="tokenizer.json"
            )

            self._session = ort.InferenceSession(model_path, providers=providers)
            self._tokenizer = Tokenizer.from_file(tokenizer_path)

            logger.info(f"ONNX model loaded successfully with providers: {providers}")

        except ImportError as e:
            raise ImportError(
                "ONNX dependencies not installed. Install with: uv pip install -e '.[onnx]'"
            ) from e
        except Exception as e:
            logger.error(f"Failed to initialize ONNX model: {e}")
            raise

    async def embed(self, text: str) -> List[float]:
        """Generate embedding using ONNX model."""
        import numpy as np

        if not self._session or not self._tokenizer:
            raise RuntimeError("ONNX model not initialized. Call initialize() first.")

        encoding = self._tokenizer.encode(text)

        input_ids = np.array([encoding.ids], dtype=np.int64)
        attention_mask = np.array([encoding.attention_mask], dtype=np.int64)
        token_type_ids = np.zeros_like(input_ids, dtype=np.int64)

        outputs = self._session.run(
            None,
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
            }
        )

        # Mean pooling over tokens
        token_embeddings = outputs[0][0]
        attention_mask_expanded = attention_mask[0][:, None].astype(float)

        sum_embeddings = np.sum(token_embeddings * attention_mask_expanded, axis=0)
        sum_mask = np.sum(attention_mask_expanded, axis=0)
        embedding = sum_embeddings / np.maximum(sum_mask, 1e-9)

        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm

        return embedding.tolist()

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for batch of texts."""
        import numpy as np

        if not self._session or not self._tokenizer:
            raise RuntimeError("ONNX model not initialized. Call initialize() first.")

        encodings = [self._tokenizer.encode(text) for text in texts]

        max_length = max(len(enc.ids) for enc in encodings)

        input_ids = np.zeros((len(texts), max_length), dtype=np.int64)
        attention_mask = np.zeros((len(texts), max_length), dtype=np.int64)
        token_type_ids = np.zeros((len(texts), max_length), dtype=np.int64)

        for i, enc in enumerate(encodings):
            input_ids[i, :len(enc.ids)] = enc.ids
            attention_mask[i, :len(enc.attention_mask)] = enc.attention_mask

        outputs = self._session.run(
            None,
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
            }
        )

        # Mean pooling over tokens for batch
        token_embeddings = outputs[0]
        attention_mask_expanded = attention_mask[:, :, None].astype(float)

        sum_embeddings = np.sum(token_embeddings * attention_mask_expanded, axis=1)
        sum_mask = np.sum(attention_mask_expanded, axis=1)
        embeddings = sum_embeddings / np.maximum(sum_mask, 1e-9)

        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = np.divide(embeddings, norms, where=norms > 0)

        return embeddings.tolist()

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def name(self) -> str:
        return f"onnx-{self.model_name}"

    async def close(self) -> None:
        self._session = None
        self._tokenizer = None
        logger.info("ONNX embedding provider closed")


class OpenAIEmbedding:
    """OpenAI API embedding provider."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        self.api_key = api_key
        self.model = model
        self._client = None
        self._dimension = 1536 if "3-small" in model else 3072

    async def initialize(self) -> None:
        """Initialize OpenAI client."""
        try:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key=self.api_key)
            logger.info(f"OpenAI embedding provider initialized: {self.model}")

        except ImportError as e:
            raise ImportError(
                "OpenAI dependencies not installed. Install with: uv pip install -e '.[api]'"
            ) from e

    async def embed(self, text: str) -> List[float]:
        """Generate embedding using OpenAI API."""
        if not self._client:
            raise RuntimeError("OpenAI client not initialized. Call initialize() first.")

        response = await self._client.embeddings.create(
            model=self.model,
            input=text
        )

        return response.data[0].embedding

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for batch of texts."""
        if not self._client:
            raise RuntimeError("OpenAI client not initialized. Call initialize() first.")

        response = await self._client.embeddings.create(
            model=self.model,
            input=texts
        )

        return [item.embedding for item in response.data]

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def name(self) -> str:
        return f"openai-{self.model}"

    async def close(self) -> None:
        await self._client.close() if self._client else None
        logger.info("OpenAI embedding provider closed")
