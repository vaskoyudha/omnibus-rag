"""
Embedding clients for NVIDIA NIM and Jina AI APIs.

Provides ``NVIDIAEmbedder`` and ``JinaEmbedder`` classes that implement
the same ``embed_documents`` / ``embed_query`` interface used by
LangChain-style embeddings, with automatic retry and exponential backoff.
"""

import os
import time
import logging
from typing import Any

import requests

logger = logging.getLogger(__name__)

# ── NVIDIA NIM configuration ────────────────────────────────────────────────
NVIDIA_EMBEDDING_MODEL = "nvidia/nv-embedqa-e5-v5"
NVIDIA_EMBEDDING_DIM = 1024
NVIDIA_API_KEY = os.getenv("NVIDIA_EMBEDDING_API_KEY") or os.getenv("NVIDIA_API_KEY")
NVIDIA_API_URL = "https://integrate.api.nvidia.com/v1/embeddings"

# ── Jina AI configuration ───────────────────────────────────────────────────
JINA_EMBEDDING_MODEL = os.getenv("JINA_EMBEDDING_MODEL", "jina-embeddings-v3")
JINA_EMBEDDING_DIM = int(os.getenv("JINA_EMBEDDING_DIM", "1024"))
JINA_API_KEY = os.getenv("JINA_API_KEY")
JINA_API_URL = "https://api.jina.ai/v1/embeddings"


class NVIDIAEmbedder:
    """
    NVIDIA NIM API embeddings client for nv-embedqa-e5-v5 model.

    Supports batch embedding with automatic retry and exponential backoff
    for rate limit handling.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = NVIDIA_EMBEDDING_MODEL,
        max_retries: int = 3,
        timeout: int = 30,
        max_tokens: int = 512,
    ):
        """
        Initialize NVIDIA embedder.

        Args:
            api_key: NVIDIA API key (defaults to env var)
            model: NVIDIA model name
            max_retries: Maximum retry attempts for failed requests
            timeout: Request timeout in seconds
            max_tokens: Maximum token limit for input text (nv-embedqa-e5-v5 has 512 token limit)
        """
        self.api_key = api_key or NVIDIA_API_KEY
        if not self.api_key:
            raise ValueError(
                "NVIDIA API key not found. Set NVIDIA_EMBEDDING_API_KEY or NVIDIA_API_KEY environment variable."
            )

        self.model = model
        self.max_retries = max_retries
        self.timeout = timeout
        self.dimension = NVIDIA_EMBEDDING_DIM
        self.max_tokens = max_tokens

        logger.info(f"Initialized NVIDIA embedder with model: {model} (max_tokens: {max_tokens})")

    def _truncate_to_token_limit(self, text: str) -> str:
        """
        Truncate text to fit within the token limit.

        Uses a conservative character-based heuristic: ~2 chars per token.

        Args:
            text: Input text

        Returns:
            Truncated text that fits within max_tokens
        """
        max_chars = self.max_tokens * 2

        if len(text) > max_chars:
            logger.warning(f"Truncating text from {len(text)} to {max_chars} characters (estimated {self.max_tokens} tokens)")
            return text[:max_chars]

        return text

    def _make_request(
        self,
        texts: list[str],
        input_type: str = "query",
        retry_count: int = 0,
    ) -> dict[str, Any]:
        """
        Make API request with exponential backoff retry logic.

        Args:
            texts: List of texts to embed
            input_type: "query" or "passage"
            retry_count: Current retry attempt

        Returns:
            API response as dict

        Raises:
            Exception: After max retries exceeded or non-retryable error
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        truncated_texts = [self._truncate_to_token_limit(text) for text in texts]

        data = {
            "input": truncated_texts,
            "model": self.model,
            "encoding_format": "float",
            "input_type": input_type,
        }

        try:
            response = requests.post(
                NVIDIA_API_URL,
                headers=headers,
                json=data,
                timeout=self.timeout,
            )

            if response.status_code == 429:
                if retry_count < self.max_retries:
                    wait_time = 2 ** retry_count
                    logger.warning(f"Rate limit hit, retrying in {wait_time}s (attempt {retry_count + 1}/{self.max_retries})")
                    time.sleep(wait_time)
                    return self._make_request(texts, input_type, retry_count + 1)
                else:
                    raise Exception(f"Rate limit exceeded after {self.max_retries} retries")

            if response.status_code != 200:
                raise Exception(f"NVIDIA API error {response.status_code}: {response.text}")

            return response.json()

        except requests.exceptions.Timeout:
            if retry_count < self.max_retries:
                wait_time = 2 ** retry_count
                logger.warning(f"Request timeout, retrying in {wait_time}s (attempt {retry_count + 1}/{self.max_retries})")
                time.sleep(wait_time)
                return self._make_request(texts, input_type, retry_count + 1)
            else:
                raise Exception(f"Request timeout after {self.max_retries} retries")

        except Exception as e:
            logger.error(f"NVIDIA API request failed: {e}")
            raise

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a batch of documents (passages).

        Args:
            texts: List of document texts

        Returns:
            List of embedding vectors (1024-dim each)
        """
        if not texts:
            return []

        batch_size = 100
        all_embeddings: list[list[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            result = self._make_request(batch, input_type="passage")
            embeddings = [item["embedding"] for item in sorted(result["data"], key=lambda x: x["index"])]
            all_embeddings.extend(embeddings)

        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        """
        Embed a single query.

        Args:
            text: Query text

        Returns:
            Embedding vector (1024-dim)
        """
        result = self._make_request([text], input_type="query")
        return result["data"][0]["embedding"]


class JinaEmbedder:
    """
    Jina AI embeddings client for jina-embeddings-v3 model.

    Supports batch embedding with automatic retry and exponential backoff
    for rate limit handling.  Uses task-specific embedding types
    (retrieval.passage for documents, retrieval.query for queries).

    API: POST https://api.jina.ai/v1/embeddings
    Token limit: 8192 (server-side truncation via truncate=true)
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        max_retries: int = 10,
        timeout: int = 60,
        dimensions: int | None = None,
    ):
        """
        Initialize Jina embedder.

        Args:
            api_key: Jina API key (defaults to JINA_API_KEY env var)
            model: Jina model name (defaults to JINA_EMBEDDING_MODEL)
            max_retries: Maximum retry attempts for failed requests (10 for aggressive rate limit handling)
            timeout: Request timeout in seconds
            dimensions: Output embedding dimensions (defaults to JINA_EMBEDDING_DIM)
        """
        self.api_key = api_key or JINA_API_KEY
        if not self.api_key:
            raise ValueError(
                "Jina API key not found. Set JINA_API_KEY environment variable."
            )

        self.model = model or JINA_EMBEDDING_MODEL
        self.max_retries = max_retries
        self.timeout = timeout
        self.dimension = dimensions or JINA_EMBEDDING_DIM

        logger.info(f"Initialized Jina embedder with model: {self.model} (dim: {self.dimension})")

    def _make_request(
        self,
        texts: list[str],
        task: str = "retrieval.query",
        retry_count: int = 0,
    ) -> dict[str, Any]:
        """
        Make API request with exponential backoff retry logic.

        Args:
            texts: List of texts to embed
            task: Jina task type — "retrieval.query" or "retrieval.passage"
            retry_count: Current retry attempt

        Returns:
            API response as dict

        Raises:
            Exception: After max retries exceeded or non-retryable error
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        data = {
            "model": self.model,
            "input": texts,
            "embedding_type": "float",
            "task": task,
            "dimensions": self.dimension,
            "normalized": True,
            "truncate": True,
        }

        try:
            response = requests.post(
                JINA_API_URL,
                headers=headers,
                json=data,
                timeout=self.timeout,
            )

            if response.status_code == 429:
                if retry_count < self.max_retries:
                    retry_after = response.headers.get("Retry-After")
                    if retry_after:
                        wait_time = int(retry_after) + 1
                    else:
                        wait_time = 2 ** (retry_count + 1)
                    logger.warning(f"Rate limit hit, retrying in {wait_time}s (attempt {retry_count + 1}/{self.max_retries})")
                    time.sleep(wait_time)
                    return self._make_request(texts, task, retry_count + 1)
                else:
                    raise Exception(f"Rate limit exceeded after {self.max_retries} retries")

            if response.status_code >= 500:
                if retry_count < self.max_retries:
                    wait_time = 2 ** (retry_count + 1)
                    logger.warning(f"Server error {response.status_code}, retrying in {wait_time}s (attempt {retry_count + 1}/{self.max_retries})")
                    time.sleep(wait_time)
                    return self._make_request(texts, task, retry_count + 1)

            if response.status_code != 200:
                raise Exception(f"Jina API error {response.status_code}: {response.text}")

            return response.json()

        except requests.exceptions.Timeout:
            if retry_count < self.max_retries:
                wait_time = 2 ** (retry_count + 1)
                logger.warning(f"Request timeout, retrying in {wait_time}s (attempt {retry_count + 1}/{self.max_retries})")
                time.sleep(wait_time)
                return self._make_request(texts, task, retry_count + 1)
            else:
                raise Exception(f"Request timeout after {self.max_retries} retries")

        except Exception as e:
            logger.error(f"Jina API request failed: {e}")
            raise

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a batch of documents (passages).

        Args:
            texts: List of document texts

        Returns:
            List of embedding vectors
        """
        if not texts:
            return []

        batch_size = 100
        all_embeddings: list[list[float]] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            result = self._make_request(batch, task="retrieval.passage")
            embeddings = [item["embedding"] for item in sorted(result["data"], key=lambda x: x["index"])]
            all_embeddings.extend(embeddings)

        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        """
        Embed a single query.

        Args:
            text: Query text

        Returns:
            Embedding vector
        """
        result = self._make_request([text], task="retrieval.query")
        return result["data"][0]["embedding"]
