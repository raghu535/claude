"""Ollama LLM client with observability.

This module provides a client for Ollama, which runs LLMs locally.
No API key needed - just have Ollama running on your machine.

Quick start:
    1. Install Ollama: https://ollama.ai
    2. Pull a model: ollama pull llama3.2
    3. Use this client:
        >>> llm = OllamaLLM()
        >>> response = llm.generate("Hello!")
"""

from __future__ import annotations

import httpx
from typing import Optional, List, Dict, Any

from .base import BaseLLM, LLMConfig, LLMResponse, Message


class OllamaLLM(BaseLLM):
    """Ollama LLM client.

    Connects to a locally running Ollama instance to run LLMs.
    All calls are automatically traced and measured.

    Example:
        >>> llm = OllamaLLM(LLMConfig(model="llama3.2"))
        >>> response = llm.generate("What is Python?")
        >>> print(response.content)

    With custom endpoint:
        >>> llm = OllamaLLM(LLMConfig(
        ...     model="mistral",
        ...     base_url="http://gpu-server:11434",
        ... ))
    """

    def __init__(self, config: Optional[LLMConfig] = None):
        """Initialize the Ollama client.

        Args:
            config: LLM configuration. Defaults to llama3.2 model.
        """
        if config is None:
            config = LLMConfig(model="llama3.2")

        if config.base_url is None:
            config.base_url = "http://localhost:11434"

        super().__init__(config)

        self._client = httpx.Client(
            base_url=self.config.base_url,
            timeout=self.config.timeout,
        )

    def _call_api(
        self,
        messages: List[Message],
        **kwargs,
    ) -> LLMResponse:
        """Make the Ollama API call.

        Args:
            messages: List of messages
            **kwargs: Generation parameters

        Returns:
            LLMResponse from Ollama
        """
        # Build the request
        request_body = {
            "model": self.config.model,
            "messages": [m.to_dict() for m in messages],
            "stream": False,
            "options": {
                "temperature": kwargs.get("temperature", self.config.temperature),
                "num_predict": kwargs.get("max_tokens", self.config.max_tokens),
                "top_p": kwargs.get("top_p", self.config.top_p),
            }
        }

        # Make the request
        response = self._client.post("/api/chat", json=request_body)
        response.raise_for_status()

        data = response.json()

        # Extract token counts
        prompt_tokens = data.get("prompt_eval_count", 0)
        completion_tokens = data.get("eval_count", 0)

        return LLMResponse(
            content=data["message"]["content"],
            model=data.get("model", self.config.model),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            finish_reason=data.get("done_reason", "stop"),
            raw_response=data,
        )

    async def achat(
        self,
        messages: List[Message],
        **kwargs,
    ) -> LLMResponse:
        """Async chat implementation.

        Args:
            messages: List of messages
            **kwargs: Generation parameters

        Returns:
            LLMResponse from Ollama
        """
        async with httpx.AsyncClient(
            base_url=self.config.base_url,
            timeout=self.config.timeout,
        ) as client:
            request_body = {
                "model": self.config.model,
                "messages": [m.to_dict() for m in messages],
                "stream": False,
                "options": {
                    "temperature": kwargs.get("temperature", self.config.temperature),
                    "num_predict": kwargs.get("max_tokens", self.config.max_tokens),
                    "top_p": kwargs.get("top_p", self.config.top_p),
                }
            }

            response = await client.post("/api/chat", json=request_body)
            response.raise_for_status()

            data = response.json()

            prompt_tokens = data.get("prompt_eval_count", 0)
            completion_tokens = data.get("eval_count", 0)

            return LLMResponse(
                content=data["message"]["content"],
                model=data.get("model", self.config.model),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                finish_reason=data.get("done_reason", "stop"),
                raw_response=data,
            )

    def list_models(self) -> List[Dict[str, Any]]:
        """List available models in Ollama.

        Returns:
            List of model information dicts
        """
        response = self._client.get("/api/tags")
        response.raise_for_status()
        return response.json().get("models", [])

    def pull_model(self, model: str) -> None:
        """Pull a model from Ollama's registry.

        Args:
            model: Model name to pull (e.g., "llama3.2")
        """
        response = self._client.post(
            "/api/pull",
            json={"name": model},
            timeout=None,  # Pulling can take a while
        )
        response.raise_for_status()

    def __del__(self):
        """Clean up the HTTP client."""
        if hasattr(self, "_client"):
            self._client.close()


def create_ollama_llm(
    model: str = "llama3.2",
    base_url: str = "http://localhost:11434",
    temperature: float = 0.7,
    max_tokens: int = 1024,
) -> OllamaLLM:
    """Create an Ollama LLM client with common settings.

    Args:
        model: Model name
        base_url: Ollama server URL
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate

    Returns:
        Configured OllamaLLM instance

    Example:
        >>> llm = create_ollama_llm(model="codellama")
        >>> response = llm.generate("Write a Python function")
    """
    return OllamaLLM(LLMConfig(
        model=model,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
    ))
