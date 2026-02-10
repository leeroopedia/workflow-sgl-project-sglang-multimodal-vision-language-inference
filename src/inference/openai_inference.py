"""
Online inference using the OpenAI-compatible API.

Communicates with a running SGLang server via the OpenAI Python SDK,
supporting single images, multiple images, video frames, and streaming.
"""

import logging
import sys
from typing import Any, Dict, List, Optional

import openai

logger = logging.getLogger(__name__)


class OpenAIInference:
    """Run multimodal inference via the OpenAI-compatible vision API.

    Args:
        base_url: SGLang server URL with ``/v1`` suffix
            (e.g., ``http://127.0.0.1:30000/v1``).
        api_key: API key string. SGLang ignores this by default;
            use any non-empty string.

    Example:
        >>> client = OpenAIInference("http://127.0.0.1:30000/v1")
        >>> response = client.image_query(
        ...     image_url="https://example.com/photo.jpg",
        ...     prompt="Describe this image.",
        ... )
        >>> print(response)
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:30000/v1",
        api_key: str = "EMPTY",
    ) -> None:
        self._client = openai.Client(base_url=base_url, api_key=api_key)
        self._base_url = base_url
        logger.info("OpenAI client configured for %s", base_url)

    def image_query(
        self,
        image_url: str,
        prompt: str = "Please describe this image.",
        model: str = "default",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stream: bool = False,
    ) -> str:
        """Send a single-image query to the server.

        Args:
            image_url: URL or base64 data URI of the image.
            prompt: Text instruction for the model.
            model: Model name on the server.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            stream: Whether to stream the response token-by-token.

        Returns:
            The model's text response.
        """
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        if stream:
            return self._stream_completion(messages, model, temperature, max_tokens)

        logger.info("Sending single-image query")
        response = self._client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        text = response.choices[0].message.content
        logger.info("Received response (%d chars)", len(text))
        return text

    def multi_image_query(
        self,
        image_urls: List[str],
        prompt: str = "Describe these images.",
        model: str = "default",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stream: bool = False,
    ) -> str:
        """Send a multi-image query to the server.

        Args:
            image_urls: List of image URLs or base64 data URIs.
            prompt: Text instruction for the model.
            model: Model name on the server.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            stream: Whether to stream the response.

        Returns:
            The model's text response.
        """
        content: List[Dict[str, Any]] = []
        for url in image_urls:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": url},
                    "modalities": "multi-images",
                }
            )
        content.append({"type": "text", "text": prompt})

        messages = [{"role": "user", "content": content}]

        if stream:
            return self._stream_completion(messages, model, temperature, max_tokens)

        logger.info("Sending multi-image query (%d images)", len(image_urls))
        response = self._client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        text = response.choices[0].message.content
        logger.info("Received response (%d chars)", len(text))
        return text

    def video_query(
        self,
        messages: List[Dict],
        model: str = "default",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        stream: bool = False,
    ) -> str:
        """Send a video query using pre-built messages (from ``prepare_video_messages``).

        Args:
            messages: OpenAI-compatible messages array with video frame content.
            model: Model name on the server.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            stream: Whether to stream the response.

        Returns:
            The model's text response.
        """
        if stream:
            return self._stream_completion(messages, model, temperature, max_tokens)

        logger.info("Sending video query")
        response = self._client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        text = response.choices[0].message.content
        logger.info("Received response (%d chars)", len(text))
        return text

    def _stream_completion(
        self,
        messages: List[Dict],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        """Stream a chat completion and collect the full response.

        Args:
            messages: The messages array to send.
            model: Model name.
            temperature: Sampling temperature.
            max_tokens: Max tokens.

        Returns:
            The concatenated streamed response text.
        """
        logger.info("Starting streaming request")
        stream = self._client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )

        full_response = ""
        for chunk in stream:
            if chunk.choices[0].delta.content is not None:
                content = chunk.choices[0].delta.content
                full_response += content
                sys.stdout.write(content)
                sys.stdout.flush()

        sys.stdout.write("\n")
        logger.info("Streaming complete (%d chars)", len(full_response))
        return full_response
