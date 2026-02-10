"""
Multimodal prompt construction utilities.

Builds prompts that correctly interleave text instructions with
model-specific image/video placeholder tokens for the Engine API,
or OpenAI-compatible content arrays for the server API.
"""

import logging
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger(__name__)


class PromptBuilder:
    """Construct multimodal prompts for different SGLang API surfaces.

    Args:
        image_token: The model's image placeholder token.
            Auto-detected from the chat template when using the Engine API.
            Common values: ``<image>``, ``<|image|>``, ``<|vision_start|>...<|vision_end|>``.

    Example:
        >>> builder = PromptBuilder(image_token="<image>")
        >>> prompt = builder.engine_prompt("What is in this image?")
        >>> # "What is in this image?\n<image>"
    """

    def __init__(self, image_token: str = "<image>") -> None:
        self.image_token = image_token

    def engine_prompt(
        self,
        text: str,
        num_images: int = 1,
    ) -> str:
        """Build a prompt string for the offline Engine API.

        The image token is appended to the text for each image.

        Args:
            text: The text instruction or question.
            num_images: Number of images being passed.

        Returns:
            A prompt string with image token placeholders.
        """
        tokens = "\n".join([self.image_token] * num_images)
        prompt = f"{text}\n{tokens}"
        logger.debug("Built engine prompt with %d image token(s)", num_images)
        return prompt

    @staticmethod
    def openai_single_image(
        image_url: str,
        text: str,
    ) -> List[Dict[str, Any]]:
        """Build an OpenAI-compatible messages array for a single image.

        Args:
            image_url: URL or base64 data URI of the image.
            text: The text instruction or question.

        Returns:
            Messages list for ``client.chat.completions.create()``.
        """
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": text},
                ],
            }
        ]

    @staticmethod
    def openai_multi_image(
        image_urls: List[str],
        text: str,
    ) -> List[Dict[str, Any]]:
        """Build an OpenAI-compatible messages array for multiple images.

        Args:
            image_urls: List of image URLs or base64 data URIs.
            text: The text instruction or question.

        Returns:
            Messages list for ``client.chat.completions.create()``.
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
        content.append({"type": "text", "text": text})
        return [{"role": "user", "content": content}]
