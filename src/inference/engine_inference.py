"""
Offline inference using the SGLang Engine API.

Provides direct engine-level inference for vision-language models,
bypassing the HTTP server for lower-latency batch processing.
"""

import logging
from typing import Any, Dict, List, Optional, Union

import sglang as sgl

logger = logging.getLogger(__name__)


class EngineInference:
    """Run multimodal inference directly through the SGLang Engine.

    Args:
        engine: An initialized sgl.Engine instance with a VLM loaded.

    Example:
        >>> engine = sgl.Engine(model_path="Qwen/Qwen2-VL-7B-Instruct")
        >>> inferencer = EngineInference(engine)
        >>> result = inferencer.generate(
        ...     prompt="What is in this image?\\n<|vision_start|><|image_pad|><|vision_end|>",
        ...     image_data="https://example.com/image.jpg",
        ... )
        >>> print(result["text"])
    """

    def __init__(self, engine: sgl.Engine) -> None:
        self._engine = engine

    def generate(
        self,
        prompt: Union[str, List[str]],
        image_data: Optional[Union[str, List[str]]] = None,
        sampling_params: Optional[Dict[str, Any]] = None,
    ) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """Run synchronous multimodal generation.

        Args:
            prompt: A single prompt string or list of prompts.
            image_data: Image URL(s), file path(s), base64 string(s), or
                PIL Image object(s) to include with the prompt.
            sampling_params: Generation parameters such as ``temperature``,
                ``max_new_tokens``, ``top_p``.

        Returns:
            A dict (single prompt) or list of dicts (batch) with keys:
            - ``text``: The generated text response.
            - ``meta_info``: Metadata including token counts and finish reason.
        """
        if sampling_params is None:
            sampling_params = {
                "temperature": 0.7,
                "max_new_tokens": 1024,
            }

        logger.info(
            "Running engine inference (batch=%s, has_images=%s)",
            isinstance(prompt, list),
            image_data is not None,
        )

        kwargs: Dict[str, Any] = {
            "prompt": prompt,
            "sampling_params": sampling_params,
        }
        if image_data is not None:
            kwargs["image_data"] = image_data

        output = self._engine.generate(**kwargs)

        if isinstance(prompt, str):
            logger.info("Generated %d tokens", output.get("meta_info", {}).get("completion_tokens", -1))
        else:
            logger.info("Batch generation complete for %d prompts", len(prompt))

        return output

    def generate_batch(
        self,
        prompts: List[str],
        image_data_list: Optional[List[Optional[Union[str, List[str]]]]] = None,
        sampling_params: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Run batch multimodal generation with per-request images.

        Args:
            prompts: List of text prompts.
            image_data_list: Parallel list of image data, one entry per prompt.
                Use None for text-only prompts in a mixed batch.
            sampling_params: Shared generation parameters for the batch.

        Returns:
            List of output dicts with ``text`` and ``meta_info`` keys.
        """
        if sampling_params is None:
            sampling_params = {
                "temperature": 0.7,
                "max_new_tokens": 1024,
            }

        results = []
        for i, prompt in enumerate(prompts):
            img = None
            if image_data_list is not None and i < len(image_data_list):
                img = image_data_list[i]
            result = self.generate(prompt, image_data=img, sampling_params=sampling_params)
            results.append(result)

        return results
