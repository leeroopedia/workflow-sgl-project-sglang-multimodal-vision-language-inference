"""
Vision-Language Model loader using SGLang Engine.

Handles initialization and lifecycle management of VLM models through the
SGLang Engine API, with support for multi-GPU tensor parallelism.
"""

import dataclasses
import logging
from typing import Optional

import sglang as sgl
from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


class VLMLoader:
    """Loads and manages a vision-language model via SGLang Engine.

    Args:
        model_path: HuggingFace model ID or local path to a VLM.
        tp_size: Tensor parallelism size for multi-GPU inference.
        chat_template: Override the auto-detected chat template.

    Example:
        >>> loader = VLMLoader("Qwen/Qwen2-VL-7B-Instruct")
        >>> engine = loader.load()
        >>> # ... use engine for inference ...
        >>> loader.shutdown()
    """

    def __init__(
        self,
        model_path: str,
        tp_size: int = 1,
        chat_template: Optional[str] = None,
    ) -> None:
        self.model_path = model_path
        self.tp_size = tp_size
        self.chat_template = chat_template
        self._engine: Optional[sgl.Engine] = None

    def load(self) -> sgl.Engine:
        """Initialize the SGLang Engine with the specified VLM.

        Returns:
            A running sgl.Engine instance with the multimodal processor loaded.

        Raises:
            RuntimeError: If the engine fails to initialize.
        """
        logger.info("Loading VLM: %s (tp_size=%d)", self.model_path, self.tp_size)

        kwargs = {
            "model_path": self.model_path,
            "tp_size": self.tp_size,
        }
        if self.chat_template is not None:
            kwargs["chat_template"] = self.chat_template

        self._engine = sgl.Engine(**kwargs)
        logger.info("VLM engine initialized successfully")
        return self._engine

    def load_from_server_args(self, server_args: ServerArgs) -> sgl.Engine:
        """Initialize the engine from a pre-built ServerArgs object.

        Args:
            server_args: Fully configured ServerArgs dataclass instance.

        Returns:
            A running sgl.Engine instance.
        """
        logger.info("Loading VLM from ServerArgs: %s", server_args.model_path)
        self._engine = sgl.Engine(**dataclasses.asdict(server_args))
        logger.info("VLM engine initialized successfully")
        return self._engine

    @property
    def engine(self) -> Optional[sgl.Engine]:
        """The underlying SGLang Engine, or None if not loaded."""
        return self._engine

    def shutdown(self) -> None:
        """Shut down the engine and release all resources."""
        if self._engine is not None:
            logger.info("Shutting down VLM engine")
            self._engine.shutdown()
            self._engine = None
            logger.info("VLM engine shut down")
