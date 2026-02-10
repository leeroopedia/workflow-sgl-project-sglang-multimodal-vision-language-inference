"""
Image input preparation utilities.

Supports loading images from URLs, local files, and raw bytes,
and encoding them as base64 for the OpenAI-compatible API.
"""

import io
import logging
from pathlib import Path
from typing import List, Union

import pybase64
import requests
from PIL import Image

logger = logging.getLogger(__name__)


def load_image_as_base64(source: Union[str, Path, Image.Image]) -> str:
    """Convert an image source to a base64-encoded data URI.

    Args:
        source: An image URL (http/https), local file path, or PIL Image object.

    Returns:
        A data URI string like ``data:image/jpeg;base64,...``.

    Raises:
        ValueError: If the source type is unsupported.
        requests.HTTPError: If a URL fetch fails.
    """
    if isinstance(source, Image.Image):
        pil_img = source
    elif isinstance(source, (str, Path)):
        source_str = str(source)
        if source_str.startswith(("http://", "https://")):
            logger.debug("Fetching image from URL: %s", source_str)
            resp = requests.get(source_str, timeout=30)
            resp.raise_for_status()
            pil_img = Image.open(io.BytesIO(resp.content))
        else:
            logger.debug("Loading image from file: %s", source_str)
            pil_img = Image.open(source_str)
    else:
        raise ValueError(f"Unsupported image source type: {type(source)}")

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG")
    b64 = pybase64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def prepare_image_data(
    image_sources: Union[str, List[str]],
) -> Union[str, List[str]]:
    """Prepare image data for the SGLang Engine API.

    For the offline Engine API, image data can be passed directly as URL strings,
    file paths, or base64 strings. This function normalizes the input.

    Args:
        image_sources: A single image source or list of sources.
            Each source can be a URL, local file path, or base64 string.

    Returns:
        The same data passed through (URLs and paths are accepted directly by
        the Engine). Use ``load_image_as_base64`` if you need base64 encoding.
    """
    if isinstance(image_sources, str):
        logger.debug("Single image source prepared")
        return image_sources

    logger.debug("Prepared %d image sources", len(image_sources))
    return image_sources
