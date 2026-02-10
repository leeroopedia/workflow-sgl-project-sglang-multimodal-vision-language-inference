"""
Video input preparation utilities.

Extracts frames from video files and encodes them as base64 images
for use with the OpenAI-compatible vision API.
"""

import io
import logging
import os
from typing import Dict, List, Optional

import numpy as np
import pybase64
import requests
from PIL import Image

logger = logging.getLogger(__name__)


def download_video(url: str, cache_dir: Optional[str] = None) -> str:
    """Download a video from a URL to a local cache directory.

    Args:
        url: HTTP(S) URL pointing to a video file.
        cache_dir: Local directory to store the downloaded file.
            Defaults to ``~/.cache``.

    Returns:
        Path to the downloaded video file.

    Raises:
        requests.HTTPError: If the download fails.
    """
    if cache_dir is None:
        cache_dir = os.path.expanduser("~/.cache")
    os.makedirs(cache_dir, exist_ok=True)

    filename = os.path.basename(url.split("?")[0]) or "video.mp4"
    file_path = os.path.join(cache_dir, filename)

    logger.info("Downloading video from %s", url)
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()

    with open(file_path, "wb") as f:
        f.write(resp.content)

    logger.info("Video saved to %s", file_path)
    return file_path


def extract_video_frames(
    video_path: str,
    max_frames: int = 32,
) -> List[str]:
    """Extract uniformly sampled frames from a video as base64 JPEG strings.

    Args:
        video_path: Path to a local video file.
        max_frames: Maximum number of frames to extract.

    Returns:
        A list of base64-encoded JPEG strings (without data URI prefix).
    """
    from decord import VideoReader, cpu

    logger.info("Extracting up to %d frames from %s", max_frames, video_path)
    vr = VideoReader(video_path, ctx=cpu(0))
    total_frames = len(vr)
    indices = np.linspace(0, total_frames - 1, max_frames, dtype=int).tolist()
    frames = vr.get_batch(indices).asnumpy()

    base64_frames: List[str] = []
    for frame in frames:
        pil_img = Image.fromarray(frame)
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG")
        b64 = pybase64.b64encode(buf.getvalue()).decode("utf-8")
        base64_frames.append(b64)

    logger.info("Extracted %d frames", len(base64_frames))
    return base64_frames


def prepare_video_messages(
    video_path: str,
    prompt: str = "Please describe the video in detail.",
    max_frames: int = 32,
) -> List[Dict]:
    """Build an OpenAI-compatible messages array with video frames.

    Each extracted frame is included as a base64 ``image_url`` entry with
    ``modalities: "video"`` so the model treats them as sequential video frames.

    Args:
        video_path: Path to a local video file.
        prompt: The text question/instruction about the video.
        max_frames: Maximum number of frames to extract.

    Returns:
        A messages list suitable for ``client.chat.completions.create()``.
    """
    base64_frames = extract_video_frames(video_path, max_frames=max_frames)

    content: List[Dict] = []
    for b64 in base64_frames:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                "modalities": "video",
            }
        )
    content.append({"type": "text", "text": prompt})

    return [{"role": "user", "content": content}]
