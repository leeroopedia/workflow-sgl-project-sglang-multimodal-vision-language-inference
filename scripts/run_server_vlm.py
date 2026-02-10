#!/usr/bin/env python3
"""
Online VLM inference using the OpenAI-compatible API.

Connects to a running SGLang server and sends image/video queries
through the OpenAI chat completions endpoint.

Prerequisites:
    Start the server first:
        python -m sglang.launch_server --model-path Qwen/Qwen2-VL-7B-Instruct --port 30000

Usage:
    python scripts/run_server_vlm.py
    python scripts/run_server_vlm.py --port 30000 --image-url https://example.com/photo.jpg
    python scripts/run_server_vlm.py --video-url https://example.com/video.mp4
    python scripts/run_server_vlm.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.openai_inference import OpenAIInference
from src.inputs.video_inputs import download_video, prepare_video_messages

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_IMAGE_URL = (
    "https://raw.githubusercontent.com/sgl-project/sglang/main/assets/logo.png"
)


def run_image_test(client: OpenAIInference, image_url: str, stream: bool) -> None:
    """Run a single-image query."""
    print("\n" + "=" * 60)
    print("Single Image Query")
    print("=" * 60)

    response = client.image_query(
        image_url=image_url,
        prompt="Please describe this image in detail.",
        stream=stream,
    )
    if not stream:
        print(response)


def run_multi_image_test(client: OpenAIInference, stream: bool) -> None:
    """Run a multi-image query."""
    print("\n" + "=" * 60)
    print("Multi-Image Query")
    print("=" * 60)

    image_urls = [
        "https://raw.githubusercontent.com/sgl-project/sglang/main/assets/logo.png",
        "https://raw.githubusercontent.com/sgl-project/sglang/main/examples/assets/example_image.png",
    ]

    response = client.multi_image_query(
        image_urls=image_urls,
        prompt="I have shown you two images. Please describe both images.",
        stream=stream,
    )
    if not stream:
        print(response)


def run_video_test(client: OpenAIInference, video_url: str, stream: bool) -> None:
    """Run a video query."""
    print("\n" + "=" * 60)
    print("Video Query")
    print("=" * 60)

    video_path = download_video(video_url)
    messages = prepare_video_messages(video_path, prompt="Please describe this video in detail.")
    response = client.video_query(messages=messages, stream=stream)
    if not stream:
        print(response)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--host", type=str, default="127.0.0.1",
        help="SGLang server host (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port", type=int, default=30000,
        help="SGLang server port (default: 30000)",
    )
    parser.add_argument(
        "--image-url", type=str, default=DEFAULT_IMAGE_URL,
        help="Image URL for single-image test",
    )
    parser.add_argument(
        "--video-url", type=str, default=None,
        help="Video URL for video test (skipped if not provided)",
    )
    parser.add_argument(
        "--stream", action="store_true",
        help="Enable streaming responses",
    )
    parser.add_argument(
        "--skip-multi-image", action="store_true",
        help="Skip the multi-image test",
    )
    args = parser.parse_args()

    base_url = f"http://{args.host}:{args.port}/v1"
    client = OpenAIInference(base_url=base_url)

    # Single image test
    run_image_test(client, args.image_url, args.stream)

    # Multi-image test
    if not args.skip_multi_image:
        run_multi_image_test(client, args.stream)

    # Video test (optional)
    if args.video_url:
        run_video_test(client, args.video_url, args.stream)

    logger.info("All tests complete")


if __name__ == "__main__":
    main()
