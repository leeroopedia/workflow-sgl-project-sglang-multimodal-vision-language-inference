#!/usr/bin/env python3
"""
Offline VLM inference using the SGLang Engine API.

Loads a vision-language model directly and runs inference without an HTTP server.
Suitable for batch processing and scripting.

Usage:
    python scripts/run_offline_vlm.py --model-path Qwen/Qwen2-VL-7B-Instruct
    python scripts/run_offline_vlm.py --model-path Qwen/Qwen2-VL-7B-Instruct --image-url https://example.com/photo.jpg
    python scripts/run_offline_vlm.py --help
"""

import argparse
import dataclasses
import logging
import sys
from pathlib import Path

# Allow imports from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sglang as sgl
from sglang.srt.parser.conversation import chat_templates
from sglang.srt.server_args import ServerArgs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_IMAGE_URL = (
    "https://github.com/sgl-project/sglang/blob/main/examples/assets/example_image.png?raw=true"
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ServerArgs.add_cli_args(parser)
    parser.add_argument(
        "--image-url",
        type=str,
        default=DEFAULT_IMAGE_URL,
        help="URL of the image to analyze (default: SGLang example image)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="What's in this image?",
        help="Text prompt for the VLM (default: 'What's in this image?')",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Maximum number of tokens to generate (default: 256)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7)",
    )
    args = parser.parse_args()

    server_args = ServerArgs.from_cli_args(args)

    # Step 1: Load the VLM
    logger.info("Loading VLM: %s", server_args.model_path)
    engine = sgl.Engine(**dataclasses.asdict(server_args))

    # Step 2: Get the image token for this model's chat template
    conv = chat_templates[server_args.chat_template].copy()
    image_token = conv.image_token

    # Step 3: Construct the multimodal prompt
    prompt = f"{args.prompt}\n{image_token}"

    sampling_params = {
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
    }

    # Step 4: Execute inference
    logger.info("Running inference with image: %s", args.image_url)
    output = engine.generate(
        prompt=prompt,
        image_data=args.image_url,
        sampling_params=sampling_params,
    )

    # Step 5: Process results
    print("\n" + "=" * 60)
    print(f"Model: {server_args.model_path}")
    print(f"Prompt: {args.prompt}")
    print(f"Image: {args.image_url}")
    print("-" * 60)
    print(f"Response: {output['text']}")
    print("=" * 60)

    engine.shutdown()
    logger.info("Done")


# The __main__ guard is required because SGLang uses 'spawn' to create
# subprocesses. Without it, each subprocess re-executes the module and
# enters an infinite loop of engine creation.
if __name__ == "__main__":
    main()
