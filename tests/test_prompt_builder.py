"""Tests for the PromptBuilder utility."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.api.prompt_builder import PromptBuilder


def test_engine_prompt_single_image():
    builder = PromptBuilder(image_token="<image>")
    prompt = builder.engine_prompt("Describe this image.")
    assert "<image>" in prompt
    assert "Describe this image." in prompt


def test_engine_prompt_multiple_images():
    builder = PromptBuilder(image_token="<image>")
    prompt = builder.engine_prompt("Compare these images.", num_images=3)
    assert prompt.count("<image>") == 3


def test_openai_single_image():
    messages = PromptBuilder.openai_single_image(
        image_url="https://example.com/img.jpg",
        text="What is this?",
    )
    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    content = messages[0]["content"]
    assert len(content) == 2
    assert content[0]["type"] == "image_url"
    assert content[0]["image_url"]["url"] == "https://example.com/img.jpg"
    assert content[1]["type"] == "text"
    assert content[1]["text"] == "What is this?"


def test_openai_multi_image():
    urls = ["https://example.com/a.jpg", "https://example.com/b.jpg"]
    messages = PromptBuilder.openai_multi_image(urls, "Describe both.")
    content = messages[0]["content"]
    # 2 images + 1 text = 3 items
    assert len(content) == 3
    assert content[0]["modalities"] == "multi-images"
    assert content[2]["text"] == "Describe both."


if __name__ == "__main__":
    test_engine_prompt_single_image()
    test_engine_prompt_multiple_images()
    test_openai_single_image()
    test_openai_multi_image()
    print("All tests passed.")
