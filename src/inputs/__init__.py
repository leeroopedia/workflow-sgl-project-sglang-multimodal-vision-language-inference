"""Visual input preparation: images, video frames, base64 encoding."""

from src.inputs.image_inputs import load_image_as_base64, prepare_image_data
from src.inputs.video_inputs import extract_video_frames, prepare_video_messages

__all__ = [
    "load_image_as_base64",
    "prepare_image_data",
    "extract_video_frames",
    "prepare_video_messages",
]
