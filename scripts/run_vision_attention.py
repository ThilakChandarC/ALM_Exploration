"""Run Qwen2.5-Omni on the FastV vision datasets and record the attention of every decoder layer and head.

Same probe, metrics and output format as the audio run, so scripts/aggregate.py and scripts/plot.py work on both.

    python scripts/run_vision_attention.py                                # settings from configs/vision.yaml
    python scripts/run_vision_attention.py --tasks aokvqa --n-per-task 2  # quick test
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from alm_attn.runner import parse_args, run_experiment  # noqa: E402
from alm_attn.vision_data import VISION_TASKS, build_messages, resize_to_tokens  # noqa: E402

cfg = parse_args(VISION_TASKS, "configs/vision.yaml",
                 [("--image-tokens", dict(type=int, help="LLM tokens per image (default from the config)"))])


def prepare(sample, processor):
    images = [resize_to_tokens(im, cfg["image_tokens"]) for im in sample.image_fn()]
    messages = build_messages(sample, images)
    prompt_images = [part["image"] for part in messages[1]["content"] if part["type"] == "image"]
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=text, images=prompt_images, return_tensors="pt")
    extra = {"image_sizes": [list(im.size) for im in prompt_images]}
    if "references" in sample.meta:
        extra["references"] = sample.meta["references"]
    return inputs, extra


run_experiment(cfg, "vision", VISION_TASKS, lambda task: VISION_TASKS[task].loader(cfg), prepare)
