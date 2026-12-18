"""Label every prompt position of a Qwen2.5-Omni chat prompt with its token type.

    <|im_start|>system\n ... <|im_end|>\n                       -> system
    <|im_start|>user\n                                          -> instruction
    <|audio_bos|> / <|vision_bos|>                              -> media_special
    <|AUDIO|> x N  /  <|IMAGE|> x N                             -> media
    <|audio_eos|> / <|vision_eos|>                              -> media_special
    {instruction text}<|im_end|>\n<|im_start|>assistant\n       -> instruction
Generated tokens are "output" (handled by the probe).
"""

import numpy as np

from . import INSTR, MEDIA, MEDIA_SPECIAL, SYS


def segment_prompt(input_ids, im_start_id, media_token_id, media_bos_id, media_eos_id):
    ids = np.asarray(input_ids).reshape(-1)
    types = np.full(len(ids), INSTR)
    im_starts = np.flatnonzero(ids == im_start_id)
    if len(im_starts) >= 2:
        types[: im_starts[1]] = SYS  # everything before the user turn is the system turn
    types[ids == media_token_id] = MEDIA
    types[(ids == media_bos_id) | (ids == media_eos_id)] = MEDIA_SPECIAL
    if not (types == MEDIA).any():
        raise ValueError("Prompt contains no audio/image tokens.")
    return types
