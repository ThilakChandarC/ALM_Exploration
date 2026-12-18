"""Load the Qwen2.5-Omni Thinker (the text-generating part) so it fits an 11 GB GPU."""

import torch

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def load_thinker(model_id, dtype="float16", device="cuda", modality="audio"):
    """Returns (thinker, processor, attention modules of the 36 decoder layers)."""
    from transformers import AutoConfig, Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    config = AutoConfig.from_pretrained(model_id)
    config.enable_audio_output = False  # skip the Talker / Token2Wav (speech output)
    thinker = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        model_id, config=config, dtype=DTYPES[dtype], attn_implementation="sdpa").thinker

    # Drop the encoder of the modality we do not use (it lives on thinker.model in transformers 5, thinker in 4.x).
    unused = "visual" if modality == "audio" else "audio_tower"
    for owner in (thinker, getattr(thinker, "model", None)):
        if getattr(owner, unused, None) is not None:
            setattr(owner, unused, None)

    thinker.to(device).eval()
    # Greedy decoding only needs the logits of the last position; computing them for the whole prompt costs ~2 GB.
    thinker.lm_head.register_forward_pre_hook(lambda module, args: (args[0][:, -1:, :],))

    attn_modules = sorted(
        (m for m in thinker.modules() if type(m).__name__ == "Qwen2_5OmniAttention"), key=lambda m: m.layer_idx)
    return thinker, Qwen2_5OmniProcessor.from_pretrained(model_id), attn_modules
