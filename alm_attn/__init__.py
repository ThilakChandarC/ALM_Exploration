"""FastV-style attention analysis for Qwen2.5-Omni on audio (AudioMarathon) and images (FastV datasets).

Every prompt position gets one of five token types. Type 1 is the "media" type: audio tokens in audio runs,
image tokens in vision runs.
"""

SYS, MEDIA, MEDIA_SPECIAL, INSTR, OUT = range(5)
NUM_TYPES = 5
TYPE_NAMES = {
    "audio": ("system", "audio", "audio_special", "instruction", "output"),
    "vision": ("system", "image", "image_special", "instruction", "output"),
}
