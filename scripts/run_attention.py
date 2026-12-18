"""Run Qwen2.5-Omni on the audio datasets and record the attention of every decoder layer and head by token type.

AudioMarathon is read from data_root; the other datasets (MMAU, MMAU-Pro, YODAS, AudioCaps, Clotho) are streamed from
the Hugging Face Hub into bench_root. Which datasets run, and where their results go, is set in configs/default.yaml
and src/alm_attn/groups.py.

    python scripts/run_attention.py                                  # settings from configs/default.yaml
    python scripts/run_attention.py --tasks had --n-per-task 2       # quick test
    python scripts/run_attention.py --tasks mmau_pro_multi,clotho    # a few datasets
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from alm_attn.benchmarks import BENCH_TASKS  # noqa: E402
from alm_attn.data import TASKS as AUDIOMARATHON  # noqa: E402
from alm_attn.data import build_messages, load_audio  # noqa: E402
from alm_attn.runner import parse_args, run_experiment  # noqa: E402

TASKS = {**AUDIOMARATHON, **BENCH_TASKS}
cfg = parse_args(TASKS, "configs/default.yaml")
if set(cfg["tasks"]) & set(AUDIOMARATHON) and not os.path.isdir(cfg["data_root"]):
    raise SystemExit(f"data_root (AudioMarathon) does not exist: {os.path.abspath(cfg['data_root'])}")


def load_samples(task):
    return TASKS[task].loader(cfg["data_root"] if task in AUDIOMARATHON else cfg)


def prepare(sample, processor):
    paths = sample.meta.get("audio_paths") or [sample.audio_path]  # several clips for multi-clip questions
    audios = [load_audio(p) for p in paths]
    messages = build_messages(TASKS[sample.task], sample, paths)
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=text, audio=audios, return_tensors="pt")
    extra = {"audio_path": sample.audio_path, "audio_seconds": sum(len(a) for a in audios) / 16000,
             "n_clips": len(audios)}
    for key in ("source", "references", "transcription", "spoken_text", "instruction_text", "task_identifier",
                "constraint_kwargs", "generated_question", "split"):
        if key in sample.meta:
            extra[key] = sample.meta[key]
    return inputs, extra


run_experiment(cfg, "audio", TASKS, load_samples, prepare)
