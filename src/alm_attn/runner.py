"""The experiment loop shared by the audio and vision scripts.

For every sample: build the prompt -> label each prompt position with its token type -> greedy generation with
the attention probe switched on -> score the answer -> save ``<out_dir>/<task>/<id>.npz`` and add one line to
``<out_dir>/<task>/responses.jsonl``. Samples whose .npz already exists are skipped, so a run can be resumed.
"""

import argparse
import json
import os
import re
import time

import numpy as np
import torch
import yaml
from tqdm import tqdm

from . import TYPE_NAMES
from .data import select_samples
from .groups import group_of
from .model import DTYPES, load_thinker
from .probe import AttentionProbe
from .scoring import score
from .token_types import segment_prompt

MEDIA_TOKENS = {"audio": ("<|AUDIO|>", "<|audio_bos|>", "<|audio_eos|>"),
                "vision": ("<|IMAGE|>", "<|vision_bos|>", "<|vision_eos|>")}


def parse_args(task_names, default_config, extra_args=()):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="usrhomes/s1521/s1521/src/configs/default.yaml")
    ap.add_argument("--tasks", help="comma separated subset of: " + ",".join(task_names))
    ap.add_argument("--n-per-task", help="number of samples per task, or 'all'")
    ap.add_argument("--data-root", help="AudioMarathon folder")
    ap.add_argument("--bench-root", help="cache folder of the other benchmarks (streamed from the Hugging Face Hub)")
    ap.add_argument("--n-per-benchmark", help="samples streamed per benchmark (max)")
    ap.add_argument("--out-dir")
    ap.add_argument("--model-id")
    ap.add_argument("--dtype", choices=list(DTYPES))
    ap.add_argument("--device")
    ap.add_argument("--no-prefill-blocks", action="store_true", help="skip the prefill type x type matrices")
    ap.add_argument("--overwrite", action="store_true", help="re-run samples that already have results")
    for name, kwargs in extra_args:
        ap.add_argument(name, **kwargs)
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key, value in vars(args).items():  # command-line values override the config
        if value is not None and key not in ("config", "tasks"):
            cfg[key] = value
    if args.tasks:
        cfg["tasks"] = args.tasks.split(",")
    unknown = set(cfg["tasks"]) - set(task_names)
    if unknown:
        raise SystemExit(f"Unknown tasks: {sorted(unknown)}")
    n = str(cfg["n_per_task"]).lower()
    cfg["n_per_task"] = 0 if n in ("all", "0", "none") else int(n)  # 0 = every sample
    nb = str(cfg.get("n_per_benchmark", "all")).lower()
    cfg["n_per_benchmark"] = 0 if nb in ("all", "0", "none") else int(nb)
    return cfg


def run_experiment(cfg, modality, tasks, load_samples, prepare):
    """tasks: {name: Task}; load_samples(task) -> samples; prepare(sample, processor) -> (model inputs, extra info)."""
    device, type_names = cfg["device"], TYPE_NAMES[modality]
    torch.manual_seed(cfg["seed"])

    print(f"Loading {cfg['model_id']} ({cfg['dtype']}, {modality}) ...")
    thinker, processor, attn_modules = load_thinker(cfg["model_id"], cfg["dtype"], device, modality)
    tok = processor.tokenizer
    media_ids = [tok.convert_tokens_to_ids(t) for t in ("<|im_start|>",) + MEDIA_TOKENS[modality]]
    print(f"Decoder layers: {len(attn_modules)}, heads: {attn_modules[0].config.num_attention_heads}")
    if device.startswith("cuda"):
        print(f"GPU memory after load: {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

    probe = AttentionProbe(attn_modules, cfg["probe"]["n_bins"], not cfg["no_prefill_blocks"] and
                           cfg["probe"]["prefill_blocks"], cfg["probe"]["query_chunk"])
    probe.install()

    for task in cfg["tasks"]:
        samples = load_samples(task)
        if not samples:
            print(f"\n[{task}] no samples found; skipping")
            continue
        chosen = select_samples(samples, cfg["n_per_task"], cfg["seed"])
        task_type, audio_type = group_of(task)
        print(f"\n[{task}] ({task_type} / {audio_type}) {len(samples)} samples available, running {len(chosen)}")
        task_dir = os.path.join(cfg["out_dir"], task_type, audio_type, task)
        os.makedirs(task_dir, exist_ok=True)

        for s in tqdm(chosen, desc=task):
            npz_path = os.path.join(task_dir, re.sub(r"[^A-Za-z0-9_.-]+", "_", s.id) + ".npz")
            if os.path.exists(npz_path) and not cfg["overwrite"]:
                continue
            start = time.time()
            inputs, extra = prepare(s, processor)
            inputs = inputs.to(device)
            for k, v in inputs.items():  # audio features / pixels in the model's dtype
                if v.is_floating_point():
                    inputs[k] = v.to(DTYPES[cfg["dtype"]])
            prompt_ids = inputs["input_ids"][0].cpu().numpy()
            prompt_types = segment_prompt(prompt_ids, *media_ids)
            max_new = s.meta.get("max_new_tokens", tasks[task].max_new_tokens)

            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            probe.begin(prompt_types, max_new)
            try:
                with torch.inference_mode():
                    out = thinker.generate(**inputs, max_new_tokens=max_new, do_sample=False)
            except torch.cuda.OutOfMemoryError:
                probe.active = False
                torch.cuda.empty_cache()
                print(f"Out of GPU memory on {s.id} ({len(prompt_ids)} prompt tokens); skipped")
                continue
            rec = probe.finish()

            generated = out[0, len(prompt_ids):].cpu().numpy()
            response = processor.batch_decode([generated.tolist()], skip_special_tokens=True,
                                              clean_up_tokenization_spaces=False)[0]
            if rec["nonfinite"]:
                print(f"Warning: {s.id}: attention contains inf/NaN (fp16 overflow?)")
            info = {
                "id": s.id, "task": task, "task_type": task_type, "audio_type": audio_type, "modality": modality,
                "label": s.label, **extra,
                "prompt_len": len(prompt_ids), "type_names": list(type_names),
                "type_counts": dict(zip(type_names, np.bincount(prompt_types, minlength=5).tolist())),
                "n_generated": len(generated), "response": response, **score(s, response),
                "nonfinite": rec.pop("nonfinite"), "seconds": round(time.time() - start, 2),
                "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.startswith("cuda") else None,
            }
            np.savez_compressed(npz_path, prompt_types=prompt_types, generated_ids=generated, info=json.dumps(info), **rec)
            with open(os.path.join(task_dir, "responses.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(info, ensure_ascii=False) + "\n")
