"""Vision datasets used in the FastV attention analysis (Chen et al., ECCV 2024, Sec. 3.2):
Flickr30K (captioning), A-OKVQA (VQA), MMMU (multimodal reasoning) and PCA-Bench (embodied decisions).

They are downloaded from the Hugging Face Hub into ``data_root`` (a datasets cache) on first use. Prompts follow
the usual LLaVA / lmms-eval formats; PCA-Bench uses its official ``question_prompt``. Each image is resized to about
``image_tokens`` LLM tokens (576 = LLaVA-1.5 in FastV; one token = 28 x 28 pixels).
"""

import ast
import math
import re

from .data import LETTERS, QWEN_SYSTEM, Sample, Task

HF_IDS = {
    "flickr30k": "lmms-lab-encoder/flickr30k",  # formerly lmms-lab/flickr30k
    "aokvqa": "HuggingFaceM4/A-OKVQA",
    "mmmu": "lmms-lab-encoder/MMMU",  # formerly lmms-lab/MMMU
    "pcabench": "PCA-Bench/PCA-Bench-V1",
}
MC_SUFFIX = "Answer with the option's letter from the given choices directly."


def hf_dataset(cfg, task, **kwargs):
    from datasets import load_dataset

    return load_dataset(HF_IDS[task], cache_dir=cfg["data_root"], **kwargs)


def options_block(options):
    return "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))


# --------------------------------------------------------------------------- loaders (cfg -> list of Samples)
def load_flickr30k(cfg):
    shards = str(cfg.get("flickr30k_shards", 1))  # the test split has 9 parquet shards of ~3.5k images
    files = None if shards == "all" else {"test": [f"data/test-{i:05d}-of-00009.parquet" for i in range(int(shards))]}
    ds = hf_dataset(cfg, "flickr30k", split="test", data_files=files)
    return [Sample("flickr30k", f"flickr_{name}", "caption", {"references": list(refs), "options": [], "kind": "free"},
                   image_fn=lambda i=i: [ds[i]["image"]])
            for i, (name, refs) in enumerate(zip(ds["filename"], ds["caption"]))]


def load_aokvqa(cfg):
    ds = hf_dataset(cfg, "aokvqa", split="validation")
    return [Sample("aokvqa", f"aokvqa_{qid}", LETTERS[int(ans)], {"question": q, "options": list(choices), "kind": "mc"},
                   image_fn=lambda i=i: [ds[i]["image"]])
            for i, (qid, q, choices, ans) in enumerate(
                zip(ds["question_id"], ds["question"], ds["choices"], ds["correct_choice_idx"]))]


def load_mmmu(cfg):
    from datasets import Image

    ds = hf_dataset(cfg, "mmmu", split="validation")
    raw = ds
    for number in range(1, 8):
        raw = raw.cast_column(f"image_{number}", Image(decode=False))
    image_columns = [raw[f"image_{number}"] for number in range(1, 8)]
    samples = []
    for i, (qid, q, opts, ans, qtype) in enumerate(
            zip(ds["id"], ds["question"], ds["options"], ds["answer"], ds["question_type"])):
        options = ast.literal_eval(opts) if qtype == "multiple-choice" and opts else []
        references = [int(n) for n in re.findall(r"<image (\d+)>", "\n".join([q] + options))]
        image_numbers = sorted(set(references)) if references else [1]
        if any(n < 1 or n > len(image_columns) or image_columns[n - 1][i] is None for n in image_numbers):
            raise ValueError(f"MMMU sample {qid} references a missing image")
        interleave = len(references) > 1 or any(re.search(r"<image \d+>", option) for option in options)

        def load_images(i=i, image_numbers=image_numbers):
            row = ds[i]
            return [row[f"image_{number}"] for number in image_numbers]

        samples.append(Sample("mmmu", qid, ans, {"question": q, "options": options, "kind": "mc" if options else "open",
                                                 "image_numbers": image_numbers, "interleave_images": interleave},
                              image_fn=load_images))
    return samples


def load_pcabench(cfg):
    samples = []
    for domain in ("Autonomous Driving", "Domestic Robot", "Open-World Game"):
        ds = hf_dataset(cfg, "pcabench", name=domain, split="test_open")  # test_closed hides the answers
        for i, (prompt, actions, ans) in enumerate(zip(ds["question_prompt"], ds["actions"], ds["answer_index"])):
            if int(ans) >= 0:
                samples.append(Sample("pcabench", f"pca_{domain.replace(' ', '_')}_{i}", LETTERS[int(ans)],
                                      {"question_prompt": prompt, "options": list(actions), "domain": domain, "kind": "mc"},
                                      image_fn=lambda ds=ds, i=i: [ds[i]["image"]]))
    return samples


# --------------------------------------------------------------------------- prompts
def prompt_mmmu(s):
    q = s.meta["question"]
    if not s.meta["interleave_images"]:
        q = re.sub(r"\s*<image \d+>\s*", " ", q).strip()
    if s.meta["options"]:
        return f"{q}\n{options_block(s.meta['options'])}\n\n{MC_SUFFIX}"
    return f"{q}\n\nAnswer the question using a single word or phrase."


VISION_TASKS = {
    "flickr30k": Task(load_flickr30k, lambda s: "Provide a one-sentence caption for the provided image.", 64),
    "aokvqa": Task(load_aokvqa, lambda s: f"{s.meta['question']}\n{options_block(s.meta['options'])}\n{MC_SUFFIX}", 16),
    "mmmu": Task(load_mmmu, prompt_mmmu, 32),
    "pcabench": Task(load_pcabench, lambda s: s.meta["question_prompt"], 512),  # the prompt asks for reasoning first
}


def resize_to_tokens(img, n_tokens, unit=28):
    """Resize (keeping the aspect ratio) to about n_tokens LLM tokens; sides are multiples of 28 px
    (14 px patches merged 2 x 2), so the processor does not resize it again."""
    img = img.convert("RGB")
    w, h = img.size
    scale = math.sqrt(n_tokens * unit * unit / (w * h))
    return img.resize((max(unit, round(w * scale / unit) * unit), max(unit, round(h * scale / unit) * unit)),
                      resample=3)  # 3 = bicubic


def build_messages(sample, images):
    text = VISION_TASKS[sample.task].prompt(sample)
    if sample.task == "mmmu" and sample.meta["interleave_images"]:
        image_by_number = dict(zip(sample.meta["image_numbers"], images))
        matches = list(re.finditer(r"<image (\d+)>", text))
        referenced = {int(match.group(1)) for match in matches}
        missing = referenced - image_by_number.keys()
        if missing:
            raise ValueError(f"MMMU sample {sample.id} references missing images: {sorted(missing)}")
        content = [{"type": "image", "image": image_by_number[n]} for n in image_by_number if n not in referenced]
        start = 0
        for match in matches:
            if match.start() > start:
                content.append({"type": "text", "text": text[start:match.start()]})
            content.append({"type": "image", "image": image_by_number[int(match.group(1))]})
            start = match.end()
        if start < len(text):
            content.append({"type": "text", "text": text[start:]})
    else:
        content = [{"type": "image", "image": im} for im in images]
        content.append({"type": "text", "text": text})
    return [
        {"role": "system", "content": [{"type": "text", "text": QWEN_SYSTEM}]},
        {"role": "user", "content": content},
    ]
