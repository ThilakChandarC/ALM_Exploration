"""Audio benchmarks besides AudioMarathon (data.py), read from the Hugging Face Hub: MMAU and MMAU-Pro (split by
audio type), YODAS English / YODAS2-MCQA, AudioCaps and Clotho. Where each one sits in the study table
(task type x audio type) is defined in groups.py.

Only the samples that are used are downloaded (``n_per_benchmark``; "all" = the whole dataset): each source is streamed
in a shuffled order, the first usable rows are kept, and their audio plus an index.json are saved in
``<bench_root>/<task>/``. Later runs reuse that folder.

Each sample has a kind (see scoring.py): "mc" multiple choice, "open" short answer, "free" (captions / open-ended
answers, not scored) or "asr" (WER). Audio longer than 300 s is cut to its first 300 s by ``load_audio``; for
multi-clip questions (MMAU-Pro "multi") every clip is cut separately and all clips are put in the prompt, in order.
When a dataset has train / validation / test splits, the validation split is used.
"""

import hashlib
import io
import json
import os
import random
import re
import tarfile
import zipfile
from dataclasses import dataclass
from typing import Callable

from .data import LETTERS, Sample, Task, letter_of

MC_SUFFIX = "Answer with the option's letter from the given choices directly."
SHORT_SUFFIX = "Answer the question using a single word or phrase."
ASR_PROMPT = "Transcribe the speech in this audio. Reply with only the transcription."
MAX_TOKENS = {"mc": 16, "open": 32, "free": 256, "asr": 256}


# --------------------------------------------------------------------------- item builders (row -> item dict)
def options_block(options):
    return "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))


def mc(question, options, answer):
    letter = letter_of(answer, options)
    if len(options) < 2 or letter not in LETTERS[: len(options)]:
        return None  # answer not among the options: skip the row
    return {"kind": "mc", "options": list(options), "label": letter,
            "prompt": f"{question}\n{options_block(options)}\n{MC_SUFFIX}"}


def open_answer(question, answer):
    return {"kind": "open", "label": str(answer), "prompt": f"{question}\n{SHORT_SUFFIX}"}


def free(prompt, references):
    return {"kind": "free", "label": "free", "references": list(references), "prompt": prompt}


def asr(transcription):
    return {"kind": "asr", "label": "asr", "transcription": transcription, "prompt": ASR_PROMPT}


def strip_letter(text):
    return re.sub(r"^\([A-Z]\)\s*", "", text)  # "(A) Man" -> "Man"


# --------------------------------------------------------------------------- one function per dataset
def mmau(row):
    return mc(row["instruction"], [strip_letter(c) for c in row["choices"]], strip_letter(row["answer"]))


def mmau_pro(row):
    """Every MMAU-Pro question is kept: multiple choice when it has options containing the answer, otherwise an
    open-ended item (not scored automatically). Instruction-following items keep their constraints for later checks."""
    if row["category"] == "instruction following":
        # the instruction is spoken at the start of the audio; its text and constraints are stored as references
        return dict(free(row["question"], []), instruction_text=row["transcription"],
                    task_identifier=row["task_identifier"], constraint_kwargs=str(row["kwargs"]))
    return (mc(row["question"], row["choices"], row["answer"]) if row["choices"] else None) or \
        free(row["question"], [row["answer"]])


def yodas_mcq(row):
    """'<question>\\n(1) first option\\n(2) ...' with label '1'..'4' -> multiple choice with letters."""
    stem, *numbered = row["question"].split("\n(1)")
    if not numbered:
        return None
    stem = stem.replace("Provide only the choice number and the statement.", "").strip()
    options = [o.strip() for o in re.split(r"\n\(\d\)", "(1)" + numbered[0])]
    options[0] = re.sub(r"^\(1\)\s*", "", options[0])
    return mc(stem, options, LETTERS[int(row["label"]) - 1])


def mmau_part(keep):
    """MMAU question of the given part; keep(attributes) tells which audio type / source dataset it belongs to."""
    def to_item(row):
        return mmau(row) if keep(json.loads(row["other_attributes"])) else None
    return to_item


BENCHMARKS = {}


@dataclass
class Bench:
    sources: list  # (repo, config, split) tuples; the sample budget is split evenly over them
    to_item: Callable  # row -> item dict (see the builders above) or None to skip the row
    reader: str = "hf"  # "hf" = datasets streaming, "tar" = WebDataset shards, "mmau_pro" = remote zip, "yodas_en"
    max_new_tokens: int = 0  # 0 = by kind (MAX_TOKENS)
    buffer: int = 0  # streaming shuffle buffer in rows; 0 = 5 x the samples needed
    shuffle: bool = True  # False = read rows in stored order (Yodas: shuffling its ~1 GB files never returns a row)
    keep_row: Callable = None  # MMAU-Pro: which questions to read (checked before the audio is fetched)


def pro(*categories, sub_cat=None):
    """MMAU-Pro part: the questions of the given categories (and instruction-following sub-category)."""
    def keep(row):
        return row["category"] in categories and (sub_cat is None or row["sub-cat"] == sub_cat)
    return Bench([MMAU_PRO], mmau_pro, reader="mmau_pro", keep_row=keep)


MMAU_PRO = ("gamma-lab-umd/MMAU-Pro", None, "test")
MMAU = ("gamma-lab-umd/MMAU-test-mini", None, "test")
CAPTION = "Describe the sounds in this audio in one sentence."

BENCHMARKS.update({
    # MMAU split by its own metadata: audio type (task) and source dataset
    "mmau_speech": Bench([MMAU], mmau_part(lambda a: a["task"] == "speech" and a["dataset"] not in ("meld", "voxceleb"))),
    "mmau_meld": Bench([MMAU], mmau_part(lambda a: a["dataset"] == "meld")),
    "mmau_voxceleb": Bench([MMAU], mmau_part(lambda a: a["dataset"] == "voxceleb")),
    "mmau_music": Bench([MMAU], mmau_part(lambda a: a["task"] == "music")),
    "mmau_sound": Bench([MMAU], mmau_part(lambda a: a["task"] == "sound")),
    # MMAU-Pro: all 5,305 questions, split by their category (see groups.py)
    "mmau_pro_speech": pro("speech"),
    "mmau_pro_music": pro("music"),
    "mmau_pro_sound": pro("sound"),
    "mmau_pro_mixed": pro("sound_speech", "sound_music", "music_speech", "sound_music_speech"),
    "mmau_pro_voice_chat": pro("voice_chat"),
    "mmau_pro_spatial": pro("spatial_audio"),
    "mmau_pro_multi": pro("multi"),
    "mmau_pro_open": pro("open"),
    "mmau_pro_if_speech": pro("instruction following", sub_cat="speech"),
    "mmau_pro_if_music": pro("instruction following", sub_cat="music"),
    "mmau_pro_if_sound": pro("instruction following", sub_cat="sound"),
    # the longest version (10-minute passages); only the first 300 s are heard, like the longest AudioMarathon clips.
    # "5mins" and "2mins" versions also exist; there is no validation split
    "yodas_mcq": Bench([("yophis/yodas2-mcqa", "10mins", "test")], yodas_mcq, shuffle=False),
    "yodas_en": Bench([("espnet/long-yodas-segmented", None, "train")], lambda r: asr(r["text"]), reader="yodas_en"),
    # validation splits (preferred over test): AudioCaps 445 clips with 5 captions each, Clotho 1,045 clips
    "audiocaps": Bench([("OpenSound/AudioCaps", None, "validation")], lambda r: free(CAPTION, r["captions"]),
                       reader="audiocaps", max_new_tokens=64),
    "clotho": Bench([("ltuncay/chime-clotho", None, "validation")],
                    lambda r: free(CAPTION, r["metadata"]["targets"]["captions"]), reader="tar", max_new_tokens=64),
})


# --------------------------------------------------------------------------- readers (yield rows with "_audio" bytes)
def audio_bytes(row):
    """Audio of a streamed row as file bytes (Yodas stores a raw float array instead of an audio file)."""
    if "audio_array" in row:
        import numpy as np
        import soundfile

        buf = io.BytesIO()
        soundfile.write(buf, np.asarray(row["audio_array"], dtype="float32"), row["sampling_rate"], format="WAV",
                        subtype="PCM_16")
        return buf.getvalue()
    column = next(k for k, v in row.items() if isinstance(v, dict) and "bytes" in v)
    return row[column]["bytes"]


def read_hf(repo, config, split, n, seed, bench):
    from datasets import load_dataset

    ds = load_dataset(repo, config, split=split, streaming=True).decode(False)
    if bench.shuffle and n:  # with every sample used, the order does not matter
        ds = ds.shuffle(seed=seed, buffer_size=bench.buffer or 5 * n)
    for row in ds:
        yield dict(row, _audio=audio_bytes(row))


def read_tar(repo, split):
    """WebDataset shards read directly (the datasets library would need torchcodec for them)."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    for shard in sorted(fs.glob(f"datasets/{repo}/data/{split}/*.tar")):
        with fs.open(shard, "rb", block_size=2**22) as f, tarfile.open(fileobj=f, mode="r|*") as tar:
            parts = {}
            for member in tar:
                key, ext = member.name.rsplit(".", 1)
                parts.setdefault(key, {})[ext] = tar.extractfile(member).read()
                if {"wav", "json"} <= parts[key].keys():
                    item = parts.pop(key)
                    yield dict(json.loads(item["json"]), _audio=item["wav"])


def read_mmau_pro(seed, keep):
    """Questions from test.parquet; each clip is read on demand from the remote 47.5 GB data.zip (no full download).
    Questions accepted by keep(row) are read; multi-clip questions yield all their clips, in order, in "_audios"."""
    from datasets import load_dataset
    from huggingface_hub import HfFileSystem

    rows = [r for r in load_dataset("gamma-lab-umd/MMAU-Pro", split="test") if r["audio_path"] and keep(r)]
    random.Random(seed).shuffle(rows)
    archive = zipfile.ZipFile(HfFileSystem().open("datasets/gamma-lab-umd/MMAU-Pro/data.zip", "rb", block_size=2**20))
    members = {os.path.basename(m): m for m in archive.namelist()}
    for row in rows:
        names = [members.get(os.path.basename(p)) for p in row["audio_path"]]
        if all(names):
            yield dict(row, _audios=[archive.read(m) for m in names])


def read_audiocaps(repo, split):
    """AudioCaps stores one row per caption: the rows of a clip are merged into one sample with all its captions."""
    from datasets import load_dataset

    clips = {}
    for row in load_dataset(repo, split=split, streaming=True).decode(False):
        clip = clips.setdefault(row["youtube_id"], dict(row, captions=[], _audio=audio_bytes(row)))
        clip["captions"].append(row["caption"])
    yield from clips.values()


def read_yodas_en(repo, max_seconds=300, min_seconds=30):
    """YODAS English: consecutive utterances of one video (stored together, in order) are joined into clips of at most
    max_seconds, with the joined transcripts as reference. The dataset is sorted by language, so the shards that hold
    English are found by reading only the small footers of the files."""
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile
    from datasets import load_dataset
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    english = []
    for shard in sorted(fs.glob(f"datasets/{repo}/data/train-*.parquet")):
        with fs.open(shard, "rb") as f:  # only the small footer is read: it holds the min / max language per row group
            md = pq.ParquetFile(f).metadata
        column = md.schema.names.index("language")
        ranges = [md.row_group(g).column(column).statistics for g in range(md.num_row_groups)]
        if any(r is not None and r.min <= "en" <= r.max for r in ranges):
            english.append(f"hf://{shard}")
        elif english:
            break  # sorted by language: past the English shards
    ds = load_dataset("parquet", data_files=english, split="train", streaming=True).decode(False)

    def clip(video, parts):
        audio = np.concatenate([a for a, _ in parts])
        buf = io.BytesIO()
        soundfile.write(buf, audio, 16000, format="WAV", subtype="PCM_16")
        return {"text": " ".join(t.strip() for _, t in parts), "video_id": video, "_audio": buf.getvalue()}

    video, parts, seconds = None, [], 0.0
    for row in ds:
        if row["language"] != "en":
            continue
        audio, rate = soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if row["video_id"] != video or seconds + len(audio) / rate > max_seconds:
            if seconds >= min_seconds:
                yield clip(video, parts)
            video, parts, seconds = row["video_id"], [], 0.0
        parts.append((audio, row["text"]))
        seconds += len(audio) / rate
    if seconds >= min_seconds:
        yield clip(video, parts)


def read_rows(bench, source, n, seed):
    repo, config, split = source
    if bench.reader == "tar":
        return read_tar(repo, split)
    if bench.reader == "mmau_pro":
        return read_mmau_pro(seed, bench.keep_row)
    if bench.reader == "yodas_en":
        return read_yodas_en(repo)
    if bench.reader == "audiocaps":
        return read_audiocaps(repo, split)
    return read_hf(repo, config, split, n, seed, bench)


# --------------------------------------------------------------------------- collecting and caching
def audio_extension(data):
    return {b"RIFF": "wav", b"fLaC": "flac", b"OggS": "ogg"}.get(data[:4], "mp3")


def collect(task, cfg, n):
    """Download the samples of a benchmark. n = 0 means every sample."""
    bench = BENCHMARKS[task]
    folder = os.path.join(cfg["bench_root"], task)
    os.makedirs(folder, exist_ok=True)
    per_source = -(-n // len(bench.sources)) if n else 0  # ceil; 0 = no limit
    items = []
    for source in bench.sources:
        taken = 0
        for row in read_rows(bench, source, per_source, cfg["seed"]):
            item = bench.to_item(row)
            if item is None:
                continue
            clips = row.get("_audios") or [row["_audio"]]  # several clips for MMAU-Pro multi-clip questions
            text = json.dumps(item, sort_keys=True, default=str).encode()
            item["id"] = f"{task}_{hashlib.sha1(b''.join(clips) + text).hexdigest()[:12]}"
            item["audio_paths"] = []
            for i, data in enumerate(clips):
                suffix = f"_{i}" if len(clips) > 1 else ""
                path = os.path.join(folder, f"{item['id']}{suffix}.{audio_extension(data)}")
                with open(path, "wb") as f:
                    f.write(data)
                item["audio_paths"].append(path)
            item["audio_path"] = item["audio_paths"][0]
            item["source"] = "/".join(p for p in source if p)
            items.append(item)
            taken += 1
            if n and (taken >= per_source or len(items) >= n):
                break
    return items[:n] if n else items


def load_benchmark(task, cfg):
    """Samples of one benchmark task, cached in bench_root/task. The number of samples is the smaller of n_per_task
    and n_per_benchmark; 0 / "all" for both means every sample the dataset offers."""
    limits = [c for c in (cfg["n_per_task"], cfg["n_per_benchmark"]) if c]
    n = min(limits) if limits else 0
    index = os.path.join(cfg["bench_root"], task, "index.json")
    cached = json.load(open(index, encoding="utf-8")) if os.path.exists(index) else {"n": -1, "items": []}
    if cached["n"] == 0 or (n and cached["n"] >= n):  # the cache holds every sample, or at least n
        items = cached["items"][:n] if n else cached["items"]
    else:
        print(f"[{task}] downloading {n or 'all'} samples ...")
        items = collect(task, cfg, n)
        with open(index, "w", encoding="utf-8") as f:
            json.dump({"n": n, "items": items}, f, ensure_ascii=False, indent=1)
    default_tokens = BENCHMARKS[task].max_new_tokens
    return [Sample(task, it["id"], it["label"],
                   dict(it, options=it.get("options", []), audio_paths=it.get("audio_paths", [it["audio_path"]]),
                        max_new_tokens=default_tokens or MAX_TOKENS[it["kind"]]),
                   it["audio_path"])
            for it in items]


BENCH_TASKS = {name: Task(lambda cfg, name=name: load_benchmark(name, cfg), lambda s: s.meta["prompt"],
                          max(MAX_TOKENS.values()))
               for name in BENCHMARKS}
