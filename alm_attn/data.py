"""AudioMarathon tasks: data loading and the official Qwen2.5-Omni prompts.

Prompts and max_new_tokens follow the official AudioMarathon evaluation scripts for Qwen2.5-Omni
(github.com/DabDans/AudioMarathon, src/Qwen_2.5_Omni/Others/*.py). Paths follow the Hugging Face dataset layout
(huggingface.co/datasets/Hezep/AudioMarathon) below ``data_root``.

Every sample has ``meta["kind"]`` (how the answer is scored: "mc" multiple choice, "open" short answer, "free" not
scored, "asr" WER), ``meta["options"]`` (answer choices; empty if not multiple choice) and ``label`` (the correct
option letter for multiple choice).
"""

import glob
import json
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

QWEN_SYSTEM = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving "
               "auditory and visual inputs, as well as generating text and speech.")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass
class Sample:
    task: str
    id: str
    label: str  # correct option letter ("asr" / "caption" for open tasks); also used for balanced sampling
    meta: dict
    audio_path: str = ""
    image_fn: Callable = None  # vision samples: loads the PIL images lazily


@dataclass
class Task:
    loader: Callable  # data_root (AudioMarathon) or config (other datasets) -> list of Samples
    prompt: Callable  # Sample -> user text ("" = audio only)
    max_new_tokens: int
    instruction: str = ""  # task description placed before the prompt in the user turn
    system: str = QWEN_SYSTEM


# --------------------------------------------------------------------------- loaders
def letter_of(answer, options):
    """Correct option letter from an answer that is either a letter or the option text."""
    answer = str(answer).strip()
    if len(answer) == 1 and answer.upper() in LETTERS[: len(options)]:
        return answer.upper()
    lowered = [str(o).strip().lower() for o in options]
    return LETTERS[lowered.index(answer.lower())] if answer.lower() in lowered else answer


def load_json_task(task, meta_file, audio_dirs, path_key="path", keep=None, id_key=None):
    """Generic loader for the JSON-based tasks: one sample per item whose audio file exists."""
    if not os.path.exists(meta_file):
        print(f"[{task}] metadata not found: {meta_file}")
        return []
    with open(meta_file, encoding="utf-8") as f:
        items = json.load(f)
    if isinstance(items, dict):  # DESED stores {"tasks": [...]}
        items = items["tasks"]
    samples = []
    for i, item in enumerate(items):
        paths = [os.path.join(d, str(item.get(path_key, ""))) for d in audio_dirs]
        path = next((p for p in paths if item.get(path_key) and os.path.isfile(p)), None)
        if path is None or (keep and not keep(item)):
            continue
        if "options" in item:  # RACE
            options = item["options"]
        elif isinstance(item.get("choices"), dict):  # DESED
            options = [item["choices"].get(k, "") for k in "ABCD"]
        else:
            options = [item[f"choice_{c}"] for c in "abcde" if f"choice_{c}" in item]
        answer = item.get("answer_gt", item.get("answer", ""))
        sample_id = f"{task}_{item.get(id_key, i) if id_key else i}"
        samples.append(Sample(task, sample_id, letter_of(answer, options), dict(item, options=options, kind="mc"), path))
    return samples


def load_librispeech(root):
    """LibriSpeech-long: every split found (dev-clean, dev-other, test-clean, test-other)."""
    samples = []
    for flac in sorted(glob.glob(os.path.join(root, "librispeech-long", "*", "*", "*", "*.flac"))):
        folder, name = os.path.dirname(flac), os.path.splitext(os.path.basename(flac))[0]
        split = os.path.relpath(flac, os.path.join(root, "librispeech-long")).split(os.sep)[0]
        own_txt = os.path.join(folder, name + ".txt")
        if os.path.exists(own_txt):
            text = open(own_txt, encoding="utf-8").read().strip()
        else:  # "<speaker>-<chapter>.trans.txt" with one "<name> <transcript>" line per file
            lines = [line for t in glob.glob(os.path.join(folder, "*.trans.txt")) for line in open(t, encoding="utf-8")]
            text = next((line.split(" ", 1)[1].strip() for line in lines if line.startswith(name)), None)
        if text:
            meta = {"transcription": text, "options": [], "kind": "asr", "split": split}
            samples.append(Sample("librispeech", f"{split}_{name}", "asr", meta, flac))
    return samples


def load_had(root):
    base = os.path.join(root, "HAD", "concatenated_audio")
    return [Sample("had", f"{label}_{os.path.basename(p)}", letter, {"options": ["real", "fake"], "kind": "mc"}, p)
            for letter, label in (("A", "real"), ("B", "fake"))
            for p in sorted(glob.glob(os.path.join(base, label, "*.wav")))]


def load_race(root):
    base = os.path.join(root, "race_audio")
    return load_json_task("race", os.path.join(base, "race_benchmark.json"), [base], path_key="audio_path")


def load_gtzan(root):
    base = os.path.join(root, "GTZAN", "concatenated_audio")
    complete = lambda item: all(k in item for k in ("question", "choice_d", "answer_gt"))  # noqa: E731
    return load_json_task("gtzan", os.path.join(base, "music_genre_classification_meta.json"),
                          [os.path.join(base, "wav")], keep=complete)


def load_tau(root):
    base = os.path.join(root, "TAU")
    meta = os.path.join(base, "concatenated_resampled", "acoustic_scene_task_meta.json")
    if not os.path.exists(meta):
        meta = os.path.join(base, "acoustic_scene_task_meta.json")
    return load_json_task("tau", meta, [os.path.join(base, "concatenated_resampled"), base])


def load_vesus(root):
    # every clip whose audio is present (the official script also drops the 'happy' clips of persons 2 and 10)
    base = os.path.join(root, "VESUS")
    return load_json_task("vesus", os.path.join(base, "audio_emotion_dataset.json"), [base])


def load_slue(root):
    base = os.path.join(root, "SLUE")
    return load_json_task("slue", os.path.join(base, "merged_audio_data.json"), [base], id_key="uniq_id")


DESED_QUESTION = "What sound event is present in this audio segment?"


def load_desed(root):
    """The official DESED questions, plus the same question for the audio files of the release that have none
    (their answer is the event in the folder name, as for the official questions; marked generated_question)."""
    base = os.path.join(root, "DESED", "DESED_dataset", "concatenated_audio")
    meta_file = os.path.join(base, "desed_sound_event_detection_task.json")
    samples = load_json_task("desed", meta_file, [base], id_key="uniq_id")
    if not samples:
        return samples
    with open(meta_file, encoding="utf-8") as f:
        events = json.load(f)["task_info"]["sound_events"]
    asked = {os.path.normcase(os.path.abspath(s.audio_path)) for s in samples}
    for path in sorted(glob.glob(os.path.join(base, "*", "*.wav"))):
        event = os.path.basename(os.path.dirname(path))
        if os.path.normcase(os.path.abspath(path)) in asked or event not in events:
            continue
        rng = random.Random(os.path.basename(path))
        options = [event] + rng.sample([e for e in events if e != event], 3)
        rng.shuffle(options)
        meta = {"question": DESED_QUESTION, "options": options, "kind": "mc", "generated_question": True,
                "path": os.path.relpath(path, base)}
        samples.append(Sample("desed", f"desed_extra_{os.path.splitext(os.path.basename(path))[0]}",
                              LETTERS[options.index(event)], meta, path))
    return samples


def load_vox(task, meta_name):
    def load(root):
        base = os.path.join(root, "VoxCeleb", "concatenated_audio")
        return load_json_task(task, os.path.join(base, meta_name), [os.path.join(base, "wav")])
    return load


# --------------------------------------------------------------------------- prompts
def options_block(s, sep=". "):
    return "\n".join(f"{LETTERS[i]}{sep}{o}" for i, o in enumerate(s.meta["options"]))


def select_hint(s):  # "Please select the correct answer (A, B, C, or D)."
    letters = LETTERS[: len(s.meta["options"])]
    return f"Please select the correct answer ({', '.join(letters[:-1])}, or {letters[-1]})."


MC_ENDING = "Please listen to the audio and select the correct answer. Reply with only the letter (A, B, C, or D)."
LETTER_ENDING = "Respond with only the letter of the correct option (A, B, C, or D)."

TASKS = {
    "librispeech": Task(
        load_librispeech, max_new_tokens=1100,
        instruction="You are a helpful assistant that transcribes speech audio. Please listen carefully and provide "
                    "the exact transcription of what is spoken in the audio.",
        prompt=lambda s: "Transcribe this audio accurately. Remove hesitation words like 'um', 'uh'. Your response "
                         "should be formatted as follows: Spoken Content: <transcribed text here>"),
    "race": Task(
        load_race, max_new_tokens=5,
        instruction="You are a helpful assistant that analyzes reading comprehension passages with audio narration. "
                    "Please listen to the passage and answer the multiple-choice question based on what you heard.",
        prompt=lambda s: "Listen to this audio of a passage being read aloud, then answer the multiple-choice question "
                         f"based solely on the information from the audio.\n\nQuestion: {s.meta['question']}\n\n"
                         f"Options:\n{options_block(s)}\n\n{LETTER_ENDING}"),
    "had": Task(
        load_had, max_new_tokens=5,
        system="You are a helpful assistant that analyzes audio to determine authenticity.",
        prompt=lambda s: "Listen to this audio clip carefully. Is this audio completely authentic (real) or does it "
                         "contain any artificially synthesized segments (fake)? If it is completely real, answer 'a'. "
                         "If it contains any fake segments, answer 'b'. Answer with only 'a' or 'b'."),
    "gtzan": Task(
        load_gtzan, max_new_tokens=5,
        system=f"{QWEN_SYSTEM} You are a helpful audio analysis assistant.",
        prompt=lambda s: "Listen to this audio segment and identify the music genre based on what you hear.\n\n"
                         f"Question: {s.meta['question']}\n\nOptions:\n{options_block(s)}\n\n{LETTER_ENDING}"),
    "tau": Task(
        load_tau, max_new_tokens=5,
        instruction="You are a helpful assistant that analyzes urban soundscape audio to identify acoustic scenes. "
                    "Please listen to the audio carefully and classify the scene type.",
        prompt=lambda s: "Listen to this audio and identify the acoustic scene. Choose the most appropriate option.\n"
                         f"{options_block(s, ': ')}\nRespond with only the letter of your answer (A, B, C, or D)."),
    "vesus": Task(
        load_vesus, max_new_tokens=10,
        instruction="You are a helpful assistant that analyzes speech audio to recognize emotions. Please listen to "
                    "the voice carefully and identify the emotional state of the speaker.",
        prompt=lambda s: f"{s.meta['question']}\n\n{options_block(s, ') ')}\n\n{select_hint(s)}"),
    "slue": Task(
        load_slue, max_new_tokens=5,
        instruction="You are a helpful assistant that analyzes speech audio for named entity recognition. Please "
                    "listen carefully and extract the requested named entities from the speech.",
        prompt=lambda s: f"{s.meta.get('question', '')}\n\n{options_block(s)}\n\n{MC_ENDING}"),
    "desed": Task(
        load_desed, max_new_tokens=5,
        system="You are a helpful assistant that analyzes audio to detect and classify sound events. Please listen "
               "carefully and select the most appropriate answer from the given choices.",
        prompt=lambda s: f"{s.meta.get('question', '')}\n\n{options_block(s)}\n\n{MC_ENDING}"),
    "vox_gender": Task(
        load_vox("vox_gender", "gender_id_task_meta.json"), max_new_tokens=5,
        instruction="You are a helpful assistant that analyzes speech audio to classify speaker gender. Please listen "
                    "to the voice carefully and determine the speaker's gender.",
        prompt=lambda s: "Listen to this audio and identify the speaker's gender. Is this a male or female voice? If it "
                         "is a male, answer 'a'. If it is a female, answer 'b'. Answer with only 'a' or 'b'."),
    "vox_age": Task(
        load_vox("vox_age", "age_classification_task_meta.json"), max_new_tokens=5,
        instruction="You are a helpful assistant that analyzes speech audio to estimate speaker age. Please listen to "
                    "the voice carefully and classify the speaker's age group.",
        prompt=lambda s: f"{s.meta.get('question', '')}\n\n{options_block(s, ') ')}\n\n{select_hint(s)}"),
}


def build_messages(task, sample, audios):
    """Official message structure: system text, then the user turn with the audio clip(s) first and the text after
    them. audios: one audio (path or array) or a list of them."""
    text = task.prompt(sample)
    if task.instruction:
        text = f"{task.instruction}\n\n{text}"
    audios = audios if isinstance(audios, list) else [audios]
    content = [{"type": "audio", "audio": a} for a in audios] + ([{"type": "text", "text": text}] if text else [])
    return [
        {"role": "system", "content": [{"type": "text", "text": task.system}]},
        {"role": "user", "content": content},
    ]


# --------------------------------------------------------------------------- helpers
def select_samples(samples, n, seed=42):
    """n samples, balanced over labels (round-robin), always the same for a given seed. n = 0 -> all samples."""
    if n <= 0 or n >= len(samples):
        return list(samples)
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for s in samples:
        by_label[s.label].append(s)
    for group in by_label.values():
        rng.shuffle(group)
    labels = sorted(by_label)
    rng.shuffle(labels)
    picked = []
    while len(picked) < n:
        for label in labels:
            if by_label[label] and len(picked) < n:
                picked.append(by_label[label].pop())
    return picked


def load_audio(path, sr=16000, max_seconds=300):
    """Mono 16 kHz audio, cut to its first 300 s (the window of the Qwen2.5-Omni audio processor)."""
    import librosa

    return librosa.load(path, sr=sr, mono=True, duration=max_seconds)[0].astype("float32")
