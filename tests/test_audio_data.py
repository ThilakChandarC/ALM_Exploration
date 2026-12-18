"""Tests of the audio dataset loaders (no model, no download)."""

import json
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from alm_attn.data import LETTERS, Sample, TASKS, build_messages  # noqa: E402


def wav(path, seconds=0.5):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, np.zeros(int(16000 * seconds), dtype="float32"), 16000)


def test_vesus_keeps_every_clip_and_desed_adds_questions_for_unasked_files(tmp_path):
    root = tmp_path
    vesus = root / "VESUS"
    wav(str(vesus / "2" / "happy.wav"))
    wav(str(vesus / "1" / "sad.wav"))
    item = {"question": "Emotion?", "choice_a": "happy", "choice_b": "sad", "choice_c": "angry", "choice_d": "fearful"}
    (vesus / "audio_emotion_dataset.json").write_text(json.dumps([
        dict(item, path="2/happy.wav", answer_gt="A", person_id=2, emotion_label="Happy"),  # dropped by the official script
        dict(item, path="1/sad.wav", answer_gt="B", person_id=1, emotion_label="Sad"),
        dict(item, path="9/missing.wav", answer_gt="B", person_id=9, emotion_label="Sad")]))  # no audio: skipped
    assert sorted(s.label for s in TASKS["vesus"].loader(str(root))) == ["A", "B"]

    base = root / "DESED" / "DESED_dataset" / "concatenated_audio"
    for name in ("Dog/Dog_single_01.wav", "Cat/Cat_concatenated_01.wav", "Other/odd.wav"):
        wav(str(base / name))
    events = ["Dog", "Cat", "Blender", "Frying", "Speech"]
    (base / "desed_sound_event_detection_task.json").write_text(json.dumps({
        "task_info": {"sound_events": events},
        "tasks": [{"path": "Dog/Dog_single_01.wav", "question": "What sound event is present in this audio segment?",
                   "choices": {"A": "Cat", "B": "Dog", "C": "Blender", "D": "Frying"}, "answer_gt": "B", "uniq_id": 1}]}))
    samples = TASKS["desed"].loader(str(root))
    assert len(samples) == 2  # the official question + one generated for Cat_concatenated_01 ("Other" is no event)
    extra = next(s for s in samples if s.meta.get("generated_question"))
    assert extra.meta["options"][LETTERS.index(extra.label)] == "Cat" and len(extra.meta["options"]) == 4
    assert "Cat" in TASKS["desed"].prompt(extra)


def test_missing_task_folder_gives_no_samples_instead_of_a_crash(tmp_path):
    assert TASKS["race"].loader(str(tmp_path)) == []


def test_multi_clip_messages_and_mmau_pro_items():
    from alm_attn.benchmarks import BENCH_TASKS, mmau_pro

    sample = Sample("mmau_pro_multi", "x", "A", {"prompt": "Which clip?", "options": ["first", "second"], "kind": "mc"})
    content = build_messages(BENCH_TASKS["mmau_pro_multi"], sample, ["a.wav", "b.wav"])[1]["content"]
    assert [c["type"] for c in content] == ["audio", "audio", "text"]

    row = {"category": "music", "question": "Genre?", "choices": ["rock", "jazz"], "answer": "jazz", "transcription": None,
           "task_identifier": None, "kwargs": None}
    assert mmau_pro(row)["label"] == "B"
    # open questions (the only "choice" is the reference answer) and answers outside the options are kept, unscored
    assert mmau_pro(dict(row, category="open", choices=["A long reference answer."], answer="A long reference answer."))["kind"] == "free"
    assert mmau_pro(dict(row, answer="blues"))["kind"] == "free"
    instruction = mmau_pro(dict(row, category="instruction following", choices=None, answer=None,
                                transcription="Describe the audio.", task_identifier="Include Keywords"))
    assert instruction["kind"] == "free" and instruction["instruction_text"] == "Describe the audio."


def test_audiocaps_rows_are_merged_per_clip(monkeypatch):
    import datasets

    from alm_attn.benchmarks import read_audiocaps

    rows = [{"youtube_id": y, "caption": c, "audio": {"bytes": b"RIFF" + y.encode(), "path": None}}
            for y, c in [("a", "dog barks"), ("b", "rain"), ("a", "a dog is barking"), ("b", "rain falls")]]

    class Fake(list):
        def decode(self, _):
            return self

    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: Fake(rows))
    clips = list(read_audiocaps("OpenSound/AudioCaps", "validation"))
    assert [(c["youtube_id"], c["captions"]) for c in clips] == [("a", ["dog barks", "a dog is barking"]),
                                                                 ("b", ["rain", "rain falls"])]
