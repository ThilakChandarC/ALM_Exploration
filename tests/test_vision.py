import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from alm_attn import INSTR, MEDIA, MEDIA_SPECIAL, SYS  # noqa: E402
from alm_attn.data import Sample  # noqa: E402
from alm_attn.scoring import extract_letter, open_answer_correct, score  # noqa: E402
from alm_attn.token_types import segment_prompt  # noqa: E402


def test_segment_image_prompt():
    # <|im_start|>system ... <|im_start|>user <|vision_bos|> <|IMAGE|>x3 <|vision_eos|> text <|im_start|>assistant
    ids = [151644, 1, 2, 151644, 3, 151652, 151655, 151655, 151655, 151653, 4, 151644, 5]
    types = segment_prompt(ids, 151644, 151655, 151652, 151653)
    assert types.tolist() == [SYS] * 3 + [INSTR] * 2 + [MEDIA_SPECIAL] + [MEDIA] * 3 + [MEDIA_SPECIAL] + [INSTR] * 3


@pytest.mark.parametrize("response,expected", [
    ("B", "B"), ("b.", "B"), ("a", "A"), ("(C) mountain", "C"), ("The answer is D", "D"), ("Answer: (B)", "B"),
    ("I think C.", "C"), ("They are on a farm.", "A"), ("I am not sure.", ""),
    ("The image shows (A) a potato and (B) a bowl. I hold the potato, so the answer is (D).", "D"),
])
def test_extract_letter(response, expected):
    assert extract_letter(response, ["farm", "street", "mountain", "park"]) == expected


def test_score_binary_and_open_answers():
    had = Sample("had", "x", "B", {"options": ["real", "fake"], "kind": "mc"})
    assert score(had, "b")["correct"] and not score(had, "a")["correct"]
    asr = Sample("librispeech", "x", "asr", {"transcription": "HELLO WORLD", "options": [], "kind": "asr"})
    assert score(asr, "Spoken Content: hello world.")["wer"] == 0
    aqa = Sample("clotho_aqa", "x", "no", {"options": [], "kind": "open"})
    assert score(aqa, "No.")["correct"] and not score(aqa, "Yes, there are birds.")["correct"]
    assert "correct" not in score(Sample("clotho", "x", "free", {"options": [], "kind": "free"}), "Rain falls.")
    assert open_answer_correct("Step 2", "2") and not open_answer_correct("Step 12", "2")
    assert open_answer_correct("about 3.5 m", "['3.5', '3.50']")


def test_benchmark_row_to_item():
    from alm_attn.benchmarks import mmau, yodas_mcq

    row = {"question": "What does the speaker say about videos? Provide only the choice number and the statement.\n"
                       "(1) They are great but not for everyone\n(2) They are the best way\n(3) They are always needed\n"
                       "(4) They are only for visual learners", "label": "3"}
    item = yodas_mcq(row)
    assert item["kind"] == "mc" and item["label"] == "C" and len(item["options"]) == 4
    assert item["options"][2] == "They are always needed" and "choice number" not in item["prompt"]
    assert "A. They are great but not for everyone" in item["prompt"]
    assert yodas_mcq({"question": "no options here", "label": "1"}) is None

    item = mmau({"instruction": "Who speaks?", "choices": ["(A) Man", "(B) Woman"], "answer": "(B) Woman"})
    assert item["label"] == "B" and item["options"] == ["Man", "Woman"]


def test_mmau_parts_are_disjoint():
    from alm_attn.benchmarks import BENCHMARKS

    def row(task, dataset):
        return {"instruction": "q", "choices": ["(A) x", "(B) y"], "answer": "(A) x",
                "other_attributes": json.dumps({"task": task, "dataset": dataset})}

    parts = ["mmau_speech", "mmau_meld", "mmau_voxceleb", "mmau_music", "mmau_sound"]
    for task, dataset, expected in [("speech", "meld", "mmau_meld"), ("speech", "voxceleb", "mmau_voxceleb"),
                                    ("speech", "iemocap", "mmau_speech"), ("music", "musicbench", "mmau_music"),
                                    ("sound", "AudioSet", "mmau_sound")]:
        hits = [p for p in parts if BENCHMARKS[p].to_item(row(task, dataset)) is not None]
        assert hits == [expected], (task, dataset, hits)


def test_every_default_task_has_a_place_in_the_study_table():
    import yaml

    from alm_attn.benchmarks import BENCH_TASKS
    from alm_attn.data import TASKS
    from alm_attn.groups import AUDIO_TYPES, GROUPS, TASK_TYPES

    config = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml")))
    for task in config["tasks"]:
        assert task in {**TASKS, **BENCH_TASKS}, f"{task} is not defined"
        task_type, audio_type = GROUPS[task]
        assert task_type in TASK_TYPES and audio_type in AUDIO_TYPES


def test_all_samples_by_default_and_cache(tmp_path):
    from alm_attn.benchmarks import load_benchmark

    folder = tmp_path / "mmau_music"
    folder.mkdir()
    items = [{"id": f"mmau_{i}", "kind": "mc", "label": "A", "options": ["x", "y"], "prompt": "q", "audio_path": "a.wav"}
             for i in range(5)]
    (folder / "index.json").write_text(json.dumps({"n": 0, "items": items}))  # n = 0: the cache holds every sample
    cfg = {"bench_root": str(tmp_path), "seed": 42, "n_per_task": 0, "n_per_benchmark": 0}
    assert len(load_benchmark("mmau_music", cfg)) == 5  # "all" by default
    assert len(load_benchmark("mmau_music", dict(cfg, n_per_benchmark=2))) == 2  # a limit takes the first samples
    assert len(load_benchmark("mmau_music", dict(cfg, n_per_task=3, n_per_benchmark=4))) == 3  # the smaller limit wins


def test_resize_to_576_tokens():
    from PIL import Image

    from alm_attn.vision_data import resize_to_tokens

    for size in [(500, 333), (640, 480), (1024, 1024), (200, 900)]:
        w, h = resize_to_tokens(Image.fromarray(np.zeros(size[::-1] + (3,), dtype=np.uint8)), 576).size
        assert w % 28 == 0 and h % 28 == 0
        assert abs((w // 28) * (h // 28) - 576) <= 0.1 * 576


def test_vision_config_uses_all_samples_and_entry_point_default(monkeypatch):
    from alm_attn.runner import parse_args
    from alm_attn.vision_data import VISION_TASKS

    config = os.path.join(os.path.dirname(__file__), "..", "configs", "vision.yaml")
    monkeypatch.setattr(sys, "argv", ["run_vision_attention.py"])
    cfg = parse_args(VISION_TASKS, config)
    assert set(cfg["tasks"]) == {"flickr30k", "aokvqa", "mmmu", "pcabench"}
    assert cfg["n_per_task"] == 0
    assert cfg["flickr30k_shards"] == "all"


def test_mmmu_loads_all_rows_and_interleaves_referenced_images(monkeypatch):
    from alm_attn import vision_data

    class Dataset:
        def __init__(self, rows):
            self.rows = rows

        def cast_column(self, name, feature):
            return self

        def __getitem__(self, key):
            if isinstance(key, str):
                return [row[key] for row in self.rows]
            return self.rows[key]

    def row(id, question, options, images):
        return {"id": id, "question": question, "options": repr(options), "answer": "A",
                "question_type": "multiple-choice", **{f"image_{i}": images.get(i) for i in range(1, 8)}}

    ds = Dataset([
        row("single", "<image 1> What is this?", ["one", "two"], {1: "first", 2: "explanation-only"}),
        row("multi", "Compare <image 2> with <image 1>.", ["<image 2>", "neither"], {1: "first", 2: "second"}),
    ])
    monkeypatch.setattr(vision_data, "hf_dataset", lambda *args, **kwargs: ds)
    single, multi = vision_data.load_mmmu({})
    assert single.image_fn() == ["first"]
    assert multi.image_fn() == ["first", "second"]
    content = vision_data.build_messages(multi, multi.image_fn())[1]["content"]
    assert [part["image"] for part in content if part["type"] == "image"] == ["second", "first", "second"]
    assert all("<image " not in part["text"] for part in content if part["type"] == "text")
    assert "Compare " in content[0]["text"] and "A. " in "".join(
        part["text"] for part in content if part["type"] == "text")


def test_mmmu_rejects_missing_referenced_image(monkeypatch):
    from alm_attn import vision_data

    class Dataset:
        def cast_column(self, name, feature):
            return self

        def __getitem__(self, key):
            columns = {"id": ["missing"], "question": ["<image 2> What?"], "options": ["['a', 'b']"],
                       "answer": ["A"], "question_type": ["multiple-choice"]}
            return columns.get(key, [None])

    monkeypatch.setattr(vision_data, "hf_dataset", lambda *args, **kwargs: Dataset())
    with pytest.raises(ValueError, match="missing image"):
        vision_data.load_mmmu({})
