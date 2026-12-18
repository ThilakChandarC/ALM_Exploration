# Attention analysis of Qwen2.5-Omni-3B on audio datasets (FastV-style), with a vision comparison

This project studies how much attention the decoder of an audio language model gives to each **type of input token**, layer by layer and head by head, while it generates an answer. It follows the attention analysis in the FastV paper, applied to audio. The same analysis is also run on FastV's own vision datasets, so the audio results can be compared with the vision findings (see [Vision comparison](#vision-comparison-fastv-datasets)).

## Token types
| type | content |
|---|---|
| `system` | system turn (`<|im_start|>system ... <|im_end|>\n`) |
| `audio` | the `<|AUDIO|>` positions, about 25 per second of audio (2,250–7,500 tokens for AudioMarathon) |
| `audio_special` | `<|audio_bos|>`, `<|audio_eos|>` |
| `instruction` | user text (task prompt) plus the chat-template tokens around it |
| `output` | tokens generated so far |

## Metrics
For a response with n generated tokens, layer j and token type t, let α^{i,j}_t be the attention (averaged over heads) that the query producing output token i puts on all tokens of type t:

* **Total attention allocation:** λ^j_t = Σ_{i=1..n} α^{i,j}_t
* **Attention efficiency:** ε^j_t = Σ_{i=1..n} α^{i,j}_t / |t|. For `output`, the number of visible output tokens at each step is used.
* `lambda_norm` and `epsilon_norm` divide by n, which makes responses of different lengths comparable. The plots use these.

Additional records:
* per-head values;
* attention to position 0 (attention sink);
* attention over 20 relative time bins of the audio (`probe.n_bins` in the config);
* **prompt-processing (prefill) type × type matrices**: how much instruction tokens attend to audio tokens in each layer. This is the main evidence for whether audio context is passed into the text tokens.

## Running within 11 GB (RTX 2080 Ti)
* Only the Thinker (the text-output part) is loaded, in fp16. The encoder of the unused modality (vision encoder for audio runs, audio encoder for vision runs) and the speech-generation part (Talker / Token2Wav) are not loaded. That leaves about 8 GB of weights.
* The model runs with `attn_implementation="sdpa"`. `AttentionProbe` wraps the registered `sdpa` function: the model's output is unchanged, and the attention probabilities are recomputed in fp32 for the query rows needed, in chunks, and immediately summed per token type. Full attention maps (about 64 GB for 7,500 tokens across all layers) are never stored.
* Only the last position goes through `lm_head` during prompt processing (greedy decoding only needs that one), which saves about 2.3 GB.
* `tests/test_probe.py` checks on a tiny random model that the probe matches the eager `output_attentions` exactly and does not change the generated tokens.

## Setup
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # pick the CUDA build for your system
pip install -r requirements.txt
# AudioMarathon data (some audio, e.g. GTZAN/VESUS, must be obtained separately; see each AUDIO_NOT_INCLUDED.txt)
huggingface-cli download Hezep/AudioMarathon --repo-type dataset --local-dir data/AudioMarathon
```

## Run
```bash
python -m pytest tests                                            # sanity checks (CPU, ~15 s)
python usrhomes/s1521/s1521/src/scripts/run_attention.py --config usrhomes/s1521/s1521/src/configs/default.yaml --tasks had --n-per-task 2        # smoke test on the GPU
python usrhomes/s1521/s1521/src/scripts/run_attention.py --config usrhomes/s1521/s1521/src/configs/default.yaml     # all tasks, every sample of every dataset (resumable); use --n-per-task 20 --n-per-benchmark 20 to subsample
python usrhomes/s1521/s1521/src/scripts/aggregate.py --results usrhomes/s1521/s1521/src/results/qwen25omni3b        # metrics per task -> aggregate.npz + summary_layers.csv
python usrhomes/s1521/s1521/src/scripts/plot.py --results usrhomes/s1521/s1521/src/results/qwen25omni3b             # figures -> results/qwen25omni3b/figures
```
Each sample is saved as `results/<model>/<task type>/<audio type>/<dataset>/<id>.npz`, with its response, score, token counts and peak GPU memory written to `responses.jsonl` in the same folder. Samples that already exist are skipped, so a run can be resumed.

## Study layout: task type x audio type
The goal is to find attention patterns that are shared by the same **task** or by the same **kind of audio**. Every dataset has a place in this table (`alm_attn/groups.py`); results are stored, averaged and plotted in that structure.

| audio type | transcription | MCQ answering | captioning | classification | open QA | instruction following |
|---|---|---|---|---|---|---|
| speech | `librispeech`, `yodas_en` | `race`, `yodas_mcq`, `slue`, `mmau_speech`, `mmau_voxceleb`, `mmau_pro_speech`, `mmau_pro_voice_chat` | - | `vesus`, `mmau_meld`, `vox_gender`, `vox_age`, `had` | - | `mmau_pro_if_speech` |
| music | - | `mmau_music`, `mmau_pro_music` | - | `gtzan` | - | `mmau_pro_if_music` |
| sound | - | `mmau_sound`, `mmau_pro_sound` | `audiocaps`, `clotho` | `tau`, `desed` | - | `mmau_pro_if_sound` |
| mixed | - | `mmau_pro_mixed` | - | - | - | - |
| spatial | - | `mmau_pro_spatial` | - | - | - | - |
| multi-clip | - | `mmau_pro_multi` | - | - | - | - |
| various | - | - | - | - | `mmau_pro_open` | - |

* **mixed**: one clip with several kinds of audio (sound+speech, sound+music, music+speech). **spatial**: questions about left / right / centre positions. **multi-clip**: 2-3 clips in one prompt (all clips are put in the prompt, in order; the position bins then run over all clips). **various**: MMAU-Pro open-ended questions, whose audio type is not labelled.
* **HAD** (real vs partly synthesized speech) is a two-way classification of speech. **voice chat**: the question is spoken in the audio; the options are given as text.
* **open QA and instruction following** have free-form answers that are logged with their references (instruction-following items also keep the instruction text and its constraints) but not scored automatically; they would need an LLM judge.

`aggregate.py` writes `results_table.md` (this table filled with the number of samples and the score of each dataset) and `summary_layers.csv` (all metrics with task type and audio type columns). `plot.py` adds:
* `study_table.png`: the table as a figure, attention allocation per layer in each cell;
* **`across_audio_types__<task type>.png`**: one task type compared across its audio types, e.g. MCQ answering on speech vs music vs sound vs mixed vs spatial vs multi-clip;
* **`across_task_types__<audio type>.png`**: one audio type compared across its task types, e.g. speech in transcription vs MCQ vs classification vs instruction following;
* `by_task_type.png` and `by_audio_type.png`: one panel per group, one line per dataset;
* group and cell rows in `fastv_summary.csv` (shallow vs deep layers).

Each `across_*` figure has the same panels: allocation (lambda / n) and efficiency (epsilon / n) for the system, audio, instruction and output tokens over the layers, plus the prefill attention of the instruction tokens to audio / system / instruction and of audio to audio. A line is the mean over the datasets of that cell; the legend lists them.

### AudioMarathon (`data_root`)
Use `huggingface.co/datasets/Hezep/AudioMarathon`. It has the same audio as the newer `AudioMarathon/AudioMarathon` release for every task, plus all the RACE audio (the newer release lacks 138 of the 237 RACE recordings); the newer release only adds AliMeeting, which is not used here. Every sample whose audio is in the copy is run:

| task | samples | notes |
|---|---|---|
| `librispeech` | 891 | LibriSpeech-long, all four splits (dev-clean, dev-other, test-clean, test-other); WER |
| `race` | 820 | every question (its 237 article recordings are all present) |
| `had` | 776 | 391 of the 1,167 metadata entries have no audio in the release |
| `gtzan`, `tau`, `slue`, `vox_gender`, `vox_age` | 120, 1,145, 490, 1,612, 957 | a few metadata entries without audio are skipped |
| `vesus` | 185 | every clip present (the official script also drops the "happy" clips of persons 2 and 10; here they are kept) |
| `desed` | 292 | the 254 official questions + the same question ("What sound event is present...", answer = the event of the folder) for the 38 files of the release that have none; marked `generated_question` |

Prompts and `max_new_tokens` follow the official AudioMarathon Qwen2.5-Omni scripts. Tasks whose files are missing are skipped with a message. Answers are scored with one simple generic parser (`alm_attn/scoring.py`: the option letter in the response, or WER for transcription); it is a sanity check and can differ slightly from the official parsers, and the attention results do not depend on it.

### Other datasets (streamed from the Hugging Face Hub)
`alm_attn/benchmarks.py`. By default **every sample** of each dataset is used (`n_per_benchmark: all`); set a number to use fewer. When a dataset has train / validation / test splits, the **validation** split is used. The samples are streamed and cached in `bench_root` (`data/audio_benchmarks`), so later runs reuse them. The full downloads are large (MMAU-Pro reads up to its whole 47.5 GB zip, Yodas MCQ is roughly 60 GB), so check the free disk space; an interrupted download of one dataset starts that dataset again.

| task | source | content | score |
|---|---|---|---|
| `mmau_speech`, `mmau_meld`, `mmau_voxceleb`, `mmau_music`, `mmau_sound` | `gamma-lab-umd/MMAU-test-mini` (1,000 questions; the full test set has no public answers), split by its own metadata: audio type and source dataset (MELD, VoxCeleb); `mmau_speech` excludes the MELD and VoxCeleb questions | multiple choice | accuracy |
| `mmau_pro_*` (11 parts) | `gamma-lab-umd/MMAU-Pro`: **all 5,305 questions**, split by category: speech 891, music 1,418, sound 1,048, mixed 191, voice chat 290, spatial 325, multi-clip 430, open 625, instruction following 29 + 29 + 29 (speech / music / sound). Audio is read from the remote zip; only the used clips are fetched | multiple choice (34 questions whose answer is not among the options, and the open / instruction-following questions, are free-form) | accuracy |
| `yodas_mcq` | `yophis/yodas2-mcqa`, config `10mins` (750; train / test only) | multiple choice about a 10-minute passage (only the first 300 s are heard); options "(1)...(4)" become A-D | accuracy |
| `yodas_en` | `espnet/long-yodas-segmented`, English only (about 25 h, about 310 clips) | consecutive utterances of one video are joined into clips of 30-300 s; transcription | WER |
| `audiocaps` | `OpenSound/AudioCaps`, **validation** (445 clips, the 5 captions of a clip are merged) | one-sentence caption | none (captions logged) |
| `clotho` | `ltuncay/chime-clotho`, **validation** (1,045; 5 reference captions) | one-sentence caption | none (captions logged) |

* Yodas2-MCQA also has `5mins` and `2mins` versions: change the config name in `BENCHMARKS["yodas_mcq"]`. Its audio is stored as float arrays (about 80 MB per question), so the download is slow. With the 10-minute version, questions about the part after 300 s cannot be answered, so its accuracy is only a rough sanity check.
* **Spatial audio** is converted to mono (the Qwen2.5-Omni audio encoder takes one channel), so left / right cues are lost; the attention is still recorded, but the answers are mostly guesses.
* **Multi-clip** questions put 2-3 clips (up to 300 s each) in one prompt, so prompts can reach about 22,500 audio tokens; whether these fit in 11 GB is not tested (lower `probe.query_chunk` if needed).
* **Why 300 s:** the Qwen2.5-Omni processor truncates audio to 300 s by default (its feature extractor window, `chunk_length: 300`); the code cuts clips to 300 s the same way (`load_audio`). The limit can be lifted by passing a larger `max_length` to the processor (checked on the processor only: 700 s gives 17,500 audio tokens). Whether the model handles that well, and whether it fits in 11 GB, is not tested.
* Licences of the original data (e.g. CC BY-NC for MMAU, Clotho captions) apply.

```bash
python scripts/run_attention.py --tasks mmau_pro_multi,clotho --n-per-task 5   # quick test of the streamed datasets
```
Samples are chosen per task with a fixed seed, balanced across answer labels.
## Vision comparison (FastV datasets)
The same probe, metrics and output format are used for image input, so audio and vision can be compared directly in the same model (Qwen2.5-Omni-3B, same 36 decoder layers). This is a **FastV-style comparison**, not an exact reproduction: FastV's attention experiment used LLaVA-1.5-7B and 1,000 sampled pairs. This configuration instead runs all samples in the evaluation splits below on Qwen, and the main plots use response-length-normalized metrics.

* **Datasets** (FastV Sec. 3.2 sampled N = 1000 pairs from these four), downloaded from the Hugging Face Hub into `data_root`:

  | task | dataset (split) | prompt | score |
  |---|---|---|---|
  | `flickr30k` | `lmms-lab-encoder/flickr30k` (test, all 9 shards, 31,783 images) | "Provide a one-sentence caption for the provided image." | none (caption + references logged) |
  | `aokvqa` | `HuggingFaceM4/A-OKVQA` (validation, 1,145) | question + A–D options + "Answer with the option's letter…" | accuracy |
  | `mmmu` | `lmms-lab-encoder/MMMU` (validation, 900 questions, including multi-image questions) | question and options; referenced images are inserted in the prompt | accuracy (open questions: approximate match) |
  | `pcabench` | `PCA-Bench/PCA-Bench-V1` (`test_open`, 317, 3 domains) | official `question_prompt` (asks for reasoning first) | action accuracy (last stated option) |
* **Image tokens:** every image is resized (aspect ratio kept) to about **576 LLM tokens**, the number LLaVA-1.5 had in FastV (`image_tokens` in `configs/vision.yaml`).
* **Token types:** `image` / `image_special` (`<|IMAGE|>`, `<|vision_bos|>`/`<|vision_eos|>`) take the places of `audio` / `audio_special`. Position bins span image tokens in prompt order; for multiple images they span all images together.
* **Memory:** for vision runs the audio encoder is dropped instead of the vision encoder.
* **Coverage:** the config requests every sample in the listed splits, not training or hidden-answer test splits. PCA-Bench items without a public answer are skipped. A GPU out-of-memory error during generation also skips the affected sample; non-finite attention is excluded from aggregation.

```bash
python scripts/run_vision_attention.py --tasks aokvqa --n-per-task 2     # smoke test
python scripts/run_vision_attention.py --config configs/vision.yaml      # all samples in the listed splits
python scripts/aggregate.py --results results/qwen25omni3b_vision
python scripts/plot.py --results results/qwen25omni3b results/qwen25omni3b_vision --out results/comparison
```
With several results folders, `plot.py` also writes:
* `modality_comparison.png`: task-averaged allocation and efficiency per token type, audio solid and vision dashed;
* `all_tasks_media_allocation.png`: every task's audio or image share;
* `fastv_summary.csv`: shallow (first 2 layers) vs deep layer averages, plus FastV's headline numbers (deep-layer system share and the system / media efficiency ratio; LLaVA-1.5: 85 % and 472×).

## Notes
* fp16 on Turing GPUs: samples whose attention contains non-finite values are flagged (`nonfinite`) and skipped during aggregation.
* If the prompt pass runs out of memory, lower `probe.query_chunk` or run with `--no-prefill-blocks`. The latter keeps all decoding-step metrics but drops the type × type matrices.
