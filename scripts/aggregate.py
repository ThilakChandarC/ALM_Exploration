"""Average the per-sample attention records of every dataset.

    python scripts/aggregate.py --results results/qwen25omni3b

Results are organised as <results>/<task type>/<audio type>/<dataset>/. Writes
  <dataset>/aggregate.npz     mean and standard error over samples of every metric
  summary_layers.csv          one row per dataset, layer, token type and metric (with task type and audio type)
  results_table.md            the study table: audio type (rows) x task type (columns), with samples and score per dataset
"""

import argparse
import glob
import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from alm_attn.groups import AUDIO_TYPES, TASK_TYPES  # noqa: E402
from alm_attn.metrics import prefill_mean, response_metrics  # noqa: E402


def mean_sem(values):
    x = np.asarray(values, dtype=float)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # NaN cells (e.g. token types without tokens)
        mean = np.nanmean(x, axis=0)
        sem = np.nanstd(x, axis=0, ddof=1) / np.sqrt(np.isfinite(x).sum(0)) if len(x) > 1 else mean * np.nan
    return mean, sem


def aggregate_task(task_dir):
    per_sample, infos = {}, []
    for path in sorted(glob.glob(os.path.join(task_dir, "*.npz"))):
        if os.path.basename(path) == "aggregate.npz":
            continue
        with np.load(path) as z:
            rec = {k: z[k] for k in z.files}
        info = json.loads(str(rec["info"]))
        if info["nonfinite"]:
            print(f"  skipping {os.path.basename(path)}: attention contains inf/NaN")
            continue
        values = response_metrics(rec)
        if "block" in rec:
            values.update(block=prefill_mean(rec, "block"), block_bins=prefill_mean(rec, "block_bins"))
        for k, v in values.items():
            per_sample.setdefault(k, []).append(v)
        infos.append(info)
    if not infos:
        return None

    agg = {"n_samples": len(infos), "type_names": infos[0]["type_names"], "modality": infos[0]["modality"],
           "task": infos[0]["task"], "task_type": infos[0]["task_type"], "audio_type": infos[0]["audio_type"],
           "n_generated_mean": np.mean([i["n_generated"] for i in infos]),
           "audio_seconds_mean": np.mean([i.get("audio_seconds", np.nan) for i in infos])}
    for k, v in per_sample.items():
        agg[f"{k}_mean"], agg[f"{k}_sem"] = mean_sem(v)
    for key in ("correct", "wer"):
        if key in infos[0]:
            agg["accuracy" if key == "correct" else "wer_mean"] = np.mean([i[key] for i in infos])
    return agg


def score_text(agg):
    if "accuracy" in agg:
        return f"acc {agg['accuracy']:.2f}"
    return f"WER {agg['wer_mean']:.1f}%" if "wer_mean" in agg else "no score"


def results_table(aggs):
    """Markdown table in the layout of the study: one row per audio type, one column per task type."""
    cells = {}
    for a in aggs:
        cells.setdefault((a["audio_type"], a["task_type"]), []).append(f"{a['task']} (n={a['n_samples']}, {score_text(a)})")
    rows = ["| audio type | " + " | ".join(TASK_TYPES) + " |", "|---|" + "---|" * len(TASK_TYPES)]
    for audio in (t for t in AUDIO_TYPES if any(k[0] == t for k in cells)):
        rows.append(f"| {audio} | " + " | ".join("<br>".join(cells.get((audio, t), ["-"])) for t in TASK_TYPES) + " |")
    return "\n".join(rows) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/qwen25omni3b")
    results = ap.parse_args().results

    csv_rows, aggs = ["task_type,audio_type,task,layer,type,metric,mean,sem,n"], []
    for task_dir in sorted(d for d in glob.glob(os.path.join(results, "*", "*", "*")) if os.path.isdir(d)):
        agg = aggregate_task(task_dir)
        if agg is None:
            continue
        np.savez_compressed(os.path.join(task_dir, "aggregate.npz"), **agg)
        aggs.append(agg)
        print(f"{agg['task_type']}/{agg['audio_type']}/{agg['task']}: {agg['n_samples']} samples, {score_text(agg)}, "
              f"mean output tokens={agg['n_generated_mean']:.1f}")
        for metric in ("lambda", "epsilon", "lambda_norm", "epsilon_norm"):
            mean, sem = agg[f"{metric}_mean"], agg[f"{metric}_sem"]
            for layer in range(mean.shape[0]):
                for t, name in enumerate(agg["type_names"]):
                    csv_rows.append(f"{agg['task_type']},{agg['audio_type']},{agg['task']},{layer},{name},{metric},"
                                    f"{mean[layer, t]:.6g},{sem[layer, t]:.6g},{agg['n_samples']}")
    with open(os.path.join(results, "summary_layers.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(csv_rows) + "\n")
    with open(os.path.join(results, "results_table.md"), "w", encoding="utf-8") as f:
        f.write(results_table(aggs))
    print(f"Wrote summary_layers.csv and results_table.md in {results}")


if __name__ == "__main__":
    main()
