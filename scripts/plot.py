"""Plot FastV-style attention figures from the aggregate.npz files of one or more runs.

    python scripts/plot.py --results results/qwen25omni3b                                   # one run
    python scripts/plot.py --results results/qwen25omni3b results/qwen25omni3b_vision \
                           --out results/comparison                                         # audio vs vision

Results are read from <results>/<task type>/<audio type>/<dataset>/aggregate.npz.

Figures (in <results>/figures, or --out):
  study_table.png                   the study table as a figure: audio type (rows) x task type (columns), lambda/n per cell
  by_task_type.png, by_audio_type.png  one panel per task type / audio type, one line per dataset (audio/image share)
  across_audio_types__<task type>.png  one task type compared across its audio types (e.g. MCQ on speech vs music vs sound)
  across_task_types__<audio type>.png  one audio type compared across its task types (e.g. speech in transcription vs MCQ)
  <task>_allocation_efficiency.png  lambda/n and epsilon/n per layer, one line per token type (FastV Fig. 3)
  <task>_heads.png                  layer x head heatmaps of the media (audio/image) and instruction allocation
  <task>_prefill_flow.png           prefill: attention from instruction / media queries to media, instruction, system
  <task>_prefill_blocks.png         prefill: query type x key type matrices for selected layers
  <task>_media_position.png         layer x position bin over the media tokens (audio time / image top -> bottom)
  all_tasks_media_allocation.png    media share and text share per layer, one line per task (audio solid, vision dashed)
  modality_comparison.png           task-averaged lambda/n and epsilon/n per token type, audio vs vision
  fastv_summary.csv                 shallow (first 2 layers) vs deep layers, as reported in FastV Sec. 3.3
"""

import argparse
import glob
import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)  # NaN cells (e.g. token types without tokens)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from alm_attn import INSTR, MEDIA, MEDIA_SPECIAL, OUT, SYS  # noqa: E402
from alm_attn.groups import AUDIO_TYPES, TASK_TYPES  # noqa: E402

COLORS = ["tab:blue", "tab:red", "tab:purple", "tab:green", "tab:orange"]  # one per token type
GROUP_COLORS = dict(zip(TASK_TYPES + AUDIO_TYPES, plt.cm.tab20.colors))  # one per task type / audio type
STYLE = {"audio": "-", "vision": "--"}
GENERIC_NAMES = ["system", "media", "media_special", "instruction", "output"]
SHALLOW = 2  # FastV: the first 2 layers are "shallow", the rest "deep"


def line(ax, y, label, color=None, ls="-", sem=None):
    x = np.arange(len(y))
    ax.plot(x, y, label=label, color=color, linestyle=ls)
    if sem is not None:
        ax.fill_between(x, y - sem, y + sem, alpha=0.2, color=color)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def save(fig, fig_dir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, name), dpi=150)
    plt.close(fig)


def plot_task(task, a, fig_dir):
    names = list(a["type_names"])
    media = names[MEDIA]

    # allocation and efficiency per layer
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for t, name in enumerate(names):
        line(axes[0], a["lambda_norm_mean"][:, t], name, COLORS[t], sem=a["lambda_norm_sem"][:, t])
        line(axes[1], a["epsilon_norm_mean"][:, t], name, COLORS[t], sem=a["epsilon_norm_sem"][:, t])
    axes[0].set(title=f"{task}: total attention allocation (lambda / n)", xlabel="layer", ylabel="attention share")
    axes[1].set(title=f"{task}: attention efficiency (epsilon / n)", xlabel="layer", ylabel="attention per token",
                yscale="log")
    axes[0].legend()
    save(fig, fig_dir, f"{task}_allocation_efficiency.png")

    # per head
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, t in zip(axes, (MEDIA, INSTR)):
        fig.colorbar(ax.imshow(a["lambda_head_norm_mean"][:, :, t], aspect="auto", origin="lower"), ax=ax)
        ax.set(title=f"{task}: {names[t]} allocation per head", xlabel="head", ylabel="layer")
    save(fig, fig_dir, f"{task}_heads.png")

    # where in the clip / image
    panels = [("decoding (mean per step)", a["bins_mean"])]
    if "block_bins_mean" in a:
        panels.append(("prefill: instruction queries", a["block_bins_mean"].mean(1)[:, INSTR]))
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4.5), squeeze=False)
    for ax, (title, m) in zip(axes[0], panels):
        fig.colorbar(ax.imshow(m, aspect="auto", origin="lower"), ax=ax)
        ax.set(title=f"{task}: attention over {media} tokens, {title}", ylabel="layer",
               xlabel="relative audio time bin" if media == "audio" else "image position bin (top -> bottom)")
    save(fig, fig_dir, f"{task}_media_position.png")

    if "block_mean" not in a:  # run with --no-prefill-blocks
        return
    block = a["block_mean"].mean(1)  # [L, query type, key type], mean over heads

    # prefill flow
    fig, ax = plt.subplots(figsize=(7, 4))
    line(ax, block[:, INSTR, MEDIA], f"instruction -> {media}", COLORS[INSTR])
    line(ax, block[:, MEDIA, MEDIA], f"{media} -> {media}", COLORS[MEDIA])
    line(ax, block[:, INSTR, INSTR], "instruction -> instruction", "gray")
    line(ax, block[:, INSTR, SYS], "instruction -> system", COLORS[SYS])
    ax.set(title=f"{task}: prefill attention by query/key type (mean per query)", xlabel="layer",
           ylabel="attention mass")
    ax.legend()
    save(fig, fig_dir, f"{task}_prefill_flow.png")

    # prefill type x type matrices
    L = block.shape[0]
    layers = sorted({0, 1, 2, L // 4, L // 2, 3 * L // 4, L - 1})
    types = [SYS, MEDIA_SPECIAL, MEDIA, INSTR]
    labels = [names[t] for t in types]
    fig, axes = plt.subplots(1, len(layers), figsize=(3.2 * len(layers), 3.4))
    for ax, layer in zip(axes, layers):
        m = block[layer][np.ix_(types, types)]
        ax.imshow(m, vmin=0, vmax=1, cmap="magma")
        ax.set_title(f"layer {layer}")
        ax.set_xticks(range(4), labels, rotation=60, fontsize=7)
        ax.set_yticks(range(4), labels, fontsize=7)
        for i, j in np.ndindex(4, 4):
            if np.isfinite(m[i, j]):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if m[i, j] < 0.5 else "black")
    fig.suptitle(f"{task}: prefill attention, query type (rows) -> key type (cols)")
    save(fig, fig_dir, f"{task}_prefill_blocks.png")


def group_means(aggs, key):
    """Curves averaged over the datasets of each group (each dataset counts equally); key = modality / task_type / audio_type."""
    groups = {}
    for a in aggs.values():
        groups.setdefault(str(a[key]), []).append(a)
    return {name: {k: np.nanmean([a[k] for a in group], axis=0) for k in ("lambda_norm_mean", "epsilon_norm_mean")}
            for name, group in groups.items()}


def plot_study_table(aggs, fig_dir):
    """The study table as a figure: audio type (rows) x task type (columns); every cell shows the attention allocation
    (lambda / n) per token type, averaged over the datasets of that cell. Empty cells stay empty, as in the table."""
    cells = {}
    for task, a in aggs.items():
        cells.setdefault((str(a["audio_type"]), str(a["task_type"])), []).append(a)
    rows = [t for t in AUDIO_TYPES if any(k[0] == t for k in cells)]
    fig, axes = plt.subplots(len(rows), len(TASK_TYPES), figsize=(4.2 * len(TASK_TYPES), 3 * len(rows)), squeeze=False)
    for i, audio in enumerate(rows):
        for j, task_type in enumerate(TASK_TYPES):
            ax, group = axes[i][j], cells.get((audio, task_type), [])
            if i == 0:
                ax.set_title(task_type, fontsize=11)
            if j == 0:
                ax.set_ylabel(audio, fontsize=11, rotation=0, labelpad=30)
            if not group:
                ax.text(0.5, 0.5, "-", ha="center", va="center", fontsize=16, transform=ax.transAxes)
                ax.set_xticks([]), ax.set_yticks([])
                continue
            mean = np.nanmean([a["lambda_norm_mean"] for a in group], axis=0)
            names = list(group[0]["type_names"])
            for t in (SYS, MEDIA, INSTR, OUT):
                line(ax, mean[:, t], names[t] if (i, j) == (0, 0) or t == MEDIA else None, COLORS[t])
            ax.set_ylim(0, 1)
            ax.text(0.98, 0.95, ", ".join(str(a["task"]) for a in group), ha="right", va="top", fontsize=6,
                    transform=ax.transAxes, wrap=True)
    for ax in axes[-1]:
        ax.set_xlabel("layer")
    axes[0][0].legend(fontsize=7, loc="center right")
    fig.suptitle("attention allocation (lambda / n) per layer: audio type (rows) x task type (columns)")
    save(fig, fig_dir, "study_table.png")


def cell_curves(aggs):
    """Curves of every cell (task type, audio type) of the study table: the mean over the datasets of the cell."""
    cells = {}
    for a in aggs.values():
        cells.setdefault((str(a["task_type"]), str(a["audio_type"])), []).append(a)
    out = {}
    for cell, group in cells.items():
        curves = {k: np.nanmean([a[k] for a in group], axis=0) for k in ("lambda_norm_mean", "epsilon_norm_mean")}
        if all("block_mean" in a for a in group):  # prefill type x type attention, mean over heads: [layers, query, key]
            curves["prefill"] = np.nanmean([a["block_mean"].mean(1) for a in group], axis=0)
        curves["datasets"] = [str(a["task"]) for a in group]
        curves["names"] = [str(n) for n in group[0]["type_names"]]
        out[cell] = curves
    return out


def plot_across(cells, fixed_key, fig_dir):
    """fixed_key = "task_type": one figure per task type that compares its audio types (e.g. MCQ answering on speech vs
    music vs sound); fixed_key = "audio_type": one figure per audio type that compares its task types. Each figure
    shows allocation and efficiency per token type and the prefill attention of the instruction tokens."""
    by_task = fixed_key == "task_type"
    fixed_values, vary_order = (TASK_TYPES, AUDIO_TYPES) if by_task else (AUDIO_TYPES, TASK_TYPES)
    for fixed in fixed_values:
        group = {cell[1 if by_task else 0]: c for cell, c in cells.items() if cell[0 if by_task else 1] == fixed}
        if not group:
            continue
        with_prefill = all("prefill" in c for c in group.values())
        rows = 3 if with_prefill else 2
        fig, axes = plt.subplots(rows, 4, figsize=(16, 3.4 * rows), squeeze=False)
        for vary in (v for v in vary_order if v in group):
            c, color = group[vary], GROUP_COLORS[vary]
            label = f"{vary}: {', '.join(c['datasets'])}"
            for col, t in enumerate((SYS, MEDIA, INSTR, OUT)):
                line(axes[0][col], c["lambda_norm_mean"][:, t], label, color)
                line(axes[1][col], c["epsilon_norm_mean"][:, t], label, color)
            if with_prefill:
                for col, (q, k) in enumerate(((INSTR, MEDIA), (INSTR, SYS), (INSTR, INSTR), (MEDIA, MEDIA))):
                    line(axes[2][col], c["prefill"][:, q, k], label, color)
        names = next(iter(group.values()))["names"]
        for col, t in enumerate((SYS, MEDIA, INSTR, OUT)):
            axes[0][col].set(title=f"{names[t]}: allocation (lambda / n)", ylabel="attention share")
            axes[1][col].set(title=f"{names[t]}: efficiency (epsilon / n)", ylabel="attention per token", yscale="log")
        if with_prefill:
            titles = [f"prefill: instruction -> {names[MEDIA]}", "prefill: instruction -> system",
                      "prefill: instruction -> instruction", f"prefill: {names[MEDIA]} -> {names[MEDIA]}"]
            for col, title in enumerate(titles):
                axes[2][col].set(title=title, ylabel="attention mass per query")
        for ax in axes[-1]:
            ax.set_xlabel("layer")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8)
        fig.suptitle(f"{fixed_key.replace('_', ' ')} = {fixed}, compared across {'audio' if by_task else 'task'} types")
        n_legend_rows = -(-len(labels) // 2)
        fig.tight_layout(rect=(0, min(0.35, 0.025 + 0.03 * n_legend_rows), 1, 0.97))
        fig.savefig(os.path.join(fig_dir, f"across_{'audio' if by_task else 'task'}_types__{fixed}.png"), dpi=150)
        plt.close(fig)


def plot_by_group(aggs, key, order, fig_dir):
    """One panel per group (task type or audio type); one line per dataset: attention share of the audio/image tokens."""
    present = [g for g in order if any(str(a[key]) == g for a in aggs.values())]
    fig, axes = plt.subplots(1, len(present), figsize=(4.5 * len(present), 3.8), squeeze=False)
    for ax, group in zip(axes[0], present):
        for task, a in aggs.items():
            if str(a[key]) == group:
                line(ax, a["lambda_norm_mean"][:, MEDIA], f"{task} ({a['audio_type'] if key == 'task_type' else a['task_type']})")
        ax.set(title=group, xlabel="layer", ylabel="audio / image attention share (lambda / n)")
        ax.legend(fontsize=6)
    save(fig, fig_dir, f"by_{key}.png")


def plot_comparison(aggs, fig_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for task, a in aggs.items():
        label, ls = f"{task} ({a['type_names'][MEDIA]})", STYLE[str(a["modality"])]
        line(axes[0], a["lambda_norm_mean"][:, MEDIA], label, ls=ls, sem=a["lambda_norm_sem"][:, MEDIA])
        line(axes[1], a["lambda_norm_mean"][:, OUT] + a["lambda_norm_mean"][:, INSTR], label, ls=ls)
    axes[0].set(title="media (audio / image) allocation (lambda / n) per task", xlabel="layer", ylabel="attention share")
    axes[1].set(title="text (instruction + output) allocation per task", xlabel="layer", ylabel="attention share")
    axes[0].legend(fontsize=6)
    save(fig, fig_dir, "all_tasks_media_allocation.png")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for mod, m in group_means(aggs, "modality").items():
        for t in (SYS, MEDIA, INSTR, OUT):
            line(axes[0], m["lambda_norm_mean"][:, t], f"{mod}: {GENERIC_NAMES[t]}", COLORS[t], STYLE[mod])
            line(axes[1], m["epsilon_norm_mean"][:, t], f"{mod}: {GENERIC_NAMES[t]}", COLORS[t], STYLE[mod])
    for ax in axes:
        ax.axvspan(-0.5, SHALLOW - 0.5, color="gray", alpha=0.12)
    axes[0].set(title="allocation (lambda / n), mean over tasks", xlabel="layer", ylabel="attention share")
    axes[1].set(title="efficiency (epsilon / n), mean over tasks", xlabel="layer", ylabel="attention per token",
                yscale="log")
    axes[0].legend(fontsize=7, ncol=2)
    fig.suptitle("audio (solid) vs vision (dashed); shaded = shallow layers (FastV)")
    save(fig, fig_dir, "modality_comparison.png")


def fastv_summary(aggs, fig_dir):
    """Shallow vs deep averages per token type, for every dataset and every group (modality, task type, audio type),
    plus FastV's headline numbers: the deep-layer system share and the system / media efficiency ratio
    (85 % and 472x for LLaVA-1.5 in FastV)."""
    rows = ["group,kind,layers,type,lambda_norm,epsilon_norm"]
    groups = [(task, "dataset", a) for task, a in aggs.items()]
    for key in ("modality", "task_type", "audio_type"):
        groups += [(name, key, m) for name, m in group_means(aggs, key).items()]
    groups += [(f"{task_type}/{audio_type}", "cell", c) for (task_type, audio_type), c in cell_curves(aggs).items()]
    print(f"FastV-style summary (deep = layers >= {SHALLOW}):")
    for name, kind, a in groups:
        lam, eps = a["lambda_norm_mean"], a["epsilon_norm_mean"]
        for part, rng in (("shallow", slice(0, SHALLOW)), ("deep", slice(SHALLOW, None))):
            for t, type_name in enumerate(GENERIC_NAMES):
                rows.append(f"{name},{kind},{part},{type_name},{np.nanmean(lam[rng, t]):.6g},{np.nanmean(eps[rng, t]):.6g}")
        deep = slice(SHALLOW, None)
        ratio = np.nanmean(eps[deep, SYS]) / np.nanmean(eps[deep, MEDIA])
        print(f"  {name:<22} {kind:<10} deep system share={np.nanmean(lam[deep, SYS]):6.1%}   "
              f"deep media share={np.nanmean(lam[deep, MEDIA]):6.1%}   eff(system)/eff(media)={ratio:8.1f}x")
    with open(os.path.join(fig_dir, "fastv_summary.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", default=["results/qwen25omni3b"], help="one or more results folders")
    ap.add_argument("--out", help="figure folder (default: <results>/figures, or results/comparison for several)")
    args = ap.parse_args()
    fig_dir = args.out or (os.path.join(args.results[0], "figures") if len(args.results) == 1
                           else os.path.join("results", "comparison"))
    os.makedirs(fig_dir, exist_ok=True)

    aggs = {}
    for results in args.results:  # <results>/<task type>/<audio type>/<dataset>/aggregate.npz
        for path in sorted(glob.glob(os.path.join(results, "*", "*", "*", "aggregate.npz"))):
            with np.load(path) as z:
                aggs[os.path.basename(os.path.dirname(path))] = {k: z[k] for k in z.files}
    if not aggs:
        raise SystemExit("No aggregate.npz found; run scripts/aggregate.py first.")

    for task, a in aggs.items():
        plot_task(task, a, fig_dir)
    plot_study_table(aggs, fig_dir)
    plot_by_group(aggs, "task_type", TASK_TYPES, fig_dir)
    plot_by_group(aggs, "audio_type", AUDIO_TYPES, fig_dir)
    cells = cell_curves(aggs)
    plot_across(cells, "task_type", fig_dir)
    plot_across(cells, "audio_type", fig_dir)
    plot_comparison(aggs, fig_dir)
    fastv_summary(aggs, fig_dir)
    print(f"Figures written to {fig_dir}")


if __name__ == "__main__":
    main()
