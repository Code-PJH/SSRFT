"""Draw the five-model training curves from the TensorBoard logs."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'figures'
MODELS = {
    "Gemma-4": "Gemma4-E2B-B",
    "Llama-3.1": "Llama3.1-8B-B",
    "LRC": "LRC-4B",
    "Gemma-4-IT": "Gemma4-E2B-Instruct",
    "Qwen-3.5-Ins": "Qwen3.5-9B-Instruct",
}
METHODS = {"SSRFT": ("SSRFT", "#7aabf4"), "SFT": ("no_character", "#fea3a0")}
SETTINGS = {"Expanded": ("logs_expand", "-", 1), "Non-Expanded": ("logs", "--", 0.6)}


def plot_training_dynamics():
    with plt.style.context("seaborn-v0_8-whitegrid"), plt.rc_context({
        "font.family": "Times New Roman", "font.size": 16, "pdf.fonttype": 42,
        "mathtext.fontset": "stix", "axes.linewidth": 0.8, "grid.linewidth": 0.6,
    }):
        OUTPUT.mkdir(exist_ok=True)
        for tag, ylabel, file_name in [
            ("train/loss", "Loss", "TrainLoss_all_16x7.2.pdf"),
            ("train/grad_norm", "Grad Norm", "TrainGradNorm_all_16x7.2.pdf"),
        ]:
            fig, axes = plt.subplots(1, len(MODELS), figsize=(16, 3.35))
            for ax, (title, prefix) in zip(axes, MODELS.items()):
                ax.set_title(title, fontweight="bold", fontsize=18)
                ax.grid(True, alpha=.3)
                if tag == "train/grad_norm":
                    ax.set_yscale("log")
                for method, (suffix, color) in METHODS.items():
                    for setting, (directory, style, opacity) in SETTINGS.items():
                        run = ROOT / directory / f"{prefix}-{suffix}-bf16"
                        log = EventAccumulator(str(run), size_guidance={"scalars": 0})
                        log.Reload()
                        points = log.Scalars(tag)
                        ax.plot([p.step for p in points], [p.value for p in points],
                                color=color, linestyle=style, alpha=opacity, linewidth=1.6,
                                label=f"{method} ({setting})")
                ax.set_xlabel("Steps", fontweight="bold")
                if ax is axes[0]:
                    ax.set_ylabel(ylabel, fontweight="bold")
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10], integer=True))
                ax.margins(x=.02)
            fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=4,
                       frameon=True, fontsize=16, bbox_to_anchor=(.5, 1.002), borderaxespad=.2)
            fig.subplots_adjust(left=.044, right=.996, bottom=.175, top=.77, wspace=.235)
            fig.savefig(OUTPUT / file_name, transparent=True)


if __name__ == "__main__":
    plot_training_dynamics()
    plt.show()
