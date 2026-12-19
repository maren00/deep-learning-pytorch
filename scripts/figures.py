"""Draw the README figures from the metrics stored in results/*.json."""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"

plt.rcParams.update({
    "figure.dpi": 150, "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
})


def load(name):
    """Read results/<name>.json."""
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def plot_character_accuracy(ax):
    final = load("sequence_models")["decryption"]["final"]
    labels = ["Intact", "Corrupted", "All"]
    values = [100 * final[key.lower()] for key in labels]
    bars = ax.barh(labels[::-1], values[::-1], height=0.5, color=BLUE)
    ax.bar_label(bars, fmt="%.2f%%", padding=4, color=INK)
    ax.set(xlim=(0, 122), xlabel="characters decoded correctly (%)",
           title="Corrupted cipher: accuracy by character")
    ax.set_xticks(range(0, 101, 25))


def plot_decrypter_training(axes):
    history = load("sequence_models")["decryption"]
    epochs = [i * history["epoch_step"] for i in range(len(history["train_loss"]))]
    axes[0].plot(epochs, history["train_loss"], color=BLUE, lw=2, label="train")
    axes[0].plot(epochs, history["test_loss"], color=ORANGE, lw=2, label="test")
    axes[0].set(xlabel="epoch", ylabel="cross-entropy", title="Loss")
    axes[0].legend()
    axes[1].plot(epochs, [100 * a for a in history["test_accuracy"]], color=ORANGE, lw=2)
    axes[1].axhline(87.5, color=MUTED, lw=1, ls="--")
    axes[1].text(epochs[-1], 85, "87.5% of characters arrive intact", ha="right", va="top",
                 color=MUTED)
    axes[1].set(xlabel="epoch", ylabel="test characters correct (%)", ylim=(0, 100),
                title="Test accuracy")


def plot_confusion(ax):
    matrix = load("sequence_models")["classification"]["confusion_matrix_h64_l2"]
    ax.imshow(matrix, cmap="Blues")
    top = max(map(max, matrix))
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, value, ha="center", va="center",
                    color="white" if value > top / 2 else INK)
    ax.set(xlabel="predicted class", ylabel="true class", title="LSTM, 2 layers, 64 units")


def plot_size_accuracy(ax):
    data = load("efficient_cnn")
    above, below = (0, 8), (0, -8)
    for model in data["models"]:
        separable = "Separable" in model["name"]
        dx, dy = below if model["name"] == "Separable, 5 blocks" else above
        name = model["name"].replace("Separable, ", "")
        ax.scatter(model["parameters"], model["test_accuracy"], s=55, zorder=3,
                   color=BLUE if separable else ORANGE)
        ax.annotate(f"{name}\n{model['test_accuracy']:.1f}%",
                    (model["parameters"], model["test_accuracy"]), (dx, dy),
                    textcoords="offset points", ha="center", va="bottom" if dy > 0 else "top")
    for colour, label in ((BLUE, "separable convolutions"), (ORANGE, "other networks")):
        ax.scatter([], [], s=55, color=colour, label=label)
    ax.legend(loc="center right", bbox_to_anchor=(1, 0.45))
    ax.vlines(data["parameter_budget"], 66, 106, color=MUTED, lw=1, ls="--")
    ax.text(data["parameter_budget"] * 0.93, 78, "150k budget", rotation=90, ha="right",
            va="center", color=MUTED)
    ax.set(xscale="log", xlim=(2e4, 2.2e6), ylim=(50, 106), xlabel="parameters (log scale)",
           ylabel="test accuracy (%)", title="SVHN digits: size against accuracy")
    ax.set_yticks(range(50, 101, 10))


def plot_transfer(ax):
    stages = load("efficient_cnn")["transfer"]["stages"]
    names = ["no block" if name == "none" else name for name, _ in stages]
    bars = ax.barh(names[::-1], [value for _, value in stages][::-1], height=0.55, color=BLUE)
    ax.bar_label(bars, fmt="%.1f%%", padding=4, color=INK)
    ax.set(xlim=(0, 115), xlabel="test accuracy on digits 9 and 0 (%)", ylabel="blocks updated",
           title="Fine-tuning on 200 images")
    ax.set_xticks(range(0, 101, 25))


def plot_vae_curve(ax, key, label, title):
    values = load("face_generation")["vae"][key]
    ax.plot(range(1, len(values) + 1), values, color=BLUE, lw=2)
    ax.set(xlabel="epoch", ylabel=label, ylim=(0, None), title=title,
           xticks=range(0, len(values) + 1, 5))


def plot_vae(axes):
    plot_vae_curve(axes[0], "train_mse", "MSE per pixel", "VAE: reconstruction error")
    plot_vae_curve(axes[1], "train_kl", "KL divergence", "VAE: KL term")


def plot_gan(axes):
    data = load("face_generation")["gan"]
    for ax, key, name in zip(axes, ("generator_loss", "discriminator_loss"),
                             ("generator", "discriminator")):
        ax.plot(range(1, len(data[key]) + 1), data[key], color=BLUE, lw=2)
        ax.set(xlabel="epoch", ylabel="loss", ylim=(0, None), title=f"GAN: {name} loss",
               xticks=range(1, len(data[key]) + 1, 2))


def save(name, draw, size, columns=1):
    """Create a figure, let ``draw`` fill it and store it in assets/."""
    fig, axes = plt.subplots(1, columns, figsize=size, layout="constrained")
    draw(axes)
    fig.savefig(ROOT / "assets" / f"{name}.png", metadata={"Software": None})
    plt.close(fig)


def plot_overview(axes):
    plot_character_accuracy(axes[0])
    plot_size_accuracy(axes[1])
    plot_vae_curve(axes[2], "train_mse", "MSE per pixel", "Face VAE: reconstruction error")


def main():
    save("overview", plot_overview, (14, 3.8), 3)
    save("decrypter_training", plot_decrypter_training, (9, 3.2), 2)
    save("sequence_confusion", plot_confusion, (3.8, 3.8))
    save("size_accuracy", plot_size_accuracy, (6.5, 4))
    save("transfer", plot_transfer, (6, 3.2))
    save("vae_training", plot_vae, (9, 3), 2)
    save("gan_training", plot_gan, (9, 3), 2)


if __name__ == "__main__":
    main()
