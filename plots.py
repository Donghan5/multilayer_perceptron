"""Curves of the training histories."""

import matplotlib.pyplot as plt


def plot_curves(panels, path):
    """Draw one panel per entry: {title: {label: values per epoch}}."""
    figure, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 5))
    for axis, (title, curves) in zip(axes, panels.items()):
        for label, values in curves.items():
            axis.plot(range(1, len(values) + 1), values, label=label)
        axis.set_title(title)
        axis.set_xlabel("Epochs")
        axis.legend()
        axis.grid(True)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    print(f"Curves saved to {path}")
