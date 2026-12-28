# plotting helpers (matrices & attention maps)
# TODO: implement

# plotting helpers (matrices & attention maps)

import numpy as np
import torch
import matplotlib.pyplot as plt


def to_numpy(x):
    """Convert PyTorch tensors or arrays to NumPy."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()

    return np.asarray(x)


def plot_matrix(
    matrix,
    title="Matrix",
    cmap="viridis",
    figsize=(6, 5),
    save_path=None
):
    """Visualize a matrix using a heatmap."""

    matrix = to_numpy(matrix)

    fig, ax = plt.subplots(figsize=figsize)

    image = ax.imshow(matrix, cmap=cmap, aspect="auto")

    ax.set_title(title)
    ax.set_xlabel("Columns")
    ax.set_ylabel("Rows")

    fig.colorbar(image, ax=ax)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.show()


def plot_attention_map(
    attention,
    title="Attention Map",
    figsize=(7, 6),
    save_path=None
):
    """Visualize attention weights as a heatmap."""

    attention = to_numpy(attention)

    if attention.ndim != 2:
        raise ValueError("Attention map must be a 2D matrix.")

    fig, ax = plt.subplots(figsize=figsize)

    image = ax.imshow(
        attention,
        cmap="Blues",
        interpolation="nearest"
    )

    ax.set_title(title)
    ax.set_xlabel("Key Position")
    ax.set_ylabel("Query Position")

    fig.colorbar(image, ax=ax, label="Attention Weight")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.show()


if __name__ == "__main__":

    # Example matrix
    matrix = torch.randn(4, 4)

    # Example attention weights
    attention = torch.softmax(torch.randn(4, 4), dim=-1)

    plot_matrix(matrix, title="Sample Matrix")

    plot_attention_map(
        attention,
        title="Sample Attention Map"
    )
