# saves attention heatmaps per head (grid)
# TODO: implement

# saves attention heatmaps per head (grid)
# saves actual attention heatmaps per head (grid)

import torch
import matplotlib.pyplot as plt
import os

from multi_head import MultiHead


def visualize_multi_head_attention(
    attention_weights,
    save_path="out/multi_head_attention.png"
):
    """
    Visualize attention maps of multiple heads.

    Input shape: (B, H, T, T)
    """

    if isinstance(attention_weights, torch.Tensor):
        attention_weights = attention_weights.detach().cpu().numpy()

    # Select first batch
    if attention_weights.ndim == 4:
        attention_weights = attention_weights[0]

    if attention_weights.ndim != 3:
        raise ValueError("Expected shape (H, T, T) or (B, H, T, T)")

    num_heads = attention_weights.shape[0]

    cols = min(4, num_heads)
    rows = (num_heads + cols - 1) // cols

    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(4 * cols, 4 * rows),
        squeeze=False
    )

    for head in range(num_heads):
        row = head // cols
        col = head % cols

        ax = axes[row, col]

        image = ax.imshow(
            attention_weights[head],
            cmap="Blues",
            interpolation="nearest"
        )

        ax.set_title(f"Attention Head {head + 1}")
        ax.set_xlabel("Key Position")
        ax.set_ylabel("Query Position")

        fig.colorbar(image, ax=ax)

    # Hide unused subplots
    for i in range(num_heads, rows * cols):
        axes[i // cols, i % cols].axis("off")

    fig.suptitle("Actual Multi-Head Attention")

    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    plt.savefig(save_path, dpi=150, bbox_inches="tight")

    print(f"Attention visualization saved to: {save_path}")

    plt.show()


if __name__ == "__main__":

    torch.manual_seed(0)

    # Model configuration
    d_model = 8
    n_heads = 4
    seq_len = 5
    batch_size = 1

    # Create multi-head attention model
    mha = MultiHead(
        d_model=d_model,
        n_heads=n_heads
    )

    # Sample input
    x = torch.randn(batch_size, seq_len, d_model)

    # Get model output and actual attention weights
    output, attention_weights = mha(x, trace=True)

    print("\nOutput shape:", tuple(output.shape))
    print("Attention weights shape:", tuple(attention_weights.shape))

    # Visualize actual attention weights
    visualize_multi_head_attention(attention_weights)

