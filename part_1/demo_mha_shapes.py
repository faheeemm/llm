# prints explicit matrix multiplications & shapes step-by-step
import torch
from attn_mask import causal_mask
from multi_head import MultiHead


def show(step: str, t: torch.Tensor):
    print(f"{step:<34}{tuple(t.shape)}")


def main():
    torch.manual_seed(0)
    B, T, C, H = 1, 3, 8, 2
    D = C // H
    mha = MultiHead(d_model=C, n_heads=H)
    x = torch.randn(B, T, C)
    show("x", x)

    qkv = x @ mha.qkv.weight.T  # what nn.Linear does (no bias)
    show("x @ W_qkv", qkv)
    q, k, v = (t.view(B, T, H, D).transpose(1, 2) for t in qkv.chunk(3, dim=-1))
    show("q, k, v (split into heads)", q)

    scores = q @ k.transpose(-2, -1) / D**0.5
    show("q @ k^T / sqrt(d_head)", scores)
    weights = scores.masked_fill(causal_mask(T), float("-inf")).softmax(dim=-1)
    show("mask + softmax", weights)
    out = weights @ v
    show("weights @ v", out)
    joined = out.transpose(1, 2).reshape(B, T, C)
    show("concat heads", joined)
    y = joined @ mha.proj.weight.T
    show("joined @ W_proj", y)

    expected, _ = mha(x)
    print("matches MultiHead:", torch.allclose(y, expected))


if __name__ == "__main__":
    main()